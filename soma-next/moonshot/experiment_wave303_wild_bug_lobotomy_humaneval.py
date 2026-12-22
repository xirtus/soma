#!/usr/bin/env python3
"""experiment_wave303_wild_bug_lobotomy_humaneval.py — Wave 303 (`SYNTH-1`: `Gap 1 WILD-1` + `Wave 301`):

**Mid-Inference Holographic Bug Lobotomy on Public `HumanEval-30` (`1.55 GB Q4_1 3B`)**:
  - Combines Gap 1's `WILD-1` (Mid-Inference Bug Lobotomy) with SOMA's `V_core^perp`
    Negative-Selection operator (`W' = W - alpha * Pi_core_perp(dW_fail)`).
  - Evaluates on the first 30 tasks of public `openai/openai_humaneval`:
      * Arm A: Base `3B Q4_1` Greedy (`Pass@1`)
      * Arm B: Standard Traceback-Prompt Retry (`Pass@2-Prompt`: feed failing traceback in prompt)
      * Arm C (`WILD-1` Bug Lobotomy): On every task failing Arm A, compute a fast rank-2
        delta `dW_fail` in `V_core^perp` from `(prompt, failed_code)` (12 steps), subtract
        `alpha * dW_fail_perp` from `3B`, regenerate greedily, then restore `base_weights`!
  - Keep Gate: `Arm C (Bug Lobotomy) >= Arm B (Traceback Retry) + 2` (`>= +6.7 pp` on HumanEval-30).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from soma_v2_engine import apply_dora_weights, load_or_build_3b_cache  # noqa: E402

PY_SYS = (
    "You are an expert Python programmer. Complete the given Python function body cleanly. "
    "Return ONLY valid Python code inside a ```python ... ``` block."
)


def extract_py_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def verify_humaneval(gen_text: str, prompt: str, test_code: str, entry_point: str) -> Tuple[bool, str]:
    code = extract_py_code(gen_text)
    # If model repeated the def signature, use it directly; else indent/append after prompt
    if f"def {entry_point}" in code:
        full_prog = f"{code}\n\n{test_code}\ncheck({entry_point})\n"
    else:
        indented = "\n".join("    " + ln if ln.strip() else "" for ln in code.splitlines())
        full_prog = f"{prompt}\n{indented}\n\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_prog)
        tf_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, tf_path],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if res.returncode == 0:
            return True, "PASS"
        err = (res.stderr or res.stdout or "FAIL").strip().splitlines()[-1][:200]
        return False, err
    except Exception as e:
        return False, str(e)[:200]
    finally:
        Path(tf_path).unlink(missing_ok=True)


@torch.no_grad()
def gen_one(model, tok, device, user_prompt: str, max_new_tokens: int = 260) -> str:
    txt = tok.apply_chat_template(
        [{"role": "system", "content": PY_SYS}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tok(txt, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def compute_bug_lobotomy_delta(
    model,
    tok,
    device: torch.device,
    prompt_str: str,
    failed_reply: str,
    target_layers: List[int],
    wide_basis: Dict[Tuple[int, str], torch.Tensor],
    steps: int = 12,
    lr: float = 2.5e-3,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Compute a fast rank-2 delta toward the failing completion in V_core^perp, to be SUBTRACTED."""
    chat_prompt = tok.apply_chat_template(
        [{"role": "system", "content": PY_SYS}, {"role": "user", "content": prompt_str}],
        tokenize=False,
        add_generation_prompt=True,
    )
    p_ids = tok(chat_prompt, return_tensors="pt")["input_ids"][0]
    f_ids = tok(failed_reply, add_special_tokens=False, return_tensors="pt")["input_ids"][0][:192]
    full_ids = torch.cat([p_ids, f_ids]).unsqueeze(0).to(device)
    labels = full_ids.clone()
    labels[:, : len(p_ids)] = -100

    # Low-rank adapters on q_proj, v_proj, o_proj in target_layers
    adapters: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    handles = []
    rank = 2
    for li in target_layers:
        attn = model.model.layers[li].layer.self_attn
        for pname in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pname)
            out_f, in_f = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros((rank, in_f), device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn((out_f, rank), device=device, dtype=torch.float32) * 0.01)
            adapters[(li, pname)] = (A, B)

            def make_hook(a_p, b_p):
                def hook(_m, inp, out):
                    x = inp[0].float()
                    delta = (x @ a_p.t()) @ b_p.t()
                    return out + delta.to(out.dtype)
                return hook

            handles.append(mod.register_forward_hook(make_hook(A, B)))

    opt = torch.optim.AdamW([p for pair in adapters.values() for p in pair], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids=full_ids).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        # Project A (rank x in_f) orthogonal to V_core (in_f x k_null)
        with torch.no_grad():
            for key, (A, _B) in adapters.items():
                if key in wide_basis:
                    Q = wide_basis[key].to(device=device, dtype=torch.float32)
                    A.sub_((A @ Q) @ Q.t())

    for h in handles:
        h.remove()

    # Return NEGATED delta for subtraction (Bug Lobotomy)
    neg_deltas: Dict[Tuple[int, str], torch.Tensor] = {}
    with torch.no_grad():
        for key, (A, B) in adapters.items():
            neg_deltas[key] = -(B.detach() @ A.detach())
    return neg_deltas


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"=== Wave 303 (`SYNTH-1`): Mid-Inference Bug Lobotomy on HumanEval-30 ===", flush=True)

    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
        from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [ds[i] for i in range(60)]

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _base_ppl, target_layers, base_weights, row_norms, _wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    wide_basis = _wide_basis

    arm_a_pass = 0
    arm_b_pass = 0
    arm_c_pass = 0
    failed_items = []

    print("\n--- Arm A: Base 3B Q4_1 Greedy (Pass@1) ---", flush=True)
    for item in tasks:
        uprompt = f"Complete this Python function:\n```python\n{item['prompt']}\n```"
        gen = gen_one(host, tok, device, uprompt)
        ok, err = verify_humaneval(gen, item["prompt"], item["test"], item["entry_point"])
        if ok:
            arm_a_pass += 1
        else:
            failed_items.append((item, uprompt, gen, err))
    print(f"  [Arm A Greedy] {arm_a_pass}/60 ({arm_a_pass/60*100:.1f}%)", flush=True)

    arm_b_pass = arm_a_pass
    arm_c_pass = arm_a_pass

    print(f"\n--- Arm B (Traceback Retry) & Arm C (Bug Lobotomy) on {len(failed_items)} failed tasks ---", flush=True)
    for item, uprompt, bad_gen, err in failed_items:
        # Arm B: Standard Traceback Retry
        retry_prompt = f"{uprompt}\n\nYour previous attempt failed with:\n{err}\nFix the bug and return the corrected function."
        gen_b = gen_one(host, tok, device, retry_prompt)
        ok_b, _ = verify_humaneval(gen_b, item["prompt"], item["test"], item["entry_point"])
        if ok_b:
            arm_b_pass += 1

        # Arm C: WILD-1 Mid-Inference Bug Lobotomy (subtract dW_fail_perp, regenerate, restore)
        neg_deltas = compute_bug_lobotomy_delta(host, tok, device, uprompt, bad_gen, target_layers, wide_basis)
        apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.45)
        gen_c = gen_one(host, tok, device, uprompt)
        ok_c, _ = verify_humaneval(gen_c, item["prompt"], item["test"], item["entry_point"])
        # Restore clean base weights
        apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.0)
        if ok_c:
            arm_c_pass += 1

    verdict = "KEEP" if (arm_c_pass >= arm_b_pass + 2) else "KILL"
    out = {
        "wave": "wave303_wild_bug_lobotomy_humaneval60",
        "arm_a_greedy_60": arm_a_pass,
        "arm_b_traceback_retry_60": arm_b_pass,
        "arm_c_bug_lobotomy_60": arm_c_pass,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave303_bug_lobotomy_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 303 VERDICT: {verdict} | Greedy={arm_a_pass}/60 | TracebackRetry={arm_b_pass}/60 | BugLobotomy={arm_c_pass}/60 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

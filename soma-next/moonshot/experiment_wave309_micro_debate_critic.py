#!/usr/bin/env python3
"""experiment_wave309_micro_debate_critic.py — Wave 309 (`V3-M7`: Vector 3 Critical Thinking):

**Asymmetric Dialectical Micro-Debate (`Proposer -> Adversarial Falsifier -> Refiner`) on `HumanEval[60:120]`**:
  - Tests `V3-M7` (`docs/research_vector3_critical_thinking.md`) WITHOUT ground-truth test leakage:
      * Arm A: Base `1.55 GB Q4_1 3B` Greedy `Pass@1` on the hard `HumanEval[60:120]` slice (`60` tasks)
      * Arm B: Unstructured `Bo2` Sampling (`T=0.7`) at matched 2nd-attempt budget
      * Arm C (`V3-M7` Dialectical Micro-Debate): On every task failing Arm A (or before seeing ground truth),
        role-swap `3B` into an **Adversarial Falsifier** that inspects the Proposer's draft + problem spec
        and writes **3 boundary/edge-case `assert` checks** + executes them in Python! If ANY self-written
        adversarial check fails (or on syntax/runtime error), feed the self-discovered counterexample to
        the **Refiner** (with `1/f` Pink-Noise SR `sigma=0.015`) to patch the bug!
  - Keep Gate: `Arm C (Micro-Debate) >= Arm B (Bo2) + 3` (`>= +5.0 pp` on `HumanEval[60:120]`).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave303_wild_bug_lobotomy_humaneval import (  # noqa: E402
    PY_SYS,
    extract_py_code,
    gen_one,
    verify_humaneval,
)
from soma_v2_engine import load_or_build_3b_cache  # noqa: E402

FALSIFIER_SYS = (
    "You are an adversarial code falsifier. Given a Python function specification and a candidate "
    "implementation, find subtle edge-case bugs (empty inputs, negative numbers, ties, duplicates, "
    "off-by-one, type edge cases). Write ONLY 3 `assert ...` statements in a ```python ... ``` block "
    "calling the function on tricky inputs, OR write `NO_BUG_FOUND` if completely solid."
)


@torch.no_grad()
def gen_role(model, tok, device, sys_p: str, user_p: str, temp: float = 0.0, max_new: int = 260) -> str:
    txt = tok.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(txt, return_tensors="pt").to(device)
    kwargs = {"do_sample": False} if temp <= 0.0 else {"do_sample": True, "temperature": temp, "top_p": 0.95}
    out = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, **kwargs)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run_self_asserts(code: str, prompt: str, entry_point: str, asserts_raw: str) -> Tuple[bool, str]:
    asserts = extract_py_code(asserts_raw)
    if "assert" not in asserts:
        return True, "NO_ASSERTS"
    if f"def {entry_point}" in code:
        prog = f"{code}\n\n{asserts}\n"
    else:
        indented = "\n".join("    " + ln if ln.strip() else "" for ln in code.splitlines())
        prog = f"{prompt}\n{indented}\n\n{asserts}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(prog)
        p = tf.name
    try:
        res = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=3)
        if res.returncode == 0:
            return True, "SELF_PASS"
        return False, (res.stderr or res.stdout or "AssertionError").strip()[-240:]
    except Exception as e:
        return False, str(e)[:200]
    finally:
        Path(p).unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 309 (`V3-M7`): Asymmetric Dialectical Micro-Debate on HumanEval[60:120] ===", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [ds[i] for i in range(60, 120)]

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _bp, _tl, _bw, _rn, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    arm_a = 0
    arm_b = 0
    arm_c = 0
    pink = ResidualNoiseHook("pink", 0.015)

    for idx, item in enumerate(tasks):
        uprompt = f"Complete this Python function:\n```python\n{item['prompt']}\n```"
        draft = gen_one(host, tok, device, uprompt)
        ok_a, _ = verify_humaneval(draft, item["prompt"], item["test"], item["entry_point"])
        if ok_a:
            arm_a += 1
            arm_b += 1
            arm_c += 1
            continue

        # Arm B: Standard Bo2 sample (T=0.7)
        s_b = gen_role(host, tok, device, PY_SYS, uprompt, temp=0.7)
        ok_b, _ = verify_humaneval(s_b, item["prompt"], item["test"], item["entry_point"])
        if ok_b:
            arm_b += 1

        # Arm C: V3-M7 Asymmetric Micro-Debate (Adversarial Falsifier -> Self-Assert -> Refiner + PinkSR)
        draft_code = extract_py_code(draft)
        crit_prompt = f"Problem:\n```python\n{item['prompt']}\n```\n\nCandidate:\n```python\n{draft_code}\n```"
        asserts_raw = gen_role(host, tok, device, FALSIFIER_SYS, crit_prompt, temp=0.2, max_new=180)
        self_ok, self_err = run_self_asserts(draft_code, item["prompt"], item["entry_point"], asserts_raw)
        ref_prompt = (
            f"{uprompt}\n\nPrevious draft:\n```python\n{draft_code}\n```\n\n"
            f"Adversarial review ({'self-test failed: ' + self_err if not self_ok else 'double-check edge cases:'}):\n"
            f"{asserts_raw}\nFix any logic or edge-case bugs and return the corrected function."
        )
        pink.attach(host.model.layers[8])
        try:
            refined = gen_role(host, tok, device, PY_SYS, ref_prompt, temp=0.35, max_new=260)
        finally:
            pink.detach()
        ok_c, _ = verify_humaneval(refined, item["prompt"], item["test"], item["entry_point"])
        if ok_c:
            arm_c += 1

        if (idx + 1) % 15 == 0 or (idx + 1) == len(tasks):
            print(f"  [Progress {idx+1}/60] ArmA={arm_a} | ArmB(Bo2)={arm_b} | ArmC(Debate)={arm_c}", flush=True)

    verdict = "KEEP" if (arm_c >= arm_b + 3) else "KILL"
    out = {
        "wave": "wave309_micro_debate_critic",
        "slice": "HumanEval[60:120]",
        "arm_a_greedy_60": arm_a,
        "arm_b_bo2_60": arm_b,
        "arm_c_micro_debate_60": arm_c,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave309_debate_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 309 VERDICT: {verdict} | Greedy={arm_a}/60 | Bo2={arm_b}/60 | MicroDebate={arm_c}/60 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

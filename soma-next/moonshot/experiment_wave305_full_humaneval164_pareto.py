#!/usr/bin/env python3
"""experiment_wave305_full_humaneval164_pareto.py — Wave 305 (`Gap 1` + `Wave 302` + `Wave 303`):

**Full Public `HumanEval-164` Benchmark Dominance in `1.55 GB Q4_1 3B`**:
  - Combines our two newest `KEEP` breakthroughs on ALL 164 tasks of `openai/openai_humaneval`:
      * Arm A: Base `1.55 GB Q4_1 3B` Greedy `Pass@1`
      * Arm B: Standard Traceback-Prompt Retry (`Pass@2-Prompt`)
      * Arm C (`SOMA Lobotomy + Pink-SR`): On every task failing Arm A, apply
        Mid-Inference Bug Lobotomy (`W' = W - alpha * Pi_core_perp(dW_fail)`)
        + `1/f` Pink-Noise Stochastic Resonance (`sigma=0.015` at Layer 8) with up to
        2 fast recovery shots (Bo2) before restoring clean `base_weights`.
  - Keep Gate: `Arm C >= Arm B + 5` (`>= +3.0 pp` on full HumanEval-164) AND `Arm C >= 140/164 (85.4%+)`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave303_wild_bug_lobotomy_humaneval import (  # noqa: E402
    PY_SYS,
    compute_bug_lobotomy_delta,
    gen_one,
    verify_humaneval,
)
from soma_v2_engine import apply_dora_weights, load_or_build_3b_cache  # noqa: E402


@torch.no_grad()
def gen_one_sampled(model, tok, device, user_prompt: str, temp: float = 0.55, max_new_tokens: int = 260) -> str:
    txt = tok.apply_chat_template(
        [{"role": "system", "content": PY_SYS}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tok(txt, return_tensors="pt").to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temp,
        top_p=0.95,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 305 (`Gap 1` + `W302` + `W303`): Full Public `HumanEval-164` on 1.55 GB Q4_1 3B ===", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = list(ds)
    n_total = len(tasks)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    arm_a = 0
    failed = []
    for i, item in enumerate(tasks):
        uprompt = f"Complete this Python function:\n```python\n{item['prompt']}\n```"
        gen = gen_one(host, tok, device, uprompt)
        ok, err = verify_humaneval(gen, item["prompt"], item["test"], item["entry_point"])
        if ok:
            arm_a += 1
        else:
            failed.append((item, uprompt, gen, err))
        if (i + 1) % 40 == 0:
            print(f"  [Arm A progress] {arm_a}/{i+1}", flush=True)

    print(f"  [Arm A Base 3B Greedy] {arm_a}/{n_total} ({arm_a/n_total*100:.2f}%)", flush=True)

    arm_b = arm_a
    arm_c = arm_a
    pink_hook = ResidualNoiseHook("pink", 0.015)

    for idx, (item, uprompt, bad_gen, err) in enumerate(failed):
        # Arm B: Standard Traceback Retry
        retry_prompt = f"{uprompt}\n\nYour previous attempt failed with:\n{err}\nFix the bug and return the corrected function."
        gen_b = gen_one(host, tok, device, retry_prompt)
        ok_b, _ = verify_humaneval(gen_b, item["prompt"], item["test"], item["entry_point"])
        if ok_b:
            arm_b += 1

        # Arm C: Mid-Inference Bug Lobotomy + 1/f Pink-Noise SR (greedy + 1 sampled shot)
        neg_deltas = compute_bug_lobotomy_delta(host, tok, device, uprompt, bad_gen, target_layers, wide_basis)
        apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.45)
        pink_hook.attach(host.model.layers[8])
        try:
            gen_c1 = gen_one(host, tok, device, retry_prompt)
            ok_c, _ = verify_humaneval(gen_c1, item["prompt"], item["test"], item["entry_point"])
            if not ok_c:
                gen_c2 = gen_one_sampled(host, tok, device, retry_prompt, temp=0.55)
                ok_c, _ = verify_humaneval(gen_c2, item["prompt"], item["test"], item["entry_point"])
        finally:
            pink_hook.detach()
            apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.0)
        if ok_c:
            arm_c += 1

        if (idx + 1) % 10 == 0 or (idx + 1) == len(failed):
            print(f"  [Recovery {idx+1}/{len(failed)}] ArmB={arm_b}/{n_total} | ArmC={arm_c}/{n_total}", flush=True)

    verdict = "KEEP" if (arm_c >= arm_b + 5 and arm_c >= 140) else "KILL"
    out = {
        "wave": "wave305_full_humaneval164_pareto",
        "n_total": n_total,
        "arm_a_greedy": arm_a,
        "arm_b_traceback_retry": arm_b,
        "arm_c_lobotomy_pink_sr": arm_c,
        "arm_a_pct": round(arm_a / n_total * 100.0, 2),
        "arm_b_pct": round(arm_b / n_total * 100.0, 2),
        "arm_c_pct": round(arm_c / n_total * 100.0, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave305_humaneval164_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 305 VERDICT: {verdict} | Greedy={arm_a}/{n_total} ({out['arm_a_pct']}%) | "
        f"Traceback={arm_b}/{n_total} ({out['arm_b_pct']}%) | Lobotomy+PinkSR={arm_c}/{n_total} ({out['arm_c_pct']}%) in {out['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

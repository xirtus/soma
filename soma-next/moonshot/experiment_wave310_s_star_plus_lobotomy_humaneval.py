#!/usr/bin/env python3
"""experiment_wave310_s_star_plus_lobotomy_humaneval.py — Wave 310 (`Gap 1` + `W302` + `W303`):

**Matched-Budget `Bo4` vs. `Mid-Inference Bug Lobotomy + 1/f Pink-Noise SR` on `HumanEval[60:120]`**:
  - Same hard `60`-task slice (`HumanEval[60:120]`) as Wave 309, at **exact matched `4`-rollout budget**:
      * Arm A: Base `1.55 GB Q4_1 3B` Greedy (`Pass@1`)
      * Arm B: Standard `Bo4` (`1` greedy + `3` sampled `T=0.7` rollouts)
      * Arm C (`SOMA Lobotomy + Pink-SR Bo4`): On every task failing Arm A, compute `dW_fail_perp`
        (`12` steps, `< 1s`), subtract `alpha=0.45` from `3B`, attach Layer-8 `1/f` Pink-Noise SR
        (`sigma=0.015`), and run `3` sampled rollouts (`T=0.65`) with traceback context before
        restoring `base_weights`!
  - Keep Gate: `Arm C >= Arm B (Bo4) + 3` (`>= +5.0 pp` at matched `4`-rollout budget).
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
from experiment_wave305_full_humaneval164_pareto import gen_one_sampled  # noqa: E402
from soma_v2_engine import apply_dora_weights, load_or_build_3b_cache  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 310 (`Gap 1` + `W302` + `W303`): Matched-Budget Bo4 vs Lobotomy+PinkSR on HumanEval[60:120] ===", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [ds[i] for i in range(60, 120)]

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _bp, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    arm_a = 0
    arm_b = 0
    arm_c = 0
    pink = ResidualNoiseHook("pink", 0.015)

    for idx, item in enumerate(tasks):
        uprompt = f"Complete this Python function:\n```python\n{item['prompt']}\n```"
        draft = gen_one(host, tok, device, uprompt)
        ok_a, err_a = verify_humaneval(draft, item["prompt"], item["test"], item["entry_point"])
        if ok_a:
            arm_a += 1
            arm_b += 1
            arm_c += 1
            continue

        # Arm B: Standard Bo4 (3 sampled rollouts T=0.7)
        for _ in range(3):
            sb = gen_one_sampled(host, tok, device, uprompt, temp=0.70)
            ok_b, _ = verify_humaneval(sb, item["prompt"], item["test"], item["entry_point"])
            if ok_b:
                arm_b += 1
                break

        # Arm C: Lobotomy + Pink-Noise SR + Traceback (3 rollouts at T=0.65)
        retry_prompt = f"{uprompt}\n\nYour previous attempt failed with:\n{err_a}\nFix the bug and return the corrected function."
        neg_deltas = compute_bug_lobotomy_delta(host, tok, device, uprompt, draft, target_layers, wide_basis)
        apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.45)
        pink.attach(host.model.layers[8])
        try:
            for k in range(3):
                sc = gen_one(host, tok, device, retry_prompt) if k == 0 else gen_one_sampled(host, tok, device, retry_prompt, temp=0.65)
                ok_c, _ = verify_humaneval(sc, item["prompt"], item["test"], item["entry_point"])
                if ok_c:
                    arm_c += 1
                    break
        finally:
            pink.detach()
            apply_dora_weights(host, base_weights, row_norms, neg_deltas, alpha=0.0)

        if (idx + 1) % 15 == 0 or (idx + 1) == len(tasks):
            print(f"  [Progress {idx+1}/60] ArmA={arm_a} | ArmB(Bo4)={arm_b} | ArmC(Lob+PinkSR)={arm_c}", flush=True)

    verdict = "KEEP" if (arm_c >= arm_b + 3) else "KILL"
    out = {
        "wave": "wave310_s_star_plus_lobotomy_humaneval",
        "slice": "HumanEval[60:120]",
        "arm_a_greedy_60": arm_a,
        "arm_b_bo4_60": arm_b,
        "arm_c_lobotomy_pinksr_bo4_60": arm_c,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave310_lobotomy_bo4_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 310 VERDICT: {verdict} | Greedy={arm_a}/60 | Bo4={arm_b}/60 | Lob+PinkSR_Bo4={arm_c}/60 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

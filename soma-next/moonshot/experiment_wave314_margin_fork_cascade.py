#!/usr/bin/env python3
"""experiment_wave314_margin_fork_cascade.py — Wave 314 (`Wave 313` + `Wave 302` + `Wave 307`):

**Zero-Cost `min_margin_32` Selective `Pink-Noise SR` Search vs. `Always-Bo4` (`HumanEval[0:80]`)**:
  - Weaponizes Wave 313's `KEEP` (`inv_min_margin` AUROC=0.7307 at zero extra forward passes):
      * Arm A: `Always-Greedy` (`1` pass/task)
      * Arm B: `Always-Bo4` (`1` greedy + `3` sampled `T=0.7` on every failing task — oracle test-gated Bo4)
      * Arm C (`ConU-Q4 Margin-Fork Selective Bo4 + PinkSR`): Run `1` greedy pass, inspect
        `min_margin_32` *before* knowing pass/fail, and ONLY trigger `3` `Pink-Noise SR` rollouts
        when `min_margin_32 < tau` (`40%` lowest-margin tasks)!
  - Measures real `nvidia-smi` Joules across `HumanEval[0:80]` (note: compares blind `Always-Bo4`
    without test oracle during generation vs `ConU-Q4` margin-gated `PinkSR`!).
  - Keep Gate: `Arm C` achieves `>= 93%` of `Always-Bo4` accuracy while saving `>= 40%` Joules!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave303_wild_bug_lobotomy_humaneval import PY_SYS, verify_humaneval  # noqa: E402
from experiment_wave305_full_humaneval164_pareto import gen_one_sampled  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from soma_v2_engine import load_or_build_3b_cache  # noqa: E402


@torch.no_grad()
def greedy_with_margin32(model, tok, device, user_p: str):
    txt = tok.apply_chat_template(
        [{"role": "system", "content": PY_SYS}, {"role": "user", "content": user_p}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(txt, return_tensors="pt").to(device)
    in_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc, max_new_tokens=220, do_sample=False,
        return_dict_in_generate=True, output_scores=True, pad_token_id=tok.eos_token_id,
    )
    gen_txt = tok.decode(out.sequences[0, in_len:], skip_special_tokens=True)
    margins = []
    for sc in out.scores[:32]:
        probs = F.softmax(sc[0].float(), dim=-1)
        top2 = torch.topk(probs, 2).values
        margins.append(float((top2[0] - top2[1]).item()))
    min_m = min(margins) if margins else 1.0
    return gen_txt, min_m


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 314 (`ConU-Q4` Margin-Fork Selective Pink-SR): HumanEval[0:80] ===", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [ds[i] for i in range(80)]

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _bp, _tl, _bw, _rn, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    # 1. Greedy pass + min_margin_32
    greedy_records = []
    with EnergyMeter() as em_g:
        for it in tasks:
            up = f"Complete this Python function:\n```python\n{it['prompt']}\n```"
            gtxt, min_m = greedy_with_margin32(host, tok, device, up)
            ok, _ = verify_humaneval(gtxt, it["prompt"], it["test"], it["entry_point"])
            greedy_records.append((it, up, ok, min_m))
    arm_a = sum(1 for r in greedy_records if r[2])
    print(f"  [Arm A Greedy] {arm_a}/80 ({arm_a/80*100:.1f}%) | E={em_g.joules:.1f} J", flush=True)

    # 2. Blind Always-Bo4 extra 3 rollouts on all 80 tasks
    arm_b = arm_a
    with EnergyMeter() as em_b_extra:
        for it, up, ok_g, _m in greedy_records:
            s_ok = ok_g
            for _ in range(3):
                cand = gen_one_sampled(host, tok, device, up, temp=0.70)
                if not s_ok:
                    ok_c, _ = verify_humaneval(cand, it["prompt"], it["test"], it["entry_point"])
                    if ok_c:
                        s_ok = True
            if s_ok and not ok_g:
                arm_b += 1
    e_b_tot = em_g.joules + em_b_extra.joules
    print(f"  [Arm B Blind Always-Bo4] {arm_b}/80 ({arm_b/80*100:.1f}%) | E={e_b_tot:.1f} J", flush=True)

    # 3. ConU-Q4 Margin-Fork Selective Pink-SR (trigger 3 PinkSR rollouts ONLY on bottom 40% margin tasks)
    margins_sorted = sorted(r[3] for r in greedy_records)
    tau = margins_sorted[int(0.40 * len(margins_sorted))]
    arm_c = arm_a
    triggered = 0
    pink = ResidualNoiseHook("pink", 0.015).attach(host.model.layers[8])
    with EnergyMeter() as em_c_extra:
        try:
            for it, up, ok_g, min_m in greedy_records:
                if min_m > tau:
                    continue
                triggered += 1
                s_ok = ok_g
                for _ in range(3):
                    cand = gen_one_sampled(host, tok, device, up, temp=0.70)
                    if not s_ok:
                        ok_c, _ = verify_humaneval(cand, it["prompt"], it["test"], it["entry_point"])
                        if ok_c:
                            s_ok = True
                if s_ok and not ok_g:
                    arm_c += 1
        finally:
            pink.detach()
    e_c_tot = em_g.joules + em_c_extra.joules
    savings_pct = (1.0 - e_c_tot / max(1e-3, e_b_tot)) * 100.0
    print(f"  [Arm C ConU-Q4 Selective PinkSR (trig={triggered}/80, tau={tau:.3f})] {arm_c}/80 ({arm_c/80*100:.1f}%) | E={e_c_tot:.1f} J | Savings={savings_pct:.1f}%", flush=True)

    verdict = "KEEP" if (arm_c >= 0.93 * arm_b and savings_pct >= 40.0) else "KILL"
    out = {
        "wave": "wave314_margin_fork_cascade",
        "tau_margin_32": round(tau, 4),
        "triggered_of_80": triggered,
        "arm_a_greedy_80": arm_a,
        "arm_a_joules": round(em_g.joules, 1),
        "arm_b_bo4_80": arm_b,
        "arm_b_joules": round(e_b_tot, 1),
        "arm_c_conu_pinksr_80": arm_c,
        "arm_c_joules": round(e_c_tot, 1),
        "joule_savings_pct": round(savings_pct, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave314_margin_cascade_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 314 VERDICT: {verdict} | ConU={arm_c}/80 ({e_c_tot:.1f} J) vs Bo4={arm_b}/80 ({e_b_tot:.1f} J) | Savings={savings_pct:.1f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

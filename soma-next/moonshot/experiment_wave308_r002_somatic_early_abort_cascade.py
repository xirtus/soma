#!/usr/bin/env python3
"""experiment_wave308_r002_somatic_early_abort_cascade.py — Wave 308_r002 (`EMO-M1` + `EMO-M2`):

Repair of Wave 308:
  - In Wave 308, EMO-M1 Cascade hit 34/40 (85.0%) vs Always-3B 31/40 (77.5%), but running
    full Bo4 on 1.5B before escalating burned 11,270 J vs 6,411 J.
  - Wave 308_r002 adds Damasio Somatic-Marker Early Abort (`EMO-M2`):
      * Run ONLY 1 greedy pass on `1.5B` (no Bo3 sampling on 1.5B!).
      * Any task failing `1.5B` greedy triggers `CAUTION` -> immediately escalated in ONE
        batched `3B + Pink-Noise SR` pass (zero per-arm small-batch overhead!).
  - Keep Gate: `EMO-M1+M2 bo4 >= Always-3B bo4` AND `EMO-M1+M2 Joules <= 0.85 * Always-3B Joules`.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from experiment_wave308_micropsi_neuromodulatory_bus import ARMS_40  # noqa: E402
from soma_v2_engine import eval_tasks_batched, load_or_build_3b_cache, verify_c99_fenced  # noqa: E402


@torch.no_grad()
def eval_1p5b_greedy_only(model, tok, device) -> Tuple[int, List[Tuple[str, str, str]]]:
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    flat_prompts = []
    flat_meta = []
    for _arm, sys_p, tlist in ARMS_40:
        for p, h in tlist:
            flat_prompts.append(
                tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            )
            flat_meta.append((sys_p, p, h))

    enc = tok(flat_prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)

    g_ok = 0
    escalated: List[Tuple[str, str, str]] = []
    for i, (sp, p, h) in enumerate(flat_meta):
        ok, _ = verify_c99_fenced(tok.decode(out_g[i, in_len:], skip_special_tokens=True), h)
        if ok:
            g_ok += 1
        else:
            escalated.append((sp, p, h))
    tok.padding_side = old_side
    return g_ok, escalated


@torch.no_grad()
def eval_3b_batched_list(model, tok, device, items: List[Tuple[str, str, str]]) -> int:
    """Evaluate an arbitrary list of (sys_p, prompt, harness) in one batched greedy + Bo3 pass."""
    if not items:
        return 0
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for sp, p, _h in items
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
    solved = [False] * len(items)
    for i, (_sp, _p, h) in enumerate(items):
        ok, _ = verify_c99_fenced(tok.decode(out_g[i, in_len:], skip_special_tokens=True), h)
        if ok:
            solved[i] = True

    rem = [i for i, s in enumerate(solved) if not s]
    if rem:
        enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_r = enc_r["input_ids"].shape[1]
        out_s = model.generate(**enc_r, max_new_tokens=220, do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3, pad_token_id=tok.pad_token_id)
        for j, idx in enumerate(rem):
            for k in range(3):
                ok, _ = verify_c99_fenced(tok.decode(out_s[j * 3 + k, in_r:], skip_special_tokens=True), items[idx][2])
                if ok:
                    solved[idx] = True
                    break
    tok.padding_side = old_side
    return sum(solved)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 308_r002 (`EMO-M1+M2`): Greedy Somatic Early-Abort Cascade ===", flush=True)

    # 1. 1.5B Greedy-Only Somatic Triage (one batch of 40)
    tok1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    m1 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m1.eval()
    quantize_spine_asym_4bit_inplace(m1, 64)
    n1 = len(m1.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        m1.model.layers[i] = O1MaskWrapper(m1.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    with EnergyMeter() as em1:
        g1, escalated = eval_1p5b_greedy_only(m1, tok1, device)
    print(f"  [1.5B Greedy Triage] solved={g1}/40 | escalated={len(escalated)}/40 | E={em1.joules:.1f} J", flush=True)
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 3B + PinkSR
    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    m3, _bp3, _tl3, _bw3, _rn3, _wb3 = load_or_build_3b_cache(
        "Qwen/Qwen2.5-Coder-3B-Instruct", tok3, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    hook3 = ResidualNoiseHook("pink", 0.015).attach(m3.model.layers[int(0.22 * len(m3.model.layers))])

    all_40_items = [(sys_p, p, h) for _arm, sys_p, tlist in ARMS_40 for (p, h) in tlist]
    with EnergyMeter() as em3_all:
        b3 = eval_3b_batched_list(m3, tok3, device, all_40_items)
    print(f"  [Always-3B+PinkSR (batched)] bo4={b3}/40 | E={em3_all.joules:.1f} J", flush=True)

    with EnergyMeter() as em3_esc:
        esc_solved = eval_3b_batched_list(m3, tok3, device, escalated)
    hook3.detach()

    emo_bo4 = g1 + esc_solved
    emo_joules = em1.joules + em3_esc.joules
    savings_pct = (1.0 - emo_joules / max(1e-3, em3_all.joules)) * 100.0
    verdict = "KEEP" if (emo_bo4 >= b3 and emo_joules <= 0.85 * em3_all.joules) else "KILL"

    out = {
        "wave": "wave308_r002_somatic_early_abort_cascade",
        "triage_1p5b_greedy_40": g1,
        "triage_1p5b_joules": round(em1.joules, 1),
        "always_3b_bo4_40": b3,
        "always_3b_joules": round(em3_all.joules, 1),
        "emo_escalated": len(escalated),
        "emo_esc_solved": esc_solved,
        "emo_bo4_40": emo_bo4,
        "emo_joules": round(emo_joules, 1),
        "joule_savings_pct": round(savings_pct, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave308_r002_emo_bus_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 308_r002 VERDICT: {verdict} | EMO={emo_bo4}/40 ({emo_joules:.1f} J) vs Always-3B={b3}/40 ({em3_all.joules:.1f} J) | Savings={savings_pct:.2f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

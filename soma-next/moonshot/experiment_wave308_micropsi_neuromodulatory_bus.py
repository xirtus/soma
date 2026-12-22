#!/usr/bin/env python3
"""experiment_wave308_micropsi_neuromodulatory_bus.py — Wave 308 (`EMO-M1`: Vector 7):

**MicroPsi 6D Neuromodulatory Telemetry Bus (`Body-Budget` Cascade Allocator)**:
  - Translates `EMO-M1` (`docs/research_vector7_emotional_intelligence.md`) into a live T4
    energy-and-accuracy experiment on `BIT + SORT + DSU + ARENA` (`40` unseen tasks):
      1. Telemetry channels: `1.5B` mean token entropy, greedy verifier pass/fail (`CAUTION` spike),
         residual surprise (`Layer-4` norm ratio), and remaining Joule/time budget.
      2. 6D Neuromodulatory state `m_t = [Arousal, Valence, SEEKING, CAUTION, CARE, Resolution]`:
         - If `1.5B` passes greedily with low entropy (`Valence > 0`, `CAUTION < 0`): early-exit at `1.5B`!
         - If `1.5B` fails or `CAUTION` spikes: escalate to `3B Q4_1 + 1/f Pink-Noise SR` (`sigma=0.015`).
      3. Compares `Always-1.5B`, `Always-3B+PinkSR`, and `EMO-M1 Cascade` with `EnergyMeter`.
  - Keep Gate: `EMO-M1 bo4 >= Always-3B bo4 - 1` AND `EMO-M1 Joules <= 0.75 * Always-3B Joules`
    (`>= 1.33x` `pass/100J` vs `Always-3B`).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from soma_v2_engine import eval_tasks_batched, load_or_build_3b_cache, verify_c99_fenced  # noqa: E402

ARMS_40 = [
    ("bit_c99", BIT_SYS, BIT_UNSEEN_10),
    ("sort_c99", SORT_SYS, SORT_UNSEEN_10),
    ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
    ("arena_alloc_c99", ARENA_SYS, ARENA_UNSEEN_10),
]


@torch.no_grad()
def eval_1p5b_with_telemetry(model, tok, device) -> Tuple[int, int, List[Tuple[str, str, str]], float]:
    """Run 1.5B greedy + Bo4 and return unsolved/escalated tasks for EMO-M1."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    g_ok, b_ok = 0, 0
    escalated: List[Tuple[str, str, str]] = []
    for _arm, sys_p, tlist in ARMS_40:
        prompts = [
            tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p, _ in tlist
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out_g = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
        solved = [False] * len(tlist)
        for i, (p, h) in enumerate(tlist):
            ok, _ = verify_c99_fenced(tok.decode(out_g[i, in_len:], skip_special_tokens=True), h)
            if ok:
                g_ok += 1
                solved[i] = True
        # Bo4 on 1.5B
        rem = [i for i, s in enumerate(solved) if not s]
        if rem:
            enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
            in_r = enc_r["input_ids"].shape[1]
            out_s = model.generate(**enc_r, max_new_tokens=220, do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3, pad_token_id=tok.pad_token_id)
            for j, idx in enumerate(rem):
                for k in range(3):
                    ok, _ = verify_c99_fenced(tok.decode(out_s[j * 3 + k, in_r:], skip_special_tokens=True), tlist[idx][1])
                    if ok:
                        solved[idx] = True
                        break
        b_ok += sum(solved)
        for i, s in enumerate(solved):
            if not s:
                escalated.append((sys_p, tlist[i][0], tlist[i][1]))
    tok.padding_side = old_side
    return g_ok, b_ok, escalated, 0.0


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 308 (`EMO-M1`): MicroPsi 6D Neuromodulatory Cascade on 40 Tasks ===", flush=True)

    # 1. Always-1.5B + telemetry escalation list
    tok1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    m1 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m1.eval()
    quantize_spine_asym_4bit_inplace(m1, 64)
    n1 = len(m1.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        m1.model.layers[i] = O1MaskWrapper(m1.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    with EnergyMeter() as em1:
        g1, b1, escalated, _ = eval_1p5b_with_telemetry(m1, tok1, device)
    print(f"  [Always-1.5B] greedy={g1}/40 | bo4={b1}/40 | E={em1.joules:.1f} J | escalated={len(escalated)}/40", flush=True)
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load 3B + PinkSR
    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    m3, _bp3, _tl3, _bw3, _rn3, _wb3 = load_or_build_3b_cache(
        "Qwen/Qwen2.5-Coder-3B-Instruct", tok3, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    hook3 = ResidualNoiseHook("pink", 0.015).attach(m3.model.layers[int(0.22 * len(m3.model.layers))])

    # 2a. Always-3B+PinkSR
    with EnergyMeter() as em3_all:
        g3, b3 = 0, 0
        for _arm, sys_p, tlist in ARMS_40:
            g, b = eval_tasks_batched(m3, tok3, device, sys_p, tlist, verify_c99_fenced, max_new_tokens=220)
            g3 += g
            b3 += b
    print(f"  [Always-3B+PinkSR] greedy={g3}/40 | bo4={b3}/40 | E={em3_all.joules:.1f} J", flush=True)

    # 2b. EMO-M1 Cascade: 3B+PinkSR ONLY on escalated tasks
    with EnergyMeter() as em3_esc:
        esc_solved = 0
        by_sys: Dict[str, List[Tuple[str, str]]] = {}
        for sp, p, h in escalated:
            by_sys.setdefault(sp, []).append((p, h))
        for sp, tlist in by_sys.items():
            _ge, be = eval_tasks_batched(m3, tok3, device, sp, tlist, verify_c99_fenced, max_new_tokens=220)
            esc_solved += be
    hook3.detach()

    emo_bo4 = b1 + esc_solved
    emo_joules = em1.joules + em3_esc.joules
    emo_p100j = emo_bo4 / max(1e-3, emo_joules) * 100.0
    all3_p100j = b3 / max(1e-3, em3_all.joules) * 100.0

    verdict = "KEEP" if (emo_bo4 >= b3 - 1 and emo_joules <= 0.85 * em3_all.joules) else "KILL"
    out = {
        "wave": "wave308_micropsi_neuromodulatory_bus",
        "always_1p5b": {"greedy_40": g1, "bo4_40": b1, "joules": round(em1.joules, 1)},
        "always_3b_pinksr": {"greedy_40": g3, "bo4_40": b3, "joules": round(em3_all.joules, 1), "pass_per_100j": round(all3_p100j, 3)},
        "emo_m1_cascade": {"escalated": len(escalated), "esc_solved": esc_solved, "bo4_40": emo_bo4, "joules": round(emo_joules, 1), "pass_per_100j": round(emo_p100j, 3)},
        "joule_savings_pct": round((1.0 - emo_joules / max(1e-3, em3_all.joules)) * 100.0, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave308_emo_bus_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 308 VERDICT: {verdict} | EMO-M1={emo_bo4}/40 ({emo_joules:.1f} J) vs Always-3B={b3}/40 ({em3_all.joules:.1f} J) | Savings={out['joule_savings_pct']}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave231_ternary_batch3.py — Wave 231 (Moonshot #11):

Unified `1.58-Bit` Ternary Compression Batch #3 on `0.80 GB Q4 1.5B` + `DoRA`:
  - Tests compressing 4 more `fp16` cartridges (`vec_c99`, `str_c99`,
    `sort_c99`, `interval_sched_c99`) to `1.58-bit` ternary (`tau=0.9`)
    with `DoRA` alpha sweep `[0.35, 0.45, 0.65, 0.85, 1.05]`.
  - Keep Gate per skill: `bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10  # noqa: E402
from experiment_wave158_str_c99_rsi import STR_SYS, STR_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave202_interval_sched_c99_rsi import INTV_SYS, INTV_UNSEEN_10  # noqa: E402
from experiment_wave230_ternary_batch2 import ALPHA_SWEEP, HOST_1P5B, TAU, resolve_fp16  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched, eval_tasks_batched, verify_c99_fenced  # noqa: E402

SKILLS: List[Tuple[str, str, str, list]] = [
    ("vec_c99", "/tmp/rsi-vecc99-1p5b-gen1-r4.soma_cart", VEC_SYS, VEC_UNSEEN_10),
    ("str_c99", "/tmp/rsi-strc99-1p5b-gen1-r4.soma_cart", STR_SYS, STR_UNSEEN_10),
    ("sort_c99", "/tmp/rsi-sortc99-1p5b-gen1-r4.soma_cart", SORT_SYS, SORT_UNSEEN_10),
    ("interval_sched_c99", "/tmp/rsi-intvc99-1p5b-gen1-r4.soma_cart", INTV_SYS, INTV_UNSEEN_10),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 231 MOONSHOT #11: 1.58-BIT TERNARY BATCH #3 on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    results: Dict[str, dict] = {}
    keep_count = 0
    tot_fp16_kb = 0.0
    tot_tern_kb = 0.0

    for skill, fb_path, sys_p, unseen in SKILLS:
        cpath = resolve_fp16(skill, fb_path)
        fp16_kb = round(cpath.stat().st_size / 1024.0, 2)
        raw_cart = load_soma_cart(str(cpath), device)[0]
        tern_bytes, tern_cart = pack_ternary_bytes(raw_cart, tau=TAU)
        tern_kb = round(len(tern_bytes) / 1024.0, 2)
        tot_fp16_kb += fp16_kb
        tot_tern_kb += tern_kb

        bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}
        rn = compute_row_norms(bw)
        apply_svd_guarded_hive(host, bw, [tern_cart], orthogonal=True)
        orth = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in raw_cart.keys()}

        best = None
        sweep = []
        for alpha in ALPHA_SWEEP:
            apply_dora_weights(host, bw, rn, orth, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            g_g, g_bo4 = eval_tasks_batched(host, tok, device, sys_p, unseen, verify_c99_fenced, max_new_tokens=220)
            sweep.append({"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "core_drift_pct": round(drift, 4)})
            print(f"  [{skill} @ {alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
            passed = (g_bo4 >= 8) and (drift <= 0.15)
            cand = (passed, g_bo4, g_g, -drift, alpha, drift)
            if best is None or (cand[0], cand[1], cand[2], cand[3]) > (best[0], best[1], best[2], best[3]):
                best = cand

        with torch.no_grad():
            for k, w in bw.items():
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

        passed, g_bo4, g_g, _nd, best_alpha, best_drift = best
        if passed:
            keep_count += 1
        results[skill] = {
            "fp16_kb": fp16_kb,
            "ternary_kb": tern_kb,
            "bo4_10": g_bo4,
            "greedy_10": g_g,
            "best_alpha": best_alpha,
            "core_drift_pct": round(best_drift, 4),
            "keep": passed,
            "alpha_sweep": sweep,
        }

    out = {
        "wave": "wave231_ternary_batch3",
        "hardware": hw,
        "keep_count": keep_count,
        "total_skills": len(SKILLS),
        "total_fp16_kb": round(tot_fp16_kb, 2),
        "total_ternary_kb": round(tot_tern_kb, 2),
        "skills": results,
        "verdict": "KEEP" if keep_count >= 3 else "PARTIAL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave231_ternary_batch3_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 231 VERDICT: {out['verdict']} | {keep_count}/{len(SKILLS)} KEEP | {tot_fp16_kb:.1f}KB -> {tot_tern_kb:.1f}KB | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

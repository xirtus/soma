#!/usr/bin/env python3
"""experiment_wave253_r002_fh_dora_sweep.py — Wave 253_r002:

Fast 60s DoRA Sweep `[0.55, 0.85, 1.05]` on saved `/tmp/rsi-fhc99-gen1-r4.soma_cart` (`3B`):
  - Wave 253 lifted `3B` greedy `5/10 -> 7/10` (`7/10` Bo4 @ `0.75`, `+0.1261%` drift).
  - Keep Gate: `gen1_fh_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave253_fenwick_heap_c99_rsi import FH_SYS, FH_UNSEEN_10  # noqa: E402
from soma_v2_engine import apply_dora_weights, eval_ppl_batched, eval_tasks_batched, load_or_build_3b_cache, verify_c99_fenced  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 253_r002: 60S DORA SWEEP ON FENWICK_HEAP_C99 3B on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, _tl, base_weights, row_norms, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-fhc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    fresh_cart = load_soma_cart("/tmp/rsi-fhc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.55, 0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, FH_SYS, FH_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave253_r002_fh_dora_sweep",
        "hardware": hw,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_fh_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave253_r002_fh_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 253_r002 VERDICT: {out['verdict']} | Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

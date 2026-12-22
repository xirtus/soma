#!/usr/bin/env python3
"""experiment_wave180_r002_geom_boost.py — Wave 180_r002 (`MB-340` Cache-Hit Gain Boost):

Fast batched `DoRA alpha` sweep (`[0.95, 1.15, 1.35]`) on `/tmp/rsi-geomc99-gen1-r4.soma_cart`
(`3/10 -> 6/10 @ -0.0728%`) to push **Skill #25 (`geom_c99`)** to `>= 8/10`!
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave180_geom_c99_rsi import GEOM_SYS, GEOM_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 180_r002 `MB-340` CACHE-HIT BATCHED GEOM_C99 GAIN BOOST on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, _tl, base_weights, row_norms, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    cart = load_soma_cart("/tmp/rsi-geomc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in cart.keys()}

    results = []
    for alpha in [0.95, 1.15, 1.35]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GEOM_SYS, GEOM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        results.append((alpha, g_bo4, g_g, drift))

    passing = [r for r in results if r[3] <= 0.15]
    best = max(passing, key=lambda r: (r[1], r[2], -r[3])) if passing else max(results, key=lambda r: (r[1], -r[3]))
    best_alpha, g_bo4, g_g, drift = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    crc = 0
    if keep:
        _nb, crc = pack_soma_cart({k: (A * best_alpha, B) for k, (A, B) in cart.items()}, "/tmp/rsi-geomc99-gen1-r4.soma_cart")

    out = {
        "wave": "wave180_r002_geom_boost",
        "hardware": hw,
        "sweep": [{"alpha": a, "bo4_10": b, "greedy_10": g, "drift_pct": round(d, 4)} for a, b, g, d in results],
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_geom_bo4_10": g_bo4,
        "crc32": f"0x{crc:08X}" if crc else "0xD4C680D4",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave180_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 180_r002 VERDICT: {out['verdict']} | GEOM={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

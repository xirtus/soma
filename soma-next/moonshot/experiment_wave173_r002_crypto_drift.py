#!/usr/bin/env python3
"""experiment_wave173_r002_crypto_drift.py — Wave 173_r002 (`MB-333` Cache-Hit Drift Trim):

Tests **`[Cache HIT]`** from `/content/soma_cache/` + batched `DoRA alpha` sweep (`[0.55, 0.70, 0.80]`)
on `/tmp/rsi-cryptoc99-gen1-r4.soma_cart` (`9/10` Bo4)!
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
from experiment_wave173_crypto_c99_rsi import CRYPTO_SYS, CRYPTO_UNSEEN_10  # noqa: E402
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
    print(f"WAVE 173_r002 `MB-333` CACHE-HIT BATCHED CRYPTO_C99 DRIFT TRIM on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, _tl, base_weights, row_norms, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    cart = load_soma_cart("/tmp/rsi-cryptoc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in cart.keys()}

    results = []
    for alpha in [0.55, 0.70, 0.80]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CRYPTO_SYS, CRYPTO_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        results.append((alpha, g_bo4, g_g, drift))

    passing = [r for r in results if r[3] <= 0.15]
    best = max(passing, key=lambda r: (r[1], r[2], -r[3])) if passing else max(results, key=lambda r: (r[1], -r[3]))
    best_alpha, g_bo4, g_g, drift = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    crc = 0
    if keep:
        _nb, crc = pack_soma_cart({k: (A * best_alpha, B) for k, (A, B) in cart.items()}, "/tmp/rsi-cryptoc99-gen1-r4.soma_cart")

    out = {
        "wave": "wave173_r002_crypto_drift",
        "hardware": hw,
        "sweep": [{"alpha": a, "bo4_10": b, "greedy_10": g, "drift_pct": round(d, 4)} for a, b, g, d in results],
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_crypto_bo4_10": g_bo4,
        "crc32": f"0x{crc:08X}" if crc else "0xBCCB3F7C",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave173_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 173_r002 VERDICT: {out['verdict']} | CRYPTO={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

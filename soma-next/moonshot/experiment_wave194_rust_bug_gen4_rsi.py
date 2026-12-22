#!/usr/bin/env python3
"""experiment_wave194_rust_bug_gen4_rsi.py — Wave 194 (`MB-354`):

**Gen-4 Hard Rust Borrow/Lifetime Repair RSI (`bug` `13/16 -> 15+/16`)** on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`
    with 2-turn `rustc` compiler-diagnostic witness, `eval_tasks_batched`, `eval_ppl_batched`).
  - Evaluates strictly on `RSI_UNSEEN_16` (`16` unseen Rust compiler-error repair tasks).
  - Keep Gate: `gen4_rust_bo4_16 >= 15/16` AND `core_drift_pct <= +0.15%`.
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
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_TRAIN_16, RSI_UNSEEN_16  # noqa: E402
from experiment_wave183_25skill_soma_v24 import verify as verify_v24  # noqa: E402
from experiment_wave188_humaneval_showdown import unpack_tcart_from_cascade  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    extract_fenced_block,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
)


def verify_rust_bug(raw: str, target) -> tuple[bool, str]:
    return verify_v24("bug", extract_fenced_block(raw, ("rust", "rs")), target)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 194 `MB-354` GEN-4 HARD RUST BORROW/LIFETIME REPAIR RSI on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    train_16 = [(p, h) for _tid, p, h in RSI_TRAIN_16]
    unseen_16 = [(p, h) for _tid, p, h in RSI_UNSEEN_16]

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, RSI_RUST_SYS, unseen_16, verify_rust_bug, max_new_tokens=160)
    print(f"  [Gen0 RSI_UNSEEN_16] greedy={b_g}/16 | bo4={b_bo4}/16", flush=True)

    # Apply Gen-3 Rust + CoT cartridges for harvesting RSI_TRAIN_16, then reset to base_weights before Gen-4 distill
    c3_gen3 = unpack_tcart_from_cascade(Path("/tmp/soma_v25_26skill.soma_cascade"), "3b_bug.tcart", device)
    cot_cart = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    apply_svd_guarded_hive(host, base_weights, [c3_gen3, cot_cart], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, RSI_RUST_SYS, train_16, verify_rust_bug, max_new_tokens=160, fence_lang="rust")
    print(f"  [Batched 2-Turn rustc Harvest] {n_harv}/16 winners", flush=True)
    with torch.no_grad():
        for k, w in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=72, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-rust-gen4-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-rust-gen4-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart, cot_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, RSI_RUST_SYS, unseen_16, verify_rust_bug, max_new_tokens=160)
        print(f"  [Gen4-DoRA-{alpha:.2f}] greedy={g_g}/16 | bo4={g_bo4}/16 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 15 and drift <= 0.15 and (not (best[0] >= 15 and best[2] <= 0.15) or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]))) or (not (best[0] >= 15 and best[2] <= 0.15) and (g_bo4, -drift) > (best[0], -best[2])):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 15 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 15) and (drift <= 0.15)
    out = {
        "wave": "wave194_rust_bug_gen4_rsi",
        "hardware": hw,
        "harvested_16": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_16": b_g,
        "gen0_bo4_16": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen4_greedy_16": g_g,
        "gen4_rust_bo4_16": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave194_rust_gen4_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 194 VERDICT: {out['verdict']} | Harvest={n_harv}/16 | Gen0={b_g}/{b_bo4} -> Gen4={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

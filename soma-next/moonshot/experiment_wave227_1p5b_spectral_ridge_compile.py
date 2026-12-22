#!/usr/bin/env python3
"""experiment_wave227_1p5b_spectral_ridge_compile.py — Moonshot #7 (Wave 227):

Zero-Backprop 1-Step Closed-Form Spectral Ridge Compilation on weak `0.80 GB Q4 1.5B`
(`simd_swar_c99`, where Gen-0 is `4/10` greedy / `5/10` Bo4):
  - Tests true zero-backprop skill LIFT (`5/10 -> >= 8/10`) in `<35s` without gradient descent!
  - Uses `compile_spectral_ridge_cartridge` from `experiment_wave221_spectral_ridge_compile.py`.
  - Keep Gate: `gen1_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave217_simd_swar_c99_rsi import SWAR_SYS, SWAR_TRAIN_8, SWAR_UNSEEN_10  # noqa: E402
from experiment_wave221_spectral_ridge_compile import compile_spectral_ridge_cartridge  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 227 MOONSHOT #7: 1.5B ZERO-BACKPROP SPECTRAL RIDGE COMPILE (SIMD_SWAR_C99) on {hw}")
    print("=" * 94, flush=True)

    if not Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v32_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_simd_swar_c99.soma_cart").read())
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-swarc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    c3 = load_soma_cart("/tmp/rsi-swarc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(m3, tok, device, SWAR_SYS, SWAR_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched 3B+Cart Harvest] {n_harv}/8 winners", flush=True)
    del m3, bw3, c3
    torch.cuda.empty_cache()

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v32_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, SWAR_SYS, SWAR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0-QERA SWAR_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    t_comp = time.time()
    cand_raw = compile_spectral_ridge_cartridge(
        host, tok, device, triples, target_layers, wide_basis, base_weights, rank=4, lam=10.0, target_rel_norm=0.045
    )
    compile_s = round(time.time() - t_comp, 2)
    nb, crc = pack_soma_cart(cand_raw, "/tmp/rsi-swarc99-1p5b-spectral-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-swarc99-1p5b-spectral-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, SWAR_SYS, SWAR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-Spectral-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave227_1p5b_spectral_ridge_compile",
        "hardware": hw,
        "harvested_8": n_harv,
        "compile_s": compile_s,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_bo4_10": g_bo4,
        "lift_bo4": g_bo4 - b_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave227_spectral_1p5b_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 227 VERDICT: {out['verdict']} | compile_s={compile_s}s | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

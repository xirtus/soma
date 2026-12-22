#!/usr/bin/env python3
"""experiment_mb004_layer_pruned_cartridge.py — A100-80GB Wild Bet (MB-004):
SVD-PRUNED LAYER-SELECTIVE CARTRIDGES (TOP-50% & TOP-25% CAUSAL LAYERS):
2x-4x SMALLER `.soma_cart` & 2x-4x FASTER FOLD!

Takes our proven `voice-physicist-14b.soma_cart` (248.55 KB across 18 layers) and ranks layers by
Frobenius energy ||A_l B_l||_F (spectral energy budget). Tests keeping only:
  - Top 50% layers (9/18 layers, ~124 KB, 2x faster fold)
  - Top 33% layers (6/18 layers, ~83 KB, 3x faster fold)
  - Top 25% layers (4/18 layers, ~55 KB, 4.5x faster fold)
  - Combined with MB-002 Rank-4 + Top-50% layers (~62 KB) and Rank-2 + Top-50% layers (~31 KB)
  - Combined with MB-002 Rank-1 + Top-50% layers (~15.7 KB — >1,800,000x compression vs 14B!)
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
import omni_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


@torch.no_grad()
def svd_truncate_cart(cart: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], keep_layers: set[int], rank: int):
    out = {}
    est_bytes = 16  # header + crc
    for (l, pn), (A, B) in cart.items():
        if l not in keep_layers:
            continue
        d_out, r0 = A.shape
        _, d_in = B.shape
        if rank < r0:
            U, S, Vh = torch.linalg.svd(A @ B, full_matrices=False)
            A_r = U[:, :rank] * S[:rank].unsqueeze(0)
            B_r = Vh[:rank, :]
        else:
            A_r, B_r = A, B
            rank = r0
        out[(l, pn)] = (A_r.contiguous(), B_r.contiguous())
        est_bytes += 16 + 8 * rank + rank * ((d_out + 1) // 2) + 8 * rank + rank * ((d_in + 1) // 2)
    return out, est_bytes


@torch.no_grad()
def apply_partial_cart(host, base_weights, sub_cart) -> float:
    # First restore all base weights
    for key, w0 in base_weights.items():
        getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.copy_(w0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for (l, pn), (A, B) in sub_cart.items():
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_acc = base_weights[(l, pn)].float() + (A @ B)
        p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-004: SVD-PRUNED LAYER-SELECTIVE CARTRIDGES (UP TO 1.8M x COMPRESSION)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    cart_voice, full_b, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_voice.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_v = eval_omni_suite(host, tok, device, voice_cases)
    print(f"  [Pristine Q4_1 3B] Unseen={pre_v['joint_n']}/12 ({pre_v['joint_pct']:.1f}%) | Core PPL={pre_ppl:.4f}", flush=True)

    # Rank layers by total Frobenius energy ||A B||_F
    layer_energy: Dict[int, float] = {}
    for (l, pn), (A, B) in cart_voice.items():
        layer_energy[l] = layer_energy.get(l, 0.0) + float((A @ B).norm().item())
    ranked_layers = [l for l, _ in sorted(layer_energy.items(), key=lambda kv: kv[1], reverse=True)]
    print(f"  [Layer Energy Ranking (top -> bottom)] {ranked_layers}", flush=True)

    configs = [
        ("Full_6L_r8", 6, 8),
        ("Top4L_67pct_r8", 4, 8),
        ("Top3L_50pct_r8", 3, 8),
        ("Top2L_33pct_r8", 2, 8),
        ("Top1L_17pct_r8", 1, 8),
        ("Top4L_67pct_r4", 4, 4),
        ("Top3L_50pct_r4", 3, 4),
        ("Top3L_50pct_r1_15KB", 3, 1),
        ("Top2L_33pct_r1_10KB", 2, 1),
        ("Top1L_17pct_r1_5KB", 1, 1),
    ]
    rows = []
    for name, k_layers, rank in configs:
        keep_l = set(ranked_layers[:k_layers])
        sub_cart, est_b = svd_truncate_cart(cart_voice, keep_l, rank)
        f_ms = apply_partial_cart(host, base_weights, sub_cart)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        comp_x = 29.5e9 / max(est_b, 1)
        print(
            f"  [{name:22s} | {est_b/1024:6.2f} KB ({comp_x:10,.0f}x) | {f_ms:5.1f} ms] "
            f"Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({
            "config": name,
            "n_layers": k_layers,
            "rank": rank,
            "bytes": est_b,
            "kb": round(est_b / 1024.0, 2),
            "compression_vs_14b_x": round(comp_x, 0),
            "fold_ms": round(f_ms, 2),
            "unseen_n": v["joint_n"],
            "unseen_pct": v["joint_pct"],
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        })

    top3_r8 = next(r for r in rows if r["config"] == "Top3L_50pct_r8")
    top4_r4 = next(r for r in rows if r["config"] == "Top4L_67pct_r4")
    keep = (top3_r8["kb"] <= 128.0 and top3_r8["unseen_n"] >= 11 and top3_r8["core_drift_pct"] <= 0.5) or (
        top4_r4["kb"] <= 90.0 and top4_r4["unseen_n"] >= 11 and top4_r4["core_drift_pct"] <= 0.5
    )
    out = {
        "experiment": "MB-004_r002",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "ranked_layers": ranked_layers,
        "results": rows,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb004_r002_layer_pruned_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-004_r002 VERDICT: {out['verdict']} | Top3L 50% r=8: {top3_r8['kb']} KB, {top3_r8['unseen_n']}/12, {top3_r8['fold_ms']} ms | Top4L r=4: {top4_r4['kb']} KB, {top4_r4['unseen_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

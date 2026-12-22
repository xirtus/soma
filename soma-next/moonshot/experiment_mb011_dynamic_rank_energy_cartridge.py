#!/usr/bin/env python3
"""experiment_mb011_dynamic_rank_energy_cartridge.py — A100-80GB Wild Bet (MB-011):
DYNAMIC PER-LAYER RANK ALLOCATION BY SINGULAR-VALUE ENERGY UNDER FIXED 64 KB & 48 KB BUDGETS!

In MB-002, uniform Rank-2 across all 6 layers (62.36 KB) scored 10/12 (83.3%) while uniform Rank-4
(124.42 KB) scored 12/12 (100.0%).
MB-011 tests greedy global singular-value water-filling: rank ALL (layer, proj, singular_value)
components across the entire network by energy `sigma_i` and allocate variable rank `r_{l,p} in {0..8}`
strictly under a fixed byte budget (48 KB, 64 KB, 80 KB)!
Keep Gate: Dynamic-rank <= 64 KB beats uniform 62.36 KB r=2 (10/12) and hits >= 11/12 (91.7%-100%)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-011: DYNAMIC PER-LAYER RANK ALLOCATION UNDER FIXED 48KB/64KB/80KB BUDGETS] on {hw} ===", flush=True)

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

    cart_full, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_full.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Precompute full SVD of every (layer, proj) and collect all rank-1 atoms ranked by energy/byte!
    svds = {}
    atoms = []
    with torch.no_grad():
        for k, (A, B) in cart_full.items():
            d_out, r0 = A.shape
            _, d_in = B.shape
            U, S, Vh = torch.linalg.svd(A @ B, full_matrices=False)
            svds[k] = (U, S, Vh, d_out, d_in)
            bytes_per_rank = 16 + ((d_out + 1) // 2) + ((d_in + 1) // 2)
            for idx in range(r0):
                energy = float(S[idx].item())
                atoms.append((energy / bytes_per_rank, energy, bytes_per_rank, k, idx))
    atoms.sort(key=lambda x: x[0], reverse=True)

    rows = []
    for budget_kb in (32.0, 48.0, 64.0, 80.0):
        budget_b = int(budget_kb * 1024)
        used_b = 16
        alloc = {k: 0 for k in cart_full.keys()}
        for _score, _en, bpr, k, _idx in atoms:
            overhead = 16 if alloc[k] == 0 else 0
            if used_b + bpr + overhead <= budget_b:
                alloc[k] += 1
                used_b += bpr + overhead

        with torch.no_grad():
            for k, w0 in base_weights.items():
                r_k = alloc[k]
                w_acc = w0.float().clone()
                if r_k > 0:
                    U, S, Vh, _, _ = svds[k]
                    w_acc.add_((U[:, :r_k] * S[:r_k].unsqueeze(0)) @ Vh[:r_k, :])
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))

        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        comp_x = 29.5e9 / max(used_b, 1)
        nonzero_p = sum(1 for r in alloc.values() if r > 0)
        print(
            f"  [Dynamic_{int(budget_kb):2d}KB | {used_b/1024:5.2f} KB ({comp_x:9,.0f}x) | {nonzero_p:2d}/18 projs] "
            f"Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({
            "budget_kb": budget_kb,
            "actual_kb": round(used_b / 1024.0, 2),
            "compression_x": round(comp_x, 0),
            "active_projs": nonzero_p,
            "unseen_n": v["joint_n"],
            "unseen_pct": v["joint_pct"],
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        })

    r64 = next(r for r in rows if r["budget_kb"] == 64.0)
    keep = r64["unseen_n"] >= 11 and abs(r64["core_drift_pct"]) <= 0.5
    out = {"experiment": "MB-011", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "results": rows, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb011_dynamic_rank_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-011 VERDICT: {out['verdict']} | Dynamic 64KB ({r64['actual_kb']} KB): {r64['unseen_n']}/12, Drift={r64['core_drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

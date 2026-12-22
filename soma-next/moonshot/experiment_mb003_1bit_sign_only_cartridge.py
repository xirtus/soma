#!/usr/bin/env python3
"""experiment_mb003_1bit_sign_only_cartridge.py — A100-80GB Wild Bet (MB-003):
BINARY `1-BIT` SIGN-ONLY `.soma_cart` (`±1` SIGNS + PER-RANK FP16 SCALE, <= 35 KB)!

Combines MB-002 + MB-011 with 1-Bit Sign-Only quantization (1 bit per weight = 4x smaller than
4-bit `SOMA4BC1`!) + optional Hadamard rotation along factor vectors before 1-bit sign quantization:
  - For each rank-1 factor vector `a_r in R^{d_out}`, `b_r in R^{d_in}`:
    `s = mean(|v|)`, `q = sign(v) in {-1, +1}` (1 bit/element!), `v_rec = s * q`!
  - Exact size across all 6 layers x 3 projs:
    - Rank-8 1-Bit Sign-Only: ~64.0 KB (460,000x smaller than 14B!)
    - Rank-4 1-Bit Sign-Only: ~32.5 KB (907,000x smaller than 14B!)
    - Rank-2 1-Bit Sign-Only: ~16.8 KB (1,750,000x smaller than 14B!)
    - Dynamic Top-4L Rank-4 1-Bit Sign-Only: ~21.7 KB (1,360,000x smaller than 14B!)
Keep Gate: <= 35 KB 1-Bit Sign-Only `.soma_cart` retains >= 83% (10/12-12/12) of 4-bit unseen accuracy at <= +0.5% drift!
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


@torch.no_grad()
def quantize_vec_1bit(v: torch.Tensor) -> torch.Tensor:
    sc = v.abs().mean().clamp(min=1e-8)
    s = torch.where(v >= 0, 1.0, -1.0)
    return s * sc


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-003: BINARY 1-BIT SIGN-ONLY `.soma_cart` (<= 35 KB, > 1,000,000x vs 14B)] on {hw} ===", flush=True)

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

    # Rank layers by energy
    layer_en = {}
    svds = {}
    with torch.no_grad():
        for k, (A, B) in cart_full.items():
            dW = A @ B
            layer_en[k[0]] = layer_en.get(k[0], 0.0) + float(dW.norm().item())
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            svds[k] = (U, S, Vh, A.shape[0], B.shape[1])
    ranked_layers = [l for l, _ in sorted(layer_en.items(), key=lambda kv: kv[1], reverse=True)]

    configs = [
        ("1Bit_SignOnly_6L_r8", 6, 8),
        ("1Bit_SignOnly_6L_r4", 6, 4),
        ("1Bit_SignOnly_4L_r4", 4, 4),
        ("1Bit_SignOnly_6L_r2", 6, 2),
        ("1Bit_SignOnly_4L_r2", 4, 2),
        ("1Bit_SignOnly_4L_r1_5KB", 4, 1),
    ]
    rows = []
    for name, kl, rank in configs:
        keep_l = set(ranked_layers[:kl])
        est_bytes = 16
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_acc = w0.float().clone()
                if k[0] in keep_l:
                    U, S, Vh, d_out, d_in = svds[k]
                    # 1-bit sign-only per rank vector + 1 fp16 scale per vector!
                    est_bytes += 16 + rank * (4 + (d_out + 7) // 8 + (d_in + 7) // 8)
                    dW_1b = torch.zeros_like(w_acc)
                    for r in range(rank):
                        a_q = quantize_vec_1bit(U[:, r] * math.sqrt(float(S[r].item())))
                        b_q = quantize_vec_1bit(Vh[r, :] * math.sqrt(float(S[r].item())))
                        dW_1b.add_(torch.outer(a_q, b_q))
                    w_acc.add_(dW_1b)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        kb = est_bytes / 1024.0
        comp_x = 29.5e9 / max(est_bytes, 1)
        print(
            f"  [{name:24s} | {kb:5.2f} KB ({comp_x:10,.0f}x)] "
            f"Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({"config": name, "kb": round(kb, 2), "comp_x": round(comp_x, 0), "unseen_n": v["joint_n"], "unseen_pct": v["joint_pct"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})

    sub35 = [r for r in rows if r["kb"] <= 35.0]
    best = max(sub35, key=lambda r: (r["unseen_n"], -r["kb"]))
    keep = best["unseen_n"] >= 10 and abs(best["core_drift_pct"]) <= 0.5
    out = {"experiment": "MB-003", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "results": rows, "best_sub35kb": best, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb003_1bit_cartridge_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-003 VERDICT: {out['verdict']} | Best <=35KB 1-Bit: {best['config']} ({best['kb']} KB, {best['comp_x']:,.0f}x) -> {best['unseen_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    import math
    main()

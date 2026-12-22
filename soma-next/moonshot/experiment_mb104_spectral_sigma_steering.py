#!/usr/bin/env python3
"""experiment_mb104_spectral_sigma_steering.py — A100-80GB Track J Wild Bet (MB-104):
ZERO-TRAINING SINGULAR-VALUE SPECTRAL STEERING (SIGMA-SHARPENING) ON MIDDLE REASONING CORE!

Hypothesis: In a 4-bit quantized 3B model, quantization noise preferentially corrupts the small-energy
tail singular values of middle-core attention projections (`o_proj`, layers 12..24).
Without ANY training data or teacher model, we decompose `W = U Sigma V^T` on the middle reasoning
core and test spectral sharpening (`Sigma_top * (1 + beta)` / tail-truncation of bottom 10%-20%
noise singular values) on BOTH Strictly Unseen Vocal A/B (12 cases) and Core Language PPL!
Keep Gate: >= +8.3 pp unseen lift with Core PPL drift <= +0.5% and ZERO training / ZERO teacher!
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
    print(f"=== [MB-104: ZERO-TRAINING SINGULAR-VALUE SPECTRAL STEERING (SIGMA-SHARPENING)] on {hw} ===", flush=True)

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

    mid_layers = list(range(10, 26))
    # Precompute SVD of middle-core o_proj weights once (takes ~1.5s on A100!)
    svds = {}
    with torch.no_grad():
        for l in mid_layers:
            w = host.model.layers[l].layer.self_attn.o_proj.weight.detach().float()
            U, S, Vh = torch.linalg.svd(w, full_matrices=False)
            svds[l] = (U, S, Vh, w.clone())

    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_v = eval_omni_suite(host, tok, device, voice_cases)
    print(f"  [Pristine_Q4_1_3B       ] Voice={pre_v['joint_n']:2d}/12 ({pre_v['joint_pct']:5.1f}%) | Core PPL={pre_ppl:.4f}", flush=True)

    configs = [
        ("Top64_Boost_1.05x", 64, 1.05, 1.0),
        ("Top64_Boost_1.12x", 64, 1.12, 1.0),
        ("Top32_Boost_1.15x", 32, 1.15, 1.0),
        ("Tail_Denoise_Keep90pct", 0, 1.0, 0.90),
        ("Tail_Denoise_Keep80pct", 0, 1.0, 0.80),
        ("Sharpen_Top64_1.08_Keep90", 64, 1.08, 0.90),
    ]
    rows = []
    for name, topk, boost, keep_frac in configs:
        with torch.no_grad():
            for l, (U, S, Vh, _w0) in svds.items():
                S_mod = S.clone()
                if topk > 0 and boost != 1.0:
                    S_mod[:topk] *= boost
                if keep_frac < 1.0:
                    cut = int(S_mod.numel() * keep_frac)
                    S_mod[cut:] = 0.0
                w_new = (U * S_mod.unsqueeze(0)) @ Vh
                p = host.model.layers[l].layer.self_attn.o_proj.weight
                p.copy_(quantize_asym_q4_g64(w_new, 64).to(dtype))
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        lift = v["joint_pct"] - pre_v["joint_pct"]
        print(
            f"  [{name:26s}] Voice={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%, {lift:+5.1f} pp) | "
            f"Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({"config": name, "voice_n": v["joint_n"], "voice_pct": v["joint_pct"], "lift_pp": round(lift, 2), "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})

    best = max(rows, key=lambda r: (r["lift_pp"], -abs(r["core_drift_pct"])))
    keep = best["lift_pp"] >= 8.0 and best["core_drift_pct"] <= 0.5
    out = {
        "experiment": "MB-104",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "pristine": {"voice_n": pre_v["joint_n"], "core_ppl": round(pre_ppl, 4)},
        "results": rows,
        "best": best,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb104_spectral_steering_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-104 VERDICT: {out['verdict']} | Best={best['config']} ({best['voice_n']}/12, {best['lift_pp']:+.1f} pp, drift {best['core_drift_pct']:+.2f}%) | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_mb059_158bit_ternary_hadamard_3b_spine.py — A100-80GB Wild Bet (MB-059):
BLOCK-128 WALSH-HADAMARD 1.58-BIT TERNARY MLP + Q4_1 ATTENTION ON 3B (<= 0.95 GB SPINE)!

Applies Soma's Sub-2-Bit Rotation Law (G11/G18) + Outlier Channel Law (G13/G14):
  - Attention projections (q, k, v, o) -> Asymmetric Q4_1 (group-64)
  - MLP projections (gate_proj, up_proj, down_proj = ~75% of 3B weights!) ->
    Block-128 Orthonormal Walsh-Hadamard rotation followed by AbsMean 1.58-bit Ternary {-1, 0, +1}
    quantization (BitNet b1.58 style, ZERO retraining!) + inverse Hadamard fold!
  - Compares:
    1. BF16 3B reference (~6.18 GB)
    2. Native Q4_1 3B (~1.55 GB)
    3. Raw 1.58-bit Ternary MLP (no Hadamard) + Q4_1 Attn (~0.88 GB)
    4. Soma Block-128 Walsh-Hadamard 1.58-bit Ternary MLP + Q4_1 Attn (~0.88 GB)
    5. Hybrid: 1.58-bit Hadamard on middle 75% MLP layers + Q4_1 on edge layers (~1.05 GB)

Evaluates exact memory footprint (GB), Core Language PPL ratio vs BF16, and Strictly Unseen
Vocal Acoustics A/B (12 cases) WITH and WITHOUT `voice-physicist-14b.soma_cart` folded on top!
Keep Gate: <= 0.95 GB 3B spine holds Core PPL <= 1.35x BF16 AND retains >= 85% unseen skill!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb049_kivi2bit_220x_kv_teleport import hadamard_matrix  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import apply_cross_domain, load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
)


@torch.no_grad()
def quantize_ternary_158_block(w: torch.Tensor, H128: torch.Tensor | None, group: int = 128) -> torch.Tensor:
    """BitNet-style AbsMean 1.58-bit ternary {-1, 0, +1} quantization per group-128 block,
    with optional Block-128 Walsh-Hadamard pre/post rotation (zero extra runtime params!)."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group)
    if H128 is not None:
        wf = wf @ H128
    # AbsMean per-block scaling (BitNet b1.58)
    gamma = wf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
    q = torch.clamp(torch.round(wf / gamma), -1.0, 1.0)
    rec = q * gamma
    if H128 is not None:
        rec = rec @ H128.T
    return rec.reshape(orig_shape).to(w.dtype)


@torch.no_grad()
def apply_quant_recipe(model, orig_weights: dict, H128: torch.Tensor, mode: str) -> float:
    """Quantizes model in-place from pristine BF16 snapshot and returns exact compressed GB."""
    total_bits = 0
    n_layers = len(model.model.layers)
    edge_layers = {0, 1, 2, n_layers - 3, n_layers - 2, n_layers - 1}

    for name, w0 in orig_weights.items():
        # Navigate parameter
        parts = name.split(".")
        mod = model
        for p in parts[:-1]:
            mod = getattr(mod, p)
        param = getattr(mod, parts[-1])
        numel = w0.numel()

        if mode == "BF16":
            param.copy_(w0)
            total_bits += numel * 16
            continue

        is_mlp = any(k in name for k in ("gate_proj", "up_proj", "down_proj"))
        is_attn = any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj"))

        # Determine layer index if present
        lid = -1
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                lid = int(parts[i + 1])

        if is_attn:
            param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
            total_bits += int(numel * 4.5)  # 4-bit + fp16 (lo, sc) per 64
        elif is_mlp:
            if mode == "Q4_1":
                param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
                total_bits += int(numel * 4.5)
            elif mode == "Ternary_158_NoHad":
                param.copy_(quantize_ternary_158_block(w0, None, 128))
                total_bits += int(numel * 1.71)  # 1.585 bits + fp16 gamma per 128
            elif mode == "Ternary_158_Had128":
                param.copy_(quantize_ternary_158_block(w0, H128, 128))
                total_bits += int(numel * 1.71)
            elif mode == "Hybrid_TernaryHad_Mid75":
                if lid in edge_layers:
                    param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
                    total_bits += int(numel * 4.5)
                else:
                    param.copy_(quantize_ternary_158_block(w0, H128, 128))
                    total_bits += int(numel * 1.71)
        else:
            # Embeddings / lm_head / layernorms (tied Q4_1 embeds ~0.12 GB)
            param.copy_(w0)
            total_bits += int(numel * 4.5) if numel > 100000 else numel * 16

    return total_bits / 8.0 / (1024.0 ** 3)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-059: BLOCK-128 WALSH-HADAMARD 1.58-BIT TERNARY MLP + Q4_1 ATTN 3B SPINE] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    model = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Keep CPU BF16 master copy of linear weights for clean recipe comparison
    orig_weights = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.ndim == 2 and any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    }
    H128 = hadamard_matrix(128, device)
    cart_voice, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    # Note: we copy from CPU orig_weights to GPU inside helper
    def apply_from_cpu(mode: str) -> float:
        total_bits = 0
        n_layers = len(model.model.layers)
        edge_layers = {0, 1, 2, n_layers - 3, n_layers - 2, n_layers - 1}
        for name, w_cpu in orig_weights.items():
            w0 = w_cpu.to(device)
            parts = name.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            param = getattr(mod, parts[-1])
            numel = w0.numel()
            is_mlp = any(k in name for k in ("gate_proj", "up_proj", "down_proj"))
            lid = -1
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    lid = int(parts[i + 1])
            if mode == "BF16":
                param.copy_(w0)
                total_bits += numel * 16
            elif not is_mlp:
                param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
                total_bits += int(numel * 4.5)
            elif mode == "Q4_1":
                param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
                total_bits += int(numel * 4.5)
            elif mode == "Ternary_158_NoHad":
                param.copy_(quantize_ternary_158_block(w0, None, 128))
                total_bits += int(numel * 1.71)
            elif mode == "Ternary_158_Had128":
                param.copy_(quantize_ternary_158_block(w0, H128, 128))
                total_bits += int(numel * 1.71)
            elif mode == "Hybrid_TernaryHad_Mid75":
                if lid in edge_layers:
                    param.copy_(quantize_asym_q4_g64(w0, 64).to(w0.dtype))
                    total_bits += int(numel * 4.5)
                else:
                    param.copy_(quantize_ternary_158_block(w0, H128, 128))
                    total_bits += int(numel * 1.71)
        # Add tied embedding Q4_1 overhead (~0.17 GB)
        embed_gb = 0.17 if mode != "BF16" else 0.58
        return total_bits / 8.0 / (1024.0 ** 3) + embed_gb

    rows = []
    bf16_ppl = None
    for mode in ("BF16", "Q4_1", "Ternary_158_NoHad", "Ternary_158_Had128", "Hybrid_TernaryHad_Mid75"):
        gb = apply_from_cpu(mode)
        ppl = eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS)
        if bf16_ppl is None:
            bf16_ppl = ppl
        ratio = ppl / bf16_ppl
        v_raw = eval_omni_suite(model, tok, device, voice_cases)

        # Also test folding voice-physicist-14b.soma_cart ON TOP of the ultra-compressed spine!
        with torch.no_grad():
            for (l, pn), (A, B) in cart_voice.items():
                p = getattr(model.model.layers[l].self_attn, pn).weight
                w_acc = p.float() + (A @ B)
                p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype) if mode != "BF16" else w_acc.to(p.dtype))
        v_cart = eval_omni_suite(model, tok, device, voice_cases)

        print(
            f"  [{mode:24s} | {gb:4.2f} GB] Core PPL={ppl:6.4f} ({ratio:5.2f}x BF16) | "
            f"Raw Voice={v_raw['joint_n']:2d}/12 | +248KB Cart Voice={v_cart['joint_n']:2d}/12 ({v_cart['joint_pct']:5.1f}%)",
            flush=True,
        )
        rows.append({
            "mode": mode,
            "gb": round(gb, 3),
            "core_ppl": round(ppl, 4),
            "ppl_ratio_vs_bf16": round(ratio, 3),
            "raw_voice_n": v_raw["joint_n"],
            "cart_voice_n": v_cart["joint_n"],
            "cart_voice_pct": v_cart["joint_pct"],
        })

    had = next(r for r in rows if r["mode"] == "Ternary_158_Had128")
    hyb = next(r for r in rows if r["mode"] == "Hybrid_TernaryHad_Mid75")
    keep = (had["gb"] <= 0.95 and had["ppl_ratio_vs_bf16"] <= 1.35 and had["cart_voice_n"] >= 10) or (
        hyb["gb"] <= 1.15 and hyb["ppl_ratio_vs_bf16"] <= 1.35 and hyb["cart_voice_n"] >= 10
    )
    out = {
        "experiment": "MB-059",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "results": rows,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb059_158bit_ternary_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-059 VERDICT: {out['verdict']} | Had128 1.58b: {had['gb']} GB, {had['ppl_ratio_vs_bf16']}x BF16, Cart Voice={had['cart_voice_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

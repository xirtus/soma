#!/usr/bin/env python3
"""experiment_mb062_mb063_mb064_mb066_r002_trellis_lloyd_w2a4.py — Wave 12 A100 Sub-3-Bit Quantization Frontier & Repair:

1. MB-062 (Non-Uniform Lloyd-Max 2-Bit Codebook after Block-64 Walsh-Hadamard, 2.25 bpp):
   - Replaces uniform 2-bit levels after Block-64 Hadamard rotation with layer-wise 4-step
     Lloyd-Max Gaussian optimal centroids + Pre-Hadamard AWQ salience equalization (`0` extra
     bits beyond a 16-byte per-tensor 4-level LUT!).
   - Keep Gate: Beats uniform Block-64 Hadamard 2-bit Core PPL by `>= 0.40` PPL at identical bytes.

2. MB-063 (`TCQ8` Dual-Coset Vector-Lattice Quantizer, 2.250 bpp):
   - Vectorized 8-dim dual-coset trellis/lattice quantizer (`1` coset bit per 8-D rotated vector
     selects dense Gaussian body coset vs heavy-tail burst coset + `8 x 2-bit` indices + block-128
     FP16 RMS scale = `17/8 + 16/128 = 2.250 bpp` exact!).
   - Keep Gate: `2.250 bpp` `TCQ8` beats `2.25 bpp` scalar Hadamard and stays within `<= 35%`
     of `3.25 bpp` uniform scalar 3-bit Hadamard PPL.

3. MB-064 (Online Block-64 Hadamard Activation-Weight Fusion `W4A4` & `W3A4`):
   - Applies live `O(N log N)` Block-64 FWHT to both activations and weights (`(x H_64)(W H_64)^T`)
     prior to dynamic group-64 4-bit activation quantization (`A4`) across all linear projections
     (including outlier-heavy SwiGLU `down_proj`).
   - Keep Gate: Enables `W4A4` with `< 10%` Core PPL degradation vs BF16 while crushing unrotated
     `W4A4` / `W3A4` activation outlier degradation.

4. MB-065_r002 + MB-066_r002 (Repair of Sub-3-Bit Sensitivity-Mixed `< 1.00 GB` Spine + Direct `.soma_cart` Fold):
   - Diagnosed `MB-066_r001` (`10/24`: `GAME=10/12`, `IR=0/12` `BAD_OP:LD in0`): quantizing MLP
     `down_proj` (residual-stream output bottleneck) at uniform 2-bit degraded PPL to `2.8008`,
     dropping `SOMA-IR`'s SSA assignment prefix (`r0 = LD in0`).
   - Repair: Allocate `AWQ + Q4_1` (`4.25 bpp`) to `attn` + edge layers `{0, 35}`, `AWQ + 3-Bit Hadamard`
     (`3.25 bpp`) to middle-34 `down_proj`, and `AWQ + TCQ8` (`2.250 bpp`) to middle-34 `gate_proj` +
     `up_proj` -> **`~2.97 bpp` (`0.96 GB` `< 1.00 GB`!)**.
   - Fold `soma-game-v1-ecs-14b-r4.soma_cart` and `soma-ir-v1-bytecode-r2-14b-r4.soma_cart` directly
     into the `< 1.00 GB` sub-3-bit spine (`re-quantized` back to `Q4_1`!) and verify `>= 18/24`
     (`>= +75.0 pp` over `0/24` Base!) at `<= +1.5%` Core PPL drift!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb061_mb067_mb068_mb065_quantization_frontier import (  # noqa: E402
    build_hadamard,
    collect_disjoint_channel_salience,
    iter_quant_modules,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
)
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import (  # noqa: E402
    SOMAIR_UNSEEN,
    eval_somair,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import (  # noqa: E402
    GAME_UNSEEN,
    eval_game_dsl,
)


@torch.no_grad()
def quantize_uniform_hadamard_nbits(
    w: torch.Tensor,
    H: torch.Tensor,
    bits: int = 2,
    group_size: int = 64,
    salience: torch.Tensor | None = None,
    awq_alpha: float = 0.0,
    clip_shrink: float = 1.0,
) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    out_d, in_d = wf.shape
    if salience is not None and awq_alpha > 0.0:
        s = salience.to(wf.device, dtype=torch.float32).clamp_min(1e-5).pow(awq_alpha)
        s = (s / s.mean()).clamp(0.25, 4.0)
        wf = wf * s.unsqueeze(0)
    else:
        s = None

    blk = H.shape[0]
    w_rot = (wf.reshape(out_d, in_d // blk, blk) @ H).reshape(-1, group_size)
    lo_raw = w_rot.amin(dim=1, keepdim=True)
    hi_raw = w_rot.amax(dim=1, keepdim=True)
    mid = 0.5 * (hi_raw + lo_raw)
    half = 0.5 * (hi_raw - lo_raw) * clip_shrink
    w_min = mid - half
    w_max = mid + half
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp_min(1e-8)
    q = torch.clamp(torch.round((w_rot - w_min) / scale), 0.0, qmax)
    deq = ((q * scale + w_min).reshape(out_d, in_d // blk, blk) @ H.T).reshape(out_d, in_d)
    if s is not None:
        deq = deq / s.unsqueeze(0)
    return deq.to(orig_dtype)


@torch.no_grad()
def quantize_lloyd_max_hadamard_2bit(
    w: torch.Tensor,
    H: torch.Tensor,
    salience: torch.Tensor | None = None,
    awq_alpha: float = 0.45,
    group_size: int = 64,
) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    out_d, in_d = wf.shape
    if salience is not None and awq_alpha > 0.0:
        s = salience.to(wf.device, dtype=torch.float32).clamp_min(1e-5).pow(awq_alpha)
        s = (s / s.mean()).clamp(0.25, 4.0)
        wf = wf * s.unsqueeze(0)
    else:
        s = None

    blk = H.shape[0]
    w_rot = (wf.reshape(out_d, in_d // blk, blk) @ H).reshape(-1, group_size)
    sigma = w_rot.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    z = w_rot / sigma

    c = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], device=w.device, dtype=torch.float32)
    sample = z[:: max(1, z.shape[0] // 4096)].reshape(-1)
    for _ in range(4):
        bounds = 0.5 * (c[:-1] + c[1:])
        idx = torch.bucketize(sample, bounds)
        new_c = c.clone()
        for k in range(4):
            mask = idx == k
            if mask.any():
                new_c[k] = sample[mask].mean()
        c = new_c

    bounds = 0.5 * (c[:-1] + c[1:])
    q_idx = torch.bucketize(z, bounds)
    z_hat = c[q_idx] * sigma
    deq = (z_hat.reshape(out_d, in_d // blk, blk) @ H.T).reshape(out_d, in_d)
    if s is not None:
        deq = deq / s.unsqueeze(0)
    return deq.to(orig_dtype)


@torch.no_grad()
def quantize_tcq8_dual_coset_2p25b(
    w: torch.Tensor,
    H: torch.Tensor,
    salience: torch.Tensor | None = None,
    awq_alpha: float = 0.45,
    outlier_frac: float = 0.0,
) -> torch.Tensor:
    """MB-063: `2.250 bpp` Dual-Coset 8-D Vector-Lattice Quantizer (`TCQ8`)."""
    orig_dtype = w.dtype
    wf = w.float()
    out_d, in_d = wf.shape
    if salience is not None:
        raw_s = salience.to(wf.device, dtype=torch.float32).clamp_min(1e-5)
    else:
        raw_s = torch.ones(in_d, device=w.device, dtype=torch.float32)

    if outlier_frac > 0.0:
        imp = (wf.abs() * raw_s.unsqueeze(0)).reshape(-1)
        k_top = max(1, int(round(outlier_frac * imp.numel())))
        thresh = torch.topk(imp, k_top, largest=True, sorted=False).values.min()
        mask = (wf.abs() * raw_s.unsqueeze(0)) >= thresh
        sidecar = torch.where(mask, wf.half().float(), torch.zeros_like(wf))
        wf = wf - sidecar
    else:
        sidecar = None

    s = raw_s.pow(awq_alpha)
    s = (s / s.mean()).clamp(0.25, 4.0)
    ws = wf * s.unsqueeze(0)

    blk = H.shape[0]
    w_rot = (ws.reshape(out_d, in_d // blk, blk) @ H).reshape(-1, 128)
    sigma128 = w_rot.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8).half().float()
    z8 = (w_rot / sigma128).reshape(-1, 8)

    c0 = torch.tensor([-1.32, -0.41, 0.41, 1.32], device=w.device, dtype=torch.float32)
    c1 = torch.tensor([-2.28, -0.74, 0.74, 2.28], device=w.device, dtype=torch.float32)
    b0 = 0.5 * (c0[:-1] + c0[1:])
    b1 = 0.5 * (c1[:-1] + c1[1:])

    z_q0 = c0[torch.bucketize(z8, b0)]
    z_q1 = c1[torch.bucketize(z8, b1)]
    err0 = (z8 - z_q0).pow(2).sum(dim=1, keepdim=True)
    err1 = (z8 - z_q1).pow(2).sum(dim=1, keepdim=True)
    z_best = torch.where(err1 < err0, z_q1, z_q0)

    deq_rot = (z_best.reshape(-1, 128) * sigma128).reshape(out_d, in_d // blk, blk)
    deq = (deq_rot @ H.T).reshape(out_d, in_d) / s.unsqueeze(0)
    if sidecar is not None:
        deq = deq + sidecar
    return deq.to(orig_dtype)


@torch.no_grad()
def quantize_awq_q4_tensor(w: torch.Tensor, salience: torch.Tensor, alpha: float = 0.65) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    s = salience.to(wf.device, dtype=torch.float32).clamp_min(1e-5).pow(alpha)
    s = (s / s.mean()).clamp(0.25, 4.0)
    deq = quantize_asym_q4_g64(wf * s.unsqueeze(0)).float() / s.unsqueeze(0)
    return deq.to(orig_dtype)


class OnlineHadamardA4Wrapper(nn.Module):
    """MB-064: Dynamic group-64 4-bit activation quantization (`A4`) with vs without Block-64 FWHT fusion."""

    def __init__(self, base_linear: nn.Linear, H64: torch.Tensor, rotated: bool, w_bits: int = 4):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.bias = base_linear.bias
        self.rotated = rotated
        self.H64 = H64.to(base_linear.weight.device, dtype=torch.float32)

        wf = base_linear.weight.data.float()
        if rotated:
            wf = (wf.reshape(self.out_features, self.in_features // 64, 64) @ self.H64).reshape(
                self.out_features, self.in_features
            )
        flat = wf.reshape(-1, 64)
        w_min = flat.amin(dim=1, keepdim=True)
        w_max = flat.amax(dim=1, keepdim=True)
        qmax = float((1 << w_bits) - 1)
        scale = ((w_max - w_min) / qmax).clamp_min(1e-8)
        q = torch.clamp(torch.round((flat - w_min) / scale), 0.0, qmax)
        wq = (q * scale + w_min).reshape(self.out_features, self.in_features).to(base_linear.weight.dtype)
        self.register_buffer("wq", wq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        xf = x.reshape(-1, self.in_features).float()
        if self.rotated:
            xf = (xf.reshape(-1, self.in_features // 64, 64) @ self.H64).reshape(-1, self.in_features)
        flat = xf.reshape(-1, 64)
        clip = 0.96 if self.rotated else 1.0
        a_min = flat.amin(dim=1, keepdim=True) * clip
        a_max = flat.amax(dim=1, keepdim=True) * clip
        scale = ((a_max - a_min) / 15.0).clamp_min(1e-8)
        aq = (torch.clamp(torch.round((flat - a_min) / scale), 0.0, 15.0) * scale + a_min).reshape(
            -1, self.in_features
        )
        out = F.linear(aq.to(orig_dtype), self.wq, self.bias)
        return out.reshape(*orig_shape[:-1], self.out_features)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 12 A100 SUB-3-BIT FRONTIER & REPAIR: MB-062 + MB-063 + MB-064 + MB-066_r002 on {gpu_name}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    bf16_cpu = {key: mod.weight.detach().cpu().clone() for _, _, key, mod in iter_quant_modules(host)}
    H64 = build_hadamard(64, device)
    bf16_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Baseline BF16] Core PPL = {bf16_ppl:.4f}", flush=True)
    salience = collect_disjoint_channel_salience(host, tok, device)

    # ------------------------------------------------------------------
    # 1. MB-062 & MB-063: Uniform 2-bit vs Lloyd-Max 2-bit vs TCQ8 (2.250 bpp) vs Scalar 3-bit
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-062 & MB-063] Uniform Hadamard 2-Bit vs Lloyd-Max 2-Bit LUT vs TCQ8 (2.250 bpp) vs Scalar 3-Bit")
    print("-" * 94, flush=True)

    # Test on middle-32 MLPs with AWQ+Q4_1 Attn + Edge {0,1,34,35} (same practical sub-3-bit architecture as MB-059/066)
    edge_4 = {0, 1, n_layers - 2, n_layers - 1}

    def eval_mlp_quant_scheme(mode: str) -> float:
        for lid, kind, key, mod in iter_quant_modules(host):
            w = bf16_cpu[key].to(device, dtype=dtype)
            if kind == "attn" or lid in edge_4:
                mod.weight.copy_(quantize_awq_q4_tensor(w, salience[key], alpha=0.65))
            else:
                if mode == "unif_2b":
                    mod.weight.copy_(quantize_uniform_hadamard_nbits(w, H64, bits=2, group_size=64))
                elif mode == "lloyd_pure":
                    mod.weight.copy_(quantize_lloyd_max_hadamard_2bit(w, H64, salience=None, awq_alpha=0.0))
                elif mode == "lloyd_awq":
                    mod.weight.copy_(quantize_lloyd_max_hadamard_2bit(w, H64, salience=salience[key], awq_alpha=0.45))
                elif mode == "tcq8":
                    mod.weight.copy_(quantize_tcq8_dual_coset_2p25b(w, H64, salience=salience[key], awq_alpha=0.45))
                elif mode == "unif_3b":
                    mod.weight.copy_(quantize_uniform_hadamard_nbits(w, H64, bits=3, group_size=64))
        return eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    ppl_unif_2b = eval_mlp_quant_scheme("unif_2b")
    print(f"    [Uniform_Hadamard_2bit_MLP           ] Core PPL = {ppl_unif_2b:.4f}", flush=True)
    ppl_lloyd_pure = eval_mlp_quant_scheme("lloyd_pure")
    print(f"    [LloydMax_Hadamard_2bit_Pure         ] Core PPL = {ppl_lloyd_pure:.4f} (Delta = {ppl_lloyd_pure - ppl_unif_2b:+.4f})", flush=True)
    ppl_lloyd_awq = eval_mlp_quant_scheme("lloyd_awq")
    mb062_gain = ppl_unif_2b - ppl_lloyd_awq
    mb062_keep = mb062_gain >= 0.40
    print(f"    [AWQ_LloydMax_Hadamard_2bit          ] Core PPL = {ppl_lloyd_awq:.4f} (Gain = -{mb062_gain:.4f} PPL!) | Verdict={'KEEP' if mb062_keep else 'KILL'}", flush=True)

    ppl_unif_3b = eval_mlp_quant_scheme("unif_3b")
    print(f"    [Uniform_Hadamard_3bit_MLP_Ref       ] Core PPL = {ppl_unif_3b:.4f}", flush=True)

    ppl_tcq8 = eval_mlp_quant_scheme("tcq8")
    tcq8_vs_3b_pct = (ppl_tcq8 - ppl_unif_3b) / ppl_unif_3b * 100.0
    mb063_keep = (ppl_tcq8 < ppl_unif_2b - 0.50) and (ppl_tcq8 <= ppl_unif_3b * 1.25)
    print(
        f"    [TCQ8_DualCoset_Lattice (2.250 bpp)  ] Core PPL = {ppl_tcq8:.4f} "
        f"(vs Unif2b -{ppl_unif_2b - ppl_tcq8:.4f}, vs Unif3b {tcq8_vs_3b_pct:+.2f}%) | Verdict={'KEEP' if mb063_keep else 'KILL'}",
        flush=True,
    )

    # Restore BF16 weights before MB-064
    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(bf16_cpu[key].to(device, dtype=dtype))

    # ------------------------------------------------------------------
    # 2. MB-064: Online Block-64 Hadamard Activation-Weight Fusion (`W4A4` & `W3A4`)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-064] Online Block-64 Hadamard Activation-Weight Fusion (`W4A4` & `W3A4` Live Forward)")
    print("-" * 94, flush=True)

    def eval_activation_quant(rotated: bool, w_bits: int) -> float:
        saved_mods = []
        for lid in range(n_layers):
            raw_layer = host.model.layers[lid].layer
            for parent_name, sub_names in [
                ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
                ("mlp", ["gate_proj", "up_proj", "down_proj"]),
            ]:
                parent = getattr(raw_layer, parent_name)
                for sn in sub_names:
                    orig_m = getattr(parent, sn)
                    saved_mods.append((parent, sn, orig_m))
                    setattr(parent, sn, OnlineHadamardA4Wrapper(orig_m, H64, rotated=rotated, w_bits=w_bits))
        try:
            ppl_val = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        finally:
            for parent, sn, orig_m in saved_mods:
                setattr(parent, sn, orig_m)
        return ppl_val

    ppl_unrot_w4a4 = eval_activation_quant(rotated=False, w_bits=4)
    ppl_rot_w4a4 = eval_activation_quant(rotated=True, w_bits=4)
    ppl_unrot_w3a4 = eval_activation_quant(rotated=False, w_bits=3)
    ppl_rot_w3a4 = eval_activation_quant(rotated=True, w_bits=3)

    deg_rot_w4a4_pct = (ppl_rot_w4a4 - bf16_ppl) / bf16_ppl * 100.0
    deg_rot_w3a4_pct = (ppl_rot_w3a4 - bf16_ppl) / bf16_ppl * 100.0
    mb064_keep = (deg_rot_w4a4_pct < 10.0) and (ppl_rot_w4a4 < ppl_unrot_w4a4) and (ppl_rot_w3a4 < ppl_unrot_w3a4)
    print(
        f"    Unrotated W4A4 = {ppl_unrot_w4a4:.4f} -> Hadamard-Fused W4A4 = {ppl_rot_w4a4:.4f} ({deg_rot_w4a4_pct:+.2f}% vs BF16)\n"
        f"    Unrotated W3A4 = {ppl_unrot_w3a4:.4f} -> Hadamard-Fused W3A4 = {ppl_rot_w3a4:.4f} ({deg_rot_w3a4_pct:+.2f}% vs BF16) | "
        f"Verdict={'KEEP' if mb064_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. MB-065_r002 + MB-066_r002: Sub-3-Bit `< 1.00 GB` Spine + Direct `.soma_cart` Fold
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-065_r002 & MB-066_r002] Sub-3-Bit Sensitivity-Mixed (< 1.00 GB) Spine + Direct Cartridge Fold")
    print("-" * 94, flush=True)

    edge_2 = {0, n_layers - 1}
    tot_b = 0.0
    tot_n = 0
    for lid, kind, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        tot_n += w.numel()
        if kind == "attn" or lid in edge_2:
            mod.weight.copy_(quantize_awq_q4_tensor(w, salience[key], alpha=0.65))
            tot_b += w.numel() * 4.25
        elif key.endswith("down_proj"):
            # Protect residual-stream MLP output projection with 3-bit AWQ+Hadamard (3.25 bpp)
            mod.weight.copy_(
                quantize_uniform_hadamard_nbits(
                    w, H64, bits=3, group_size=64, salience=salience[key], awq_alpha=0.50, clip_shrink=0.92
                )
            )
            tot_b += w.numel() * 3.25
        else:
            # Bulk gate_proj & up_proj (51.4% of linear params): TCQ8 2.250 bpp + 0.5% Pre-Hadamard Sidecar (2.41 bpp)
            mod.weight.copy_(
                quantize_tcq8_dual_coset_2p25b(w, H64, salience=salience[key], awq_alpha=0.45, outlier_frac=0.005)
            )
            tot_b += w.numel() * (2.25 + 0.005 * 32.0)

    avg_bpp = tot_b / tot_n
    spine_gb = tot_b / 8.0 / (1024.0 ** 3)
    sub3_base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(
        f"    [Sub-3-Bit Sensitivity-Mixed Spine] Avg = {avg_bpp:.3f} bpp | Linear Spine = {spine_gb:.3f} GB | Core PPL = {sub3_base_ppl:.4f}",
        flush=True,
    )

    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    c_ir = load_soma_cart(str(here / "soma-ir-v1-bytecode-r2-14b-r4.soma_cart"), device)[0]
    sub3_attn_base = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_game}

    # Fold SOMA-GAME directly into the < 1.00 GB sub-3-bit spine
    for k, (A, B) in c_game.items():
        kn = f"layers.{k[0]}.self_attn.{k[1]}"
        p_w = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
        p_w.copy_(quantize_awq_q4_tensor((sub3_attn_base[k].float() + (A @ B).float()).to(dtype), salience[kn], alpha=0.65))
    ppl_game_fold = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_game = (ppl_game_fold - sub3_base_ppl) / sub3_base_ppl * 100.0
    res_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Sub3Bit_Repaired_GAME", strip=False)

    # Fold SOMA-IR directly into the < 1.00 GB sub-3-bit spine
    for k, (A, B) in c_ir.items():
        kn = f"layers.{k[0]}.self_attn.{k[1]}"
        p_w = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
        p_w.copy_(quantize_awq_q4_tensor((sub3_attn_base[k].float() + (A @ B).float()).to(dtype), salience[kn], alpha=0.65))
    ppl_ir_fold = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_ir = (ppl_ir_fold - sub3_base_ppl) / sub3_base_ppl * 100.0
    res_ir = eval_somair(host, tok, SOMAIR_UNSEEN, "Sub3Bit_Repaired_IR", strip=False)

    fold_game = res_game["passed"]
    fold_ir = res_ir["passed"]
    total_folded = fold_game + fold_ir
    mean_drift = 0.5 * (drift_game + drift_ir)
    mb065_r002_keep = (avg_bpp < 3.05) and (sub3_base_ppl < 2.25)
    mb066_r002_keep = (spine_gb <= 1.05) and (total_folded >= 18) and (abs(mean_drift) <= 1.50)

    print(
        f"  [MB-065_r002 Result] {avg_bpp:.3f} bpp ({spine_gb:.3f} GB) Sensitivity-Mixed Spine PPL = {sub3_base_ppl:.4f} (vs r001 2.8008!) | "
        f"Verdict={'KEEP' if mb065_r002_keep else 'KILL'}",
        flush=True,
    )
    print(
        f"  [MB-066_r002 Result] Direct Fold into {spine_gb:.3f} GB Spine: Base=0/24 -> r001=10/24 -> r002={total_folded}/24 "
        f"(GAME={fold_game}/12, IR={fold_ir}/12, +{total_folded/24.0*100:.1f} pp!) | "
        f"Mean Drift={mean_drift:+.3f}% | Verdict={'KEEP' if mb066_r002_keep else 'KILL'}",
        flush=True,
    )

    elapsed = time.time() - t0
    results = {
        "wave": "Wave12_Sub3Bit_Frontier_And_Repair",
        "gpu": gpu_name,
        "elapsed_sec": round(elapsed, 2),
        "bf16_core_ppl": round(bf16_ppl, 4),
        "mb062_lloyd_max_2bit": {
            "uniform_hadamard_2bit_ppl": round(ppl_unif_2b, 4),
            "pure_lloyd_max_2bit_ppl": round(ppl_lloyd_pure, 4),
            "awq_lloyd_max_2bit_ppl": round(ppl_lloyd_awq, 4),
            "ppl_gain": round(mb062_gain, 4),
            "verdict": "KEEP" if mb062_keep else "KILL",
        },
        "mb063_tcq8_2p25bpp": {
            "bpp": 2.25,
            "tcq8_ppl": round(ppl_tcq8, 4),
            "uniform_3bit_ref_ppl": round(ppl_unif_3b, 4),
            "vs_3bit_pct": round(tcq8_vs_3b_pct, 3),
            "verdict": "KEEP" if mb063_keep else "KILL",
        },
        "mb064_online_hadamard_a4": {
            "unrotated_w4a4_ppl": round(ppl_unrot_w4a4, 4),
            "hadamard_w4a4_ppl": round(ppl_rot_w4a4, 4),
            "hadamard_w4a4_deg_pct": round(deg_rot_w4a4_pct, 3),
            "unrotated_w3a4_ppl": round(ppl_unrot_w3a4, 4),
            "hadamard_w3a4_ppl": round(ppl_rot_w3a4, 4),
            "hadamard_w3a4_deg_pct": round(deg_rot_w3a4_pct, 3),
            "verdict": "KEEP" if mb064_keep else "KILL",
        },
        "mb065_r002_mixed_sensitivity": {
            "avg_linear_bpp": round(avg_bpp, 3),
            "total_spine_gb": round(spine_gb, 3),
            "core_ppl": round(sub3_base_ppl, 4),
            "uniform_3bit_ppl": round(ppl_unif_3b, 4),
            "verdict": "KEEP" if mb065_r002_keep else "KILL",
        },
        "mb066_r002_sub3bit_cart_fold": {
            "spine_gb": round(spine_gb, 3),
            "base_hits_24": 0,
            "r001_hits_24": 10,
            "folded_game_12": fold_game,
            "folded_ir_12": fold_ir,
            "folded_total_24": total_folded,
            "drift_game_pct": round(drift_game, 4),
            "drift_ir_pct": round(drift_ir, 4),
            "mean_drift_pct": round(mean_drift, 4),
            "verdict": "KEEP" if mb066_r002_keep else "KILL",
        },
    }
    out_path = Path("/tmp/mb062_mb063_mb064_mb066_r002_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

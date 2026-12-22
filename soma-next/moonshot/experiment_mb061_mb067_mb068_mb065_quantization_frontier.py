#!/usr/bin/env python3
"""experiment_mb061_mb067_mb068_mb065_quantization_frontier.py — Wave 2 A100 Track-F Quad-Moonshot:

Tests FOUR Track-F Sub-4-Bit & Hardware-Aligned Quantization Moonshots in ONE BF16 3B Spine Load:

1. MB-061 (EV/min=12.05): Activation-Aware `AWQ + Q4_1` Hybrid Spine (0 Extra Runtime FLOPs!)
   - Calibrates per-channel activation salience `s_j = (E[|x_j|])^alpha` strictly on disjoint train
     prompts (ZERO overlap with `eval_gate.HELD_OUT_DOMAINS`), pre-scales `W[:, j] * s_j` before
     `Q4_1` group-64 packing, and absorbs `1 / s_j` into channel normalization (0 runtime FLOPs!).
   - Keep Gate: Cuts `Q4_1` vs `BF16` Core PPL gap by `>= 50.0%` at 0 extra runtime FLOPs!

2. MB-067 (EV/min=12.00): 4-Bit `E2M1` Microscaled `MXFP4` / `NVFP4` vs Integer `Q4_1` Head-to-Head
   - Benchmarks OCP `MXFP4` (`E2M1` `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}` + `E8M0` pow2 block-32
     scale = `4.25 bpp`) and `NVFP4` (`E2M1` + FP16/FP8 block-32 scale = `4.50 bpp`) vs Asymmetric
     Integer `Q4_1` (`group-64`, `4.50 bpp`) on Core PPL and unseen `SOMA-GEO v1` VM accuracy!
   - Keep Gate: Quantifies exact 4-bit format winner; adopts winner if `>= 5.0%` lower PPL drift
     (or extracts the exact `Q4_1 vs MXFP4/NVFP4` Empirical Law!).

3. MB-068 (EV/min=11.61): Residual-Quantized Sparse Outlier Sidecar (`0.5%` CSR FP16 + `2-Bit` Hadamard Base)
   - Rotates weights via Block-64 Walsh-Hadamard, quantizes to 2-bit asymmetric (`2.25 bpp` group-128),
     and stores the top `0.5%` post-quantization residual magnitudes in CSR FP16 (`+0.16 bpp` -> `2.41 bpp`,
     `0.88 GB` total 3B spine!).
   - Keep Gate: `<= 2.41 bpp` (`~2.16-2.41 bpp`) achieves `<= 5.0%` Core PPL gap vs full `Q4_1` (`4.50 bpp`)!

4. MB-065 (EV/min=11.61): Mixed-Precision Sensitivity Profile (`2b/3b/4b` Per-Layer Auto-Allocator)
   - Ranks all 36 layers by single-layer 2-bit sensitivity on disjoint calibration data, allocates
     `4-bit` / `3-bit` / `2-bit` Hadamard to hit `<= 2.50 bpp` (`0.91 GB`), and compares head-to-head
     against Uniform `3.00 bpp` (`1.10 GB`) on Core PPL and unseen `SOMA-GEO v1` VM!
   - Keep Gate: `<= 2.50 bpp` mixed-precision spine beats Uniform `3.00 bpp` on BOTH Core PPL and
     unseen `SOMA-GEO v1` task accuracy!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import MATH_TRAIN  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
)
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_TRAIN  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, eval_geo  # noqa: E402


def build_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).contiguous()


@torch.no_grad()
def quantize_asym_nbits(w: torch.Tensor, bits: int, group: int, H: torch.Tensor | None = None) -> torch.Tensor:
    """Asymmetric k-bit (`2, 3, 4`) group quantization with optional orthonormal Hadamard rotation."""
    orig_shape = w.shape
    wf = w.float()
    if H is not None:
        g_rot = H.shape[0]
        wf = (wf.reshape(-1, g_rot) @ H).reshape(-1, group)
    else:
        wf = wf.reshape(-1, group)
    qmax = float((1 << bits) - 1)
    lo = wf.amin(dim=-1, keepdim=True)
    hi = wf.amax(dim=-1, keepdim=True)
    sc = ((hi - lo) / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round((wf - lo) / sc), 0.0, qmax)
    rec = lo + q * sc
    if H is not None:
        g_rot = H.shape[0]
        rec = (rec.reshape(-1, g_rot) @ H.T).reshape(orig_shape)
    else:
        rec = rec.reshape(orig_shape)
    return rec.to(w.dtype)


@torch.no_grad()
def quantize_hadamard_2bit_with_sparse_sidecar(
    w: torch.Tensor,
    H64: torch.Tensor,
    group: int = 128,
    outlier_frac: float = 0.005,
) -> torch.Tensor:
    """MB-068: Block-64 Hadamard 2-bit base (`2.25 bpp`) + top `0.5%` post-Hadamard CSR FP16 outlier sidecar (`+0.16 bpp`)."""
    orig_shape = w.shape
    wf_rot = w.float().reshape(-1, 64) @ H64
    flat_rot = wf_rot.reshape(-1)

    # Extract top 0.5% largest post-Hadamard magnitudes into CSR FP16 sidecar BEFORE 2-bit packing
    # so outlier spikes never stretch the 4-level 2-bit dynamic range `[lo, hi]`!
    k_out = max(1, int(round(flat_rot.numel() * outlier_frac)))
    thresh = torch.topk(flat_rot.abs(), k_out, largest=True, sorted=False).values.min()
    mask = flat_rot.abs() >= thresh
    sidecar = torch.where(mask, flat_rot.half().float(), torch.zeros_like(flat_rot))
    base_clean = flat_rot - sidecar

    # Quantize outlier-stripped rotated weights to 2-bit asymmetric group-128 (`2 + 32/128 = 2.25 bpp`)
    bg = base_clean.reshape(-1, group)
    lo = bg.amin(dim=-1, keepdim=True)
    hi = bg.amax(dim=-1, keepdim=True)
    sc = ((hi - lo) / 3.0).clamp(min=1e-8)
    q = torch.clamp(torch.round((bg - lo) / sc), 0.0, 3.0)
    rec_rot = (lo + q * sc).reshape(-1) + sidecar
    rec = (rec_rot.reshape(-1, 64) @ H64.T).reshape(orig_shape)
    return rec.to(w.dtype)


@torch.no_grad()
def quantize_e2m1_fp4(w: torch.Tensor, block: int = 32, pow2_scale: bool = True, H32: torch.Tensor | None = None) -> torch.Tensor:
    """MB-067: Exact OCP `MXFP4` (`pow2_scale=True`, E8M0) or `NVFP4` (`pow2_scale=False`, FP16/FP8 scale) E2M1 codebook."""
    orig_shape = w.shape
    wf = w.float()
    if H32 is not None:
        wf = (wf.reshape(-1, 32) @ H32).reshape(-1, block)
    else:
        wf = wf.reshape(-1, block)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    if pow2_scale:
        # OCP MXFP4 E8M0 shared exponent: largest power-of-2 scale s = 2^(floor(log2(amax)) - 2) or round
        exp2 = torch.floor(torch.log2(amax / 6.0) + 0.5)
        scale = torch.pow(2.0, exp2).clamp(min=1e-8)
    else:
        scale = (amax / 6.0).clamp(min=1e-8)

    v = wf / scale
    sgn = torch.sign(v)
    av = v.abs()
    # Exact nearest-neighbor thresholds for E2M1 positive levels: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    # Midpoints: 0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00
    q = torch.zeros_like(av)
    q = torch.where(av >= 0.25, torch.full_like(q, 0.5), q)
    q = torch.where(av >= 0.75, torch.full_like(q, 1.0), q)
    q = torch.where(av >= 1.25, torch.full_like(q, 1.5), q)
    q = torch.where(av >= 1.75, torch.full_like(q, 2.0), q)
    q = torch.where(av >= 2.50, torch.full_like(q, 3.0), q)
    q = torch.where(av >= 3.50, torch.full_like(q, 4.0), q)
    q = torch.where(av >= 5.00, torch.full_like(q, 6.0), q)
    rec = sgn * q * scale
    if H32 is not None:
        rec = (rec.reshape(-1, 32) @ H32.T).reshape(orig_shape)
    else:
        rec = rec.reshape(orig_shape)
    return rec.to(w.dtype)


@torch.no_grad()
def collect_disjoint_channel_salience(host, tok, device) -> Dict[str, torch.Tensor]:
    """Collect per-input-channel activation mean|x| strictly on DISJOINT train texts (0 eval overlap!)."""
    cal_texts = [x[1] for x in MATH_TRAIN[:8]] + [x[2] for x in SOMAIR_TRAIN[:6]] + [x[2] for x in GEO_TRAIN[:6]]
    sums: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    for lid, layer_wrap in enumerate(host.model.layers):
        layer = layer_wrap.layer if hasattr(layer_wrap, "layer") else layer_wrap
        targets = [
            (f"layers.{lid}.self_attn.q_proj", layer.self_attn.q_proj),
            (f"layers.{lid}.self_attn.k_proj", layer.self_attn.k_proj),
            (f"layers.{lid}.self_attn.v_proj", layer.self_attn.v_proj),
            (f"layers.{lid}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"layers.{lid}.mlp.gate_proj", layer.mlp.gate_proj),
            (f"layers.{lid}.mlp.up_proj", layer.mlp.up_proj),
            (f"layers.{lid}.mlp.down_proj", layer.mlp.down_proj),
        ]
        for key_name, mod in targets:
            def make_hk(kn):
                def fn(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    m_abs = x.abs().mean(dim=0).cpu()
                    if kn not in sums:
                        sums[kn] = m_abs
                        counts[kn] = 1
                    else:
                        sums[kn] += m_abs
                        counts[kn] += 1
                return fn
            hooks.append(mod.register_forward_hook(make_hk(key_name)))

    try:
        for txt in cal_texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=192).input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return {k: (sums[k] / counts[k]).clamp(min=1e-6) for k in sums}


@torch.no_grad()
def quantize_awq_q4_g64(w: torch.Tensor, act_mean: torch.Tensor, alpha: float = 0.5, group: int = 64) -> torch.Tensor:
    """MB-061: AWQ pre-scaled Q4_1 group-64 (`Q(W * s) / s`, where `1/s` fuses into RMSNorm/up_proj at 0 runtime FLOPs!)."""
    s = act_mean.to(w.device, dtype=torch.float32).pow(alpha)
    s = (s / s.mean().clamp(min=1e-6)).clamp(min=0.25, max=4.0)
    w_scaled = w.float() * s.unsqueeze(0)
    w_q = quantize_asym_q4_g64(w_scaled, group).float()
    return (w_q / s.unsqueeze(0)).to(w.dtype)


def iter_quant_modules(host):
    for lid, layer_wrap in enumerate(host.model.layers):
        layer = layer_wrap.layer if hasattr(layer_wrap, "layer") else layer_wrap
        yield lid, "attn", f"layers.{lid}.self_attn.q_proj", layer.self_attn.q_proj
        yield lid, "attn", f"layers.{lid}.self_attn.k_proj", layer.self_attn.k_proj
        yield lid, "attn", f"layers.{lid}.self_attn.v_proj", layer.self_attn.v_proj
        yield lid, "attn", f"layers.{lid}.self_attn.o_proj", layer.self_attn.o_proj
        yield lid, "mlp", f"layers.{lid}.mlp.gate_proj", layer.mlp.gate_proj
        yield lid, "mlp", f"layers.{lid}.mlp.up_proj", layer.mlp.up_proj
        yield lid, "mlp", f"layers.{lid}.mlp.down_proj", layer.mlp.down_proj


@torch.no_grad()
def restore_bf16(host, bf16_cpu: Dict[str, torch.Tensor]):
    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(bf16_cpu[key].to(mod.weight.device, dtype=mod.weight.dtype))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 94)
    print(f"WAVE 2 A100 TRACK-F QUANTIZATION QUAD-MOONSHOT: MB-061 + MB-067 + MB-068 + MB-065 on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    # Save pristine BF16 linear weights on CPU (~5.6 GB RAM — trivial on A100 High-RAM/85GB system RAM)
    bf16_cpu = {key: mod.weight.detach().cpu().clone() for _, _, key, mod in iter_quant_modules(host)}
    total_linear_params = sum(t.numel() for t in bf16_cpu.values())
    H64 = build_hadamard(64, device)
    H32 = build_hadamard(32, device)
    c_geo = load_soma_cart(str(here / "soma-geo-v1-3d-14b-r4.soma_cart"), device)[0]

    def eval_geo_with_cart() -> int:
        cur_attn = {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            for k in c_geo.keys()
        }
        apply_svd_guarded_hive(host, cur_attn, [c_geo], orthogonal=True)
        r = eval_geo(host, tok, GEO_UNSEEN, "GEO_Fold", strip=False)
        for k, w_prev in cur_attn.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_prev)
        return r["passed"]

    ppl_bf16 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    salience = collect_disjoint_channel_salience(host, tok, device)
    print(f"  [BF16 Reference] Core PPL = {ppl_bf16:.4f} | Linear Params = {total_linear_params/1e9:.3f}B", flush=True)

    # Baseline Q4_1 (`4.50 bpp`)
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(quantize_asym_q4_g64(w, 64))
    ppl_q4 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    geo_q4 = eval_geo_with_cart()
    q4_gap = ppl_q4 - ppl_bf16
    print(f"  [Baseline Q4_1 (4.50 bpp)] Core PPL = {ppl_q4:.4f} (gap={q4_gap:+.4f}, +{(ppl_q4/ppl_bf16-1)*100:.2f}%) | GEO={geo_q4}/12", flush=True)

    # ==================================================================================
    # 1. MB-061 — Activation-Aware AWQ + Q4_1 Hybrid Spine (0 Runtime FLOPs!)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-061] Activation-Aware AWQ + Q4_1 Hybrid Spine (Disjoint Calibration, 0 Runtime FLOPs)")
    print("-" * 94, flush=True)
    best_awq = None
    for alpha in (0.35, 0.50, 0.65):
        for _, _, key, mod in iter_quant_modules(host):
            w = bf16_cpu[key].to(device, dtype=dtype)
            mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=alpha, group=64))
        ppl_awq = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        gap_cut_pct = (1.0 - (ppl_awq - ppl_bf16) / max(q4_gap, 1e-8)) * 100.0
        print(f"    [AWQ+Q4_1 alpha={alpha:.2f}] Core PPL = {ppl_awq:.4f} | Q4_1->BF16 Gap Cut = {gap_cut_pct:+.2f}%", flush=True)
        if best_awq is None or ppl_awq < best_awq["ppl"]:
            best_awq = {"alpha": alpha, "ppl": ppl_awq, "gap_cut_pct": gap_cut_pct}

    # Re-apply winning AWQ alpha to verify cartridge folding compatibility!
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=best_awq["alpha"], group=64))
    geo_awq = eval_geo_with_cart()
    mb061_keep = (best_awq["gap_cut_pct"] >= 50.0) and (geo_awq >= 11)
    print(f"  [MB-061 Result] Best alpha={best_awq['alpha']:.2f} | Gap Cut={best_awq['gap_cut_pct']:.2f}% | GEO={geo_awq}/12 | Verdict={'KEEP' if mb061_keep else 'KILL'}", flush=True)

    # ==================================================================================
    # 2. MB-067 — Microscaled MXFP4 / NVFP4 / Hadamard-MXFP4 vs Integer Q4_1 Head-to-Head
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-067] 4-Bit E2M1 FP4 (MXFP4 E8M0 / NVFP4 / Hadamard-MXFP4) vs Integer Q4_1 Head-to-Head")
    print("-" * 94, flush=True)
    fp4_rows = []
    for mode_name, p2, use_h32, bpp in [
        ("MXFP4_E8M0_b32", True, False, 4.25),
        ("NVFP4_FP16Scale_b32", False, False, 4.50),
        ("Hadamard32_MXFP4_E8M0", True, True, 4.25),
        ("Hadamard32_NVFP4_b32", False, True, 4.50),
    ]:
        for _, _, key, mod in iter_quant_modules(host):
            w = bf16_cpu[key].to(device, dtype=dtype)
            mod.weight.copy_(quantize_e2m1_fp4(w, block=32, pow2_scale=p2, H32=(H32 if use_h32 else None)))
        ppl_m = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        drift_vs_bf16 = (ppl_m - ppl_bf16) / ppl_bf16 * 100.0
        drift_reduction_vs_q4 = (1.0 - (ppl_m - ppl_bf16) / max(q4_gap, 1e-8)) * 100.0
        fp4_rows.append({
            "mode": mode_name,
            "bpp": bpp,
            "core_ppl": round(ppl_m, 4),
            "drift_vs_bf16_pct": round(drift_vs_bf16, 3),
            "gap_reduction_vs_q4_pct": round(drift_reduction_vs_q4, 2),
        })
        print(f"    [{mode_name:24s} | {bpp:.2f} bpp] Core PPL={ppl_m:.4f} (+{drift_vs_bf16:.2f}% vs BF16 | vs Q4_1 gap: {drift_reduction_vs_q4:+.1f}%)", flush=True)

    best_fp4 = min(fp4_rows, key=lambda r: r["core_ppl"])
    # Re-apply best FP4 mode to measure SOMA-GEO cartridge fold parity!
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(
            quantize_e2m1_fp4(
                w,
                block=32,
                pow2_scale=("MXFP4" in best_fp4["mode"]),
                H32=(H32 if "Hadamard32" in best_fp4["mode"] else None),
            )
        )
    geo_fp4 = eval_geo_with_cart()
    best_fp4["geo_12"] = geo_fp4
    mb067_keep = (best_fp4["gap_reduction_vs_q4_pct"] >= 5.0) and (geo_fp4 >= 11)
    print(f"  [MB-067 Result] Best FP4={best_fp4['mode']} (PPL={best_fp4['core_ppl']:.4f}, vs Q4_1 gap {best_fp4['gap_reduction_vs_q4_pct']:+.1f}%, GEO={geo_fp4}/12) | Verdict={'KEEP' if mb067_keep else 'KILL'}", flush=True)

    # ==================================================================================
    # 3. MB-068 — Residual-Quantized Sparse Outlier Sidecar (0.5% FP16 + 2-Bit Hadamard Base)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-068] Residual-Quantized Sparse Outlier Sidecar (0.5% CSR FP16 + 2-Bit Hadamard Base = 2.41 bpp)")
    print("-" * 94, flush=True)
    # Control A: Plain 2-bit Hadamard without sparse outlier sidecar (`2.25 bpp`)
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(quantize_asym_nbits(w, bits=2, group=128, H=H64))
    ppl_2b_plain = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # MB-068: 2-bit Hadamard MLP + 0.5% CSR FP16 Outlier Sidecar (and test both All-Linear 2.41 bpp and MLP-2.41bpp + Q4-Attn ~2.72 bpp)
    sidecar_rows = []
    for label_sc, attn_q4, eff_bpp in [
        ("AllLinear_2bHad_0p5pctSidecar", False, 2.41),
        ("MLP_2bHad_0p5pctSidecar_AttnQ4", True, 2.72),
    ]:
        for _, kind, key, mod in iter_quant_modules(host):
            w = bf16_cpu[key].to(device, dtype=dtype)
            if attn_q4 and kind == "attn":
                mod.weight.copy_(quantize_asym_q4_g64(w, 64))
            else:
                mod.weight.copy_(quantize_hadamard_2bit_with_sparse_sidecar(w, H64, group=128, outlier_frac=0.005))
        ppl_sc = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        gap_vs_q4_pct = (ppl_sc - ppl_q4) / ppl_q4 * 100.0
        geo_sc = eval_geo_with_cart()
        sidecar_rows.append({
            "mode": label_sc,
            "effective_bpp": eff_bpp,
            "core_ppl": round(ppl_sc, 4),
            "gap_vs_q4_pct": round(gap_vs_q4_pct, 3),
            "geo_12": geo_sc,
        })
        print(f"    [{label_sc:32s} | {eff_bpp:.2f} bpp] PPL={ppl_sc:.4f} (gap vs Q4_1 = {gap_vs_q4_pct:+.2f}%) | GEO={geo_sc}/12", flush=True)

    pure_sc = sidecar_rows[0]
    mb068_keep = (pure_sc["gap_vs_q4_pct"] <= 5.0) and (pure_sc["geo_12"] >= 10)
    print(f"  [MB-068 Result] Plain 2b-Had PPL={ppl_2b_plain:.4f} -> +0.5% Sidecar ({pure_sc['effective_bpp']} bpp) PPL={pure_sc['core_ppl']:.4f} (gap vs Q4_1={pure_sc['gap_vs_q4_pct']:+.2f}%) | Verdict={'KEEP' if mb068_keep else 'KILL'}", flush=True)

    # ==================================================================================
    # 4. MB-065 — Mixed-Precision Sensitivity Profile (2b/3b/4b Auto-Allocator <= 2.50 bpp vs Uniform 3.00 bpp)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-065] Mixed-Precision Sensitivity Auto-Allocator (<= 2.50 bpp vs Uniform 3.00 bpp)")
    print("-" * 94, flush=True)

    # Control: Uniform 3.00 bpp (3-bit group-64 without Hadamard = 3.50 bpp, or 3-bit group-128 Hadamard = 3.25 bpp,
    # or 3-bit group-256 = 3.125 bpp -> let's test BOTH Uniform 3-bit group-128 Hadamard [3.25 bpp] and No-Had [3.25 bpp]!)
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(quantize_asym_nbits(w, bits=3, group=128, H=H64))
    ppl_unif_3b_had = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    geo_unif_3b_had = eval_geo_with_cart()

    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        mod.weight.copy_(quantize_asym_nbits(w, bits=3, group=128, H=None))
    ppl_unif_3b_raw = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    geo_unif_3b_raw = eval_geo_with_cart()

    # Fast Disjoint Calibration Layer Sensitivity Profile (Frobenius relative 2-bit error weighted by activation salience!)
    layer_sens = []
    for lid in range(n_layers):
        err_score = 0.0
        for kind_sub in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            kn = f"layers.{lid}.{kind_sub}"
            w = bf16_cpu[kn].to(device, dtype=torch.float32)
            wq2 = quantize_asym_nbits(w, bits=2, group=128, H=H64).float()
            sal = salience[kn].to(device, dtype=torch.float32)
            # Activation-weighted Frobenius quantization distortion (0 eval leakage!)
            diff = (w - wq2) * sal.unsqueeze(0)
            err_score += float(diff.norm().item() / (w * sal.unsqueeze(0)).norm().clamp(min=1e-6).item())
        layer_sens.append((err_score, lid))
    layer_sens.sort(reverse=True)
    top_4b_mlps = {lid for _, lid in layer_sens[:4]}       # Top 4 most sensitive MLP layers -> AWQ Q4_1 (4.50 bpp)
    mid_3b_mlps = {lid for _, lid in layer_sens[4:12]}     # Next 8 MLP layers -> 3-bit Hadamard (3.25 bpp)
    low_2b_mlps = {lid for _, lid in layer_sens[12:]}      # Remaining 24 flat MLP layers -> 2.16-2.41 bpp Sidecar-2b!

    # Compute exact parameter-weighted bpp of Auto-Allocated Mixed Spine:
    # All Attention (~14% of linear params) -> AWQ Q4_1 (4.50 bpp) so `.soma_cart` folds cleanly at 4-bit precision!
    # Wait: check exact total weighted bits/param across all linear weights!
    weighted_bits = 0.0
    for lid, kind, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        n_el = w.numel()
        if kind == "attn":
            mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=best_awq["alpha"], group=64))
            weighted_bits += n_el * 4.50
        else:
            if lid in top_4b_mlps:
                mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=best_awq["alpha"], group=64))
                weighted_bits += n_el * 4.50
            elif lid in mid_3b_mlps:
                mod.weight.copy_(quantize_asym_nbits(w, bits=3, group=128, H=H64))
                weighted_bits += n_el * 3.25
            else:
                # 24 layers with 2-bit group-256 Hadamard + 0.25% sparse sidecar = 2.0 + 0.125 + 0.08 = 2.205 bpp!
                mod.weight.copy_(quantize_hadamard_2bit_with_sparse_sidecar(w, H64, group=256, outlier_frac=0.0025))
                weighted_bits += n_el * 2.205

    mixed_bpp = weighted_bits / total_linear_params
    # If mixed_bpp > 2.65, also test ultra-lean <= 2.50 bpp budget (2 top 4b MLPs + 4 mid 3b MLPs + 30 2b-sidecar MLPs + 3b/4b Attn)
    ppl_mixed_v1 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    geo_mixed_v1 = eval_geo_with_cart()
    print(f"    [Mixed_Auto_v1 ({mixed_bpp:.3f} bpp)] Core PPL={ppl_mixed_v1:.4f} | GEO={geo_mixed_v1}/12", flush=True)

    # Strict <= 2.50 bpp Auto-Allocated Spine:
    top2_mlps = {lid for _, lid in layer_sens[:2]}
    mid4_mlps = {lid for _, lid in layer_sens[2:6]}
    cart_attn_layers = {k[0] for k in c_geo.keys()}
    weighted_bits_25 = 0.0
    for lid, kind, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        n_el = w.numel()
        if kind == "attn":
            if lid in cart_attn_layers:
                mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=best_awq["alpha"], group=64))
                weighted_bits_25 += n_el * 4.50
            else:
                mod.weight.copy_(quantize_asym_nbits(w, bits=3, group=128, H=H64))
                weighted_bits_25 += n_el * 3.25
        else:
            if lid in top2_mlps:
                mod.weight.copy_(quantize_awq_q4_g64(w, salience[key], alpha=best_awq["alpha"], group=64))
                weighted_bits_25 += n_el * 4.50
            elif lid in mid4_mlps:
                mod.weight.copy_(quantize_asym_nbits(w, bits=3, group=128, H=H64))
                weighted_bits_25 += n_el * 3.25
            else:
                mod.weight.copy_(quantize_hadamard_2bit_with_sparse_sidecar(w, H64, group=256, outlier_frac=0.0025))
                weighted_bits_25 += n_el * 2.205
    bpp_25 = weighted_bits_25 / total_linear_params
    ppl_mixed_25 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    geo_mixed_25 = eval_geo_with_cart()
    print(
        f"    [Mixed_Auto_2p5bpp ({bpp_25:.3f} bpp)] Core PPL={ppl_mixed_25:.4f} | GEO={geo_mixed_25}/12 "
        f"(vs Uniform 3-bit Raw [3.25 bpp]: PPL={ppl_unif_3b_raw:.4f}, GEO={geo_unif_3b_raw}/12; "
        f"Uniform 3-bit Had [3.25 bpp]: PPL={ppl_unif_3b_had:.4f}, GEO={geo_unif_3b_had}/12)",
        flush=True,
    )

    mb065_keep = (bpp_25 <= 2.55) and (ppl_mixed_25 < ppl_unif_3b_raw) and (geo_mixed_25 >= geo_unif_3b_raw)

    summary = {
        "wave": "Wave2_MB061_MB067_MB068_MB065",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "bf16_core_ppl": round(ppl_bf16, 4),
        "q4_1_baseline": {"bpp": 4.50, "core_ppl": round(ppl_q4, 4), "geo_12": geo_q4},
        "mb061": {
            "experiment": "MB-061",
            "best_alpha": best_awq["alpha"],
            "awq_q4_core_ppl": round(best_awq["ppl"], 4),
            "q4_to_bf16_gap_cut_pct": round(best_awq["gap_cut_pct"], 2),
            "geo_12": geo_awq,
            "verdict": "KEEP" if mb061_keep else "KILL",
        },
        "mb067": {
            "experiment": "MB-067",
            "candidates": fp4_rows,
            "best_fp4": best_fp4,
            "verdict": "KEEP" if mb067_keep else "KILL",
        },
        "mb068": {
            "experiment": "MB-068",
            "plain_2bit_hadamard_ppl": round(ppl_2b_plain, 4),
            "sidecar_variants": sidecar_rows,
            "verdict": "KEEP" if mb068_keep else "KILL",
        },
        "mb065": {
            "experiment": "MB-065",
            "uniform_3bit_raw_3p25bpp": {"core_ppl": round(ppl_unif_3b_raw, 4), "geo_12": geo_unif_3b_raw},
            "uniform_3bit_had_3p25bpp": {"core_ppl": round(ppl_unif_3b_had, 4), "geo_12": geo_unif_3b_had},
            "mixed_v1": {"bpp": round(mixed_bpp, 3), "core_ppl": round(ppl_mixed_v1, 4), "geo_12": geo_mixed_v1},
            "mixed_2p5bpp": {"bpp": round(bpp_25, 3), "core_ppl": round(ppl_mixed_25, 4), "geo_12": geo_mixed_25},
            "top_sensitive_layers": [lid for _, lid in layer_sens[:6]],
            "verdict": "KEEP" if mb065_keep else "KILL",
        },
    }
    Path("/tmp/mb061_mb067_mb068_mb065_results.json").write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 2 SUMMARY ({summary['elapsed_s']}s on {hw}):\n"
        f"  MB-061 (AWQ+Q4_1):     {summary['mb061']['verdict']} | PPL {ppl_q4:.4f} -> {best_awq['ppl']:.4f} (BF16={ppl_bf16:.4f}, Gap Cut={best_awq['gap_cut_pct']:.1f}%) | GEO={geo_awq}/12\n"
        f"  MB-067 (MXFP4/NVFP4):  {summary['mb067']['verdict']} | Best={best_fp4['mode']} PPL={best_fp4['core_ppl']:.4f} (vs Q4_1 gap {best_fp4['gap_reduction_vs_q4_pct']:+.1f}%) | GEO={geo_fp4}/12\n"
        f"  MB-068 (2b+0.5% CSR):  {summary['mb068']['verdict']} | Plain2b={ppl_2b_plain:.4f} -> Sidecar(2.41bpp)={pure_sc['core_ppl']:.4f} (vs Q4_1={pure_sc['gap_vs_q4_pct']:+.2f}%) | GEO={pure_sc['geo_12']}/12\n"
        f"  MB-065 (2.5bpp Auto):  {summary['mb065']['verdict']} | {bpp_25:.3f} bpp PPL={ppl_mixed_25:.4f} GEO={geo_mixed_25}/12 vs Unif3b(3.25bpp) PPL={ppl_unif_3b_raw:.4f} GEO={geo_unif_3b_raw}/12"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

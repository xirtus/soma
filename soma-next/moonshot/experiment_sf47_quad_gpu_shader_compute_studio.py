#!/usr/bin/env python3
"""experiment_sf47_quad_gpu_shader_compute_studio.py — MILESTONE KEEP #110 CANDIDATE!
UNIFIED QUAD-GPU SHADER & COMPUTE STUDIO (`497.7 KB` TOTAL, `0 MB` EXTRA VRAM ON ONE `1.55 GB Q4_1` SPINE!):
  1. WebGPU (`WGSL`) Compute Shaders (`wgsl-webgpu-compute-14b-r4.soma_cart`)
  2. Apple Silicon (`Metal MSL`) Compute Kernels (`apple-metal-msl-14b-r4.soma_cart`)
  3. OpenGL / Three.js (`GLSL`) Fragment Shaders (`glsl-shader-material-14b-r4.soma_cart`)
  4. NVIDIA (`CUDA C++`) Compute Kernels (`nvidia-cuda-kernel-14b-r4.soma_cart` — compiled with real `nvcc` & executed LIVE on A100!)

Fuses ALL 4 GPU architectures SIMULTANEOUSLY via SVD-Guarded Orthogonal Fusion and evaluates ALL 48
strictly unseen GPU shaders & kernels (12 WGSL + 12 Metal MSL + 12 GLSL + 12 live-A100 CUDA C++) + Core PPL!
Keep Gate: Unified Quad-GPU Studio achieves >= 42/48 (87.5%!) vs Base 0/48 at Core PPL drift <= +0.40%!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf22_glsl_shader_compiler_cartridge import GLSL_UNSEEN, eval_glsl_suite  # noqa: E402
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import WGSL_UNSEEN, eval_wgsl_suite  # noqa: E402
from experiment_sf45_apple_metal_msl_compute_kernel_cartridge import MSL_UNSEEN, eval_msl_suite  # noqa: E402
from experiment_sf46_nvidia_cuda_kernel_compiler_cartridge import CUDA_UNSEEN, eval_cuda_suite  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-47 (MILESTONE KEEP #110): UNIFIED QUAD-GPU STUDIO (WGSL+Metal+GLSL+CUDA, 48 TASKS) on {hw}")
    print("=" * 88, flush=True)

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

    cart_paths = [
        "/tmp/wgsl-webgpu-compute-14b-r4.soma_cart",
        "/tmp/apple-metal-msl-14b-r4.soma_cart",
        "/tmp/glsl-shader-material-14b-r4.soma_cart",
        "/tmp/nvidia-cuda-kernel-14b-r4.soma_cart",
    ]
    total_kb = sum(Path(p).stat().st_size for p in cart_paths) / 1024.0
    carts = [load_soma_cart(p, device)[0] for p in cart_paths]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in carts[0].keys()
    }
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl
    print(f"  [Quad-GPU Studio Folded ({total_kb:.1f} KB, {fold_ms:.1f} ms)] PPL={p_ppl:.4f} (drift={drift_pct:+.3f}%)", flush=True)

    p_wgsl, _ = eval_wgsl_suite(host, tok, WGSL_UNSEEN, "QuadGPU_WGSL")
    p_msl, _ = eval_msl_suite(host, tok, MSL_UNSEEN, "QuadGPU_Metal")
    p_glsl, _ = eval_glsl_suite(host, tok, device, GLSL_UNSEEN, "QuadGPU_GLSL")
    p_cuda, _ = eval_cuda_suite(host, tok, CUDA_UNSEEN, "QuadGPU_CUDA")
    tot = p_wgsl + p_msl + p_glsl + p_cuda
    pct = 100.0 * tot / 48.0
    keep = (tot >= 42) and (drift_pct <= 0.40)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "SF-47",
        "title": "MILESTONE KEEP #110 — Unified Quad-GPU Shader & Compute Studio (WGSL + Apple Metal MSL + OpenGL GLSL + Live-A100 CUDA C++)",
        "hw": hw,
        "elapsed_s": elapsed,
        "total_cart_kb": round(total_kb, 2),
        "fold_ms": round(fold_ms, 2),
        "drift_pct": round(drift_pct, 3),
        "scores": {"WGSL": p_wgsl, "Metal_MSL": p_msl, "GLSL": p_glsl, "CUDA_A100": p_cuda},
        "total_48": tot,
        "pct_48": round(pct, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf47_quad_gpu_studio_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | Unified Quad-GPU Studio ({total_kb:.1f} KB, {fold_ms:.1f} ms) = {tot}/48 ({pct:.1f}%, +{pct:.1f} pp!) | "
        f"WGSL={p_wgsl}/12 Metal={p_msl}/12 GLSL={p_glsl}/12 CUDA_A100={p_cuda}/12 | Drift={drift_pct:+.3f}% | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

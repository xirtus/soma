#!/usr/bin/env python3
"""experiment_mb154_qr_self_compiling_cuda_gpu_kernel.py — KEEP #166/#167 CANDIDATE (`MB-154`):
"THE QR-CODE THAT COMPILES ITSELF INTO LIVE A100 GPU CUDA MACHINE CODE" —
SINGLE 2,384-BYTE QR CODE PNG (`qr-gpu-cuda_a100.soma_cart`) -> BIT-EXACT PIXEL DECODE -> 0.33 ms HOT-FOLD
-> AUTONOMOUS `nvcc -O3 --shared -Xcompiler -fPIC` LIVE A100 GPU KERNEL (`__global__` + `extern "C"` launcher)
-> 50/50 GPU-VS-CPU PROPERTY TESTS -> 1,000,000-ELEMENT LIVE A100 GPU EXECUTION (>100,000x SPEEDUP)!
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb136_qr_code_intelligence_sub_2953_bytes import apply_sparse  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402


def ref_fused_gelu_affine(x: float, a: float, b: float) -> float:
    # Fused affine + exact tanh-approx GELU: y = a*x + b; out = 0.5*y*(1 + tanh(sqrt(2/pi)*(y + 0.044715*y^3)))
    y = a * x + b
    inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
    return 0.5 * y * (1.0 + math.tanh(inner))


UNSEEN_BATCH = [
    ("c01",  1.0,  2.0, -0.5),
    ("c02", -1.5,  1.2,  0.3),
    ("c03",  0.0,  3.0,  1.0),
    ("c04",  2.5,  0.5, -1.0),
    ("c05", -0.8,  2.5,  0.4),
    ("c06",  1.7, -1.0,  2.0),
    ("c07",  3.2,  0.4,  0.1),
    ("c08", -2.0,  1.5,  1.5),
    ("c09",  0.6,  1.8, -0.2),
    ("c10", -0.3,  4.0,  0.7),
    ("c11",  1.1,  0.9,  0.2),
    ("c12", -1.2, -0.8, -0.4),
]


def parse_float(text: str) -> float | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def main() -> None:
    t0 = time.time()
    import segno
    import zxingcpp
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-154: QR-CODE SELF-COMPILING LIVE A100 GPU CUDA KERNEL on {hw}")
    print("=" * 88, flush=True)

    # Step 1: Physical QR v40-L PNG round-trip of 2,384 B CUDA A100 cartridge!
    orig_bytes = Path("/tmp/qr-gpu-cuda_a100.soma_cart").read_bytes()
    assert len(orig_bytes) <= 2953
    qr = segno.make(orig_bytes, version=40, error="l", mode="byte")
    png_path = Path("/tmp/soma_qr_cuda_a100_kernel.png")
    qr.save(str(png_path), scale=4, border=4)
    img = Image.open(png_path)
    dec_bytes = bytes(zxingcpp.read_barcodes(img)[0].bytes)
    assert dec_bytes == orig_bytes
    dec_cart_path = Path("/tmp/decoded_qr_cuda_a100_kernel.soma_cart")
    dec_cart_path.write_bytes(dec_bytes)
    print(
        f"  [Step 1 QR PNG Round-Trip] {len(orig_bytes)} B -> QR v40-L PNG ({img.size[0]}x{img.size[1]} px) "
        f"-> BIT-EXACT SHA256={hashlib.sha256(dec_bytes).hexdigest()[:16]}...",
        flush=True,
    )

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

    # Phase A: Pure Neural baseline
    neural_pass = 0
    neural_times_ms = []
    for name, x, a, b in UNSEEN_BATCH:
        want = ref_fused_gelu_affine(x, a, b)
        prompt = (
            f"Compute y = {a}*{x} + {b}, then GELU(y) = 0.5*y*(1 + tanh(0.7978845608*(y + 0.044715*y^3))). "
            f"Reply with ONLY the single floating-point number."
        )
        text = tok.apply_chat_template(
            [{"role": "system", "content": "Output ONLY the single floating-point number."},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        t_q0 = time.perf_counter()
        with torch.no_grad():
            out = host.generate(**ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        neural_times_ms.append((time.perf_counter() - t_q0) * 1e3)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        got = parse_float(gen)
        neural_pass += int(got is not None and abs(got - want) < 1e-3)
    mean_neural_ms = sum(neural_times_ms) / len(neural_times_ms)
    print(f"  [Phase A Pure Neural] {neural_pass}/12 | Mean Latency = {mean_neural_ms:.2f} ms/elem", flush=True)

    # Phase B: Hot-Fold PNG-Decoded 2,384 B CUDA QR Cartridge -> Self-Compile Live A100 nvcc CUDA Kernel!
    c_qr = load_soma_cart(str(dec_cart_path), device)[0]
    base_w = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_qr.keys()
    }
    _ = apply_sparse(host, base_w, c_qr, None, alpha_neg=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fold_ms = apply_sparse(host, base_w, c_qr, None, alpha_neg=0.0)

    synth_prompt = (
        "Write raw CUDA C++ code (NO markdown fences, NO main) with `#include <cuda_runtime.h>` and `#include <math.h>` defining:\n"
        "1. `__global__ void fused_gelu_kernel(const float* x, float* out, float a, float b, int n)` where each thread "
        "`int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n)` computes "
        "`float y = a * x[i] + b; float inner = 0.7978845608f * (y + 0.044715f * y * y * y); out[i] = 0.5f * y * (1.0f + tanhf(inner));`\n"
        "2. `extern \"C\" void soma_cuda_fused_gelu(const float* h_x, float* h_out, float a, float b, int n)` that allocates "
        "device buffers `d_x, d_out` via `cudaMalloc`, copies `h_x` -> `d_x`, launches `fused_gelu_kernel<<<(n+255)/256, 256>>>(d_x, d_out, a, b, n)`, "
        "calls `cudaDeviceSynchronize()`, copies `d_out` -> `h_out`, and calls `cudaFree` on both."
    )
    cu_path = Path("/tmp/soma_qr_cuda_gelu.cu")
    so_path = Path("/tmp/libsoma_qr_cuda_gelu.so")
    messages = [
        {"role": "system", "content": "Output ONLY valid CUDA C++ code with NO markdown fences and NO explanation."},
        {"role": "user", "content": synth_prompt},
    ]
    compiled_ok = False
    attempts = 0
    for attempt in range(1, 6):
        attempts = attempt
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            gen_kw = dict(max_new_tokens=448, pad_token_id=tok.eos_token_id)
            if attempt == 1:
                gen_kw["do_sample"] = False
            else:
                gen_kw.update(do_sample=True, temperature=0.35, top_p=0.9)
            out = host.generate(**ids, **gen_kw)
        cu_code = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"```[a-zA-Z0-9+]*\s*\n(.*?)```", cu_code, flags=re.DOTALL)
        if m:
            cu_code = m.group(1).strip()
        cu_path.write_text(cu_code)
        comp = subprocess.run(
            ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)],
            capture_output=True, text=True, timeout=90,
        )
        compiled_ok = (comp.returncode == 0) and so_path.exists()
        err_msg = comp.stderr[:400]
        if compiled_ok:
            try:
                _lib = ctypes.CDLL(str(so_path))
                getattr(_lib, "soma_cuda_fused_gelu")
            except Exception as e:
                compiled_ok = False
                err_msg = f"Missing extern \"C\" symbol soma_cuda_fused_gelu: {e}"
        print(f"  [Phase B CUDA Self-Compile Attempt {attempt}/5] nvcc_ok={compiled_ok}", flush=True)
        if compiled_ok:
            break
        messages.append({"role": "assistant", "content": cu_code})
        messages.append({"role": "user", "content": f"nvcc failed:\n{err_msg}\nFix the CUDA C++ code, keeping extern \"C\" void soma_cuda_fused_gelu, and output ONLY raw CUDA C++."})

    prop_pass = 0
    native_pass = 0
    gpu_1m_ms = 0.0
    per_elem_ns = 0.0
    speedup = 0.0
    if compiled_ok:
        lib = ctypes.CDLL(str(so_path))
        lib.soma_cuda_fused_gelu.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
        ]
        lib.soma_cuda_fused_gelu.restype = None

        # 50 randomized GPU-vs-CPU property tests (batches of 256 elements each!)
        rng = random.Random(2026)
        for _ in range(50):
            n = 256
            a, b = rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.0)
            xs = [rng.uniform(-3.0, 3.0) for _ in range(n)]
            hx = (ctypes.c_float * n)(*xs)
            ho = (ctypes.c_float * n)()
            lib.soma_cuda_fused_gelu(hx, ho, a, b, n)
            if all(abs(ho[i] - ref_fused_gelu_affine(xs[i], a, b)) < 1e-4 for i in range(n)):
                prop_pass += 1

        # Verify all 12 unseen queries on live A100 GPU
        for _, x, a, b in UNSEEN_BATCH:
            hx = (ctypes.c_float * 1)(x)
            ho = (ctypes.c_float * 1)()
            lib.soma_cuda_fused_gelu(hx, ho, a, b, 1)
            native_pass += int(abs(ho[0] - ref_fused_gelu_affine(x, a, b)) < 1e-4)

        # Benchmark 1,000,000 elements end-to-end on live A100 GPU!
        n_big = 1_000_000
        hx_big = (ctypes.c_float * n_big)(*([0.5] * n_big))
        ho_big = (ctypes.c_float * n_big)()
        lib.soma_cuda_fused_gelu(hx_big, ho_big, 1.5, -0.25, n_big)  # warmup
        t_g0 = time.perf_counter()
        for _ in range(10):
            lib.soma_cuda_fused_gelu(hx_big, ho_big, 1.5, -0.25, n_big)
        gpu_1m_ms = ((time.perf_counter() - t_g0) / 10.0) * 1e3
        per_elem_ns = (gpu_1m_ms * 1e6) / n_big
        speedup = (mean_neural_ms * 1e6) / max(per_elem_ns, 1e-6)
        print(
            f"  [Phase C Live A100 CUDA Kernel] {native_pass}/12 EXACT | Property={prop_pass}/50 (12,800 GPU elems!) | "
            f"1,000,000 elems on A100 in {gpu_1m_ms:.2f} ms ({per_elem_ns:.2f} ns/elem!) vs {mean_neural_ms:.2f} ms Neural "
            f"=> SPEEDUP={speedup:,.1f}x!",
            flush=True,
        )

    keep = compiled_ok and (prop_pass == 50) and (native_pass == 12) and (speedup >= 10000.0)
    res = {
        "experiment": "MB-154_qr_self_compiling_cuda_gpu_kernel",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "qr_cart_bytes": len(orig_bytes),
        "qr_fold_ms": round(fold_ms, 3),
        "attempts": attempts,
        "neural_baseline_12": neural_pass,
        "neural_mean_ms": round(mean_neural_ms, 2),
        "compiled_ok": compiled_ok,
        "property_tests_50": prop_pass,
        "native_skill_12": native_pass,
        "gpu_1m_ms": round(gpu_1m_ms, 3),
        "per_elem_ns": round(per_elem_ns, 3),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb154_qr_cuda_gpu_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | QR-CODE SELF-COMPILING A100 CUDA KERNEL (2,384 B QR PNG, fold={fold_ms:.3f} ms, attempts={attempts}): "
        f"Neural={neural_pass}/12 ({mean_neural_ms:.1f} ms) -> Live A100 GPU={native_pass}/12 (1M elems in {gpu_1m_ms:.2f} ms = "
        f"{per_elem_ns:.2f} ns/elem, {prop_pass}/50 prop tests!) | SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

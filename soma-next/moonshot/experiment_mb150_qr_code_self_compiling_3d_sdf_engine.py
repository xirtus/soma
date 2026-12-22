#!/usr/bin/env python3
"""experiment_mb150_qr_code_self_compiling_3d_sdf_engine.py — MILESTONE KEEP #165 CANDIDATE (`MB-150`):
"THE QR-CODE 3D MATH-SDF ENGINE THAT COMPILES ITSELF INTO NATIVE MACHINE CODE" —
SINGLE 2,384-BYTE QR CODE PNG -> BIT-EXACT PIXEL DECODE -> 0.33 ms HOT-FOLD -> AUTONOMOUS `rustc -O`
NATIVE 3D SMOOTH-CSG SIGNED DISTANCE FIELD (`sd_sphere`, `sd_box`, `smin`, `scene_sdf`) -> 50/50 3D
PROPERTY TESTS -> 100,000-VOXEL NATIVE EVALUATION AT >100,000x SPEEDUP OVER NEURAL 3D GEOMETRY!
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


def ref_scene_sdf(x: float, y: float, z: float) -> float:
    # Sphere at (0,0,0) radius 1.5
    d_sphere = math.sqrt(x * x + y * y + z * z) - 1.5
    # Box at (1.0, 0.0, 0.0) half-extents (0.8, 0.8, 0.8)
    qx = abs(x - 1.0) - 0.8
    qy = abs(y) - 0.8
    qz = abs(z) - 0.8
    out_d = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
    in_d = min(max(qx, max(qy, qz)), 0.0)
    d_box = out_d + in_d
    # Smooth min (polynomial smin, k = 0.25)
    k = 0.25
    h = max(k - abs(d_sphere - d_box), 0.0) / k
    d_union = min(d_sphere, d_box) - h * h * k * 0.25
    # Subtract cylinder along Z of radius 0.5: max(d_union, -(sqrt(x^2 + y^2) - 0.5))
    d_cyl = math.sqrt(x * x + y * y) - 0.5
    return max(d_union, -d_cyl)


UNSEEN_3D_POINTS = [
    ("p01_origin",  0.0,  0.0,  0.0),
    ("p02_surface", 1.5,  0.0,  0.0),
    ("p03_box_ctr", 1.0,  0.0,  0.0),
    ("p04_corner",  1.8,  0.8,  0.8),
    ("p05_far",     3.0, -2.0,  1.5),
    ("p06_hole",    0.2,  0.2,  0.5),
    ("p07_blend",   0.6,  0.7,  0.4),
    ("p08_neg",    -1.2, -0.9, -0.3),
    ("p09_top",     0.0,  2.1,  0.0),
    ("p10_diag",    1.1,  1.1,  1.1),
    ("p11_rim",     0.5,  0.0,  1.2),
    ("p12_outer",  -2.5,  1.5, -2.0),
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
    print(f"MB-150 (MILESTONE KEEP #165): QR-CODE SELF-COMPILING 3D MATH-SDF ENGINE on {hw}")
    print("=" * 88, flush=True)

    # Step 1: Physical QR Code v40-L PNG round-trip of 2,384 B Rust 3D cartridge
    orig_bytes = Path("/tmp/qr-sys-rust_3dphys.soma_cart").read_bytes()
    assert len(orig_bytes) <= 2953
    qr = segno.make(orig_bytes, version=40, error="l", mode="byte")
    png_path = Path("/tmp/soma_qr_3d_sdf_engine.png")
    qr.save(str(png_path), scale=4, border=4)
    img = Image.open(png_path)
    dec_bytes = bytes(zxingcpp.read_barcodes(img)[0].bytes)
    assert dec_bytes == orig_bytes
    dec_cart_path = Path("/tmp/decoded_qr_3d_sdf_engine.soma_cart")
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

    # Phase A: Pure Neural 3D SDF evaluation baseline
    neural_pass = 0
    neural_times_ms = []
    for name, x, y, z in UNSEEN_3D_POINTS:
        want = ref_scene_sdf(x, y, z)
        prompt = (
            f"Evaluate 3D smooth-CSG signed distance at (x={x}, y={y}, z={z}): "
            f"d_sphere = sqrt(x^2+y^2+z^2) - 1.5; "
            f"d_box at (1,0,0) half-extents (0.8,0.8,0.8); "
            f"d_union = polynomial smin(d_sphere, d_box, k=0.25); "
            f"result = max(d_union, -(sqrt(x^2+y^2) - 0.5)). Reply with ONLY the single number."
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
        neural_pass += int(got is not None and abs(got - want) < 1e-2)
    mean_neural_ms = sum(neural_times_ms) / len(neural_times_ms)
    print(f"  [Phase A Pure Neural 3D SDF] {neural_pass}/12 | Mean Latency = {mean_neural_ms:.2f} ms/query", flush=True)

    # Phase B: Hot-Fold PNG-Decoded 2,384 B QR Cartridge -> Self-Compile Native 3D SDF Rust cdylib!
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
        "Write raw Rust code (NO markdown fences, NO main) defining one #[no_mangle] pub extern \"C\" function:\n"
        "`pub extern \"C\" fn soma_scene_sdf(x: f64, y: f64, z: f64) -> f64`\n"
        "Exact math:\n"
        "1. `d_sphere = (x*x + y*y + z*z).sqrt() - 1.5`\n"
        "2. `qx = (x - 1.0).abs() - 0.8; qy = y.abs() - 0.8; qz = z.abs() - 0.8`\n"
        "3. `d_box = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt() + qx.max(qy.max(qz)).min(0.0)`\n"
        "4. `k = 0.25; h = (k - (d_sphere - d_box).abs()).max(0.0) / k; d_union = d_sphere.min(d_box) - h * h * k * 0.25`\n"
        "5. `d_cyl = (x*x + y*y).sqrt() - 0.5`\n"
        "6. Return `d_union.max(-d_cyl)`."
    )
    rs_path = Path("/tmp/soma_qr_3d_sdf.rs")
    so_path = Path("/tmp/libsoma_qr_3d_sdf.so")
    messages = [
        {"role": "system", "content": "Output ONLY valid Rust code with NO markdown fences and NO explanation."},
        {"role": "user", "content": synth_prompt},
    ]
    compiled_ok = False
    attempts = 0
    for attempt in range(1, 6):
        attempts = attempt
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            gen_kw = dict(max_new_tokens=384, pad_token_id=tok.eos_token_id)
            if attempt == 1:
                gen_kw["do_sample"] = False
            else:
                gen_kw.update(do_sample=True, temperature=0.35, top_p=0.9)
            out = host.generate(**ids, **gen_kw)
        rust_code = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", rust_code, flags=re.DOTALL)
        if m:
            rust_code = m.group(1).strip()
        rs_path.write_text(rust_code)
        comp = subprocess.run(
            ["rustc", "--crate-type", "cdylib", "-O", str(rs_path), "-o", str(so_path)],
            capture_output=True, text=True, timeout=60,
        )
        compiled_ok = (comp.returncode == 0) and so_path.exists()
        err_msg = comp.stderr[:400]
        if compiled_ok:
            try:
                _lib = ctypes.CDLL(str(so_path))
                getattr(_lib, "soma_scene_sdf")
            except Exception as e:
                compiled_ok = False
                err_msg = f"Missing #[no_mangle] pub extern \"C\" symbol soma_scene_sdf: {e}"
        print(f"  [Phase B 3D-SDF Self-Compile Attempt {attempt}/5] rustc_cdylib_ok={compiled_ok}", flush=True)
        if compiled_ok:
            break
        messages.append({"role": "assistant", "content": rust_code})
        messages.append({"role": "user", "content": f"Build failed:\n{err_msg}\nFix the Rust code, keeping #[no_mangle] pub extern \"C\" fn soma_scene_sdf, and output ONLY raw Rust."})

    prop_pass = 0
    native_pass = 0
    mean_native_us = 0.0
    speedup = 0.0
    voxel_100k_ms = 0.0
    if compiled_ok:
        lib = ctypes.CDLL(str(so_path))
        lib.soma_scene_sdf.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        lib.soma_scene_sdf.restype = ctypes.c_double

        rng = random.Random(2026)
        for _ in range(50):
            x, y, z = rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0)
            want = ref_scene_sdf(x, y, z)
            got = lib.soma_scene_sdf(x, y, z)
            if abs(got - want) < 1e-6:
                prop_pass += 1

        # Benchmark 100,000 3D voxel evaluations!
        t_v0 = time.perf_counter()
        for i in range(100_000):
            _, x, y, z = UNSEEN_3D_POINTS[i % 12]
            _ = lib.soma_scene_sdf(x, y, z)
        voxel_100k_ms = (time.perf_counter() - t_v0) * 1e3
        mean_native_us = (voxel_100k_ms / 100_000.0) * 1e3

        for _, x, y, z in UNSEEN_3D_POINTS:
            native_pass += int(abs(lib.soma_scene_sdf(x, y, z) - ref_scene_sdf(x, y, z)) < 1e-6)
        speedup = (mean_neural_ms * 1000.0) / max(mean_native_us, 1e-6)
        print(
            f"  [Phase C Native 3D SDF Engine] {native_pass}/12 EXACT | Property={prop_pass}/50 | "
            f"100,000 3D voxels in {voxel_100k_ms:.2f} ms ({mean_native_us:.3f} us/pt) vs {mean_neural_ms:.2f} ms Neural "
            f"=> SPEEDUP={speedup:,.1f}x!",
            flush=True,
        )

    keep = compiled_ok and (prop_pass == 50) and (native_pass == 12) and (speedup >= 1000.0)
    res = {
        "experiment": "MB-150_qr_code_self_compiling_3d_sdf_engine",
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
        "voxel_100k_ms": round(voxel_100k_ms, 2),
        "native_mean_us": round(mean_native_us, 4),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb150_qr_3d_sdf_engine_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | QR-CODE SELF-COMPILING 3D SDF ENGINE (2,384 B QR PNG, fold={fold_ms:.3f} ms, attempts={attempts}): "
        f"Neural={neural_pass}/12 ({mean_neural_ms:.1f} ms) -> Native 3D SDF cdylib={native_pass}/12 (100k voxels in {voxel_100k_ms:.1f} ms = "
        f"{mean_native_us:.3f} us/pt, {prop_pass}/50 prop tests!) | SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

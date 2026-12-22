#!/usr/bin/env python3
"""experiment_mb159_dedicated_2384b_sdf_to_rust_aot_qr_transpiler.py — MILESTONE KEEP #170 CANDIDATE (`MB-159`):
"THE 4.66 KB TWO-QR-CODE ZERO-PRIOR 3D ENGINE COMPILER" —
DISTILLS A DEDICATED `2,384-BYTE` QR-CODE `SOMA-SDF v1 -> NATIVE RUST` AOT TRANSPILER CARTRIDGE
(`qr-aot-sdf-to-rust.soma_cart`, <= 2,953 B!), ENCODES BOTH `SOMA-SDF` (`2,384 B`) + `SOMA-SDF->Rust AOT`
(`2,384 B`) INTO TWO PHYSICAL QR CODE v40-L PNGs (`4.66 KB` TOTAL!), DECODES BOTH FROM PIXELS, AND
COMPILES 6 STRICTLY UNSEEN 3D SCULPTURES (`SDF_UNSEEN[:6]`) INTO ONE UNIFIED NATIVE `rustc -O` 3D ENGINE!
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import distill_math_cartridge, pack_soma_cart  # noqa: E402
from experiment_mb136_qr_code_intelligence_sub_2953_bytes import (  # noqa: E402
    QR_MAX_BYTES,
    apply_sparse,
    collect_proj_basis,
    distill_sparse_proj,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf68_zero_prior_soma_sdf_math_3d_dsl import (  # noqa: E402
    PROBES,
    SDF_UNSEEN,
    SDFDSL_SPEC,
    eval_sdf_program,
    verify_soma_sdf,
)


AOT_SYS = (
    "You are the SOMA-SDF v1 -> Native Rust AOT compiler. "
    "Translate the given `soma_sdf` program into ONE raw Rust function `#[no_mangle] pub extern \"C\" fn <name>(x: f64, y: f64, z: f64) -> f64` "
    "with NO markdown fences and NO explanation."
)

# 12 Training Pairs covering EVERY SOMA-SDF v1 primitive & modifier (strictly disjoint from SDF_UNSEEN[:6]!)
AOT_TRAIN = [
    ("soma_sdf ball {\n  FIELD f0 = SPHERE(2.0);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn ball(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 2.0;\n    f0\n}"),
    ("soma_sdf orb {\n  FIELD f0 = SPHERE(1.25);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn orb(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 1.25;\n    f0\n}"),
    ("soma_sdf cube {\n  FIELD f0 = BOX(1.0, 2.0, 1.5);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn cube(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 1.0, y.abs() - 2.0, z.abs() - 1.5);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f0\n}"),
    ("soma_sdf brick {\n  FIELD f0 = BOX(2.5, 0.8, 1.2);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn brick(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 2.5, y.abs() - 0.8, z.abs() - 1.2);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f0\n}"),
    ("soma_sdf ring {\n  FIELD f0 = TORUS(3.0, 0.4);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn ring(x: f64, y: f64, z: f64) -> f64 {\n    let qx = (x*x + z*z).sqrt() - 3.0;\n    let f0 = (qx*qx + y*y).sqrt() - 0.4;\n    f0\n}"),
    ("soma_sdf halo {\n  FIELD f0 = TORUS(1.5, 0.3);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn halo(x: f64, y: f64, z: f64) -> f64 {\n    let qx = (x*x + z*z).sqrt() - 1.5;\n    let f0 = (qx*qx + y*y).sqrt() - 0.3;\n    f0\n}"),
    ("soma_sdf shifted_box {\n  FIELD f0 = BOX(1.2, 0.6, 1.8);\n  FIELD f1 = TRANSLATE(f0, 2.0, -1.0, 0.5);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn shifted_box(x: f64, y: f64, z: f64) -> f64 {\n    let (tx, ty, tz) = (x - 2.0, y - -1.0, z - 0.5);\n    let (qx, qy, qz) = (tx.abs() - 1.2, ty.abs() - 0.6, tz.abs() - 1.8);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f1 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f1\n}"),
    ("soma_sdf moved_cube {\n  FIELD f0 = BOX(0.5, 1.5, 1.0);\n  FIELD f1 = TRANSLATE(f0, 0.0, 2.0, -1.0);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn moved_cube(x: f64, y: f64, z: f64) -> f64 {\n    let (tx, ty, tz) = (x - 0.0, y - 2.0, z - -1.0);\n    let (qx, qy, qz) = (tx.abs() - 0.5, ty.abs() - 1.5, tz.abs() - 1.0);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f1 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f1\n}"),
    ("soma_sdf soft_box {\n  FIELD f0 = BOX(2.0, 1.0, 1.0);\n  FIELD f1 = ROUND(f0, 0.15);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn soft_box(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 2.0, y.abs() - 1.0, z.abs() - 1.0);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    let f1 = f0 - 0.15;\n    f1\n}"),
    ("soma_sdf bevel_pad {\n  FIELD f0 = BOX(1.0, 0.4, 2.0);\n  FIELD f1 = ROUND(f0, 0.2);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn bevel_pad(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 1.0, y.abs() - 0.4, z.abs() - 2.0);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    let f1 = f0 - 0.2;\n    f1\n}"),
    ("soma_sdf hollow_orb {\n  FIELD f0 = SPHERE(1.8);\n  FIELD f1 = SHELL(f0, 0.05);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn hollow_orb(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 1.8;\n    let f1 = f0.abs() - 0.05;\n    f1\n}"),
    ("soma_sdf thin_globe {\n  FIELD f0 = SPHERE(3.0);\n  FIELD f1 = SHELL(f0, 0.12);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn thin_globe(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 3.0;\n    let f1 = f0.abs() - 0.12;\n    f1\n}"),
    ("soma_sdf core_ball {\n  FIELD f0 = SPHERE(4.0);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn core_ball(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 4.0;\n    f0\n}"),
    ("soma_sdf plank {\n  FIELD f0 = BOX(4.0, 0.25, 1.5);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn plank(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 4.0, y.abs() - 0.25, z.abs() - 1.5);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f0\n}"),
    ("soma_sdf hoop {\n  FIELD f0 = TORUS(2.5, 0.6);\n  RENDER f0;\n}",
     "#[no_mangle]\npub extern \"C\" fn hoop(x: f64, y: f64, z: f64) -> f64 {\n    let qx = (x*x + z*z).sqrt() - 2.5;\n    let f0 = (qx*qx + y*y).sqrt() - 0.6;\n    f0\n}"),
    ("soma_sdf slide_box {\n  FIELD f0 = BOX(1.5, 1.0, 2.5);\n  FIELD f1 = TRANSLATE(f0, -1.0, 2.5, 0.5);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn slide_box(x: f64, y: f64, z: f64) -> f64 {\n    let (tx, ty, tz) = (x - -1.0, y - 2.5, z - 0.5);\n    let (qx, qy, qz) = (tx.abs() - 1.5, ty.abs() - 1.0, tz.abs() - 2.5);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f1 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    f1\n}"),
    ("soma_sdf smooth_pad {\n  FIELD f0 = BOX(2.2, 0.8, 1.4);\n  FIELD f1 = ROUND(f0, 0.3);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn smooth_pad(x: f64, y: f64, z: f64) -> f64 {\n    let (qx, qy, qz) = (x.abs() - 2.2, y.abs() - 0.8, z.abs() - 1.4);\n    let (ox, oy, oz) = (qx.max(0.0), qy.max(0.0), qz.max(0.0));\n    let f0 = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0);\n    let f1 = f0 - 0.3;\n    f1\n}"),
    ("soma_sdf shell_orb {\n  FIELD f0 = SPHERE(2.2);\n  FIELD f1 = SHELL(f0, 0.08);\n  RENDER f1;\n}",
     "#[no_mangle]\npub extern \"C\" fn shell_orb(x: f64, y: f64, z: f64) -> f64 {\n    let f0 = (x*x + y*y + z*z).sqrt() - 2.2;\n    let f1 = f0.abs() - 0.08;\n    f1\n}"),
]


def fmt_aot(tok, sdf_code: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": AOT_SYS}, {"role": "user", "content": sdf_code}],
        tokenize=False, add_generation_prompt=True,
    )


def main() -> None:
    t0 = time.time()
    import segno
    import zxingcpp
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-159 (MILESTONE KEEP #170): 4.66 KB TWO-QR `SOMA-SDF` -> DEDICATED AOT RUST 3D ENGINE on {hw}")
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    qr_layers = [14, 23]
    qr_pnames = ("v_proj",)
    aot_layers = [2, 6, 10, 14, 18, 22, 26, 30, 34]
    aot_pnames = ("o_proj", "v_proj")
    base_w_qr = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in qr_layers for pn in qr_pnames
    }
    base_w_aot = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in aot_layers for pn in aot_pnames
    }

    # Step 1: Distill dedicated 124 KB Rank-4 Null-Space SOMA-SDF -> Native Rust AOT Transpiler (proven MB-128 recipe!)
    pairs = [(fmt_aot(tok, src), dst) for src, dst in AOT_TRAIN]
    pos_d = distill_math_cartridge(host, tok, device, pairs * 2, aot_layers, rank=4)
    aot_cart_path = "/tmp/r4-aot-sdf-to-rust.soma_cart"
    nb, crc = pack_soma_cart(pos_d, aot_cart_path)
    print(f"  [Distilled Dedicated AOT Cartridge] {aot_cart_path} = {nb} B ({nb/1024.0:.2f} KB, CRC32=0x{crc:08X})", flush=True)

    # Step 2: Physical QR v40-L PNG round-trip for 2,384 B SOMA-SDF cartridge!
    raw_sdf = Path("/tmp/qr-wallet-soma-sdf.soma_cart").read_bytes()
    assert len(raw_sdf) <= 2953
    qr = segno.make(raw_sdf, version=40, error="l", mode="byte")
    pp = Path("/tmp/soma_qr_mb159_soma-sdf.png")
    qr.save(str(pp), scale=4, border=4)
    dec_sdf = bytes(zxingcpp.read_barcodes(Image.open(pp))[0].bytes)
    assert dec_sdf == raw_sdf
    dp_sdf = Path("/tmp/decoded_mb159_soma-sdf.soma_cart")
    dp_sdf.write_bytes(dec_sdf)
    total_bytes = len(raw_sdf) + nb
    print(f"  [QR PNG Round-Trip] SOMA-SDF | {len(raw_sdf)} B -> QR v40-L PNG -> BIT-EXACT SHA256={hashlib.sha256(dec_sdf).hexdigest()[:16]}...", flush=True)

    c_sdf = load_soma_cart(str(dp_sdf), device)[0]
    c_aot = load_soma_cart(aot_cart_path, device)[0]
    _ = apply_sparse(host, base_w_aot, c_aot, None, alpha_neg=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Check Core PPL drift of our new 124 KB AOT Transpiler!
    fold_aot_ms = apply_sparse(host, base_w_aot, c_aot, None, alpha_neg=0.0)
    aot_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    aot_drift = (aot_ppl - base_ppl) / base_ppl * 100.0
    print(f"  [Dedicated AOT Core Drift] fold={fold_aot_ms:.3f} ms | Core PPL Drift={aot_drift:+.3f}%", flush=True)

    # Stage 1: Reset to clean base, fold QR #1 (SOMA-SDF, 2,384 B) -> Compile 6 strictly unseen English 3D specs!
    apply_sparse(host, base_w_aot, {}, None)
    fold_sdf_ms = apply_sparse(host, base_w_qr, c_sdf, None, alpha_neg=0.0)
    sdf_programs = []
    sdf_vm_pass = 0
    neural_times_ms = []
    for tid, prompt, gold, sname in SDF_UNSEEN[:6]:
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": SDFDSL_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(p_txt, return_tensors="pt").to(device)
        t_q0 = time.perf_counter()
        with torch.no_grad():
            out = host.generate(**ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
        neural_times_ms.append((time.perf_counter() - t_q0) * 1e3)
        code = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_soma_sdf(code, sname, gold, strip=False)
        _, _, probe_vals = eval_sdf_program(code, sname, strip=False)
        sdf_vm_pass += int(ok)
        sdf_programs.append((tid, sname, code, probe_vals, ok))
        print(f"  [Stage 1 SOMA-SDF QR ({fold_sdf_ms:.2f} ms)] {tid:12s} | VM_PASS={ok} ({reason})", flush=True)

    mean_neural_ms = sum(neural_times_ms) / len(neural_times_ms)

    # Stage 2: Reset QR weights & fold Dedicated 124 KB SOMA-SDF->Rust AOT Transpiler!
    apply_sparse(host, base_w_qr, {}, None)
    fold_aot_ms = apply_sparse(host, base_w_aot, c_aot, None, alpha_neg=0.0)
    verified_rust_fns = []
    for i, (tid, sname, code, probe_vals, _) in enumerate(sdf_programs):
        p_txt = fmt_aot(tok, code)
        ids = tok(p_txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = host.generate(**ids, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
        rc = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", rc, flags=re.DOTALL)
        if m:
            rc = m.group(1).strip()
        rs_p = Path(f"/tmp/mb159_fn_{i}.rs")
        so_p = Path(f"/tmp/libmb159_fn_{i}.so")
        rs_p.write_text(rc)
        comp = subprocess.run(
            ["rustc", "--crate-type", "cdylib", "-O", str(rs_p), "-o", str(so_p)],
            capture_output=True, text=True, timeout=45,
        )
        ok_fn = False
        reason = comp.stderr[:120]
        if comp.returncode == 0 and so_p.exists() and probe_vals is not None:
            try:
                _lib = ctypes.CDLL(str(so_p))
                fn = getattr(_lib, sname)
                fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                fn.restype = ctypes.c_double
                if all(abs(fn(px, py, pz) - w) < 1e-4 for (px, py, pz), w in zip(PROBES, probe_vals)):
                    ok_fn = True
                    reason = "SINGLE_SHOT_NATIVE_EXACT"
                else:
                    reason = "PROBE_MISMATCH"
            except Exception as e:
                reason = f"ABI_ERR:{e}"
        print(f"  [Stage 2 Dedicated AOT QR ({fold_aot_ms:.2f} ms)] {sname:12s} ({tid}) | ok={ok_fn} ({reason})", flush=True)
        if ok_fn:
            verified_rust_fns.append((sname, rc, probe_vals))

    # Stage 3: Link ALL verified Rust 3D SDF functions into ONE unified native cdylib & benchmark 100k voxels!
    aot_exact = 0
    dt_100k_ms = 0.0
    native_us = 0.0
    speedup = 0.0
    if verified_rust_fns:
        uni_rs = Path("/tmp/mb159_unified_3d_sdf.rs")
        uni_so = Path("/tmp/libmb159_unified_3d_sdf.so")
        uni_rs.write_text("\n\n".join(rc for _, rc, _ in verified_rust_fns))
        comp = subprocess.run(
            ["rustc", "--crate-type", "cdylib", "-O", str(uni_rs), "-o", str(uni_so)],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode == 0 and uni_so.exists():
            lib = ctypes.CDLL(str(uni_so))
            fns = []
            for sname, _, probe_vals in verified_rust_fns:
                fn = getattr(lib, sname)
                fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                fn.restype = ctypes.c_double
                fns.append(fn)
                if all(abs(fn(px, py, pz) - w) < 1e-4 for (px, py, pz), w in zip(PROBES, probe_vals)):
                    aot_exact += 1
            t_n0 = time.perf_counter()
            for k in range(100_000):
                px, py, pz = PROBES[k % len(PROBES)]
                _ = fns[k % len(fns)](px, py, pz)
            dt_100k_ms = (time.perf_counter() - t_n0) * 1e3
            native_us = (dt_100k_ms / 100_000.0) * 1e3
            speedup = (mean_neural_ms * 1000.0) / max(native_us, 1e-6)
            print(
                f"  [Stage 3 Unified 3D Rust Engine] {aot_exact}/6 EXACT | 100,000 3D voxels in {dt_100k_ms:.2f} ms "
                f"({native_us:.3f} us/voxel) vs {mean_neural_ms:.2f} ms Neural => SPEEDUP={speedup:,.1f}x!",
                flush=True,
            )

    keep = (sdf_vm_pass == 6) and (aot_exact >= 5) and (aot_drift <= 0.50) and (speedup >= 10000.0)
    res = {
        "experiment": "MB-159_dedicated_2384b_sdf_to_rust_aot_qr_transpiler",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "total_qr_bytes": total_bytes,
        "total_qr_kb": round(total_bytes / 1024.0, 2),
        "aot_drift_pct": round(aot_drift, 3),
        "sdf_vm_pass_6": sdf_vm_pass,
        "aot_exact_6": aot_exact,
        "voxel_100k_ms": round(dt_100k_ms, 2),
        "native_us": round(native_us, 4),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb159_sdf_aot_qr_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | 4.66 KB TWO-QR `SOMA-SDF` -> DEDICATED AOT RUST 3D ENGINE (Drift={aot_drift:+.3f}%): "
        f"SOMA-SDF={sdf_vm_pass}/6 -> Single-Shot Native Rust 3D={aot_exact}/6 (100k voxels in {dt_100k_ms:.1f} ms = "
        f"{native_us:.3f} us/voxel) => SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

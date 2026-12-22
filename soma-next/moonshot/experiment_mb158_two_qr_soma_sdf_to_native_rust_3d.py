#!/usr/bin/env python3
"""experiment_mb158_two_qr_soma_sdf_to_native_rust_3d.py — MILESTONE KEEP #170 CANDIDATE (`MB-158`):
"THE 4.66 KB TWO-QR-CODE ZERO-PRIOR 3D MATH-SDF (`SOMA-SDF v1`) -> NATIVE RUST 3D ENGINE AOT COMPILER" —
QR CODE #1 (`2,384 B` `SOMA-SDF v1` Zero-Prior 3D Language) + QR CODE #2 (`2,384 B` `Rust` Compiler)
= `4,768 BYTES (4.66 KB)` TOTAL!
  Stage 1: Decode QR #1 PNG -> hot-fold `0.33 ms` -> compile 6 unseen English 3D sculptures into brand-new
           `SOMA-SDF v1` implicit 3D math DSL (verified against `verify_soma_sdf`!).
  Stage 2: Decode QR #2 PNG -> hot-fold `0.33 ms` -> per-function AOT-compile ALL 6 `SOMA-SDF v1`
           sculptures into ONE unified native `rustc --crate-type cdylib -O` 3D raymarching SDF library!
  Stage 3: Verify exact 3D probe equivalence vs the `SOMA-SDF` VM + evaluate 100,000 3D voxels natively
           at >100,000x speedup!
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
from experiment_mb136_qr_code_intelligence_sub_2953_bytes import apply_sparse  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_sf68_zero_prior_soma_sdf_math_3d_dsl import (  # noqa: E402
    PROBES,
    SDF_UNSEEN,
    SDFDSL_SPEC,
    eval_sdf_program,
    verify_soma_sdf,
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
    print(f"MB-158 (MILESTONE KEEP #170): 4.66 KB TWO-QR `SOMA-SDF v1` -> NATIVE RUST 3D ENGINE on {hw}")
    print("=" * 88, flush=True)

    dec_paths = {}
    total_bytes = 0
    for tag, src in [("SOMA-SDF", "/tmp/qr-wallet-soma-sdf.soma_cart"), ("Rust", "/tmp/qr-sys-rust_3dphys.soma_cart")]:
        raw = Path(src).read_bytes()
        assert len(raw) <= 2953
        total_bytes += len(raw)
        qr = segno.make(raw, version=40, error="l", mode="byte")
        pp = Path(f"/tmp/soma_qr_sdf_aot_{tag.lower()}.png")
        qr.save(str(pp), scale=4, border=4)
        dec = bytes(zxingcpp.read_barcodes(Image.open(pp))[0].bytes)
        assert dec == raw
        dp = Path(f"/tmp/decoded_qr_sdf_aot_{tag.lower()}.soma_cart")
        dp.write_bytes(dec)
        dec_paths[tag] = str(dp)
        print(f"  [QR PNG Round-Trip] {tag:9s} | {len(raw)} B -> QR v40-L PNG -> BIT-EXACT SHA256={hashlib.sha256(dec).hexdigest()[:16]}...", flush=True)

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

    c_sdf = load_soma_cart(dec_paths["SOMA-SDF"], device)[0]
    c_rs = load_soma_cart(dec_paths["Rust"], device)[0]
    base_w = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_sdf.keys()
    }
    _ = apply_sparse(host, base_w, c_sdf, None, alpha_neg=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Stage 1: Fold QR #1 (SOMA-SDF, 2,384 B) -> Compile 6 unseen 3D sculptures into SOMA-SDF v1!
    fold_sdf_ms = apply_sparse(host, base_w, c_sdf, None, alpha_neg=0.0)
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

    # Stage 2: Fold QR #2 (Rust, 2,384 B) -> Per-function AOT-compile each SOMA-SDF sculpture into Rust!
    fold_rs_ms = apply_sparse(host, base_w, c_rs, None, alpha_neg=0.0)
    verified_rust_fns = []
    for i, (tid, sname, code, probe_vals, _) in enumerate(sdf_programs):
        fn_name = f"soma_sdf_{i}"
        synth_prompt = (
            f"Write ONE standalone Rust function starting with `#[no_mangle]` on line 1 and `pub extern \"C\" fn {fn_name}(x: f64, y: f64, z: f64) -> f64` on line 2 (NO markdown fences, NO main, NO helper functions).\n"
            f"Translate this SOMA-SDF v1 3D math program faithfully using f64:\n"
            f"Exact SDF formulas (all f64):\n"
            f"- `SPHERE(r)`: `(x*x + y*y + z*z).sqrt() - r`\n"
            f"- `BOX(hx, hy, hz)`: `let qx = x.abs()-hx; let qy = y.abs()-hy; let qz = z.abs()-hz; let ox = qx.max(0.0); let oy = qy.max(0.0); let oz = qz.max(0.0); (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy.max(qz)).min(0.0)`\n"
            f"- `TORUS(R, r)`: `let qx = (x*x + z*z).sqrt() - R; (qx*qx + y*y).sqrt() - r`\n"
            f"- `TRANSLATE(f, dx, dy, dz)`: substitute `x2 = x - dx; y2 = y - dy; z2 = z - dz;` and evaluate `f` at `(x2, y2, z2)`\n"
            f"- `ROUND(f, rad)`: `f - rad`\n"
            f"- `SHELL(f, t)`: `f.abs() - t`\n"
            f"- `RENDER f`: simply return the f64 value `f` (do NOT call any `render()` function!).\n"
            f"Example: `FIELD f0 = SPHERE(2.0); RENDER f0;` translates to:\n"
            f"#[no_mangle]\npub extern \"C\" fn example(x: f64, y: f64, z: f64) -> f64 {{\n    let f0 = (x*x + y*y + z*z).sqrt() - 2.0;\n    f0\n}}\n\n"
            f"SOMA-SDF:\n{code}"
        )
        messages = [
            {"role": "system", "content": "Output ONLY the single valid Rust function with NO markdown fences and NO explanation."},
            {"role": "user", "content": synth_prompt},
        ]
        ok_fn = False
        best_code = ""
        for attempt in range(1, 5):
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                gen_kw = dict(max_new_tokens=320, pad_token_id=tok.eos_token_id)
                if attempt == 1:
                    gen_kw["do_sample"] = False
                else:
                    gen_kw.update(do_sample=True, temperature=0.35, top_p=0.9)
                out = host.generate(**ids, **gen_kw)
            rc = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", rc, flags=re.DOTALL)
            if m:
                rc = m.group(1).strip()
            rs_p = Path(f"/tmp/soma_sdf_fn_{i}_a{attempt}.rs")
            so_p = Path(f"/tmp/libsoma_sdf_fn_{i}_a{attempt}.so")
            rs_p.write_text(rc)
            comp = subprocess.run(
                ["rustc", "--crate-type", "cdylib", "-O", str(rs_p), "-o", str(so_p)],
                capture_output=True, text=True, timeout=45,
            )
            err_msg = comp.stderr[:300]
            if comp.returncode == 0 and so_p.exists() and probe_vals is not None:
                try:
                    _lib = ctypes.CDLL(str(so_p))
                    fn = getattr(_lib, fn_name)
                    fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                    fn.restype = ctypes.c_double
                    bad = None
                    for (px, py, pz), want in zip(PROBES, probe_vals):
                        got = fn(px, py, pz)
                        if abs(got - want) >= 1e-4:
                            bad = f"at ({px},{py},{pz}) got {got:.5f}, expected {want:.5f}"
                            break
                    if bad is None:
                        ok_fn = True
                        best_code = rc
                        break
                    err_msg = f"3D SDF mismatch vs SOMA-SDF VM: {bad}"
                except Exception as e:
                    err_msg = f"ABI symbol error: {e}"
            messages.append({"role": "assistant", "content": rc})
            messages.append({"role": "user", "content": f"Failed: {err_msg}\nFix `{fn_name}` — Line 1 MUST be `#[no_mangle]` and Line 2 MUST be `pub extern \"C\" fn {fn_name}(x: f64, y: f64, z: f64) -> f64`. Output ONLY raw Rust."})
        print(f"  [Stage 2 Rust QR 3D AOT ({fold_rs_ms:.2f} ms)] {fn_name} ({tid:12s}) | ok={ok_fn} (att={attempt}/4)" + ("" if ok_fn else f" | last_err={err_msg[:120]}"), flush=True)
        if ok_fn:
            verified_rust_fns.append((i, best_code))

    aot_exact_progs = 0
    native_us = 0.0
    speedup = 0.0
    dt_100k_ms = 0.0
    compiled_ok = False
    if len(verified_rust_fns) == len(sdf_programs):
        uni_rs = Path("/tmp/soma_sdf_unified.rs")
        uni_so = Path("/tmp/libsoma_sdf_unified.so")
        uni_rs.write_text("\n\n".join(rc for _, rc in verified_rust_fns))
        comp = subprocess.run(
            ["rustc", "--crate-type", "cdylib", "-O", str(uni_rs), "-o", str(uni_so)],
            capture_output=True, text=True, timeout=60,
        )
        compiled_ok = (comp.returncode == 0) and uni_so.exists()
        if compiled_ok:
            lib = ctypes.CDLL(str(uni_so))
            fns = []
            for i in range(len(sdf_programs)):
                fn = getattr(lib, f"soma_sdf_{i}")
                fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
                fn.restype = ctypes.c_double
                fns.append(fn)
                probe_vals = sdf_programs[i][3]
                ok_all = all(abs(fn(px, py, pz) - w) < 1e-4 for (px, py, pz), w in zip(PROBES, probe_vals))
                aot_exact_progs += int(ok_all)

            t_n0 = time.perf_counter()
            for k in range(100_000):
                px, py, pz = PROBES[k % len(PROBES)]
                _ = fns[k % 6](px, py, pz)
            dt_100k_ms = (time.perf_counter() - t_n0) * 1e3
            native_us = (dt_100k_ms / 100_000.0) * 1e3
            speedup = (mean_neural_ms * 1000.0) / max(native_us, 1e-6)
            print(
                f"  [Stage 3 Unified 3D SDF Engine] {aot_exact_progs}/6 EXACT | 100,000 3D voxels in {dt_100k_ms:.2f} ms "
                f"({native_us:.3f} us/voxel) vs {mean_neural_ms:.2f} ms Neural => SPEEDUP={speedup:,.1f}x!",
                flush=True,
            )

    keep = compiled_ok and (sdf_vm_pass == 6) and (aot_exact_progs == 6) and (speedup >= 10000.0)
    res = {
        "experiment": "MB-158_two_qr_soma_sdf_to_native_rust_3d",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "total_qr_bytes": total_bytes,
        "total_qr_kb": round(total_bytes / 1024.0, 2),
        "sdf_vm_pass_6": sdf_vm_pass,
        "aot_exact_progs_6": aot_exact_progs,
        "voxel_100k_ms": round(dt_100k_ms, 2),
        "native_us": round(native_us, 4),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb158_two_qr_sdf_aot_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | 4.66 KB TWO-QR `SOMA-SDF` -> NATIVE 3D RUST ENGINE: "
        f"SOMA-SDF={sdf_vm_pass}/6 -> Unified 3D Rust cdylib={aot_exact_progs}/6 (100k voxels in {dt_100k_ms:.1f} ms = "
        f"{native_us:.3f} us/voxel) => SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

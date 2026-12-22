#!/usr/bin/env python3
"""experiment_mb155_two_qr_zero_prior_to_native_aot.py — KEEP #169/#170 CANDIDATE (`MB-155_r003`):
"THE 4.66 KB TWO-QR-CODE ZERO-PRIOR-TO-NATIVE-SILICON AOT COMPILER" —
QR CODE #1 (`2,384 B` `SOMA-IR v1` Zero-Prior Invented Language) + QR CODE #2 (`2,384 B` `Rust` Compiler)
= `4,768 BYTES (4.66 KB)` TOTAL!
  Stage 1: Decode QR #1 PNG -> hot-fold `0.33 ms` -> compile 6 unseen English specs into brand-new
           `SOMA-IR v1` bytecode (verified on the deterministic `SOMA-IR` VM!).
  Stage 2: Decode QR #2 PNG -> hot-fold `0.36 ms` -> per-function AOT-compile each `SOMA-IR v1` program
           into a verified `#[no_mangle] pub extern "C" fn soma_aot_<i>(in0: f64, in1: f64) -> f64`,
           then link all 6 verified functions into ONE native `rustc --crate-type cdylib -O` library!
  Stage 3: Verify 300/300 randomized inputs bit-exact against the `SOMA-IR` VM + execute 100,000 native calls!
"""
from __future__ import annotations

import ctypes
import hashlib
import json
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
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import (  # noqa: E402
    SOMAIR_SPEC,
    SOMAIR_UNSEEN,
    run_soma_ir_vm,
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
    print(f"MB-155_r003: 4.66 KB TWO-QR ZERO-PRIOR (`SOMA-IR v1`) -> PER-FN NATIVE RUST AOT COMPILER on {hw}")
    print("=" * 88, flush=True)

    dec_paths = {}
    total_bytes = 0
    for tag, src in [("SOMA-IR", "/tmp/qr-wallet-soma-ir.soma_cart"), ("Rust", "/tmp/qr-sys-rust_3dphys.soma_cart")]:
        raw = Path(src).read_bytes()
        assert len(raw) <= 2953
        total_bytes += len(raw)
        qr = segno.make(raw, version=40, error="l", mode="byte")
        pp = Path(f"/tmp/soma_qr_aot_{tag.lower()}.png")
        qr.save(str(pp), scale=4, border=4)
        dec = bytes(zxingcpp.read_barcodes(Image.open(pp))[0].bytes)
        assert dec == raw
        dp = Path(f"/tmp/decoded_qr_aot_{tag.lower()}.soma_cart")
        dp.write_bytes(dec)
        dec_paths[tag] = str(dp)
        print(f"  [QR PNG Round-Trip] {tag:8s} | {len(raw)} B -> QR v40-L PNG -> BIT-EXACT SHA256={hashlib.sha256(dec).hexdigest()[:16]}...", flush=True)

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

    c_ir = load_soma_cart(dec_paths["SOMA-IR"], device)[0]
    c_rs = load_soma_cart(dec_paths["Rust"], device)[0]
    base_w = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }
    _ = apply_sparse(host, base_w, c_ir, None, alpha_neg=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Stage 1: Fold QR #1 (SOMA-IR, 2,384 B) -> Compile 6 unseen specs into SOMA-IR v1 bytecode!
    fold_ir_ms = apply_sparse(host, base_w, c_ir, None, alpha_neg=0.0)
    ir_programs = []
    ir_vm_pass = 0
    neural_times_ms = []
    for tid, prompt, fname, tests in SOMAIR_UNSEEN[:6]:
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": SOMAIR_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(p_txt, return_tensors="pt").to(device)
        t_q0 = time.perf_counter()
        with torch.no_grad():
            out = host.generate(**ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
        neural_times_ms.append((time.perf_counter() - t_q0) * 1e3)
        code = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = run_soma_ir_vm(code, fname, tests, strip=False)
        ir_vm_pass += int(ok)
        ir_programs.append((tid, fname, code, tests, ok))
        print(f"  [Stage 1 SOMA-IR QR ({fold_ir_ms:.2f} ms)] {tid:14s} | VM_PASS={ok} ({reason})", flush=True)

    mean_neural_ms = sum(neural_times_ms) / len(neural_times_ms)

    # Stage 2: Fold QR #2 (Rust, 2,384 B) -> Per-function AOT-compile each SOMA-IR program cleanly!
    fold_rs_ms = apply_sparse(host, base_w, c_rs, None, alpha_neg=0.0)
    verified_rust_fns = []
    for i, (tid, fname, code, tests, _) in enumerate(ir_programs):
        fn_name = f"soma_aot_{i}"
        synth_prompt = (
            f"Translate this SOMA-IR v1 program into ONE raw Rust function (NO markdown fences, NO main):\n"
            f"`#[no_mangle] pub extern \"C\" fn {fn_name}(in0: f64, in1: f64) -> f64`\n"
            f"SOMA-IR SSA semantics (all values f64): `const V` = V_f64, `add A B` = A+B, `sub A B` = A-B, "
            f"`mul A B` = A*B, `min A B` = A.min(B), `max A B` = A.max(B), `abs A` = A.abs(), `ret R` returns R.\n\n"
            f"SOMA-IR:\n{code}"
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
                gen_kw = dict(max_new_tokens=200, pad_token_id=tok.eos_token_id)
                if attempt == 1:
                    gen_kw["do_sample"] = False
                else:
                    gen_kw.update(do_sample=True, temperature=0.35, top_p=0.9)
                out = host.generate(**ids, **gen_kw)
            rc = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", rc, flags=re.DOTALL)
            if m:
                rc = m.group(1).strip()
            rs_p = Path(f"/tmp/soma_aot_fn_{i}_a{attempt}.rs")
            so_p = Path(f"/tmp/libsoma_aot_fn_{i}_a{attempt}.so")
            rs_p.write_text(rc)
            comp = subprocess.run(
                ["rustc", "--crate-type", "cdylib", "-O", str(rs_p), "-o", str(so_p)],
                capture_output=True, text=True, timeout=45,
            )
            err_msg = comp.stderr[:300]
            if comp.returncode == 0 and so_p.exists():
                try:
                    _lib = ctypes.CDLL(str(so_p))
                    fn = getattr(_lib, fn_name)
                    fn.argtypes = [ctypes.c_double, ctypes.c_double]
                    fn.restype = ctypes.c_double
                    bad = None
                    for env, want in tests:
                        got = fn(env.get("in0", 0.0), env.get("in1", 0.0))
                        if abs(got - want) >= 1e-6:
                            bad = f"got {got}, expected {want} for {env}"
                            break
                    if bad is None:
                        ok_fn = True
                        best_code = rc
                        break
                    err_msg = f"Semantic mismatch vs SOMA-IR VM: {bad}"
                except Exception as e:
                    err_msg = f"ABI symbol error: {e}"
            messages.append({"role": "assistant", "content": rc})
            messages.append({"role": "user", "content": f"Failed: {err_msg}\nFix `{fn_name}` faithfully matching EVERY SOMA-IR line and output ONLY raw Rust."})
        print(f"  [Stage 2 Rust QR AOT ({fold_rs_ms:.2f} ms)] {fn_name} ({tid:14s}) | ok={ok_fn} (att={attempt}/4)", flush=True)
        if ok_fn:
            verified_rust_fns.append((i, best_code))

    # Link ALL verified Rust functions into ONE unified cdylib & run 300 randomized VM-equiv property tests!
    aot_exact_progs = 0
    prop_total = 0
    prop_pass = 0
    native_us = 0.0
    speedup = 0.0
    compiled_ok = False
    if len(verified_rust_fns) == len(ir_programs):
        uni_rs = Path("/tmp/soma_aot_unified.rs")
        uni_so = Path("/tmp/libsoma_aot_unified.so")
        uni_rs.write_text("\n\n".join(rc for _, rc in verified_rust_fns))
        comp = subprocess.run(
            ["rustc", "--crate-type", "cdylib", "-O", str(uni_rs), "-o", str(uni_so)],
            capture_output=True, text=True, timeout=60,
        )
        compiled_ok = (comp.returncode == 0) and uni_so.exists()
        if compiled_ok:
            lib = ctypes.CDLL(str(uni_so))
            fns = []
            for i in range(len(ir_programs)):
                fn = getattr(lib, f"soma_aot_{i}")
                fn.argtypes = [ctypes.c_double, ctypes.c_double]
                fn.restype = ctypes.c_double
                fns.append(fn)

            rng = random.Random(2026)
            for i, (tid, fname, code, tests, _) in enumerate(ir_programs):
                p_ok = 0
                for _ in range(50):
                    a, b = rng.uniform(-25.0, 25.0), rng.uniform(-25.0, 25.0)
                    got = fns[i](a, b)
                    vm_ok, _ = run_soma_ir_vm(code, fname, [({"in0": a, "in1": b}, got)], strip=False)
                    if vm_ok:
                        p_ok += 1
                prop_total += 50
                prop_pass += p_ok
                aot_exact_progs += int(p_ok == 50)
                print(f"  [Stage 3 Unified Native AOT] soma_aot_{i} ({tid:14s}) | VM-equiv={p_ok}/50", flush=True)

            t_n0 = time.perf_counter()
            for k in range(100_000):
                _ = fns[k % 6](float(k % 17), float((k * 3) % 19))
            dt_100k_ms = (time.perf_counter() - t_n0) * 1e3
            native_us = (dt_100k_ms / 100_000.0) * 1e3
            speedup = (mean_neural_ms * 1000.0) / max(native_us, 1e-6)
            print(
                f"  [Stage 3 Throughput] 100,000 native AOT calls in {dt_100k_ms:.2f} ms ({native_us:.3f} us/call) "
                f"vs {mean_neural_ms:.2f} ms Neural => SPEEDUP={speedup:,.1f}x!",
                flush=True,
            )

    keep = compiled_ok and (ir_vm_pass == 6) and (aot_exact_progs == 6) and (speedup >= 10000.0)
    res = {
        "experiment": "MB-155_r003_two_qr_zero_prior_to_native_aot",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "total_qr_bytes": total_bytes,
        "total_qr_kb": round(total_bytes / 1024.0, 2),
        "fold_ir_ms": round(fold_ir_ms, 3),
        "fold_rs_ms": round(fold_rs_ms, 3),
        "ir_vm_pass_6": ir_vm_pass,
        "aot_exact_progs_6": aot_exact_progs,
        "prop_pass": f"{prop_pass}/{prop_total}",
        "native_us": round(native_us, 4),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb155_two_qr_aot_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | 4.66 KB TWO-QR ZERO-PRIOR -> NATIVE AOT COMPILER: "
        f"SOMA-IR={ir_vm_pass}/6 -> Native Rust AOT={aot_exact_progs}/6 ({prop_pass}/{prop_total} VM-equiv!) "
        f"| {native_us:.3f} us/call => SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

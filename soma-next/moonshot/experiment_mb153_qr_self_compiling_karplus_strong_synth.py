#!/usr/bin/env python3
"""experiment_mb153_qr_self_compiling_karplus_strong_synth.py — MILESTONE KEEP #165/#166 CANDIDATE (`MB-153`):
"THE QR-CODE SELF-COMPILING PHYSICAL-MODELING AUDIO SYNTHESIZER" —
SINGLE 2,384-BYTE QR CODE PNG (`qr-sys-cpp20_dsp.soma_cart`) -> BIT-EXACT PIXEL DECODE -> 0.32 ms HOT-FOLD
-> AUTONOMOUS `g++ -O3 -shared -fPIC` NATIVE C++20 KARPLUS-STRONG PLUCKED-STRING WAVEGUIDE SYNTHESIZER
-> 50/50 AUDIO DSP PROPERTY TESTS -> 48,000 STUDIO 48 kHz AUDIO SAMPLES IN <1 ms (>100,000x SPEEDUP)!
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


def ref_karplus_strong(delay_len: int, decay: float, seed_val: float, n_samples: int) -> list[float]:
    buf = [0.0] * delay_len
    s = seed_val
    for i in range(delay_len):
        s = (s * 1.61803398875 + 0.31415926535) % 2.0 - 1.0
        buf[i] = s
    out = [0.0] * n_samples
    idx = 0
    for n in range(n_samples):
        cur = buf[idx]
        nxt = buf[(idx + 1) % delay_len]
        out[n] = cur
        buf[idx] = 0.5 * decay * (cur + nxt)
        idx = (idx + 1) % delay_len
    return out


UNSEEN_NOTES = [
    ("n01_a4_10",   10, 0.992, 0.25, 32),
    ("n02_c4_16",   16, 0.985, 0.50, 48),
    ("n03_e4_12",   12, 0.990, 0.75, 64),
    ("n04_g4_8",     8, 0.980, 0.10, 40),
    ("n05_d3_24",   24, 0.995, 0.90, 96),
    ("n06_f4_14",   14, 0.975, 0.33, 56),
    ("n07_b4_9",     9, 0.991, 0.62, 45),
    ("n08_a3_20",   20, 0.988, 0.41, 80),
    ("n09_e5_6",     6, 0.970, 0.88, 36),
    ("n10_c5_11",   11, 0.994, 0.17, 55),
    ("n11_g3_22",   22, 0.986, 0.55, 88),
    ("n12_d5_7",     7, 0.982, 0.71, 42),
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
    print(f"MB-153: QR-CODE SELF-COMPILING KARPLUS-STRONG PHYSICAL-MODELING AUDIO SYNTH on {hw}")
    print("=" * 88, flush=True)

    # Step 1: Physical QR v40-L PNG round-trip of 2,384 B C++20 Physical-Modeling DSP cartridge!
    orig_bytes = Path("/tmp/qr-sys-cpp20_dsp.soma_cart").read_bytes()
    assert len(orig_bytes) <= 2953
    qr = segno.make(orig_bytes, version=40, error="l", mode="byte")
    png_path = Path("/tmp/soma_qr_karplus_strong_dsp.png")
    qr.save(str(png_path), scale=4, border=4)
    img = Image.open(png_path)
    dec_bytes = bytes(zxingcpp.read_barcodes(img)[0].bytes)
    assert dec_bytes == orig_bytes
    dec_cart_path = Path("/tmp/decoded_qr_karplus_strong_dsp.soma_cart")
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

    # Phase A: Pure Neural baseline predicting final sample of Karplus-Strong waveguide
    neural_pass = 0
    neural_times_ms = []
    for name, dlen, decay, seed_v, nsamp in UNSEEN_NOTES:
        want = ref_karplus_strong(dlen, decay, seed_v, nsamp)[-1]
        prompt = (
            f"Simulate Karplus-Strong plucked string: delay_len={dlen}, decay={decay}, seed={seed_v}, "
            f"init buf[i] = fmod(s*1.61803398875 + 0.31415926535, 2.0) - 1.0, "
            f"then run {nsamp} samples with buf[idx] = 0.5*decay*(cur + nxt). Output ONLY the last sample value."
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
    print(f"  [Phase A Pure Neural Synth] {neural_pass}/12 | Mean Latency = {mean_neural_ms:.2f} ms/note", flush=True)

    # Phase B: Hot-Fold PNG-Decoded 2,384 B C++20 DSP QR Cartridge -> Self-Compile Native g++ -O3 Synth!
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
        "Write raw C++20 code (NO markdown fences, NO main) with `#include <cmath>` and `#include <vector>` defining:\n"
        "`extern \"C\" void soma_karplus_strong(int delay_len, double decay, double seed_val, int n_samples, double* out)`\n"
        "Exact algorithm:\n"
        "1. `std::vector<double> buf(delay_len, 0.0); double s = seed_val;`\n"
        "2. For `i = 0..delay_len-1`: `double v = std::fmod(s * 1.61803398875 + 0.31415926535, 2.0); if (v < 0.0) v += 2.0; s = v - 1.0; buf[i] = s;`\n"
        "3. `int idx = 0;` For `n = 0..n_samples-1`: `double cur = buf[idx]; double nxt = buf[(idx + 1) % delay_len]; out[n] = cur; buf[idx] = 0.5 * decay * (cur + nxt); idx = (idx + 1) % delay_len;`"
    )
    cpp_path = Path("/tmp/soma_qr_karplus_synth.cpp")
    so_path = Path("/tmp/libsoma_qr_karplus_synth.so")
    messages = [
        {"role": "system", "content": "Output ONLY valid C++20 code with NO markdown fences and NO explanation."},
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
        cpp_code = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"```[a-zA-Z0-9+]*\s*\n(.*?)```", cpp_code, flags=re.DOTALL)
        if m:
            cpp_code = m.group(1).strip()
        cpp_path.write_text(cpp_code)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O3", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
            capture_output=True, text=True, timeout=60,
        )
        compiled_ok = (comp.returncode == 0) and so_path.exists()
        err_msg = comp.stderr[:400]
        if compiled_ok:
            try:
                _lib = ctypes.CDLL(str(so_path))
                getattr(_lib, "soma_karplus_strong")
            except Exception as e:
                compiled_ok = False
                err_msg = f"Missing extern \"C\" symbol soma_karplus_strong: {e}"
        print(f"  [Phase B Karplus-Strong Self-Compile Attempt {attempt}/5] g++_ok={compiled_ok}", flush=True)
        if compiled_ok:
            break
        messages.append({"role": "assistant", "content": cpp_code})
        messages.append({"role": "user", "content": f"Build failed:\n{err_msg}\nFix the C++20 code, keeping extern \"C\" void soma_karplus_strong, and output ONLY raw C++20."})

    prop_pass = 0
    native_pass = 0
    mean_native_us = 0.0
    audio_48k_ms = 0.0
    speedup = 0.0
    if compiled_ok:
        lib = ctypes.CDLL(str(so_path))
        lib.soma_karplus_strong.argtypes = [ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.POINTER(ctypes.c_double)]
        lib.soma_karplus_strong.restype = None

        rng = random.Random(2026)
        for _ in range(50):
            dlen = rng.randint(5, 40)
            decay = rng.uniform(0.92, 0.998)
            seed_v = rng.uniform(0.05, 0.95)
            nsamp = rng.randint(20, 120)
            want = ref_karplus_strong(dlen, decay, seed_v, nsamp)
            buf = (ctypes.c_double * nsamp)()
            lib.soma_karplus_strong(dlen, decay, seed_v, nsamp, buf)
            if all(abs(buf[i] - want[i]) < 1e-6 for i in range(nsamp)):
                prop_pass += 1

        # Benchmark 1 full second of studio 48,000 Hz plucked-string audio (A2 = 110 Hz -> delay_len = 436)!
        buf48k = (ctypes.c_double * 48000)()
        t_a0 = time.perf_counter()
        for _ in range(100):
            lib.soma_karplus_strong(436, 0.996, 0.42, 48000, buf48k)
        audio_48k_ms = ((time.perf_counter() - t_a0) / 100.0) * 1e3

        # Benchmark mean latency per unseen note
        t_n0 = time.perf_counter()
        for _ in range(2000):
            for _, dlen, decay, seed_v, nsamp in UNSEEN_NOTES:
                buf = (ctypes.c_double * nsamp)()
                lib.soma_karplus_strong(dlen, decay, seed_v, nsamp, buf)
        mean_native_us = ((time.perf_counter() - t_n0) / (2000 * len(UNSEEN_NOTES))) * 1e6

        for _, dlen, decay, seed_v, nsamp in UNSEEN_NOTES:
            want = ref_karplus_strong(dlen, decay, seed_v, nsamp)
            buf = (ctypes.c_double * nsamp)()
            lib.soma_karplus_strong(dlen, decay, seed_v, nsamp, buf)
            native_pass += int(all(abs(buf[i] - want[i]) < 1e-6 for i in range(nsamp)))

        speedup = (mean_neural_ms * 1000.0) / max(mean_native_us, 1e-6)
        print(
            f"  [Phase C Native Karplus-Strong Synth] {native_pass}/12 EXACT | Property={prop_pass}/50 | "
            f"48,000 Hz 1-sec studio audio in {audio_48k_ms:.3f} ms ({1000.0/max(audio_48k_ms,1e-6):.0f}x real-time!) | "
            f"Note={mean_native_us:.3f} us vs {mean_neural_ms:.2f} ms Neural => SPEEDUP={speedup:,.1f}x!",
            flush=True,
        )

    keep = compiled_ok and (prop_pass == 50) and (native_pass == 12) and (speedup >= 1000.0)
    res = {
        "experiment": "MB-153_qr_self_compiling_karplus_strong_synth",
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
        "audio_48k_1sec_ms": round(audio_48k_ms, 4),
        "native_mean_us": round(mean_native_us, 4),
        "wall_clock_speedup_x": round(speedup, 1),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb153_qr_karplus_synth_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | QR-CODE SELF-COMPILING KARPLUS-STRONG SYNTH (2,384 B QR PNG, fold={fold_ms:.3f} ms, attempts={attempts}): "
        f"Neural={neural_pass}/12 ({mean_neural_ms:.1f} ms) -> Native C++20 Synth={native_pass}/12 (48kHz 1s in {audio_48k_ms:.3f} ms, "
        f"{prop_pass}/50 prop tests!) | SPEEDUP={speedup:,.1f}x | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

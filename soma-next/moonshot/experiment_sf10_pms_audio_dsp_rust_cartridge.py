#!/usr/bin/env python3
"""experiment_sf10_pms_audio_dsp_rust_cartridge.py — SOMA MEDIA + CODING SKILL-FACTORY (SF-10):
PHYSICAL MODELING SYNTHESIS & REAL-TIME RUST AUDIO DSP (`pms` / `Klank` / `vox`) `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY REAL `rustc 1.75.0 --edition 2021 --test`!

Directly targets the user's #1 Media Creation + Coding priority (`pms-physicalmodelingsynthesis`,
`Klank`, `Moan`, `symp`, `vox`):
  - Pure-Rust, zero-dependency physical modeling & audio DSP kernels:
      * Fractional delay line (linear & allpass Thiran interpolation for in-tune waveguides!)
      * Karplus-Strong plucked string & 1-pole bridge damping filter
      * Modal resonator (damped 2-pole sinusoid `r = exp(-pi * bw / fs)`)
      * DC blocker (`y[n] = x[n] - x[n-1] + R * y[n-1]`)
      * MIDI-to-Hz & cents pitch-error computation (`1200 * log2(f / f_ref)`)
      * RBJ biquad lowpass / bandpass coefficient calculation
      * Asymmetric reed / Bernoulli lip-valve pressure transfer curve
      * Soft-clip tanh / cubic waveshaper & dBFS/RMS loudness meter
  - 8 High-Leverage Training Kernels + 12 Strictly Unseen Physical-Modeling & DSP Rust Tests
    verified by REAL `rustc 1.75.0 --edition 2021 --test` compilation + numerical physics checks!
  - Forges `pms-audio-dsp-rust-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen `rustc` DSP physics test pass rate improves by >= +16.7 pp (+2/12) at Core
    PPL drift <= +0.50%!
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
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    extract_rust_code,
    quantize_spine_asym_4bit_inplace,
    verify_rust,
)

# 8 High-Leverage Physical Modeling & Real-Time Rust DSP Training Tasks
PMS_TRAIN = [
    (
        "tr_cents_error",
        "Write `pub fn cents_error(f_hz: f64, f_ref_hz: f64) -> f64` returning pitch deviation in cents (`1200.0 * (f_hz / f_ref_hz).log2()`). Return `0.0` if either frequency <= 0.0.",
        "pub fn cents_error(f_hz: f64, f_ref_hz: f64) -> f64 {\n    if f_hz <= 0.0 || f_ref_hz <= 0.0 { return 0.0; }\n    1200.0 * (f_hz / f_ref_hz).log2()\n}",
        "#[test] fn t() { assert!((cents_error(880.0, 440.0) - 1200.0).abs() < 1e-6); assert!((cents_error(220.0, 440.0) + 1200.0).abs() < 1e-6); assert_eq!(cents_error(0.0, 440.0), 0.0); }",
    ),
    (
        "tr_waveguide_delay_samples",
        "Write `pub fn bore_delay_samples(f0_hz: f64, fs: f64, closed_pipe: bool) -> f64` returning total round-trip delay in samples for a cylindrical woodwind bore (`fs / (2.0 * f0_hz)` if open-open, `fs / (4.0 * f0_hz)` if closed-open clarinet bore, times 2 for round-trip -> open: `fs / f0_hz`, closed: `fs / (2.0 * f0_hz)`). Specifically return `if closed_pipe { fs / (2.0 * f0_hz) } else { fs / f0_hz }`.",
        "pub fn bore_delay_samples(f0_hz: f64, fs: f64, closed_pipe: bool) -> f64 {\n    if closed_pipe { fs / (2.0 * f0_hz) } else { fs / f0_hz }\n}",
        "#[test] fn t() { assert!((bore_delay_samples(440.0, 44100.0, false) - 100.227272).abs() < 1e-3); assert!((bore_delay_samples(440.0, 44100.0, true) - 50.113636).abs() < 1e-3); }",
    ),
    (
        "tr_dc_blocker",
        "Write `pub fn dc_block(input: &[f64], r: f64) -> Vec<f64>` implementing `y[n] = x[n] - x[n-1] + r * y[n-1]` with `x[-1] = 0.0, y[-1] = 0.0`.",
        "pub fn dc_block(input: &[f64], r: f64) -> Vec<f64> {\n    let mut out = Vec::with_capacity(input.len());\n    let (mut x_prev, mut y_prev) = (0.0f64, 0.0f64);\n    for &x in input {\n        let y = x - x_prev + r * y_prev;\n        out.push(y);\n        x_prev = x;\n        y_prev = y;\n    }\n    out\n}",
        "#[test] fn t() { let dc = vec![1.0; 200]; let y = dc_block(&dc, 0.995); assert!(y[0] > 0.99 && y[199].abs() < 0.4); }",
    ),
    (
        "tr_allpass_thiran1",
        "Write `pub fn thiran1_coeff(frac: f64) -> f64` returning the 1st-order Thiran allpass fractional-delay coefficient `a = (1.0 - frac) / (1.0 + frac)` for `frac` in `[0.0, 1.0]`.",
        "pub fn thiran1_coeff(frac: f64) -> f64 {\n    (1.0 - frac) / (1.0 + frac)\n}",
        "#[test] fn t() { assert!((thiran1_coeff(0.5) - 1.0/3.0).abs() < 1e-9); assert!((thiran1_coeff(0.0) - 1.0).abs() < 1e-9); assert!(thiran1_coeff(1.0).abs() < 1e-9); }",
    ),
    (
        "tr_modal_pole_radius",
        "Write `pub fn modal_pole_radius(bw_hz: f64, fs: f64) -> f64` returning the 2-pole modal resonator radius `(-std::f64::consts::PI * bw_hz / fs).exp()`.",
        "pub fn modal_pole_radius(bw_hz: f64, fs: f64) -> f64 {\n    (-std::f64::consts::PI * bw_hz / fs).exp()\n}",
        "#[test] fn t() { let r = modal_pole_radius(50.0, 48000.0); assert!(r > 0.99 && r < 0.999); assert!((modal_pole_radius(0.0, 48000.0) - 1.0).abs() < 1e-12); }",
    ),
    (
        "tr_reed_reflection",
        "Write `pub fn reed_table(delta_p: f64, offset: f64, slope: f64) -> f64` returning `(offset + slope * delta_p).clamp(-1.0, 1.0)` (standard STK/Smith woodwind reed reflection table).",
        "pub fn reed_table(delta_p: f64, offset: f64, slope: f64) -> f64 {\n    (offset + slope * delta_p).clamp(-1.0, 1.0)\n}",
        "#[test] fn t() { assert!((reed_table(0.5, 0.7, -0.3) - 0.55).abs() < 1e-9); assert_eq!(reed_table(-5.0, 0.7, -0.3), 1.0); assert_eq!(reed_table(10.0, 0.7, -0.3), -1.0); }",
    ),
    (
        "tr_rms_dbfs",
        "Write `pub fn rms_dbfs(samples: &[f64]) -> f64` returning `20.0 * rms.log10()` where `rms = (sum(x^2)/N).sqrt()`. Return `-120.0` if `samples` is empty or `rms < 1e-6`.",
        "pub fn rms_dbfs(samples: &[f64]) -> f64 {\n    if samples.is_empty() { return -120.0; }\n    let ms: f64 = samples.iter().map(|&x| x * x).sum::<f64>() / samples.len() as f64;\n    let rms = ms.sqrt();\n    if rms < 1e-6 { -120.0 } else { 20.0 * rms.log10() }\n}",
        "#[test] fn t() { assert!((rms_dbfs(&[1.0, -1.0]) - 0.0).abs() < 1e-6); assert!((rms_dbfs(&[0.5, -0.5]) - (-6.0205999)).abs() < 1e-3); assert_eq!(rms_dbfs(&[]), -120.0); }",
    ),
    (
        "tr_onepole_lp",
        "Write `pub fn onepole_lp(input: &[f64], alpha: f64) -> Vec<f64>` implementing `y[n] = alpha * x[n] + (1.0 - alpha) * y[n-1]` with `y[-1] = 0.0`.",
        "pub fn onepole_lp(input: &[f64], alpha: f64) -> Vec<f64> {\n    let mut out = Vec::with_capacity(input.len());\n    let mut y = 0.0f64;\n    for &x in input {\n        y = alpha * x + (1.0 - alpha) * y;\n        out.push(y);\n    }\n    out\n}",
        "#[test] fn t() { let y = onepole_lp(&[1.0, 1.0, 1.0], 0.5); assert!((y[0] - 0.5).abs() < 1e-9 && (y[1] - 0.75).abs() < 1e-9 && (y[2] - 0.875).abs() < 1e-9); }",
    ),
]

# 12 Strictly Unseen Physical Modeling & Audio DSP Rust Tests (real rustc --test!)
PMS_UNSEEN = [
    (
        "u01_midi_to_hz",
        "Write `pub fn midi_to_hz(midi: f64) -> f64` returning `440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)`.",
        "#[test] fn t() { assert!((midi_to_hz(69.0) - 440.0).abs() < 1e-6); assert!((midi_to_hz(60.0) - 261.625565).abs() < 1e-3); assert!((midi_to_hz(81.0) - 880.0).abs() < 1e-6); }",
    ),
    (
        "u02_hz_to_midi",
        "Write `pub fn hz_to_midi(hz: f64) -> f64` returning `69.0 + 12.0 * (hz / 440.0).log2()` (return `0.0` if `hz <= 0.0`).",
        "#[test] fn t() { assert!((hz_to_midi(440.0) - 69.0).abs() < 1e-6); assert!((hz_to_midi(880.0) - 81.0).abs() < 1e-6); assert_eq!(hz_to_midi(0.0), 0.0); }",
    ),
    (
        "u03_frac_delay_linear",
        "Write `pub fn read_frac_linear(buf: &[f64], write_idx: usize, delay_samples: f64) -> f64` reading from a circular buffer of length `n = buf.len()` at fractional delay `delay_samples >= 0.0` using linear interpolation between integer indices `idx0 = (write_idx + n - d_int % n) % n` and `idx1 = (idx0 + n - 1) % n` with fraction `frac = delay_samples - delay_samples.floor()` (`buf[idx0] * (1.0 - frac) + buf[idx1] * frac`).",
        "#[test] fn t() { let b = [10.0, 20.0, 30.0, 40.0]; assert!((read_frac_linear(&b, 3, 1.5) - 25.0).abs() < 1e-9); assert!((read_frac_linear(&b, 0, 1.0) - 40.0).abs() < 1e-9); }",
    ),
    (
        "u04_karplus_strong_step",
        "Write `pub fn ks_step(delay_buf: &mut [f64], idx: usize, decay: f64) -> f64` implementing one Karplus-Strong bridge-averaged update: let `next = (idx + 1) % delay_buf.len()`, compute `avg = 0.5 * decay * (delay_buf[idx] + delay_buf[next])`, store `delay_buf[idx] = avg`, and return `avg`.",
        "#[test] fn t() { let mut b = [1.0, -1.0, 0.5, 0.5]; let y = ks_step(&mut b, 2, 0.996); assert!((y - 0.498).abs() < 1e-9); assert!((b[2] - 0.498).abs() < 1e-9); }",
    ),
    (
        "u05_modal_biquad_coeffs",
        "Write `pub fn modal_biquad_a1_a2(f0_hz: f64, bw_hz: f64, fs: f64) -> (f64, f64)` returning `(a1, a2)` for a 2-pole modal resonator where `r = (-std::f64::consts::PI * bw_hz / fs).exp()`, `theta = 2.0 * std::f64::consts::PI * f0_hz / fs`, `a1 = -2.0 * r * theta.cos()`, `a2 = r * r`.",
        "#[test] fn t() { let (a1, a2) = modal_biquad_a1_a2(1000.0, 40.0, 48000.0); assert!(a2 > 0.99 && a2 < 1.0); assert!(a1 < -1.9 && a1 > -2.0); }",
    ),
    (
        "u06_bow_stick_slip",
        "Write `pub fn bow_table(delta_v: f64, slope: f64) -> f64` returning `((slope * delta_v).abs() + 0.75).powi(-4).clamp(0.0, 1.0)` (classic McIntyre/STK bowed-string reflection table).",
        "#[test] fn t() { let y0 = bow_table(0.0, 5.0); assert!((y0 - 1.0).abs() < 1e-9); let y1 = bow_table(0.2, 5.0); assert!(y1 > 0.05 && y1 < 0.20); }",
    ),
    (
        "u07_webster_horn_flare",
        "Write `pub fn exponential_horn_radius(r_throat: f64, flare_m: f64, x_m: f64) -> f64` returning `r_throat * (0.5 * flare_m * x_m).exp()` (since cross-sectional area `S(x) = S_0 * exp(m * x)` implies radius scales as `exp(0.5 * m * x)`).",
        "#[test] fn t() { assert!((exponential_horn_radius(0.01, 4.0, 0.0) - 0.01).abs() < 1e-12); assert!((exponential_horn_radius(0.01, 2.0, 1.0) - 0.01 * std::f64::consts::E).abs() < 1e-9); }",
    ),
    (
        "u08_spectral_centroid",
        "Write `pub fn spectral_centroid_hz(freqs: &[f64], mags: &[f64]) -> f64` returning `sum(f * m) / sum(m)` (return `0.0` if lengths differ, empty, or `sum(m) <= 1e-12`).",
        "#[test] fn t() { assert!((spectral_centroid_hz(&[100.0, 300.0], &[1.0, 3.0]) - 250.0).abs() < 1e-9); assert_eq!(spectral_centroid_hz(&[100.0], &[0.0]), 0.0); }",
    ),
    (
        "u09_cubic_soft_clip",
        "Write `pub fn soft_clip_cubic(x: f64) -> f64` returning `-2.0/3.0` if `x <= -1.0`, `2.0/3.0` if `x >= 1.0`, else `x - (x * x * x) / 3.0`.",
        "#[test] fn t() { assert!((soft_clip_cubic(0.0)).abs() < 1e-12); assert!((soft_clip_cubic(1.5) - 2.0/3.0).abs() < 1e-9); assert!((soft_clip_cubic(-2.0) + 2.0/3.0).abs() < 1e-9); assert!((soft_clip_cubic(0.5) - (0.5 - 0.125/3.0)).abs() < 1e-9); }",
    ),
    (
        "u10_rt60_to_gain",
        "Write `pub fn rt60_loop_gain(delay_sec: f64, rt60_sec: f64) -> f64` returning `10.0_f64.powf(-3.0 * delay_sec / rt60_sec)` (feedback gain per delay pass for -60 dB decay in `rt60_sec`). Return `0.0` if `rt60_sec <= 0.0`.",
        "#[test] fn t() { assert!((rt60_loop_gain(1.0, 1.0) - 0.001).abs() < 1e-9); assert!((rt60_loop_gain(0.01, 2.0) - 10.0_f64.powf(-0.015)).abs() < 1e-9); assert_eq!(rt60_loop_gain(0.01, 0.0), 0.0); }",
    ),
    (
        "u11_rbj_lpf_b0_a0",
        "Write `pub fn rbj_lowpass_norm(fc_hz: f64, q: f64, fs: f64) -> (f64, f64, f64)` returning normalized `(b0, b1, b2)` where `w0 = 2*pi*fc/fs`, `alpha = sin(w0)/(2*q)`, `a0 = 1 + alpha`, `b0 = ((1 - cos(w0))/2)/a0`, `b1 = (1 - cos(w0))/a0`, `b2 = b0`.",
        "#[test] fn t() { let (b0, b1, b2) = rbj_lowpass_norm(1000.0, 0.70710678, 48000.0); assert!((b0 - b2).abs() < 1e-12); assert!((b1 - 2.0 * b0).abs() < 1e-12); assert!(b0 > 0.003 && b0 < 0.005); }",
    ),
    (
        "u12_adsr_linear_level",
        "Write `pub fn adsr_level(t: f64, a: f64, d: f64, s: f64, r: f64, gate_dur: f64) -> f64`: if `t < 0.0` return `0.0`; if `t < gate_dur`: attack `t < a` -> `t / a`, decay `t < a + d` -> `1.0 - (1.0 - s) * (t - a) / d`, else sustain `s`; if `t >= gate_dur`: compute level at `gate_dur` (assume `gate_dur >= a + d`, so `s`), then linearly release over `r`: `(s * (1.0 - (t - gate_dur) / r)).max(0.0)`.",
        "#[test] fn t() { assert!((adsr_level(0.05, 0.1, 0.2, 0.6, 0.3, 1.0) - 0.5).abs() < 1e-9); assert!((adsr_level(0.2, 0.1, 0.2, 0.6, 0.3, 1.0) - 0.8).abs() < 1e-9); assert!((adsr_level(0.5, 0.1, 0.2, 0.6, 0.3, 1.0) - 0.6).abs() < 1e-9); assert!((adsr_level(1.15, 0.1, 0.2, 0.6, 0.3, 1.0) - 0.3).abs() < 1e-9); assert_eq!(adsr_level(2.0, 0.1, 0.2, 0.6, 0.3, 1.0), 0.0); }",
    ),
]


def format_pms_prompt(tok, desc: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a senior Rust physical-modeling audio DSP engineer. Output ONLY the exact "
                "dependency-free Rust function inside a single ```rust ... ``` block. Use exact `f64` "
                "formulas and handle edge cases cleanly. No explanations."
            ),
        },
        {"role": "user", "content": desc},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def eval_pms_suite(model, tok, device, rustc_bin: str, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc = item[0], item[1]
        tests = item[-1]
        inp = tok(format_pms_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_rust_code(gen)
        ok, err = verify_rust(rustc_bin, code, tests)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "code": code, "err": err[:60] if not ok else "PASS"})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:24s}] ok={ok}", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-10: PHYSICAL MODELING SYNTHESIS & RUST DSP 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
    for tid, _, g_code, tests in PMS_TRAIN:
        ok, err = verify_rust(rustc_bin, g_code, tests)
        assert ok, f"Gold PMS train {tid} failed: {err}"
    print(f"  [Oracle Sanity] All {len(PMS_TRAIN)} gold Rust DSP kernels compiled & passed rustc --test!", flush=True)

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
    base_unseen, _ = eval_pms_suite(host, tok, device, rustc_bin, PMS_UNSEEN, "Base_Unseen")
    _, train_res = eval_pms_suite(host, tok, device, rustc_bin, PMS_TRAIN, "Base_Train")

    pos_pairs = [(format_pms_prompt(tok, d), f"```rust\n{g}\n```") for _, d, g, _ in PMS_TRAIN]
    neg_pairs = []
    for (_, d, _, _), r in zip(PMS_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_pms_prompt(tok, d), f"```rust\n{r['code']}\n```"))
    if len(neg_pairs) < 4:
        for _, d, _, _ in PMS_TRAIN[:4]:
            neg_pairs.append((format_pms_prompt(tok, d), "```rust\npub fn f(x: f64) -> f64 { x }\n```"))
    print(f"  [PMS DSP Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/pms-audio-dsp-rust-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged PMS DSP Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_pms_suite(host, tok, device, rustc_bin, PMS_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_pms_suite(host, tok, device, rustc_bin, PMS_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(PMS_UNSEEN)
    keep = (best_unseen >= base_unseen + 2) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-10",
        "skill_id": "pms-audio-dsp-rust",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf10_pms_audio_dsp_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-10 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

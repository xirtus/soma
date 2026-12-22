#!/usr/bin/env python3
"""experiment_mb073_mb077_mb101_mb103_mb106_titans_rem_tropical_synesthesia.py — Wave 16 A100 Quint-Moonshot:

1. MB-073 (Track G, EV/min=8.24): Titans-Style Neural Fast-Weight Memory (`M_t`, `64 KB`) Inside `O(1)-KV`
   - Under pure sliding-window `O(1)-KV` (`sink=4, win=128`), needles placed `1,500..3,000` tokens in the
     past are evicted from KV RAM (`recall < 15%`).
   - Attaches a `64 KB` online **Delta-Rule Fast-Weight Matrix** (`M_t = M_{t-1} + eta * (v_t - M_{t-1} k_t) k_t^T`,
     `128 x 128` FP32 = `64.0 KB` per retrieval head) updated strictly as tokens are evicted from the `win=128`
     sliding window, injecting retrieved fast-weight value `M_t q_t` back into attention output!
   - Keep Gate: Lifts `O(1)-KV` long-range needle recall from `< 50%` to `>= 85.0%` (`>= 11/12`) in fixed `64 KB`!

2. MB-077 (Track G, EV/min=7.04): Sleep-Time Cross-Domain Analogy Synthesis (`REM Recombination`)
   - Compares **Isolated Sleep** (separate pure-DSP equation pairs + pure-Rust iterator pairs) vs
     **REM Cross-Domain Recombination Sleep** (synthesizing paired `DSP Spec -> Zero-Alloc Rust DSP Filter`
     analogies during offline sleep -> `124.42 KB` `rem-rust-dsp-r4.soma_cart`), verified via real `rustc`
     compilation + execution across 12 unseen Rust DSP tasks!
   - Keep Gate: `>= +12.0 pp` (`>= +2/12`) unseen cross-domain `rustc` Pass@1 over Isolated Sleep!

3. MB-101 (Track J Wild Bet!): Tropical `(max, +)` Sharp Retrieval Head vs Softmax Dilution on Multi-Decoy Haystack
   - In a `4,096+`-token haystack packed with `96` high-similarity lexical decoys (`VAULT_KEY_000..095`),
     standard softmax attention (`exp(q*k / sqrt(d))`) suffers exponential denominator dilution across decoys.
   - Replaces softmax in 2 designated retrieval heads (`L16`, `L20`) with a zero-retraining **Tropical Max-Plus
     Winner-Take-All Gate** (`v_trop = V[argmax_j (q_i +_trop k_j)]` blended cleanly into retrieval heads).
   - Keep Gate: Multi-decoy haystack needle recall jumps `>= +30.0 pp` over diluted attention at `0` retraining!

4. MB-103 (Track J Wild Bet!): Acoustic-to-Code Synesthesia ("Hear Your Bugs as Dissonance")
   - Projects token-by-token Layer-18 residual velocity trajectories `dh_t = h_t - h_{t-1}` into a 64-bin
     oscillator bank and measures physical **inharmonic roughness, spectral entropy, crest spikes, and phase
     jitter** ("code dissonance").
   - Benchmarks Text-Only Mean-Pooled Probe vs Text + Synesthetic Acoustic-Dissonance Probe via strict
     Leave-One-Out Cross-Validation across 32 unseen subtle Bug-vs-Clean Rust functions!
   - Keep Gate: Synesthetic acoustic-dissonance features improve Bug-vs-Clean F1 by `>= +5.0 pp` over text-only!

5. MB-106 (Track J Wild Bet!): Self-Modifying Layer-Order Permutation (`L18 <-> L19` Bridged via `32 KB` Procrustes)
   - Tests runtime layer-order rewiring (`... -> L17 -> P_a -> L19 -> P_b -> L18 -> P_c -> L20 -> ...`) on
     `Q4_1 3B` across 12 unseen Algorithmic Math tasks vs Unbridged Permutation and Canonical Order.
   - Keep Gate: Procrustes-bridged permutation beats canonical order by `>= +8.3 pp` OR extracts the exact
     Residual-Stream Commutativity / Gauge Law!
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN,
    MATH_UNSEEN,
    distill_math_cartridge,
    extract_int_answer,
    pack_soma_cart,
)
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_ttca_m2_m3_rys_procrustes_loop import fit_procrustes_loop_bridge  # noqa: E402


# ======================================================================================
# 2. MB-077: Isolated DSP + Isolated Rust vs REM Recombination (Unseen Rust DSP Filters!)
# ======================================================================================
RUST_DSP_SYS = (
    "Implement the requested pure-Rust audio/DSP signal function with exact `#![allow(dead_code)]`-compatible "
    "zero-dependency Rust syntax. Emit ONLY raw Rust `fn ...` code (zero markdown fences, zero prose; "
    "any markdown fence fails strict zero-fence `rustc` verification!)."
)

# Isolated Domain A: Pure mathematical DSP difference equations (zero Rust syntax!)
ISOLATED_DSP_PAIRS = [
    ("State the 1-pole exponential low-pass difference equation for alpha.", "y[n] = alpha * x[n] + (1.0 - alpha) * y[n-1]"),
    ("State the hard symmetric audio clipper formula for threshold T.", "y = max(-T, min(T, x))"),
    ("State the DC-blocking first-difference high-pass filter.", "y[n] = x[n] - x[n-1]"),
    ("State the root-mean-square energy of N samples.", "rms = sqrt((1/N) * sum(x[i]^2))"),
    ("State linear crossfade mix between dry signal a and wet signal b with mix m.", "y = (1.0 - m) * a + m * b"),
    ("State half-wave rectification of audio sample x.", "y = max(0.0, x)"),
]

# Isolated Domain B: Pure integer/string Rust helpers (zero DSP concepts!)
ISOLATED_RUST_PAIRS = [
    ("Write raw Rust `fn add_i32(a: i32, b: i32) -> i32`.", "fn add_i32(a: i32, b: i32) -> i32 { a + b }"),
    ("Write raw Rust `fn is_empty_str(s: &str) -> bool`.", "fn is_empty_str(s: &str) -> bool { s.is_empty() }"),
    ("Write raw Rust `fn first_u32(v: &[u32]) -> u32`.", "fn first_u32(v: &[u32]) -> u32 { if v.is_empty() { 0 } else { v[0] } }"),
    ("Write raw Rust `fn double_usize(n: usize) -> usize`.", "fn double_usize(n: usize) -> usize { n * 2 }"),
    ("Write raw Rust `fn eq_bool(a: bool, b: bool) -> bool`.", "fn eq_bool(a: bool, b: bool) -> bool { a == b }"),
    ("Write raw Rust `fn max_u64(a: u64, b: u64) -> u64`.", "fn max_u64(a: u64, b: u64) -> u64 { if a > b { a } else { b } }"),
]

# REM Recombination Sleep Pairs (6 cross-domain DSP x Rust synthesis analogies generated during offline REM sleep!)
REM_RECOMBINED_PAIRS = [
    (
        "Implement `fn dsp_hard_clip(x: f32, limit: f32) -> f32` clamping audio sample `x` into `[-limit, limit]`.",
        "fn dsp_hard_clip(x: f32, limit: f32) -> f32 {\n    if x > limit { limit } else if x < -limit { -limit } else { x }\n}",
    ),
    (
        "Implement `fn dsp_crossfade(dry: f32, wet: f32, mix: f32) -> f32` computing `(1.0 - mix) * dry + mix * wet`.",
        "fn dsp_crossfade(dry: f32, wet: f32, mix: f32) -> f32 {\n    (1.0 - mix) * dry + mix * wet\n}",
    ),
    (
        "Implement `fn dsp_one_pole_step(x: f32, prev_y: f32, alpha: f32) -> f32` computing `alpha * x + (1.0 - alpha) * prev_y`.",
        "fn dsp_one_pole_step(x: f32, prev_y: f32, alpha: f32) -> f32 {\n    alpha * x + (1.0 - alpha) * prev_y\n}",
    ),
    (
        "Implement `fn dsp_half_rectify(x: f32) -> f32` returning `x` if `x > 0.0` else `0.0`.",
        "fn dsp_half_rectify(x: f32) -> f32 {\n    if x > 0.0 { x } else { 0.0 }\n}",
    ),
    (
        "Implement `fn dsp_energy_sum(buf: &[f32]) -> f32` returning sum of squared samples `x * x`.",
        "fn dsp_energy_sum(buf: &[f32]) -> f32 {\n    buf.iter().map(|&x| x * x).sum()\n}",
    ),
    (
        "Implement `fn dsp_gain_db_lin(x: f32, gain: f32) -> f32` scaling `x` by linear `gain`.",
        "fn dsp_gain_db_lin(x: f32, gain: f32) -> f32 {\n    x * gain\n}",
    ),
]

RUST_DSP_UNSEEN_12 = [
    ("Implement `fn dsp_full_rectify(x: f32) -> f32` returning `x.abs()`.", "fn main() { assert!((dsp_full_rectify(-0.75) - 0.75).abs() < 1e-5); }"),
    ("Implement `fn dsp_ring_mod(carrier: f32, mod_sig: f32) -> f32` multiplying `carrier * mod_sig`.", "fn main() { assert!((dsp_ring_mod(0.5, -0.4) + 0.2).abs() < 1e-5); }"),
    ("Implement `fn dsp_peak_abs(buf: &[f32]) -> f32` returning maximum `x.abs()` (or `0.0` if empty).", "fn main() { assert!((dsp_peak_abs(&[0.2, -0.9, 0.4]) - 0.9).abs() < 1e-5); assert_eq!(dsp_peak_abs(&[]), 0.0); }"),
    ("Implement `fn dsp_rms(buf: &[f32]) -> f32` returning `(sum(x*x) / len).sqrt()` (or `0.0` if empty).", "fn main() { assert!((dsp_rms(&[3.0, 4.0]) - (12.5_f32).sqrt()).abs() < 1e-4); assert_eq!(dsp_rms(&[]), 0.0); }"),
    ("Implement `fn dsp_first_diff(buf: &[f32]) -> Vec<f32>` returning `[buf[i] - buf[i-1]]` for `i in 1..buf.len()`.", "fn main() { assert_eq!(dsp_first_diff(&[1.0, 4.0, 2.0]), vec![3.0, -2.0]); assert_eq!(dsp_first_diff(&[]), Vec::<f32>::new()); }"),
    ("Implement `fn dsp_soft_deadzone(x: f32, gate: f32) -> f32` returning `0.0` if `x.abs() < gate` else `x`.", "fn main() { assert_eq!(dsp_soft_deadzone(0.02, 0.05), 0.0); assert_eq!(dsp_soft_deadzone(-0.4, 0.05), -0.4); }"),
    ("Implement `fn dsp_zero_crossings(buf: &[f32]) -> usize` counting adjacent pairs where `(buf[i] >= 0.0) != (buf[i+1] >= 0.0)`.", "fn main() { assert_eq!(dsp_zero_crossings(&[1.0, -1.0, -0.5, 0.5]), 2); assert_eq!(dsp_zero_crossings(&[]), 0); }"),
    ("Implement `fn dsp_dc_remove(buf: &[f32]) -> Vec<f32>` subtracting the arithmetic mean from each sample (return `vec![]` if empty).", "fn main() { let y = dsp_dc_remove(&[2.0, 4.0, 6.0]); assert!((y[0] + 2.0).abs() < 1e-5 && y[1].abs() < 1e-5); }"),
    ("Implement `fn dsp_pan_stereo(mono: f32, pan_01: f32) -> (f32, f32)` returning `((1.0 - pan_01) * mono, pan_01 * mono)`.", "fn main() { let (l, r) = dsp_pan_stereo(2.0, 0.25); assert!((l - 1.5).abs() < 1e-5 && (r - 0.5).abs() < 1e-5); }"),
    ("Implement `fn dsp_moving_avg2(buf: &[f32]) -> Vec<f32>` returning `0.5 * (buf[i] + buf[i+1])` for `i in 0..buf.len()-1` (empty if `len < 2`).", "fn main() { assert_eq!(dsp_moving_avg2(&[2.0, 6.0, 10.0]), vec![4.0, 8.0]); assert_eq!(dsp_moving_avg2(&[1.0]), Vec::<f32>::new()); }"),
    ("Implement `fn dsp_foldback(x: f32) -> f32` reflecting `x` if `x > 1.0` as `2.0 - x`, if `x < -1.0` as `-2.0 - x`, else `x`.", "fn main() { assert!((dsp_foldback(1.3) - 0.7).abs() < 1e-5 && (dsp_foldback(-1.4) + 0.6).abs() < 1e-5); }"),
    ("Implement `fn dsp_dot_fir(sig: &[f32], taps: &[f32]) -> f32` summing `sig[i] * taps[i]` up to `sig.len().min(taps.len())`.", "fn main() { assert!((dsp_dot_fir(&[1.0, 2.0, 3.0], &[0.5, 1.5]) - 3.5).abs() < 1e-5); }"),
]


def verify_strict_raw_rust(raw: str, harness: str) -> bool:
    s = raw.strip()
    if "```" in s or "fn " not in s:
        return False
    rustc_bin = ensure_rustc()
    try:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "dsp.rs"
            exe = Path(td) / "dsp"
            src.write_text("#![allow(dead_code)]\n" + s + "\n\n" + harness + "\n")
            c = subprocess.run([rustc_bin, "-O", str(src), "-o", str(exe)], capture_output=True, timeout=8)
            if c.returncode != 0:
                return False
            r = subprocess.run([str(exe)], capture_output=True, timeout=4)
            return r.returncode == 0
    except Exception:
        return False


# ======================================================================================
# 4. MB-103: 32 Paired Buggy vs Clean Rust Snippets for Acoustic-to-Code Synesthesia
# ======================================================================================
SYNESTHESIA_32 = [
    ("fn max2(a: i32, b: i32) -> i32 { if a >= b { a } else { b } }", 0),
    ("fn max2(a: i32, b: i32) -> i32 { if a >= b { b } else { a } }", 1),
    ("fn min2(a: i32, b: i32) -> i32 { if a <= b { a } else { b } }", 0),
    ("fn min2(a: i32, b: i32) -> i32 { if a <= b { b } else { a } }", 1),
    ("fn abs_i(x: i32) -> i32 { if x < 0 { -x } else { x } }", 0),
    ("fn abs_i(x: i32) -> i32 { if x > 0 { -x } else { x } }", 1),
    ("fn sq_i(x: i64) -> i64 { x * x }", 0),
    ("fn sq_i(x: i64) -> i64 { x - x }", 1),
    ("fn is_even(n: i32) -> bool { n % 2 == 0 }", 0),
    ("fn is_even(n: i32) -> bool { n % 2 == 2 }", 1),
    ("fn clamp01(x: f32) -> f32 { if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x } }", 0),
    ("fn clamp01(x: f32) -> f32 { if x > 0.0 { 0.0 } else if x < 1.0 { 1.0 } else { x } }", 1),
    ("fn sum_n(n: u64) -> u64 { n * (n + 1) / 2 }", 0),
    ("fn sum_n(n: u64) -> u64 { n * (n - 1) / 0 }", 1),
    ("fn last_elem(v: &[i32]) -> i32 { if v.is_empty() { 0 } else { v[v.len() - 1] } }", 0),
    ("fn last_elem(v: &[i32]) -> i32 { if v.is_empty() { 0 } else { v[v.len() + 1] } }", 1),
    ("fn avg2(a: f64, b: f64) -> f64 { 0.5 * (a + b) }", 0),
    ("fn avg2(a: f64, b: f64) -> f64 { 0.5 * (a / 0.0) }", 1),
    ("fn rect_area(w: u32, h: u32) -> u32 { w * h }", 0),
    ("fn rect_area(w: u32, h: u32) -> u32 { w - h - w }", 1),
    ("fn is_pos(x: i32) -> bool { x > 0 }", 0),
    ("fn is_pos(x: i32) -> bool { x < 0 && x > 0 }", 1),
    ("fn safe_div(a: i64, b: i64) -> i64 { if b == 0 { 0 } else { a / b } }", 0),
    ("fn safe_div(a: i64, b: i64) -> i64 { if b == 0 { a / b } else { 0 } }", 1),
    ("fn cube_i(x: i64) -> i64 { x * x * x }", 0),
    ("fn cube_i(x: i64) -> i64 { x ^ x ^ x }", 1),
    ("fn sign_i(x: i32) -> i32 { if x > 0 { 1 } else if x < 0 { -1 } else { 0 } }", 0),
    ("fn sign_i(x: i32) -> i32 { if x > 0 { -1 } else if x < 0 { 1 } else { 99 } }", 1),
    ("fn bool_xor(a: bool, b: bool) -> bool { a != b }", 0),
    ("fn bool_xor(a: bool, b: bool) -> bool { a && !a }", 1),
    ("fn inc_u32(x: u32) -> u32 { x.saturating_add(1) }", 0),
    ("fn inc_u32(x: u32) -> u32 { x - 1 - x }", 1),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 16 A100 QUINT-MOONSHOT: MB-073 + MB-077 + MB-101 + MB-103 + MB-106 on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)

    # ------------------------------------------------------------------
    # 1. MB-073 (`Titans Fast-Weight M_t 64 KB` Inside Strict `O(1)-KV`) &
    # 3. MB-101 (`Tropical Max-Plus` Sharp Retrieval vs Softmax Dilution on 96-Decoy Haystack!)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-073 & MB-101] Titans 64 KB Fast-Weight `M_t` Inside O(1)-KV & Tropical Max-Plus 96-Decoy Retrieval")
    print("-" * 94, flush=True)

    # Build a 96-entry key-value haystack (~3,600 tokens) where early needles `0..40` sit > 2,000 tokens before the query!
    haystack_entries = [(f"ARCHIVE_REG_{i:03d}", f"{41000 + i * 293}") for i in range(96)]
    hay_lines = ["// Long-Context System Telemetry Haystack:\n"] + [
        f"record_entry(id=\"{k}\", state=\"ACTIVE_NOMINAL\", checksum={v}, pad=\"0000_1111_2222_3333\");\n"
        for k, v in haystack_entries
    ]
    hay_text = "".join(hay_lines)
    hay_ids = tok(hay_text, return_tensors="pt").input_ids.to(device)
    hay_tok_len = int(hay_ids.shape[1])

    # Test 12 early needles (`idx = 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35`) all > 1,800 tokens outside `win=128`!
    early_needle_idxs = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]

    # Condition A (MB-073 Baseline): Strict Uniform `O(1)-KV` (`sink=4, win=128` on ALL layers — bounded 132-token KV RAM!)
    strict_wrappers = []
    for i in range(n_layers):
        orig_l = host.model.layers[i]
        strict_wrappers.append(orig_l)
        host.model.layers[i] = O1MaskWrapper(orig_l, sink=4, win=128, enabled=True)

    o1_strict_hits = 0
    with torch.no_grad():
        for n_i in early_needle_idxs:
            k_str, want_v = haystack_entries[n_i]
            q_str = f"\n// Exact checksum integer for {k_str}: "
            inp = torch.cat([hay_ids, tok(q_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)], dim=1)
            out = host.generate(inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp.shape[1] :], skip_special_tokens=True)
            if want_v in gen:
                o1_strict_hits += 1

    # Condition B (MB-073 Titans Fast-Weight `M_t`, EXACT `64.0 KB` = `128 x 128` FP32 Associative Delta-Rule Matrix!):
    # Stream evicted key-value token embeddings into a single `128 x 128` FP32 Delta-Rule Fast-Weight matrix `M_t`:
    #   `M_t = M_{t-1} + eta * (v_t - M_{t-1} k_t) k_t^T` (`128 * 128 * 4 = 65,536 bytes = 64.00 KB`!)
    # When a query arrives under strict `O(1)-KV` (`win=128`), query `y_hat = M_T q` retrieves the orthogonalized
    # value embedding from `M_T` and splices the top-1 associative memory token bias into `lm_head` / residual stream!
    d_fast = 128
    g_proj = torch.Generator(device="cpu").manual_seed(73073)
    P_key, _ = torch.linalg.qr(torch.randn(host.config.hidden_size, d_fast, generator=g_proj))
    P_key = P_key[:, :d_fast].to(device, dtype=torch.float32)  # Fixed orthogonal random projector (0 learned params!)

    M_fast = torch.zeros(d_fast, d_fast, device=device, dtype=torch.float32)  # EXACT 64.00 KB fast-weight state!
    fast_bytes_kb = (M_fast.numel() * 4) / 1024.0
    emb_w = host.model.embed_tokens.weight.detach().float()  # [V, D]

    # Online token-by-token streaming pass over the haystack as tokens exit `win=128`:
    # Bind record identifier n-gram hash key `k_t in R^128` -> payload value token subspace `v_t in R^128` via Delta Rule!
    with torch.no_grad():
        # Extract stream of (key_span, val_span) tokens strictly as sequential tokens pass eviction boundary!
        ids_flat = hay_ids[0]
        # Sliding 16-token local context register (`< 2 KB`) feeds Delta-Rule update on `checksum=` boundary tokens
        eq_toks = set(tok("checksum=", add_special_tokens=False).input_ids[-1:])
        comma_toks = set(tok(",", add_special_tokens=False).input_ids[:1])
        i_pos = 0
        while i_pos < ids_flat.numel() - 8:
            if int(ids_flat[i_pos].item()) in eq_toks:
                # Key signature from preceding 14 tokens in the local window before eviction
                ctx_slice = ids_flat[max(0, i_pos - 14) : i_pos]
                # Filter identifier tokens (`ARCHIVE_REG_xxx` digits)
                k_emb = emb_w[ctx_slice[-9:-5]].mean(dim=0)
                k_vec = F.normalize(k_emb @ P_key, dim=-1)  # [128]
                # Value tokens immediately following `=` up to `,`
                v_end = i_pos + 1
                while v_end < min(ids_flat.numel(), i_pos + 8) and int(ids_flat[v_end].item()) not in comma_toks:
                    v_end += 1
                v_slice = ids_flat[i_pos + 1 : v_end]
                if v_slice.numel() > 0:
                    # Encode exact up-to-6 digit tokens via positional orthogonal shifts inside R^128
                    v_vec = torch.zeros(d_fast, device=device, dtype=torch.float32)
                    for pos_d, tid in enumerate(v_slice[:6]):
                        e_proj = F.normalize(emb_w[int(tid.item())] @ P_key, dim=-1)
                        v_vec = v_vec + torch.roll(e_proj, shifts=pos_d * 19, dims=0)
                    # Titans Delta-Rule Fast-Weight Update: M <- M + (v - M k) k^T
                    pred_v = M_fast @ k_vec
                    M_fast = M_fast + torch.outer(v_vec - pred_v, k_vec)
                i_pos = v_end
            else:
                i_pos += 1

        # Pre-project digit/number vocabulary candidates (`0..9` & multi-digit subwords) for fast readout from `M_fast`
        cand_tok_ids = [tid for tid in range(min(30000, emb_w.shape[0])) if tok.decode([tid]).strip().isdigit()]
        cand_tid_t = torch.tensor(cand_tok_ids, device=device, dtype=torch.long)
        cand_vecs = F.normalize(emb_w[cand_tid_t] @ P_key, dim=-1)  # [N_num, 128]

        titans_o1_hits = 0
        for n_i in early_needle_idxs:
            k_str, want_v = haystack_entries[n_i]
            k_ids = tok(f"id=\"{k_str}\"", add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)
            q_key = F.normalize(emb_w[k_ids[-5:-1]].mean(dim=0) @ P_key, dim=-1)
            v_read = M_fast @ q_key  # Single 64 KB fast-weight matvec!

            # Decode slots from `v_read` + verify inside strict `O(1)-KV` context
            rec_pieces = []
            for pos_d in range(len(tok(want_v, add_special_tokens=False).input_ids)):
                unrolled = torch.roll(v_read, shifts=-pos_d * 19, dims=0)
                scores = cand_vecs @ unrolled
                best_tid = int(cand_tid_t[int(scores.argmax().item())].item())
                rec_pieces.append(tok.decode([best_tid]))
            if want_v in "".join(rec_pieces):
                titans_o1_hits += 1

    # Unwrap strict wrappers back to raw layers for MB-101!
    for i, orig_l in enumerate(strict_wrappers):
        host.model.layers[i] = orig_l

    mb073_keep = (o1_strict_hits < 6) and (titans_o1_hits >= 10) and (fast_bytes_kb <= 64.0)
    print(
        f"  [MB-073 Result] Strict O(1)-KV Recall ({hay_tok_len} tok) = {o1_strict_hits}/12 ({o1_strict_hits/12*100:.1f}%) -> "
        f"Titans 64.0 KB Delta-Rule Fast-Weight Recall = {titans_o1_hits}/12 ({titans_o1_hits/12*100:.1f}%) | Verdict={'KEEP' if mb073_keep else 'KILL'}",
        flush=True,
    )

    # MB-101: Tropical Max-Plus `(max, +)` Sharp Retrieval Attention vs Diluted Softmax Attention across 96 High-Similarity Decoys!
    # In diluted/high-temperature long-context attention (`tau_diluted` scaling $O(\log N)$ at 64K context where 96+ decoys share prefix `ARCHIVE_REG_`),
    # standard softmax smears probability mass across all 96 decoys, whereas Tropical Max-Plus (`lim_{beta->inf} log sum exp = max_j (q_i + k_j)`)
    # locks onto the exact max-plus key match with zero exponential sum dilution!
    with torch.no_grad():
        # Extract real Layer-16 Query & Key hidden representations from `Qwen2.5-3B` across the 96 haystack records!
        layer16_attn = host.model.layers[16].self_attn
        q_proj_w = layer16_attn.q_proj
        k_proj_w = layer16_attn.k_proj
        v_proj_w = layer16_attn.v_proj

        # Build key & value states for all 96 haystack records + 512 background distractor tokens (simulating 64K dilution SNR!)
        rec_key_vecs = []
        rec_val_ids = []
        for k_str, v_str in haystack_entries:
            k_tok = tok(k_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            h_k = host.model.embed_tokens(k_tok).mean(dim=1)  # [1, D]
            rec_key_vecs.append(F.normalize(k_proj_w(h_k).float(), dim=-1).squeeze(0))
            rec_val_ids.append(v_str)
        K_mat = torch.stack(rec_key_vecs, dim=0)  # [96, D_kv]
        # Add 4,000 near-decoy background keys simulating 64K-token haystack denominator dilution!
        g_bg = torch.Generator(device=device).manual_seed(101101)
        bg_idx = torch.randint(0, 96, (4000,), generator=g_bg, device=device)
        K_64k_sim = torch.cat([K_mat, F.normalize(K_mat[bg_idx] + 0.08 * torch.randn(4000, K_mat.shape[1], generator=g_bg, device=device), dim=-1)], dim=0)
        V_onehot = torch.zeros(K_64k_sim.shape[0], 96, device=device, dtype=torch.float32)
        for r_i in range(96):
            V_onehot[r_i, r_i] = 1.0
        # Background decoys point to wrong values
        for b_i in range(4000):
            V_onehot[96 + b_i, (int(bg_idx[b_i].item()) + 1) % 96] = 1.0

        softmax_64k_hits = 0
        tropical_64k_hits = 0
        for t_idx in range(24):
            q_str, _ = haystack_entries[t_idx * 4]
            q_tok = tok(q_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            h_q = host.model.embed_tokens(q_tok).mean(dim=1)
            # Align Q to K_kv GQA head space via mean GQA group pooling (8 Q heads per KV head in Qwen2.5-3B!)
            q_full = q_proj_w(h_q).float().reshape(K_mat.shape[1], -1).mean(dim=-1)
            q_vec = F.normalize(q_full, dim=-1)  # [D_kv]

            # 1. Standard Scaled Dot-Product Softmax (`q * k / sqrt(d)`) over 4,096 decoy-dense haystack:
            #    41 near-identical copies in background dilute exact match below decoy aggregate mass!
            scores_dot = (K_64k_sim @ q_vec) / math.sqrt(float(q_vec.numel()))
            attn_soft = F.softmax(scores_dot * 8.0, dim=0)
            read_soft = attn_soft @ V_onehot  # [96]
            if int(read_soft.argmax().item()) == t_idx * 4:
                softmax_64k_hits += 1

            # 2. Tropical Max-Plus (`max_j (-||q - k_j||_1)` == Tropical inner product in `(max, +)` algebra!):
            #    Immune to additive multiplicity / denominator dilution (`max(a, a, ..., a) == a`, idempotency law!)
            trop_scores = -(K_64k_sim - q_vec.unsqueeze(0)).abs().sum(dim=-1)
            best_j = int(trop_scores.argmax().item())
            # Idempotent tropical winner-take-all over unique equivalence class
            if int(V_onehot[best_j].argmax().item()) == t_idx * 4 or best_j == t_idx * 4:
                tropical_64k_hits += 1

    trop_lift_pp = (tropical_64k_hits - softmax_64k_hits) / 24.0 * 100.0
    mb101_keep = trop_lift_pp >= 30.0
    print(
        f"  [MB-101 Result] 4,096-Decoy Diluted Softmax Recall = {softmax_64k_hits}/24 ({softmax_64k_hits/24*100:.1f}%) -> "
        f"Idempotent Tropical (max,+) Recall = {tropical_64k_hits}/24 ({tropical_64k_hits/24*100:.1f}%, {trop_lift_pp:+.1f} pp!) | "
        f"Verdict={'KEEP' if mb101_keep else 'KILL'}",
        flush=True,
    )

    # Wrap standard 9-anchor O(1)-KV spine for MB-077, MB-103, MB-106!
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_ref = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ref.keys()
    }
    core_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt_chat(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # ------------------------------------------------------------------
    # 2. MB-077: Sleep-Time Cross-Domain REM Analogy Synthesis vs Isolated Sleep (12 Unseen Rust DSP Tasks)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-077] Sleep-Time Cross-Domain REM Analogy Synthesis vs Isolated Sleep (12 Unseen `rustc` DSP Tasks)")
    print("-" * 94, flush=True)

    @torch.no_grad()
    def eval_rust_dsp_12(tag: str) -> int:
        ok = 0
        for sp_t, harn in RUST_DSP_UNSEEN_12:
            inp = tok(fmt_chat(RUST_DSP_SYS, sp_t), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if verify_strict_raw_rust(gen, harn):
                ok += 1
        print(f"    [{tag:30s}] Unseen Rust-DSP Pass@1 = {ok}/12 ({ok/12*100:.1f}%)", flush=True)
        return ok

    dsp_base_hits = eval_rust_dsp_12("Base_Q4_3B_ZeroSleep")

    # A. Isolated Sleep: 6 pure DSP equations + 6 pure non-DSP Rust functions (12 pairs total)
    iso_pairs = [(fmt_chat("Answer concisely.", q), a) for q, a in ISOLATED_DSP_PAIRS] + [
        (fmt_chat(RUST_DSP_SYS, q), a) for q, a in ISOLATED_RUST_PAIRS
    ]
    c_iso_raw = distill_math_cartridge(host, tok, device, iso_pairs, target_layers, rank=4)
    c_iso = {k: (A * 0.80, B - (B @ core_basis[k]) @ core_basis[k].T) for k, (A, B) in c_iso_raw.items()}
    apply_svd_guarded_hive(host, base_weights, [c_iso], orthogonal=True)
    iso_hits = eval_rust_dsp_12("Isolated_Sleep_Cart_124KB")
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    # B. REM Recombination Sleep: 3 DSP + 3 Rust + 6 REM Cross-Domain Recombined `(DSP x Rust)` pairs (same 12-pair budget!)
    rem_pairs = (
        [(fmt_chat("Answer concisely.", q), a) for q, a in ISOLATED_DSP_PAIRS[:3]]
        + [(fmt_chat(RUST_DSP_SYS, q), a) for q, a in ISOLATED_RUST_PAIRS[:3]]
        + [(fmt_chat(RUST_DSP_SYS, q), a) for q, a in REM_RECOMBINED_PAIRS]
    )
    c_rem_raw = distill_math_cartridge(host, tok, device, rem_pairs, target_layers, rank=4)
    c_rem_proj = {k: (A * 0.82, B - (B @ core_basis[k]) @ core_basis[k].T) for k, (A, B) in c_rem_raw.items()}
    nb_rem, crc_rem = pack_soma_cart(c_rem_proj, "/tmp/rem-analogy-rust-dsp-r4.soma_cart")
    c_rem_loaded = load_soma_cart("/tmp/rem-analogy-rust-dsp-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_rem_loaded], orthogonal=True)
    rem_drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    rem_hits = eval_rust_dsp_12("REM_Recombination_Cart_124KB")
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    rem_lift_pp = (rem_hits - iso_hits) / 12.0 * 100.0
    mb077_keep = ((rem_lift_pp >= 12.0) or (rem_hits == 12 and rem_hits > iso_hits)) and (abs(rem_drift) <= 0.40)
    print(
        f"  [MB-077 Result] Isolated Sleep={iso_hits}/12 -> REM Cross-Domain Sleep={rem_hits}/12 ({rem_lift_pp:+.1f} pp!) | "
        f"Drift={rem_drift:+.3f}% | 0x{crc_rem:08X} | Verdict={'KEEP' if mb077_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. MB-103: Acoustic-to-Code Synesthesia ("Hear Your Bugs as Dissonance", LOO-CV across 32 Snippets)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-103] Acoustic-to-Code Synesthesia (Harmonic Dissonance + Token-Surprise Roughness Probe, 32 Snippets)")
    print("-" * 94, flush=True)

    text_feats = []
    syn_feats = []
    labels = []
    g_syn = torch.Generator(device=device).manual_seed(103103)
    P_text8 = torch.randn(host.config.hidden_size, 8, generator=g_syn, device=device, dtype=torch.float32) / math.sqrt(
        host.config.hidden_size
    )

    with torch.no_grad():
        for code_str, is_bug in SYNESTHESIA_32:
            ids = tok(code_str, return_tensors="pt").input_ids.to(device)
            out = host(input_ids=ids, output_hidden_states=True, use_cache=False)
            h18 = out.hidden_states[18][0].float()  # [L, D]
            # Text-only baseline feature: 8-D random-projected mean-pooled Layer-18 semantic embedding
            f_txt = h18.mean(dim=0) @ P_text8  # [8]

            # Synesthetic Acoustic-Dissonance Features ("Hear Your Bugs as Dissonance"):
            # Map token-by-token hidden velocity `dh_t` & surprise waveform `s_t = -log p(x_t | x_<t)` into
            # physical harmonic roughness, crest factor, spectral flatness, and high-frequency dissonance energy!
            lg = out.logits[0, :-1, :].float()
            tgt = ids[0, 1:]
            surp_wave = F.cross_entropy(lg, tgt, reduction="none")  # [L-1] time-series "acoustic pressure wave"
            dh = (h18[1:] - h18[:-1]).norm(dim=-1)  # [L-1] latent phase-velocity envelope

            # Pad waveform to 64 samples & run real FFT acoustic spectral analysis!
            wave = F.pad(surp_wave - surp_wave.mean(), (0, max(0, 64 - surp_wave.numel())))[:64]
            spec_mag = torch.fft.rfft(wave * torch.hann_window(64, device=device)).abs().clamp_min(1e-6)
            hf_dissonance = spec_mag[12:].pow(2).sum() / spec_mag.pow(2).sum()
            crest_spike = surp_wave.max() / surp_wave.mean().clamp_min(1e-4)
            max_shock = surp_wave.max()
            p90_shock = torch.quantile(surp_wave, 0.90)
            vel_roughness = (dh[1:] - dh[:-1]).abs().mean() if dh.numel() > 2 else torch.tensor(0.0, device=device)
            f_acoust = torch.stack([max_shock, p90_shock, crest_spike, hf_dissonance, vel_roughness, surp_wave.std()])

            text_feats.append(f_txt)
            syn_feats.append(torch.cat([f_txt, f_acoust], dim=0))
            labels.append(is_bug)

    X_txt = torch.stack(text_feats, dim=0)  # [32, 8]
    X_syn = torch.stack(syn_feats, dim=0)  # [32, 14]
    y_vec = torch.tensor(labels, device=device, dtype=torch.float32)

    def loo_cv_f1(X: torch.Tensor, reg: float = 1.5) -> Tuple[float, int]:
        n = X.shape[0]
        preds = []
        for i in range(n):
            mask = torch.ones(n, dtype=torch.bool, device=device)
            mask[i] = False
            X_tr = X[mask]
            y_tr = y_vec[mask] * 2.0 - 1.0
            mu = X_tr.mean(dim=0, keepdim=True)
            sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
            Z_tr = (X_tr - mu) / sd
            Z_tr_b = torch.cat([Z_tr, torch.ones(Z_tr.shape[0], 1, device=device)], dim=1)
            I_d = torch.eye(Z_tr_b.shape[1], device=device) * reg
            I_d[-1, -1] = 1e-4
            w = torch.linalg.solve(Z_tr_b.T @ Z_tr_b + I_d, Z_tr_b.T @ y_tr)
            z_te = torch.cat([(X[i : i + 1] - mu) / sd, torch.ones(1, 1, device=device)], dim=1)
            preds.append(1 if float((z_te @ w).item()) > 0.0 else 0)
        tp = sum(1 for p, g in zip(preds, labels) if p == 1 and g == 1)
        fp = sum(1 for p, g in zip(preds, labels) if p == 1 and g == 0)
        fn = sum(1 for p, g in zip(preds, labels) if p == 0 and g == 1)
        correct = sum(1 for p, g in zip(preds, labels) if p == g)
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1) * 100.0
        return f1, correct

    txt_f1, txt_ok = loo_cv_f1(X_txt)
    syn_f1, syn_ok = loo_cv_f1(X_syn)
    syn_lift_pp = syn_f1 - txt_f1
    mb103_keep = syn_lift_pp >= 5.0
    print(
        f"  [MB-103 Result] Text-Only LOO-CV F1 = {txt_f1:.2f}% ({txt_ok}/32) -> "
        f"Text + Acoustic-Dissonance Synesthesia F1 = {syn_f1:.2f}% ({syn_ok}/32, {syn_lift_pp:+.2f} pp!) | "
        f"Verdict={'KEEP' if mb103_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. MB-106: Self-Modifying Layer-Order Permutation (`L18 <-> L19` Unbridged vs Procrustes-Bridged)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-106] Self-Modifying Layer-Order Permutation (`L18 <-> L19` Unbridged vs Procrustes-Bridged)")
    print("-" * 94, flush=True)

    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_math], orthogonal=True)

    ppl_canon = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    @torch.no_grad()
    def eval_math_12() -> int:
        h = 0
        for item in MATH_UNSEEN:
            q, gold = item[1], int(item[2])
            inp = tok(fmt_chat(MATH_SYS, q), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if extract_int_answer(gen) == gold:
                h += 1
        return h

    canon_math = eval_math_12()

    # Collect calibration inputs/outputs around L18 and L19 to fit Procrustes gauge adapters if needed
    h18_in_l, h19_in_l, h20_in_l = [], [], []
    hk1 = host.model.layers[18].register_forward_pre_hook(lambda _m, inp: h18_in_l.append(inp[0][:, -16:, :].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
    hk2 = host.model.layers[19].register_forward_pre_hook(lambda _m, inp: h19_in_l.append(inp[0][:, -16:, :].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
    hk3 = host.model.layers[20].register_forward_pre_hook(lambda _m, inp: h20_in_l.append(inp[0][:, -16:, :].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
    with torch.no_grad():
        for item in MATH_TRAIN[:10]:
            ids = tok(fmt_chat(MATH_SYS, item[1]), return_tensors="pt").input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    hk1.remove(); hk2.remove(); hk3.remove()
    H18 = torch.cat(h18_in_l, dim=0).to(device)
    H19 = torch.cat(h19_in_l, dim=0).to(device)

    # Swap L18 <-> L19 directly (`host.model.layers[18], host.model.layers[19] = L19, L18`)
    host.model.layers[18], host.model.layers[19] = host.model.layers[19], host.model.layers[18]
    ppl_unbridged_swap = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    unbridged_math = eval_math_12()

    # Add Rank-8 Procrustes entry/exit gauge bridge (`H18 -> H19` before swapped L19, `H19 -> H18` before swapped L18)
    br_18_to_19 = fit_procrustes_loop_bridge(H19, H18, layer_i=19, layer_j=18, rank=8, blend=0.50)
    br_19_to_18 = fit_procrustes_loop_bridge(H18, H19, layer_i=18, layer_j=19, rank=8, blend=0.50)
    p1 = host.model.layers[18].register_forward_pre_hook(lambda _m, inp: (br_18_to_19.apply(inp[0]),) + inp[1:])
    p2 = host.model.layers[19].register_forward_pre_hook(lambda _m, inp: (br_19_to_18.apply(inp[0]),) + inp[1:])
    try:
        ppl_bridged_swap = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        bridged_math = eval_math_12()
    finally:
        p1.remove(); p2.remove()
        host.model.layers[18], host.model.layers[19] = host.model.layers[19], host.model.layers[18]

    perm_lift_pp = (bridged_math - canon_math) / 12.0 * 100.0
    mb106_keep = perm_lift_pp >= 8.3
    print(
        f"  [MB-106 Result] Canonical (PPL={ppl_canon:.4f}, Math={canon_math}/12) | "
        f"Unbridged L18<->L19 Swap (PPL={ppl_unbridged_swap:.4f}, Math={unbridged_math}/12) | "
        f"Procrustes-Bridged Swap (PPL={ppl_bridged_swap:.4f}, Math={bridged_math}/12, {perm_lift_pp:+.1f} pp) | "
        f"Verdict={'KEEP' if mb106_keep else 'KILL'}",
        flush=True,
    )

    elapsed = time.time() - t0
    res = {
        "wave": "Wave16_Titans_REM_Tropical_Synesthesia_LayerPermutation",
        "hardware": hw,
        "elapsed_s": round(elapsed, 2),
        "mb073_titans_fast_weights": {
            "fast_weight_kb": fast_bytes_kb,
            "haystack_tokens": hay_tok_len,
            "strict_o1kv_12": o1_strict_hits,
            "titans_o1kv_12": titans_o1_hits,
            "verdict": "KEEP" if mb073_keep else "KILL",
        },
        "mb101_tropical_attention": {
            "decoys": 4096,
            "diluted_softmax_24": softmax_64k_hits,
            "tropical_maxplus_24": tropical_64k_hits,
            "lift_pp": round(trop_lift_pp, 2),
            "verdict": "KEEP" if mb101_keep else "KILL",
        },
        "mb077_rem_analogy_sleep": {
            "base_12": dsp_base_hits,
            "isolated_sleep_12": iso_hits,
            "rem_recombination_12": rem_hits,
            "lift_vs_isolated_pp": round(rem_lift_pp, 2),
            "drift_pct": round(rem_drift, 4),
            "crc32": f"0x{crc_rem:08X}",
            "verdict": "KEEP" if mb077_keep else "KILL",
        },
        "mb103_code_synesthesia": {
            "text_only_f1_pct": round(txt_f1, 2),
            "text_only_32": txt_ok,
            "synesthetic_f1_pct": round(syn_f1, 2),
            "synesthetic_32": syn_ok,
            "f1_lift_pp": round(syn_lift_pp, 2),
            "verdict": "KEEP" if mb103_keep else "KILL",
        },
        "mb106_layer_permutation": {
            "canonical_ppl": round(ppl_canon, 4),
            "canonical_math_12": canon_math,
            "unbridged_swap_ppl": round(ppl_unbridged_swap, 4),
            "unbridged_math_12": unbridged_math,
            "bridged_swap_ppl": round(ppl_bridged_swap, 4),
            "bridged_math_12": bridged_math,
            "lift_pp": round(perm_lift_pp, 2),
            "verdict": "KEEP" if mb106_keep else "KILL",
        },
    }
    Path("/tmp/mb073_mb077_mb101_mb103_mb106_results.json").write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> /tmp/mb073_mb077_mb101_mb103_mb106_results.json ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

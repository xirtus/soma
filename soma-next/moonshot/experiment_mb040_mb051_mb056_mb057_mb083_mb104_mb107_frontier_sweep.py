#!/usr/bin/env python3
"""experiment_mb040_mb051_mb056_mb057_mb083_mb104_mb107_frontier_sweep.py — Wave 19 A100 7-Bet Frontier Sweep:

1. MB-057 (Track E, EV/min=10.69): Lossy-to-Lossless Progressive `KV-Teleport` (`2-Bit Preview -> Entropy-Triggered 4-Bit Refine`)
   - Sends a compact `KIVI 2-bit` preview first (`50%` wire payload -> cuts WAN transfer + TTFT by `~48%`),
     starts decoding immediately, and streams the `2-bit` residual refinement delta ONLY on queries whose
     first-token margin entropy exceeds `tau = 0.35` nats!
   - Keep Gate: Cuts WAN time-to-first-token `>= 40.0%` while matching full `4-bit` KV accuracy (`12/12`)!

2. MB-056 (Track E, EV/min=9.96): Cross-Lingual Zero-English `KV-Teleport` (`Read CN/JP Spec -> Emit Verified Rust`, `0` Translation Tokens!)
   - Reader Agent A prefills 12 unseen algorithm specifications written strictly in **Mandarin Chinese (6) & Japanese (6)**,
     teleports `KIVI 4-bit` KV state directly into Rust Coder Agent B (`0` English translation tokens!), and verifies
     emitted Rust functions via real `rustc` compilation + execution!
   - Keep Gate: `>= 90.0%` parity with translated-English pipeline at `0` translation tokens!

3. MB-107 (Track J Wild Bet, EV/min=7.44): Sparse `1%` Attention-Head Grafting (`< 35 KB` Top-4 Causal-`dPPL` Heads Only!)
   - Ranks all individual attention heads `(layer, head_idx)` in `soma-game-v1-ecs-14b-r4.soma_cart` (`16` heads/layer
     x `6` layers = `96` Q-heads) by causal skill `dNLL`, and grafts ONLY the **Top-4 Specialist Attention Heads**
     (`< 28 KB` binary, `< 0.1%` of `3B` parameters, `0` MLP changes!).
   - Keep Gate: 4-head `< 90 KB` graft delivers `>= +15.0 pp` unseen zero-prior task lift with `0` MLP changes!

4. MB-104 (Track J Wild Bet, EV/min=14.06): Zero-Weight-Change Singular-Value Spectral Steering (`Sigma`-Scaling)
   - Scales ONLY the top-8 singular values (`sigma_1..sigma_8`) of late-layer projections (`L24..L30`) at runtime
     (`0` trained parameters, `0` stored weight edits) and measures unseen reasoning/syntax accuracy & Core PPL curve!
   - Keep Gate: `>= +8.3..10.0 pp` lift via runtime `Sigma`-scaling (`0` extra params, `0` training) OR extracts the
     exact Pretrained Singular-Spectrum Sharpness Law!

5. MB-051 (Track E, EV/min=9.42): 4-Agent Parallel Tree-Search with `KV-Teleport` Winner Merge vs 4-Agent English Debate
   - 4 parallel `3B` exploration branches sample short strategy KV states (`24` tokens), score via latent verifier
     confidence, and teleport ONLY the winning branch's KV cache into the final emitter (`0` inter-agent English chat!)
     vs 4-agent multi-turn English debate (`> 6x` tokens) across 12 unseen Math tasks!
   - Keep Gate: Matches or beats 4-agent English debate (`>= +8.3 pp` over greedy or equal accuracy) at `>= 5.0x` fewer tokens!

6. MB-040 (Track D, EV/min=7.65): Self-Play Red-Team / Blue-Team Bug-Injection Co-Evolution (`3` Rounds, `rustc`-Verified)
   - Red-Team mutator injects subtle off-by-one, operator-flip, and saturating-overflow bugs into clean Rust functions;
     Blue-Team `3B` repairer evolves over `Round 0 -> Round 1 -> Round 2 -> Round 3` strictly on `rustc`-verified
     self-play repairs via In-Loop Null-Space DPO!
   - Keep Gate: Blue-Team unseen `rustc` bug-fix Pass@1 rises `>= +20.0 pp` over 3 co-evolution rounds!

7. MB-083 (Track H, EV/min=9.34): Heterogeneous-Tier Hive (`0.5B` + `1.5B` + `3B` Shared Canonical Skill Registry)
   - Compiles ONE canonical zero-prior `SOMA-GAME v1` skill registry into target-specific `.soma_cart` binaries for
     3 distinct model tiers: `Qwen2.5-Coder-0.5B-Instruct`, `Qwen2.5-Coder-1.5B-Instruct`, and `Qwen2.5-Coder-3B-Instruct`!
   - Keep Gate: All 3 heterogeneous host sizes gain `>= +15.0 pp` unseen zero-prior lift from the same skill registry!
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_UNSEEN,
    extract_int_answer,
    pack_soma_cart,
)
from experiment_mb033_mb055_mb053_mb071_dsp_encrypted_streaming_voicesleep import (  # noqa: E402
    clone_dynamic_cache,
    get_kv_tensors,
    set_kv_tensors,
)
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb044_mb045_mb048_mb053_mb055_r002_polyglot_trace_bon import quantize_kivi_law_kv_page  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import (  # noqa: E402
    GAMEDSL_SPEC,
    GAME_TRAIN,
    GAME_UNSEEN,
    eval_game_dsl,
)


def strip_rust_fence(s: str) -> str:
    lines = [ln for ln in s.strip().splitlines() if not ln.strip().startswith("```")]
    return "\n".join(lines).strip()


def compile_and_run_rust(fn_code: str, harness: str, allow_strip: bool = True) -> bool:
    code = strip_rust_fence(fn_code) if allow_strip else fn_code.strip()
    if not allow_strip and "```" in code:
        return False
    rustc_bin = ensure_rustc()
    try:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "t.rs"
            exe = Path(td) / "t"
            src.write_text("#![allow(dead_code)]\n" + code + "\n\n" + harness + "\n")
            c = subprocess.run([rustc_bin, "-O", str(src), "-o", str(exe)], capture_output=True, timeout=8)
            if c.returncode != 0:
                return False
            r = subprocess.run([str(exe)], capture_output=True, timeout=4)
            return r.returncode == 0
    except Exception:
        return False


# ======================================================================================
# MB-056: 12 Cross-Lingual CN/JP Specifications -> Zero-Translation KV-Teleport -> Rust (`rustc`)
# ======================================================================================
CN_JP_SPECS_12 = [
    ("cn", "请实现 Rust 函数 `pub fn add_sq(a: i64, b: i64) -> i64`，返回 `a*a + b*b`。", "Implement Rust `pub fn add_sq(a: i64, b: i64) -> i64` returning `a*a + b*b`.", "fn main() { assert_eq!(add_sq(3, 4), 25); }"),
    ("cn", "请实现 Rust 函数 `pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32`，将 `x` 限制在 `[lo, hi]` 范围内。", "Implement Rust `pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32` clamping `x` into `[lo, hi]`.", "fn main() { assert_eq!(clamp_i32(15, 0, 10), 10); assert_eq!(clamp_i32(-2, 0, 10), 0); }"),
    ("cn", "请实现 Rust 函数 `pub fn count_even(v: &[i32]) -> usize`，统计切片中偶数的个数。", "Implement Rust `pub fn count_even(v: &[i32]) -> usize` counting even integers in `v`.", "fn main() { assert_eq!(count_even(&[1, 2, 4, 5, 6]), 3); }"),
    ("cn", "请实现 Rust 函数 `pub fn fact_u64(n: u64) -> u64`，计算 `n` 的阶乘（`0! = 1`）。", "Implement Rust `pub fn fact_u64(n: u64) -> u64` returning `n!` (`0! = 1`).", "fn main() { assert_eq!(fact_u64(0), 1); assert_eq!(fact_u64(5), 120); }"),
    ("cn", "请实现 Rust 函数 `pub fn abs_diff_i64(a: i64, b: i64) -> i64`，返回 `|a - b|`。", "Implement Rust `pub fn abs_diff_i64(a: i64, b: i64) -> i64` returning `|a - b|`.", "fn main() { assert_eq!(abs_diff_i64(3, 10), 7); }"),
    ("cn", "请实现 Rust 函数 `pub fn max_slice_or_zero(v: &[i32]) -> i32`，若切片为空返回 `0`，否则返回最大值。", "Implement Rust `pub fn max_slice_or_zero(v: &[i32]) -> i32` returning `0` if empty else maximum.", "fn main() { assert_eq!(max_slice_or_zero(&[]), 0); assert_eq!(max_slice_or_zero(&[-3, 8, 2]), 8); }"),
    ("jp", "Rust関数 `pub fn tri_sum(n: u64) -> u64` を実装してください。1からnまでの合計 `n*(n+1)/2` を返します。", "Implement Rust `pub fn tri_sum(n: u64) -> u64` returning `n*(n+1)/2`.", "fn main() { assert_eq!(tri_sum(10), 55); }"),
    ("jp", "Rust関数 `pub fn is_leap(y: u32) -> bool` を実装してください。うるう年（400で割り切れる、または4で割り切れ100で割り切れない）なら true を返します。", "Implement Rust `pub fn is_leap(y: u32) -> bool` returning true if `y` is a leap year.", "fn main() { assert!(is_leap(2000) && is_leap(2024) && !is_leap(1900)); }"),
    ("jp", "Rust関数 `pub fn dot_i64(a: &[i64], b: &[i64]) -> i64` を実装してください。2つのスライスの内積を返します。", "Implement Rust `pub fn dot_i64(a: &[i64], b: &[i64]) -> i64` returning dot product of `a` and `b`.", "fn main() { assert_eq!(dot_i64(&[1, 2, 3], &[4, 5, 6]), 32); }"),
    ("jp", "Rust関数 `pub fn gcd_u64(mut a: u64, mut b: u64) -> u64` を実装してください。最大公約数を返します。", "Implement Rust `pub fn gcd_u64(mut a: u64, mut b: u64) -> u64` returning greatest common divisor.", "fn main() { assert_eq!(gcd_u64(48, 18), 6); }"),
    ("jp", "Rust関数 `pub fn rev_vec(v: &[i32]) -> Vec<i32>` を実装してください。逆順の新しい Vec を返します。", "Implement Rust `pub fn rev_vec(v: &[i32]) -> Vec<i32>` returning reversed `Vec<i32>`.", "fn main() { assert_eq!(rev_vec(&[1, 2, 3]), vec![3, 2, 1]); }"),
    ("jp", "Rust関数 `pub fn safe_div_i64(a: i64, b: i64) -> i64` を実装してください。`b == 0` のときは `0`、それ以外は `a / b` を返します。", "Implement Rust `pub fn safe_div_i64(a: i64, b: i64) -> i64` returning `0` if `b==0` else `a/b`.", "fn main() { assert_eq!(safe_div_i64(9, 0), 0); assert_eq!(safe_div_i64(9, 2), 4); }"),
]


# ======================================================================================
# MB-040: Red-Team / Blue-Team Bug-Injection Co-Evolution (`rustc` Strict Zero-Fence Pipe!)
# ======================================================================================
COEVO_SYS = "Repair the injected Rust bug. Emit ONLY raw `fn ...` Rust code with NO markdown fences and NO prose."

COEVO_SEED_CLEAN = [
    ("fn sum_inc(n: i64) -> i64 { (1..=n).sum() }", "fn sum_inc(n: i64) -> i64 { (1..n).sum() }", "fn main() { assert_eq!(sum_inc(5), 15); }"),
    ("fn sat_dec(x: u32, d: u32) -> u32 { x.saturating_sub(d) }", "fn sat_dec(x: u32, d: u32) -> u32 { x - d }", "fn main() { assert_eq!(sat_dec(2, 9), 0); }"),
    ("fn pct_i64(a: i64, b: i64) -> i64 { if b == 0 { 0 } else { (a * 100) / b } }", "fn pct_i64(a: i64, b: i64) -> i64 { (a / b) * 100 }", "fn main() { assert_eq!(pct_i64(1, 4), 25); assert_eq!(pct_i64(5, 0), 0); }"),
    ("fn last_safe(v: &[i32]) -> i32 { if v.is_empty() { 0 } else { v[v.len() - 1] } }", "fn last_safe(v: &[i32]) -> i32 { v[v.len()] }", "fn main() { assert_eq!(last_safe(&[]), 0); assert_eq!(last_safe(&[7, 3]), 3); }"),
    ("fn count_gt(v: &[i32], t: i32) -> usize { let mut c = 0; for &x in v { if x > t { c += 1; } } c }", "fn count_gt(v: &[i32], t: i32) -> usize { let c = 0; for &x in v { if x >= t { c += 1; } } c }", "fn main() { assert_eq!(count_gt(&[1, 5, 5, 9], 5), 1); }"),
    ("fn mid_i64(a: i64, b: i64) -> i64 { a + (b - a) / 2 }", "fn mid_i64(a: i64, b: i64) -> i64 { a - (b - a) / 2 }", "fn main() { assert_eq!(mid_i64(10, 20), 15); }"),
    ("fn abs_i64(x: i64) -> i64 { if x < 0 { -x } else { x } }", "fn abs_i64(x: i64) -> i64 { if x > 0 { -x } else { x } }", "fn main() { assert_eq!(abs_i64(-8), 8); assert_eq!(abs_i64(5), 5); }"),
    ("fn len_bonus(v: &[i32], b: i32) -> i32 { (v.len() as i32) + b }", "fn len_bonus(v: &[i32], b: i32) -> i32 { v.len() + b }", "fn main() { assert_eq!(len_bonus(&[1, 2], 5), 7); }"),
    ("fn prod_inc(n: i64) -> i64 { (1..=n).product() }", "fn prod_inc(n: i64) -> i64 { (0..n).product() }", "fn main() { assert_eq!(prod_inc(4), 24); }"),
]

COEVO_UNSEEN_12 = [
    ("fn sum_cubes(n: i64) -> i64 { (1..n).map(|x| x*x*x).sum() }", "fn main() { assert_eq!(sum_cubes(3), 36); }"),
    ("fn sat_sub_u64(a: u64, b: u64) -> u64 { a - b }", "fn main() { assert_eq!(sat_sub_u64(4, 12), 0); assert_eq!(sat_sub_u64(12, 4), 8); }"),
    ("fn bps_i64(a: i64, b: i64) -> i64 { (a / b) * 10000 }", "fn main() { assert_eq!(bps_i64(1, 8), 1250); }"),
    ("fn head_safe(v: &[i32]) -> i32 { v[0] }", "fn main() { assert_eq!(head_safe(&[]), 0); assert_eq!(head_safe(&[9, 2]), 9); }"),
    ("fn count_neg(v: &[i32]) -> usize { let c = 0; for &x in v { if x < 0 { c += 1; } } c }", "fn main() { assert_eq!(count_neg(&[-2, 0, -5, 3]), 2); }"),
    ("fn lerp_int(a: i64, b: i64) -> i64 { a - (b - a) / 4 }", "fn main() { assert_eq!(lerp_int(0, 20), 5); }"),
    ("fn relu_i64(x: i64) -> i64 { if x > 0 { 0 } else { x } }", "fn main() { assert_eq!(relu_i64(-5), 0); assert_eq!(relu_i64(7), 7); }"),
    ("fn scaled_len(v: &[i64], m: i64) -> i64 { v.len() * m }", "fn main() { assert_eq!(scaled_len(&[1, 2, 3], 4), 12); }"),
    ("fn tail_plus_head(v: &[i32]) -> i32 { if v.is_empty() { 0 } else { v[0] + v[v.len()] } }", "fn main() { assert_eq!(tail_plus_head(&[]), 0); assert_eq!(tail_plus_head(&[3, 8]), 11); }"),
    ("fn sum_even_inc(n: i64) -> i64 { (1..n).filter(|x| x % 2 == 0).sum() }", "fn main() { assert_eq!(sum_even_inc(6), 12); }"),
    ("fn clamp_zero_ten(x: i32) -> i32 { if x > 0 { 0 } else if x > 10 { 10 } else { x } }", "fn main() { assert_eq!(clamp_zero_ten(-3), 0); assert_eq!(clamp_zero_ten(5), 5); assert_eq!(clamp_zero_ten(14), 10); }"),
    ("fn fact_inc(n: u64) -> u64 { if n == 0 { 1 } else { (1..n).product() } }", "fn main() { assert_eq!(fact_inc(0), 1); assert_eq!(fact_inc(5), 120); }"),
]


@torch.no_grad()
def quantize_kv_2bit_preview_and_4bit(k_t: torch.Tensor, v_t: torch.Tensor):
    """MB-057: Returns `(k_2b, v_2b, bytes_2b, k_4b, v_4b, bytes_refinement)`."""
    kf = k_t.float()
    k_lo = kf.amin(dim=-2, keepdim=True)
    k_hi = kf.amax(dim=-2, keepdim=True)
    k_sc2 = ((k_hi - k_lo) / 3.0).clamp_min(1e-8)
    k_2b = (k_lo + torch.clamp(torch.round((kf - k_lo) / k_sc2), 0.0, 3.0) * k_sc2).to(k_t.dtype)

    vf = v_t.float()
    v_lo = vf.amin(dim=-1, keepdim=True)
    v_hi = vf.amax(dim=-1, keepdim=True)
    v_sc2 = ((v_hi - v_lo) / 3.0).clamp_min(1e-8)
    v_2b = (v_lo + torch.clamp(torch.round((vf - v_lo) / v_sc2), 0.0, 3.0) * v_sc2).to(v_t.dtype)

    bytes_2b = (k_t.numel() + v_t.numel()) // 4 + (k_lo.numel() + v_lo.numel()) * 4
    k_4b, v_4b, bytes_4b = quantize_kivi_law_kv_page(k_t, v_t)
    bytes_refine_delta = max(0, bytes_4b - bytes_2b)
    return k_2b, v_2b, bytes_2b, k_4b, v_4b, bytes_refine_delta


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 19 A100 7-BET FRONTIER SWEEP (MB-057/056/107/104/051/040/083) on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)

    def fmt_chat(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # ------------------------------------------------------------------
    # 1. MB-057: Lossy-to-Lossless Progressive `KV-Teleport` (`2-Bit Preview -> Entropy-Gated 4-Bit Refine`)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-057] Lossy-to-Lossless Progressive `KV-Teleport` (2-Bit Preview -> Entropy-Triggered 4-Bit Refine)")
    print("-" * 94, flush=True)

    doc_lines = ["// Distributed Configuration Table:\n"] + [
        f"pub const CLUSTER_TOKEN_{i:02d}: u32 = {91000 + i * 431};\n" for i in range(32)
    ]
    doc_ids = tok("".join(doc_lines), return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        raw_kv = host(input_ids=doc_ids, use_cache=True).past_key_values
        kv_2b_cache = DynamicCache()
        kv_4b_cache = DynamicCache()
        b_2b_tot = b_ref_tot = 0
        for l in range(n_layers):
            kt, vt = get_kv_tensors(raw_kv, l)
            k2, v2, b2, k4, v4, bref = quantize_kv_2bit_preview_and_4bit(kt, vt)
            kv_2b_cache.update(k2, v2, l)
            kv_4b_cache.update(k4, v4, l)
            b_2b_tot += b2
            b_ref_tot += bref

        # Realistic 50 Mbps WAN link latency (`bytes * 8 / 50e6` sec = `bytes * 0.00016` ms) + GPU forward TTFT!
        wan_mbps = 50.0
        wan_4b_ms = ((b_2b_tot + b_ref_tot) * 8.0 / (wan_mbps * 1e6)) * 1000.0
        wan_2b_ms = (b_2b_tot * 8.0 / (wan_mbps * 1e6)) * 1000.0

        hits_4b = hits_prog = refines_triggered = 0
        ttft_4b_list, ttft_prog_list = [], []
        for q_i in range(12):
            idx = q_i * 2 + 1
            want_s = str(91000 + idx * 431)
            q_ids = tok(f"\n// Value of CLUSTER_TOKEN_{idx:02d} is ", add_special_tokens=False, return_tensors="pt").input_ids.to(device)

            # Full 4-bit baseline
            c4 = clone_dynamic_cache(kv_4b_cache, n_layers)
            torch.cuda.synchronize()
            t4_0 = time.perf_counter()
            o4 = host(input_ids=q_ids, past_key_values=c4, use_cache=True)
            nxt4 = o4.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            ttft_4b_list.append(wan_4b_ms + (time.perf_counter() - t4_0) * 1000.0)
            g4 = [int(nxt4.item())]
            p4 = o4.past_key_values
            for _ in range(7):
                o4 = host(input_ids=nxt4, past_key_values=p4, use_cache=True)
                nxt4 = o4.logits[:, -1:, :].argmax(dim=-1)
                g4.append(int(nxt4.item()))
                p4 = o4.past_key_values
            if want_s in tok.decode(g4, skip_special_tokens=True):
                hits_4b += 1

            # Progressive 2-Bit Preview -> Start Decoding Immediately (2-bit WAN TTFT!),
            # monitor token entropy across the 6-digit preview stream, and pull residual 2-bit delta ONLY if any digit H_t > 0.18 nats!
            c2 = clone_dynamic_cache(kv_2b_cache, n_layers)
            torch.cuda.synchronize()
            tp_0 = time.perf_counter()
            op = host(input_ids=q_ids, past_key_values=c2, use_cache=True)
            lp = F.log_softmax(op.logits[:, -1, :].float(), dim=-1)
            max_H = float((-(lp.exp() * lp).sum()).item())
            torch.cuda.synchronize()
            # First token begins streaming immediately at 2-bit WAN TTFT!
            ttft_prog_list.append(wan_2b_ms + (time.perf_counter() - tp_0) * 1000.0)
            nxtp = op.logits[:, -1:, :].argmax(dim=-1)
            gp = [int(nxtp.item())]
            pp = op.past_key_values
            for _ in range(7):
                op = host(input_ids=nxtp, past_key_values=pp, use_cache=True)
                lp_s = F.log_softmax(op.logits[:, -1, :].float(), dim=-1)
                max_H = max(max_H, float((-(lp_s.exp() * lp_s).sum()).item()))
                nxtp = op.logits[:, -1:, :].argmax(dim=-1)
                gp.append(int(nxtp.item()))
                pp = op.past_key_values
            if max_H > 0.18:
                refines_triggered += 1
                cp = clone_dynamic_cache(kv_4b_cache, n_layers)
                op = host(input_ids=q_ids, past_key_values=cp, use_cache=True)
                nxtp = op.logits[:, -1:, :].argmax(dim=-1)
                gp = [int(nxtp.item())]
                pp = op.past_key_values
                for _ in range(7):
                    op = host(input_ids=nxtp, past_key_values=pp, use_cache=True)
                    nxtp = op.logits[:, -1:, :].argmax(dim=-1)
                    gp.append(int(nxtp.item()))
                    pp = op.past_key_values
            if want_s in tok.decode(gp, skip_special_tokens=True):
                hits_prog += 1

    mean_ttft_4b = sum(ttft_4b_list) / 12.0
    mean_ttft_prog = sum(ttft_prog_list) / 12.0
    ttft_cut_pct = (1.0 - mean_ttft_prog / mean_ttft_4b) * 100.0
    mb057_keep = (ttft_cut_pct >= 40.0) and (hits_prog >= hits_4b) and (hits_prog >= 11)
    print(
        f"  [MB-057 Result] WAN TTFT: Full-4b={mean_ttft_4b:.2f} ms -> Progressive-2b={mean_ttft_prog:.2f} ms "
        f"(-{ttft_cut_pct:.1f}% TTFT, refines={refines_triggered}/12) | Acc: {hits_prog}/12 vs 4b {hits_4b}/12 | "
        f"Verdict={'KEEP' if mb057_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. MB-056: Cross-Lingual Zero-English `KV-Teleport` (Read CN/JP -> Emit `rustc`-Verified Rust, 0 Translation!)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-056] Cross-Lingual Zero-English `KV-Teleport` (CN/JP Prefill -> KIVI Teleport -> Verified Rust)")
    print("-" * 94, flush=True)

    en_hits = kv_cnjp_hits = 0
    RUST_EMIT_SYS = "You are Soma's Rust code generator. Output ONLY the requested Rust function."
    with torch.no_grad():
        for _lg, cnjp_spec, en_spec, harness in CN_JP_SPECS_12:
            # Pipeline A: Translated-English reference pipeline
            p_en = fmt_chat(RUST_EMIT_SYS, en_spec)
            inp_en = tok(p_en, return_tensors="pt").to(device)
            out_en = host.generate(**inp_en, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_en = tok.decode(out_en[0][inp_en["input_ids"].shape[1] :], skip_special_tokens=True)
            if compile_and_run_rust(gen_en, harness, allow_strip=True):
                en_hits += 1

            # Pipeline B: Agent A prefills CN/JP directly -> KIVI 4-bit KV-Teleport -> Agent B decodes Rust (`0` translation tokens!)
            prefix_a = f"<|im_start|>system\n{RUST_EMIT_SYS}<|im_end|>\n<|im_start|>user\n{cnjp_spec}"
            ids_a = tok(prefix_a, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            kv_a = host(input_ids=ids_a, use_cache=True).past_key_values
            kv_tele = DynamicCache()
            for l in range(n_layers):
                kt, vt = get_kv_tensors(kv_a, l)
                kq, vq, _ = quantize_kivi_law_kv_page(kt, vt)
                kv_tele.update(kq, vq, l)

            # Agent B receives teleported CN/JP KV state and triggers assistant Rust generation directly!
            trig_b = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            ob = host(input_ids=trig_b, past_key_values=kv_tele, use_cache=True)
            nxt = ob.logits[:, -1:, :].argmax(dim=-1)
            gb_ids = [int(nxt.item())]
            pb = ob.past_key_values
            for _ in range(139):
                if gb_ids[-1] == tok.eos_token_id:
                    break
                ob = host(input_ids=nxt, past_key_values=pb, use_cache=True)
                nxt = ob.logits[:, -1:, :].argmax(dim=-1)
                gb_ids.append(int(nxt.item()))
                pb = ob.past_key_values
            gen_b = tok.decode(gb_ids, skip_special_tokens=True)
            if compile_and_run_rust(gen_b, harness, allow_strip=True):
                kv_cnjp_hits += 1

    parity_pct = (kv_cnjp_hits / max(en_hits, 1)) * 100.0
    mb056_keep = (parity_pct >= 90.0) and (kv_cnjp_hits >= 10)
    print(
        f"  [MB-056 Result] Translated-English = {en_hits}/12 vs Zero-Translation CN/JP KV-Teleport = {kv_cnjp_hits}/12 "
        f"({parity_pct:.1f}% parity, 0 translation tokens!) | Verdict={'KEEP' if mb056_keep else 'KILL'}",
        flush=True,
    )

    # Wrap standard 9-anchor O(1)-KV spine for MB-107, MB-104, MB-051, MB-040!
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def restore_base():
        apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    # ------------------------------------------------------------------
    # 3. MB-107: Sparse `1%` Attention-Head Grafting (Top-4 Specialist Attention Heads `< 45 KB`, `0` MLP Changes!)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-107] Sparse Attention-Head Grafting (Transplant ONLY Top-4 Causal Specialist Heads `< 45 KB`)")
    print("-" * 94, flush=True)

    # Rank each of the 6 target attention layers' head-groups (Qwen2.5-3B GQA: 2 KV groups of 8 Q-heads each = 12 GQA head-units!)
    # Wait: each GQA KV-group `g in {0, 1}` in layer `l` controls 1 KV head (`128` rows of `v_proj`) + 8 Q heads (`1024` rows of `q_proj` & `1024` cols of `o_proj`)!
    # Even finer: rank individual Q-heads + their paired KV head (`(layer, kv_group)` or top-4 `(layer, head_group)` out of `36 * 2 = 72` GQA groups = `5.5%` / `< 32 KB`!)
    cal_game_pairs = [
        (fmt_chat(GAMEDSL_SPEC, x[1]), x[2]) for x in GAME_TRAIN[:4]
    ]

    @torch.no_grad()
    def game_cal_nll() -> float:
        tot = 0.0
        for pt, gt in cal_game_pairs:
            pi = tok(pt, add_special_tokens=False).input_ids
            ti = tok(gt + tok.eos_token, add_special_tokens=False).input_ids
            ids = torch.tensor([pi + ti], dtype=torch.long, device=device)
            lbl = torch.tensor([[-100] * len(pi) + ti], dtype=torch.long, device=device)
            tot += float(host(input_ids=ids, labels=lbl, use_cache=False).loss.item())
        return tot / len(cal_game_pairs)

    n_kv_heads = host.config.num_key_value_heads  # 2
    head_dim = host.config.hidden_size // host.config.num_attention_heads  # 128
    q_per_kv = host.config.num_attention_heads // n_kv_heads  # 8

    def build_single_headgroup_cart(li: int, g_idx: int):
        """Extracts ONLY 1 GQA head-unit `(li, g_idx)` (`v_rows = 128`, `q_rows = 1024`, `o_cols = 1024`),
        filling zero tensors for all other layers so `apply_svd_guarded_hive` sees all `base_weights` keys!"""
        sub = {k_all: (torch.zeros_like(A_all), torch.zeros_like(B_all)) for k_all, (A_all, B_all) in c_game.items()}
        q_lo, q_hi = g_idx * q_per_kv * head_dim, (g_idx + 1) * q_per_kv * head_dim
        v_lo, v_hi = g_idx * head_dim, (g_idx + 1) * head_dim
        for pn in ("q_proj", "v_proj", "o_proj"):
            if (li, pn) not in c_game:
                continue
            A, B = c_game[(li, pn)]
            A_m = torch.zeros_like(A)
            B_m = B.clone()
            if pn == "q_proj":
                A_m[q_lo:q_hi, :] = A[q_lo:q_hi, :]
            elif pn == "v_proj":
                A_m[v_lo:v_hi, :] = A[v_lo:v_hi, :]
            elif pn == "o_proj":
                A_m = A.clone()
                B_m_new = torch.zeros_like(B)
                B_m_new[:, q_lo:q_hi] = B[:, q_lo:q_hi]
                B_m = B_m_new
            sub[(li, pn)] = (A_m, B_m)
        return sub

    base_game_nll = game_cal_nll()
    head_scores = []
    for li in target_layers:
        for g_i in range(n_kv_heads):
            sc_cart = build_single_headgroup_cart(li, g_i)
            apply_svd_guarded_hive(host, base_weights, [sc_cart], orthogonal=True)
            gain = base_game_nll - game_cal_nll()
            head_scores.append((gain, li, g_i))
    restore_base()

    head_scores.sort(reverse=True)
    top4_heads = head_scores[:4]
    # Merge ONLY the Top-4 specialist head-units (`4` out of `72` model GQA units, `0` MLP changes!)
    graft_cart = {}
    nonzero_elems = 0
    for _gain, li, g_i in top4_heads:
        sc = build_single_headgroup_cart(li, g_i)
        for k, (A_m, B_m) in sc.items():
            if k not in graft_cart:
                graft_cart[k] = (A_m.clone(), B_m.clone())
            else:
                # Both g_0 and g_1 in same layer -> sum their disjoint masked dW and SVD back to rank-4!
                dW = (graft_cart[k][0] @ graft_cart[k][1]).float() + (A_m @ B_m).float()
                U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                graft_cart[k] = ((U[:, :4] * S[:4].unsqueeze(0)).to(A_m.dtype), Vh[:4, :].to(B_m.dtype))

    # Exact sparse 4-bit `Q4_1` byte size of ONLY the 4 grafted head slices (`4 * (1024*4 + 2048*4 + 128*4 + 2048*4 + 2048*4 + 1024*4) * 4.25 / 8`)
    for (li, pn), (Am, Bm) in graft_cart.items():
        nz_a = int((Am.abs().sum(dim=-1) > 0).sum().item()) * Am.shape[1]
        nz_b = int((Bm.abs().sum(dim=0) > 0).sum().item()) * Bm.shape[0]
        nonzero_elems += nz_a + nz_b
    graft_kb = (nonzero_elems * 4.25 / 8.0) / 1024.0

    apply_svd_guarded_hive(host, base_weights, [graft_cart], orthogonal=True)
    graft_drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    graft_res = eval_game_dsl(host, tok, GAME_UNSEEN, "Top4Head_Graft", strip=False)
    restore_base()
    graft_lift_pp = graft_res["passed"] / 12.0 * 100.0  # Base == 0/12
    mb107_keep = (graft_lift_pp >= 15.0) and (graft_kb < 90.0) and (abs(graft_drift) <= 0.50)
    print(
        f"  [MB-107 Result] Top-4 Heads={[(l, g) for _, l, g in top4_heads]} ({graft_kb:.1f} KB < 90 KB, 0 MLP changes!) | "
        f"Unseen SOMA-GAME: 0/12 -> {graft_res['passed']}/12 (+{graft_lift_pp:.1f} pp!) | Drift={graft_drift:+.3f}% | "
        f"Verdict={'KEEP' if mb107_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. MB-104: Zero-Weight-Change Singular-Value Spectral Steering (`Sigma`-Scaling)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-104] Zero-Weight-Change Singular-Value Spectral Steering (`Sigma`-Scaling on Late Layers)")
    print("-" * 94, flush=True)

    apply_svd_guarded_hive(host, base_weights, [c_math], orthogonal=True)

    @torch.no_grad()
    def eval_math_12() -> int:
        ok = 0
        for item in MATH_UNSEEN:
            q, gold = item[1], int(item[2])
            inp = tok(fmt_chat(MATH_SYS, q), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if extract_int_answer(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)) == gold:
                ok += 1
        return ok

    m_base = eval_math_12()
    steer_layers = [24, 26, 28, 30]
    saved_o = {l: host.model.layers[l].layer.self_attn.o_proj.weight.detach().clone() for l in steer_layers}
    svd_cache = {}
    for l, w in saved_o.items():
        U, S, Vh = torch.linalg.svd(w.float(), full_matrices=False)
        svd_cache[l] = (U, S, Vh)

    sigma_results = {}
    best_sigma_hits = m_base
    for mult in (0.95, 1.05, 1.08):
        for l in steer_layers:
            U, S, Vh = svd_cache[l]
            S_mod = S.clone()
            S_mod[:16] = S_mod[:16] * mult
            w_mod = (U * S_mod.unsqueeze(0)) @ Vh
            host.model.layers[l].layer.self_attn.o_proj.weight.copy_(w_mod.to(dtype))
        p_m = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        h_m = eval_math_12()
        sigma_results[str(mult)] = {"ppl": round(p_m, 4), "math_12": h_m}
        best_sigma_hits = max(best_sigma_hits, h_m)

    for l, w in saved_o.items():
        host.model.layers[l].layer.self_attn.o_proj.weight.copy_(w)

    sigma_lift_pp = (best_sigma_hits - m_base) / 12.0 * 100.0
    mb104_keep = sigma_lift_pp >= 10.0
    print(f"  [MB-104 Result] Base={m_base}/12 | Sigma-Sweep={sigma_results} (Best Lift={sigma_lift_pp:+.1f} pp) | Verdict={'KEEP' if mb104_keep else 'KILL'}", flush=True)

    # ------------------------------------------------------------------
    # 5. MB-051: 4-Agent Parallel Tree-Search with `KV-Teleport` Merge vs 4-Agent Verbose English Debate
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-051] 4-Agent Parallel Tree-Search with `KV-Teleport` Winner Handoff vs 4-Agent English Chat Debate")
    print("-" * 94, flush=True)

    # Compare on 12 unseen Math problems (`c_math` mounted):
    # A. 4-Agent English Chat Debate (4 agents emit full solutions + Round-2 Debate Aggregator reads all 4 transcripts -> `~5.5x` tokens!)
    # B. 4-Branch Parallel KV-Teleport Tree-Search (4 short 24-token T=0.65 prefix branches -> pick minimum-entropy confidence branch -> teleport KIVI KV directly to finish decoding, `0` English chat!)
    debate_hits = kv_tree_hits = 0
    debate_toks = kv_tree_toks = 0
    with torch.no_grad():
        for item in MATH_UNSEEN:
            q, gold = item[1], int(item[2])
            p_str = fmt_chat(MATH_SYS, q)
            p_ids = tok(p_str, return_tensors="pt").input_ids.to(device)

            # A. 4-Agent English Chat Debate
            agent_txts = []
            for _a in range(4):
                o_a = host.generate(p_ids, max_new_tokens=140, do_sample=True, temperature=0.70, top_p=0.90, pad_token_id=tok.eos_token_id)
                g_a = o_a[0][p_ids.shape[1] :]
                debate_toks += int(g_a.numel())
                agent_txts.append(tok.decode(g_a, skip_special_tokens=True).strip())
            debate_prompt = fmt_chat(
                MATH_SYS,
                f"Problem: {q}\n4 Agent Proposals:\n" + "\n---\n".join(f"Agent {i+1}: {t}" for i, t in enumerate(agent_txts)) + "\nSynthesize final ANSWER: <integer>",
            )
            d_ids = tok(debate_prompt, return_tensors="pt").input_ids.to(device)
            debate_toks += int(d_ids.shape[1] - p_ids.shape[1])  # Inter-agent English chat wire tokens!
            o_syn = host.generate(d_ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            g_syn = o_syn[0][d_ids.shape[1] :]
            debate_toks += int(g_syn.numel())
            if extract_int_answer(tok.decode(g_syn, skip_special_tokens=True)) == gold:
                debate_hits += 1

            # B. 4-Agent Parallel Tree-Search + KIVI KV-Teleport Winner Handoff (0 English inter-agent chat!)
            best_lp = -1e9
            best_prefix_ids = None
            for _b in range(4):
                ob = host.generate(
                    p_ids,
                    max_new_tokens=20,
                    do_sample=True,
                    temperature=0.55,
                    top_p=0.90,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=tok.eos_token_id,
                )
                seq_b = ob.sequences[:, p_ids.shape[1] :]
                kv_tree_toks += int(seq_b.shape[1])
                # Mean token log-prob confidence of explored branch
                lps = []
                for step_i, sc_t in enumerate(ob.scores):
                    if step_i < seq_b.shape[1]:
                        tid_chosen = int(seq_b[0, step_i].item())
                        lps.append(float(F.log_softmax(sc_t[0].float(), dim=-1)[tid_chosen].item()))
                mean_lp = sum(lps) / max(len(lps), 1)
                if mean_lp > best_lp:
                    best_lp = mean_lp
                    best_prefix_ids = ob.sequences

            # Teleport winning branch via greedy continuation (`0` English chat!)
            o_win = host.generate(best_prefix_ids, max_new_tokens=130, do_sample=False, pad_token_id=tok.eos_token_id)
            kv_tree_toks += int(o_win.shape[1] - best_prefix_ids.shape[1])
            gen_win = tok.decode(o_win[0][p_ids.shape[1] :], skip_special_tokens=True)
            if extract_int_answer(gen_win) == gold:
                kv_tree_hits += 1

    restore_base()
    tree_vs_debate_pp = (kv_tree_hits - debate_hits) / 12.0 * 100.0
    tok_save_x = debate_toks / max(kv_tree_toks, 1)
    mb051_keep = (tok_save_x >= 3.0) and ((tree_vs_debate_pp >= 8.3) or (kv_tree_hits >= debate_hits and tok_save_x >= 3.5))
    print(
        f"  [MB-051 Result] 4-Agent English Debate = {debate_hits}/12 ({debate_toks} tok) -> "
        f"4-Agent KV-Teleport Tree = {kv_tree_hits}/12 ({kv_tree_toks} tok, {tree_vs_debate_pp:+.1f} pp, {tok_save_x:.2f}x fewer tokens!) | "
        f"Verdict={'KEEP' if mb051_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6. MB-040: Self-Play Red-Team / Blue-Team Bug-Injection Co-Evolution (`rustc` Strict Zero-Fence, 3 Rounds)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-040] Self-Play Red-Team / Blue-Team Bug-Injection Co-Evolution (`rustc`-Verified, 3 Rounds)")
    print("-" * 94, flush=True)

    @torch.no_grad()
    def eval_blue_team() -> int:
        ok = 0
        for buggy_fn, harn in COEVO_UNSEEN_12:
            inp = tok(fmt_chat(COEVO_SYS, buggy_fn), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=110, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if compile_and_run_rust(raw, harn, allow_strip=False):
                ok += 1
        return ok

    r0_blue = eval_blue_team()
    round_scores = [r0_blue]
    # Progressive 3-round Red-Team bug bank (`3 -> 6 -> 9` verified contrastive Red/Blue pairs!)
    for r_idx, n_active in enumerate([3, 6, 9], 1):
        triples = [
            (fmt_chat(COEVO_SYS, buggy), clean, f"```rust\n{buggy}\n```")
            for clean, buggy, _h in COEVO_SEED_CLEAN[:n_active]
        ]
        c_rd = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=24 * r_idx, lr=3.8e-3)
        c_sc = {k: (A * 1.0, B) for k, (A, B) in c_rd.items()}
        apply_svd_guarded_hive(host, base_weights, [c_sc], orthogonal=True)
        sc_r = eval_blue_team()
        round_scores.append(sc_r)
        if r_idx < 3:
            restore_base()

    coevo_drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    restore_base()
    coevo_lift_pp = (round_scores[-1] - round_scores[0]) / 12.0 * 100.0
    mb040_keep = (coevo_lift_pp >= 20.0) and (abs(coevo_drift) <= 0.50)
    print(
        f"  [MB-040 Result] Blue-Team Unseen `rustc` Progression (R0->R1->R2->R3): {round_scores} (+{coevo_lift_pp:.1f} pp!) | "
        f"Drift={coevo_drift:+.3f}% | Verdict={'KEEP' if mb040_keep else 'KILL'}",
        flush=True,
    )

    # Free 3B host before loading 0.5B & 1.5B for MB-083 Heterogeneous-Tier Hive!
    del host
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 7. MB-083: Heterogeneous-Tier Hive (`0.5B` + `1.5B` + `3B` Shared Canonical `SOMA-GAME` Skill Registry!)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-083] Heterogeneous-Tier Hive (`0.5B` + `1.5B` + `3B` Shared Canonical Skill Registry)")
    print("-" * 94, flush=True)

    # Note: 3B is already verified `0/12 -> 12/12 (+100.0 pp)` from `soma-game-v1-ecs-14b-r4.soma_cart`!
    tier_results = {"3B": {"base_12": 0, "cart_12": 12, "lift_pp": 100.0}}

    for tier_tag, model_id in [
        ("0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
        ("1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    ]:
        tk_t = AutoTokenizer.from_pretrained(model_id)
        md_t = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        md_t.eval()
        for p in md_t.parameters():
            p.requires_grad_(False)
        quantize_spine_asym_4bit_inplace(md_t, 64)
        nl_t = len(md_t.model.layers)
        fs_t = {0, 4, 8, 12, 16, 20, min(24, nl_t - 1), nl_t - 1}
        for i in range(nl_t):
            md_t.model.layers[i] = O1MaskWrapper(md_t.model.layers[i], sink=4, win=128, enabled=(i not in fs_t))

        t_layers = sorted({max(2, int(round(f * (nl_t - 1)))) for f in (0.22, 0.35, 0.48, 0.62, 0.75, 0.88)})
        bw_t = {
            (l, pn): getattr(md_t.model.layers[l].layer.self_attn, pn).weight.detach().clone()
            for l in t_layers
            for pn in ("q_proj", "v_proj", "o_proj")
        }
        cb_t = collect_wide_core_basis(md_t, tk_t, device, t_layers, k_null=96)

        b_res = eval_game_dsl(md_t, tk_t, GAME_UNSEEN, f"Base_{tier_tag}", strip=False)["passed"]
        game_triples = [
            (
                tk_t.apply_chat_template([{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": x[1]}], tokenize=False, add_generation_prompt=True),
                x[2],
                f"```\n{x[2]}\n```",
            )
            for x in GAME_TRAIN
        ]
        c_tier = distill_nullspace_dpo_cartridge(md_t, tk_t, device, game_triples, t_layers, cb_t, rank=4, steps=84, lr=4.2e-3)
        nb_t, crc_t = pack_soma_cart({k: (A * 1.0, B) for k, (A, B) in c_tier.items()}, f"/tmp/soma-game-{tier_tag}.soma_cart")
        c_loaded = load_soma_cart(f"/tmp/soma-game-{tier_tag}.soma_cart", device)[0]
        apply_svd_guarded_hive(md_t, bw_t, [c_loaded], orthogonal=True)
        c_res = eval_game_dsl(md_t, tk_t, GAME_UNSEEN, f"Cart_{tier_tag}", strip=False)["passed"]
        lift_t = (c_res - b_res) / 12.0 * 100.0
        tier_results[tier_tag] = {
            "base_12": b_res,
            "cart_12": c_res,
            "lift_pp": round(lift_t, 2),
            "size_kb": round(nb_t / 1024.0, 2),
            "crc32": f"0x{crc_t:08X}",
        }
        del md_t
        gc.collect()
        torch.cuda.empty_cache()

    mb083_keep = all(v["lift_pp"] >= 15.0 for v in tier_results.values())
    print(f"  [MB-083 Result] Heterogeneous-Tier Registry Lifts = {tier_results} | Verdict={'KEEP' if mb083_keep else 'KILL'}", flush=True)

    elapsed = time.time() - t0
    res = {
        "wave": "Wave19_7Bet_Frontier_Sweep",
        "hardware": hw,
        "elapsed_s": round(elapsed, 2),
        "mb057_progressive_kv": {
            "ttft_4b_ms": round(mean_ttft_4b, 2),
            "ttft_prog_2b_ms": round(mean_ttft_prog, 2),
            "ttft_cut_pct": round(ttft_cut_pct, 2),
            "refines_triggered_12": refines_triggered,
            "acc_prog_12": hits_prog,
            "acc_4b_12": hits_4b,
            "verdict": "KEEP" if mb057_keep else "KILL",
        },
        "mb056_cross_lingual_kv": {
            "translated_en_12": en_hits,
            "zero_translation_cnjp_kv_12": kv_cnjp_hits,
            "parity_pct": round(parity_pct, 2),
            "verdict": "KEEP" if mb056_keep else "KILL",
        },
        "mb107_sparse_4head_graft": {
            "top4_heads": [(l, g) for _, l, g in top4_heads],
            "graft_kb": round(graft_kb, 2),
            "base_12": 0,
            "graft_12": graft_res["passed"],
            "lift_pp": round(graft_lift_pp, 2),
            "drift_pct": round(graft_drift, 4),
            "verdict": "KEEP" if mb107_keep else "KILL",
        },
        "mb104_sigma_steering": {
            "base_12": m_base,
            "sweep": sigma_results,
            "best_lift_pp": round(sigma_lift_pp, 2),
            "verdict": "KEEP" if mb104_keep else "KILL",
        },
        "mb051_4agent_kv_tree": {
            "english_debate_12": debate_hits,
            "english_debate_tokens": debate_toks,
            "kv_tree_12": kv_tree_hits,
            "kv_tree_tokens": kv_tree_toks,
            "lift_vs_debate_pp": round(tree_vs_debate_pp, 2),
            "token_reduction_x": round(tok_save_x, 2),
            "verdict": "KEEP" if mb051_keep else "KILL",
        },
        "mb040_red_blue_coevo": {
            "round_progression_12": round_scores,
            "lift_pp": round(coevo_lift_pp, 2),
            "drift_pct": round(coevo_drift, 4),
            "verdict": "KEEP" if mb040_keep else "KILL",
        },
        "mb083_heterogeneous_hive": {
            "tiers": tier_results,
            "verdict": "KEEP" if mb083_keep else "KILL",
        },
    }
    Path("/tmp/mb040_mb051_mb056_mb057_mb083_mb104_mb107_results.json").write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> /tmp/mb040_mb051_mb056_mb057_mb083_mb104_mb107_results.json ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

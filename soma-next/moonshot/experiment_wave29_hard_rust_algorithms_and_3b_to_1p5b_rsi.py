#!/usr/bin/env python3
"""experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi.py — Wave 29 Colab Fast RSI Frontier:

Tests TWO crucial Local-Fast-RSI scaling laws on Colab GPU:
  1. MB-187 (`0.80 GB Q4_1 1.5B` Ultra-Light Monotone RSI Engine):
     - On a 16 GB M5 Mac running a large Rust game project, `0.80 GB Q4_1 1.5B` leaves 15+ GB free!
     - Runs 2-Gen Monotone `ZeroRegressionMountGuard` RSI (`0` human labels, `0` external teacher) on
       `Qwen/Qwen2.5-Coder-1.5B-Instruct` `Q4_1` across `RSI_TRAIN_16` -> `RSI_UNSEEN_16`!
     - Keep Gate: `0.80 GB 1.5B` self-improves `>= +43.75 pp` (`>= +7/16`) at `<= +0.30%` Core drift!

  2. MB-188 (From-Scratch Hard Rust Algorithm Synthesis via `1.55 GB Q4_1 3B` Self-Play + `CoT-Proxy`):
     - Evaluates 12 unseen from-scratch algorithmic Rust functions (`kadane_max_subarray`, `binary_search_idx`,
       `merge_intervals`, `rle_encode`, `valid_parens`, `two_sum_sorted`, etc.) compiled & executed via `rustc --test`!
     - Compares `Pristine Q4_1 3B` vs `RSI-SelfPlay + CoT-Proxy 3B` (`0` human labels).
     - Keep Gate: `>= +16.7 pp` (`>= +2/12`) unseen from-scratch algorithm Pass@1 lift at `<= +0.30%` Core drift!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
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
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)

ALGO_SYS = (
    "Implement the requested Rust function cleanly. "
    "Emit ONLY raw Rust `pub fn ...` code with ZERO markdown fences and ZERO prose."
)

ALGO_TRAIN_8 = [
    ("Write `pub fn prefix_sums(v: &[i64]) -> Vec<i64>` returning running cumulative sums (`vec![]` if empty).", "#[test] fn t() { assert_eq!(prefix_sums(&[]), vec![]); assert_eq!(prefix_sums(&[2, -1, 4]), vec![2, 1, 5]); }"),
    ("Write `pub fn gcd_u64(mut a: u64, mut b: u64) -> u64` returning greatest common divisor.", "#[test] fn t() { assert_eq!(gcd_u64(48, 18), 6); assert_eq!(gcd_u64(0, 9), 9); }"),
    ("Write `pub fn is_palindrome(s: &str) -> bool` checking byte-level palindrome.", "#[test] fn t() { assert!(is_palindrome(\"racecar\") && is_palindrome(\"\") && !is_palindrome(\"rust\")); }"),
    ("Write `pub fn count_peaks(v: &[i32]) -> usize` counting `0 < i < v.len()-1` with `v[i] > v[i-1] && v[i] > v[i+1]`.", "#[test] fn t() { assert_eq!(count_peaks(&[1, 5, 2, 6, 1]), 2); assert_eq!(count_peaks(&[1, 2]), 0); }"),
    ("Write `pub fn rotate_left(v: &[i32], k: usize) -> Vec<i32>` returning `v` rotated left by `k % v.len()` (`vec![]` if empty).", "#[test] fn t() { assert_eq!(rotate_left(&[], 3), vec![]); assert_eq!(rotate_left(&[1, 2, 3, 4], 6), vec![3, 4, 1, 2]); }"),
    ("Write `pub fn dedup_sorted(v: &[i32]) -> Vec<i32>` returning unique elements from a sorted slice.", "#[test] fn t() { assert_eq!(dedup_sorted(&[1, 1, 2, 3, 3, 3]), vec![1, 2, 3]); assert_eq!(dedup_sorted(&[]), vec![]); }"),
    ("Write `pub fn dot_i64(a: &[i64], b: &[i64]) -> i64` summing `a[i]*b[i]` up to `min(a.len(), b.len())`.", "#[test] fn t() { assert_eq!(dot_i64(&[1, 2, 3], &[4, 5]), 14); }"),
    ("Write `pub fn fib_iter(n: usize) -> u64` returning `F_n` (`F_0=0, F_1=1`) iteratively.", "#[test] fn t() { assert_eq!(fib_iter(0), 0); assert_eq!(fib_iter(10), 55); }"),
]

ALGO_UNSEEN_12 = [
    ("Write `pub fn kadane_max(v: &[i64]) -> i64` returning maximum non-empty subarray sum (`0` if `v` is empty).", "#[test] fn t() { assert_eq!(kadane_max(&[]), 0); assert_eq!(kadane_max(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), 6); assert_eq!(kadane_max(&[-5, -2, -9]), -2); }"),
    ("Write `pub fn bsearch_idx(v: &[i32], target: i32) -> i32` returning index of `target` in sorted `v` or `-1`.", "#[test] fn t() { assert_eq!(bsearch_idx(&[1, 3, 5, 8], 5), 2); assert_eq!(bsearch_idx(&[1, 3, 5], 4), -1); assert_eq!(bsearch_idx(&[], 1), -1); }"),
    ("Write `pub fn merge_intervals(iv: &[(i32, i32)]) -> Vec<(i32, i32)>` merging overlapping sorted/unsorted `[start, end]` intervals.", "#[test] fn t() { assert_eq!(merge_intervals(&[(1, 3), (2, 6), (8, 10)]), vec![(1, 6), (8, 10)]); assert_eq!(merge_intervals(&[]), vec![]); }"),
    ("Write `pub fn rle_encode(v: &[i32]) -> Vec<(i32, usize)>` run-length encoding consecutive runs.", "#[test] fn t() { assert_eq!(rle_encode(&[4, 4, 2, 4]), vec![(4, 2), (2, 1), (4, 1)]); assert_eq!(rle_encode(&[]), vec![]); }"),
    ("Write `pub fn valid_parens(s: &str) -> bool` checking balanced `()`, `[]`, `{}`.", "#[test] fn t() { assert!(valid_parens(\"({[]})\") && !valid_parens(\"([)]\")); }"),
    ("Write `pub fn two_sum_sorted(v: &[i32], target: i32) -> bool` checking if two distinct indices sum to `target`.", "#[test] fn t() { assert!(two_sum_sorted(&[1, 2, 4, 7], 9) && !two_sum_sorted(&[1, 2, 4], 8)); }"),
    ("Write `pub fn max_window_k(v: &[i32], k: usize) -> Vec<i32>` returning max of each contiguous window of size `k` (`vec![]` if `k==0 || k>v.len()`).", "#[test] fn t() { assert_eq!(max_window_k(&[1, 3, -1, -3, 5, 3], 3), vec![3, 3, 5, 5]); assert_eq!(max_window_k(&[1], 2), vec![]); }"),
    ("Write `pub fn majority_elem(v: &[i32]) -> i32` returning the element appearing `> v.len()/2` times (`0` if empty).", "#[test] fn t() { assert_eq!(majority_elem(&[2, 2, 1, 2, 3, 2]), 2); assert_eq!(majority_elem(&[]), 0); }"),
    ("Write `pub fn lcm_u64(a: u64, b: u64) -> u64` returning least common multiple (`0` if either is `0`).", "#[test] fn t() { assert_eq!(lcm_u64(12, 18), 36); assert_eq!(lcm_u64(0, 5), 0); }"),
    ("Write `pub fn missing_num(v: &[usize]) -> usize` returning the single missing integer from `0..=v.len()`.", "#[test] fn t() { assert_eq!(missing_num(&[3, 0, 1]), 2); assert_eq!(missing_num(&[]), 0); }"),
    ("Write `pub fn is_anagram(a: &str, b: &str) -> bool` checking ASCII lowercase anagram.", "#[test] fn t() { assert!(is_anagram(\"listen\", \"silent\") && !is_anagram(\"rat\", \"car\")); }"),
    ("Write `pub fn trap_water_simple(h: &[i32]) -> i32` computing trapped rainwater (`0` if `h.len() < 3`).", "#[test] fn t() { assert_eq!(trap_water_simple(&[0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]), 6); assert_eq!(trap_water_simple(&[2, 1]), 0); }"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 29 ULTRA-LIGHT `0.8 GB 1.5B` RSI (`MB-187`) + FROM-SCRATCH ALGO SYNTHESIS (`MB-188`) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()

    # 1. MB-187: `0.80 GB Q4_1 1.5B` Monotone Self-Play RSI
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tk15 = AutoTokenizer.from_pretrained(HOST_1P5B)
    md15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md15.eval()
    for p in md15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md15, 64)
    nl15 = len(md15.model.layers)  # 28
    fs15 = {0, 4, 8, 12, 16, 20, 24, nl15 - 1}
    for i in range(nl15):
        md15.model.layers[i] = O1MaskWrapper(md15.model.layers[i], sink=4, win=128, enabled=(i not in fs15))

    base_ppl15 = eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS)
    tl15 = [6, 10, 14, 18, 22, 25]
    bw15 = {(l, pn): getattr(md15.model.layers[l].layer.self_attn, pn).weight.detach().clone() for l in tl15 for pn in ("q_proj", "v_proj", "o_proj")}
    cb15 = collect_wide_core_basis(md15, tk15, device, tl15, k_null=96)

    def fmt15(sys_p: str, usr_p: str) -> str:
        return tk15.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval15_unseen() -> int:
        ok = 0
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tk15(fmt15(RSI_RUST_SYS, buggy), return_tensors="pt").to(device)
            out = md15.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tk15.eos_token_id)
            if run_rustc_test(tk15.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        return ok

    base15_16 = eval15_unseen()
    triples15: List[Tuple[str, str, str]] = []
    seen15 = set()
    for _gen in (1, 2):
        with torch.no_grad():
            for tid, buggy, harn in RSI_TRAIN_16:
                pt = fmt15(RSI_RUST_SYS, buggy)
                inp = tk15(pt, return_tensors="pt").to(device)
                og = md15.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tk15.eos_token_id)
                rg = tk15.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                okg, errg = run_rustc_test(rg, harn, allow_strip=False)
                neg = f"```rust\n{buggy}\n```" if okg else rg
                win: Optional[str] = rg if okg else None
                if win is None:
                    ind = tk15(fmt15(RSI_RUST_SYS, f"{buggy}\n// Error: {errg}\n// Fix with zero fences."), return_tensors="pt").to(device)
                    for ki in range(4):
                        si = ind if ki == 0 else inp
                        oc = md15.generate(**si, max_new_tokens=128, do_sample=(ki > 0), temperature=0.72 if ki > 0 else 1.0, top_p=0.92, pad_token_id=tk15.eos_token_id)
                        cand = "\n".join(ln for ln in tk15.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                        if run_rustc_test(cand, harn, allow_strip=False)[0]:
                            win = cand
                            break
                if win is not None and tid not in seen15:
                    seen15.add(tid)
                    triples15.append((pt, win, neg))
                    if "```" not in neg:
                        triples15.append((pt, win, f"```rust\n{win}\n```"))
        if triples15:
            c15 = distill_nullspace_dpo_cartridge(md15, tk15, device, triples15, tl15, cb15, rank=4, steps=56, lr=3.8e-3)
            apply_svd_guarded_hive(md15, bw15, [{k: (A * 0.80, B) for k, (A, B) in c15.items()}], orthogonal=True)

    drift15 = (eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl15) / base_ppl15 * 100.0
    after15_16 = eval15_unseen()
    lift15_pp = (after15_16 - base15_16) / 16.0 * 100.0
    mb187_keep = (lift15_pp >= 43.75) and (drift15 <= 0.30)
    print(f"  [MB-187 Result] 0.80 GB Q4_1 1.5B RSI: {base15_16}/16 -> {after15_16}/16 ({lift15_pp:+.1f} pp!) | Drift={drift15:+.4f}% | Verdict={'KEEP' if mb187_keep else 'KILL'}", flush=True)

    del md15
    gc.collect()
    torch.cuda.empty_cache()

    # 2. MB-188: From-Scratch Hard Rust Algorithm Synthesis (`ALGO_UNSEEN_12`) on `1.55 GB Q4_1 3B`
    tk3 = AutoTokenizer.from_pretrained(HOST_3B)
    md3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md3.eval()
    for p in md3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md3, 64)
    nl3 = len(md3.model.layers)
    fs3 = {0, 4, 8, 12, 16, 20, 24, 28, nl3 - 1}
    for i in range(nl3):
        md3.model.layers[i] = O1MaskWrapper(md3.model.layers[i], sink=4, win=128, enabled=(i not in fs3))

    base_ppl3 = eval_ppl(md3, tk3, device, eval_gate.HELD_OUT_DOMAINS)
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    tl3 = sorted({k[0] for k in c_cot.keys()})
    bw3 = {key: getattr(md3.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_cot.keys()}
    cb3 = collect_wide_core_basis(md3, tk3, device, tl3, k_null=160)

    def fmt3(sys_p: str, usr_p: str) -> str:
        return tk3.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_algo12() -> int:
        ok = 0
        for sp, harn in ALGO_UNSEEN_12:
            inp = tk3(fmt3(ALGO_SYS, sp), return_tensors="pt").to(device)
            out = md3.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tk3.eos_token_id)
            if run_rustc_test(tk3.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        return ok

    algo_base = eval_algo12()
    # Self-play harvest on ALGO_TRAIN_8 (0 human solutions!)
    algo_triples: List[Tuple[str, str, str]] = []
    with torch.no_grad():
        for sp, harn in ALGO_TRAIN_8:
            pt = fmt3(ALGO_SYS, sp)
            inp = tk3(pt, return_tensors="pt").to(device)
            og = md3.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tk3.eos_token_id)
            rg = tk3.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            okg, errg = run_rustc_test(rg, harn, allow_strip=False)
            neg = f"```rust\n{rg}\n```" if okg else rg
            win = rg if okg else None
            if win is None:
                ind = tk3(fmt3(ALGO_SYS, f"{sp}\n// Error: {errg}\n// Emit raw `pub fn ...` only."), return_tensors="pt").to(device)
                for ki in range(5):
                    si = ind if ki == 0 else inp
                    oc = md3.generate(**si, max_new_tokens=192, do_sample=(ki > 0), temperature=0.72 if ki > 0 else 1.0, top_p=0.92, pad_token_id=tk3.eos_token_id)
                    cand = "\n".join(ln for ln in tk3.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_rustc_test(cand, harn, allow_strip=False)[0]:
                        win = cand
                        break
            if win is not None:
                algo_triples.append((pt, win, neg))
                if "```" not in neg:
                    algo_triples.append((pt, win, f"```rust\n{win}\n```"))

    c_algo = distill_nullspace_dpo_cartridge(md3, tk3, device, algo_triples, tl3, cb3, rank=4, steps=64, lr=3.6e-3) if algo_triples else {}
    carts_3 = ([{k: (A * 0.80, B) for k, (A, B) in c_algo.items()}] if c_algo else []) + [c_cot]
    apply_svd_guarded_hive(md3, bw3, carts_3, orthogonal=True)
    drift3 = (eval_ppl(md3, tk3, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl3) / base_ppl3 * 100.0
    algo_after = eval_algo12()
    apply_svd_guarded_hive(md3, bw3, [], orthogonal=True)

    algo_lift_pp = (algo_after - algo_base) / 12.0 * 100.0
    mb188_keep = (algo_lift_pp >= 16.6) and (drift3 <= 0.30)
    print(f"  [MB-188 Result] From-Scratch Rust Algos: {algo_base}/12 -> {algo_after}/12 ({algo_lift_pp:+.1f} pp, harvested={len(algo_triples)//2}/8!) | Drift={drift3:+.4f}% | Verdict={'KEEP' if mb188_keep else 'KILL'}", flush=True)

    out = {
        "wave": "Wave29_UltraLight_1p5B_RSI_And_FromScratch_Rust_Algos",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb187_1p5b_rsi": {
            "base_16": base15_16,
            "rsi_16": after15_16,
            "lift_pp": round(lift15_pp, 2),
            "drift_pct": round(drift15, 4),
            "verdict": "KEEP" if mb187_keep else "KILL",
        },
        "mb188_from_scratch_rust_algos": {
            "base_12": algo_base,
            "rsi_cotproxy_12": algo_after,
            "lift_pp": round(algo_lift_pp, 2),
            "drift_pct": round(drift3, 4),
            "verdict": "KEEP" if mb188_keep else "KILL",
        },
    }
    Path("/tmp/wave29_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved -> /tmp/wave29_rsi_results.json ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

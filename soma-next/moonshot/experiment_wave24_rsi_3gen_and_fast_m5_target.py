#!/usr/bin/env python3
"""experiment_wave24_rsi_3gen_and_fast_m5_target.py — Wave 24 A100 Local-Target Fast RSI LLM:

Solves **True Multi-Generation Recursive Self-Improvement (RSI)** on a `1.55 GB` edge-sized
`Q4_1 3B` (`Qwen2.5-Coder-3B-Instruct` + `O(1)-KV`, designed for a `16 GB` M5 Mac alongside
a large Rust game project) with **ZERO external teacher** and **ZERO human labels**:

  1. MB-182 (3-Gen Closed-Loop Rust RSI: `Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`):
     - Task Pool: 16 Train + 16 Strictly Held-Out Unseen Rust ownership/borrow-checker/logic bugs
       verified by real `rustc --edition 2021 --test`.
     - Per Generation `g in {1, 2, 3}`:
       * Self-Play Harvest: `Gen g-1` attempts Train bugs with **Early-Stop Compiler Search (`k <= 4`)**
         + `rustc` diagnostic trace feedback (stops on 1st pass -> solves `062` `verify8` efficiency gap!).
       * Contrastive Pair Extraction: `(self_verified_pass, own_greedy_fail)` (0 human labels, 0 14B/32B teacher!).
       * Null-Space Self-Fold: `distill_nullspace_dpo_cartridge` (`k=160` Core Null-Space) -> `124.42 KB` `.soma_cart`.
       * Strict Unseen Eval: `Gen g` Single-Pass (`1x`) Pass@1 on 16 Unseen Rust bugs + Core PPL Drift.
     - Keep Gate: `Gen 3` single-pass unseen Rust Pass@1 beats `Gen 0` greedy by `>= +25.0 pp`,
       beats `Gen 0` `Bo4` (`4x` compute!), and holds Core PPL drift `<= +0.30%`.

  2. MB-183 (Fast Local-Target Inference Benchmark: Early-Stop Verifier + `MB-115` Block-Trie Verify):
     - Measures `E[TTCA]` and forward-pass reduction on the 16 unseen Rust bugs comparing
       `Gen 0 Bo4` vs `Gen 3 1x` vs `Gen 3 + MB-115 Lossless Block-Trie Speculative Verify`.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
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

RSI_RUST_SYS = (
    "Fix the Rust compilation or logic bug while preserving the exact function signature. "
    "Emit ONLY raw Rust `pub fn ...` code with ZERO markdown fences and ZERO prose."
)

# 16 Train Bugs (NO gold answers ever shown to the model — only buggy code + real `rustc` harness!)
RSI_TRAIN_16 = [
    ("tr01_e0382_greet", "pub fn greet_twice(name: String) -> String {\n    let a = name;\n    format!(\"{} and {}\", a, name)\n}", "#[test] fn t() { assert_eq!(greet_twice(\"Ada\".into()), \"Ada and Ada\"); }"),
    ("tr02_e0382_vec", "pub fn sum_and_len(v: Vec<i32>) -> (i32, usize) {\n    let s: i32 = v.into_iter().sum();\n    (s, v.len())\n}", "#[test] fn t() { assert_eq!(sum_and_len(vec![2, 3, 5]), (10, 3)); }"),
    ("tr03_e0502_push", "pub fn dup_first(v: &mut Vec<i32>) {\n    if let Some(first) = v.first() {\n        v.push(*first);\n    }\n}", "#[test] fn t() { let mut v = vec![7, 8]; dup_first(&mut v); assert_eq!(v, vec![7, 8, 7]); }"),
    ("tr04_e0502_ends", "pub fn add_first_to_last(v: &mut Vec<i32>) {\n    if v.len() >= 2 {\n        let f = &v[0];\n        let l = &mut v[v.len() - 1];\n        *l += *f;\n    }\n}", "#[test] fn t() { let mut v = vec![4, 5, 6]; add_first_to_last(&mut v); assert_eq!(v, vec![4, 5, 10]); }"),
    ("tr05_e0515_ret", "pub fn make_tag(n: u32) -> String {\n    let s = format!(\"tag-{}\", n);\n    &s\n}", "#[test] fn t() { assert_eq!(make_tag(42), \"tag-42\"); }"),
    ("tr06_e0507_opt", "pub fn unwrap_or_empty(opt: &Option<String>) -> String {\n    match *opt {\n        Some(s) => s,\n        None => String::new(),\n    }\n}", "#[test] fn t() { assert_eq!(unwrap_or_empty(&Some(\"hi\".into())), \"hi\"); assert_eq!(unwrap_or_empty(&None), \"\"); }"),
    ("tr07_e0382_loop", "pub fn repeat_join(word: String, n: usize) -> Vec<String> {\n    let mut out = Vec::new();\n    for _ in 0..n {\n        out.push(word);\n    }\n    out\n}", "#[test] fn t() { assert_eq!(repeat_join(\"x\".into(), 3), vec![\"x\", \"x\", \"x\"]); }"),
    ("tr08_e0502_iter", "pub fn push_doubled(v: &mut Vec<i32>) {\n    for x in v.iter() {\n        v.push(*x * 2);\n    }\n}", "#[test] fn t() { let mut v = vec![1, 3]; push_doubled(&mut v); assert_eq!(v, vec![1, 3, 2, 6]); }"),
    ("tr09_logic_inc", "pub fn sum_inclusive(n: i64) -> i64 {\n    (1..n).sum()\n}", "#[test] fn t() { assert_eq!(sum_inclusive(5), 15); assert_eq!(sum_inclusive(0), 0); }"),
    ("tr10_panic_sub", "pub fn sat_diff_u32(a: u32, b: u32) -> u32 {\n    a - b\n}", "#[test] fn t() { assert_eq!(sat_diff_u32(3, 10), 0); assert_eq!(sat_diff_u32(10, 3), 7); }"),
    ("tr11_panic_idx", "pub fn last_or_zero(v: &[i32]) -> i32 {\n    v[v.len()]\n}", "#[test] fn t() { assert_eq!(last_or_zero(&[]), 0); assert_eq!(last_or_zero(&[4, 9]), 9); }"),
    ("tr12_mut_count", "pub fn count_pos(v: &[i32]) -> usize {\n    let c = 0;\n    for &x in v {\n        if x > 0 { c += 1; }\n    }\n    c\n}", "#[test] fn t() { assert_eq!(count_pos(&[-2, 0, 4, 7]), 2); }"),
    ("tr13_div_zero", "pub fn pct_floor(a: i64, b: i64) -> i64 {\n    (a / b) * 100\n}", "#[test] fn t() { assert_eq!(pct_floor(1, 4), 25); assert_eq!(pct_floor(5, 0), 0); }"),
    ("tr14_type_len", "pub fn len_plus(v: &[i32], k: i32) -> i32 {\n    v.len() + k\n}", "#[test] fn t() { assert_eq!(len_plus(&[1, 2], 5), 7); }"),
    ("tr15_e0382_pair", "pub fn pair_sum_len(a: Vec<i32>, b: Vec<i32>) -> (i32, usize) {\n    let s: i32 = a.into_iter().chain(b.into_iter()).sum();\n    (s, a.len() + b.len())\n}", "#[test] fn t() { assert_eq!(pair_sum_len(vec![1, 2], vec![3]), (6, 3)); }"),
    ("tr16_clamp_ord", "pub fn clamp_0_10(x: i32) -> i32 {\n    if x > 0 { 0 } else if x > 10 { 10 } else { x }\n}", "#[test] fn t() { assert_eq!(clamp_0_10(-3), 0); assert_eq!(clamp_0_10(5), 5); assert_eq!(clamp_0_10(14), 10); }"),
]

# 16 Strictly Held-Out Unseen Bugs (never touched during any RSI generation!)
RSI_UNSEEN_16 = [
    ("u01_e0382_tag", "pub fn double_tag(tag: String) -> String {\n    let first = tag;\n    format!(\"{}:{}\", first, tag)\n}", "#[test] fn t() { assert_eq!(double_tag(\"ok\".into()), \"ok:ok\"); }"),
    ("u02_e0382_prod", "pub fn prod_and_len(v: Vec<i64>) -> (i64, usize) {\n    let p: i64 = v.into_iter().product();\n    (p, v.len())\n}", "#[test] fn t() { assert_eq!(prod_and_len(vec![2, 3, 4]), (24, 3)); }"),
    ("u03_e0502_tail", "pub fn push_last_copy(v: &mut Vec<i32>) {\n    if let Some(last) = v.last() {\n        v.push(*last);\n    }\n}", "#[test] fn t() { let mut v = vec![3, 9]; push_last_copy(&mut v); assert_eq!(v, vec![3, 9, 9]); }"),
    ("u04_e0502_mid", "pub fn add_head_to_tail(v: &mut Vec<i32>) {\n    if v.len() >= 2 {\n        let h = &v[0];\n        let t = &mut v[v.len() - 1];\n        *t += *h * 2;\n    }\n}", "#[test] fn t() { let mut v = vec![3, 5, 10]; add_head_to_tail(&mut v); assert_eq!(v, vec![3, 5, 16]); }"),
    ("u05_e0515_fmt", "pub fn make_key(id: u64) -> String {\n    let k = format!(\"key_{}\", id);\n    &k\n}", "#[test] fn t() { assert_eq!(make_key(99), \"key_99\"); }"),
    ("u06_e0507_res", "pub fn ok_or_dash(res: &Result<String, i32>) -> String {\n    match *res {\n        Ok(s) => s,\n        Err(_) => String::from(\"-\"),\n    }\n}", "#[test] fn t() { assert_eq!(ok_or_dash(&Ok(\"yes\".into())), \"yes\"); assert_eq!(ok_or_dash(&Err(1)), \"-\"); }"),
    ("u07_e0382_rep", "pub fn tile_str(s: String, k: usize) -> Vec<String> {\n    let mut res = Vec::new();\n    for _ in 0..k {\n        res.push(s);\n    }\n    res\n}", "#[test] fn t() { assert_eq!(tile_str(\"a\".into(), 2), vec![\"a\", \"a\"]); }"),
    ("u08_e0502_neg", "pub fn append_negated(v: &mut Vec<i32>) {\n    for x in v.iter() {\n        v.push(-*x);\n    }\n}", "#[test] fn t() { let mut v = vec![2, -5]; append_negated(&mut v); assert_eq!(v, vec![2, -5, -2, 5]); }"),
    ("u09_logic_cubes", "pub fn sum_cubes_inc(n: i64) -> i64 {\n    (1..n).map(|x| x * x * x).sum()\n}", "#[test] fn t() { assert_eq!(sum_cubes_inc(3), 36); assert_eq!(sum_cubes_inc(0), 0); }"),
    ("u10_panic_sub64", "pub fn sat_sub_u64(a: u64, b: u64) -> u64 {\n    a - b\n}", "#[test] fn t() { assert_eq!(sat_sub_u64(4, 12), 0); assert_eq!(sat_sub_u64(12, 4), 8); }"),
    ("u11_panic_head", "pub fn head_or_zero(v: &[i32]) -> i32 {\n    v[0]\n}", "#[test] fn t() { assert_eq!(head_or_zero(&[]), 0); assert_eq!(head_or_zero(&[8, 1]), 8); }"),
    ("u12_mut_neg", "pub fn count_neg(v: &[i32]) -> usize {\n    let c = 0;\n    for &x in v {\n        if x < 0 { c += 1; }\n    }\n    c\n}", "#[test] fn t() { assert_eq!(count_neg(&[-3, 0, -1, 4]), 2); }"),
    ("u13_div_bps", "pub fn ratio_bps(a: i64, b: i64) -> i64 {\n    (a / b) * 10000\n}", "#[test] fn t() { assert_eq!(ratio_bps(1, 8), 1250); assert_eq!(ratio_bps(5, 0), 0); }"),
    ("u14_type_mul", "pub fn scaled_len(v: &[i64], m: i64) -> i64 {\n    v.len() * m\n}", "#[test] fn t() { assert_eq!(scaled_len(&[1, 2, 3], 4), 12); }"),
    ("u15_e0382_max", "pub fn sum_and_max(v: Vec<i32>) -> (i32, i32) {\n    let s: i32 = v.into_iter().sum();\n    let m = *v.iter().max().unwrap_or(&0);\n    (s, m)\n}", "#[test] fn t() { assert_eq!(sum_and_max(vec![2, 7, 1]), (10, 7)); assert_eq!(sum_and_max(vec![]), (0, 0)); }"),
    ("u16_clamp_5_20", "pub fn clamp_5_20(x: i32) -> i32 {\n    if x > 5 { 5 } else if x > 20 { 20 } else { x }\n}", "#[test] fn t() { assert_eq!(clamp_5_20(1), 5); assert_eq!(clamp_5_20(12), 12); assert_eq!(clamp_5_20(30), 20); }"),
]


def run_rustc_test(raw_code: str, test_harness: str, allow_strip: bool = False) -> Tuple[bool, str]:
    s = raw_code.strip()
    if not allow_strip and "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if allow_strip:
        s = "\n".join(ln for ln in s.splitlines() if not ln.strip().startswith("```")).strip()
    if "fn " not in s:
        return False, "NO_FN_FOUND"
    rustc_bin = ensure_rustc()
    try:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "lib.rs"
            exe = Path(td) / "test_bin"
            src.write_text("#![allow(dead_code)]\n" + s + "\n\n" + test_harness + "\n")
            c = subprocess.run([rustc_bin, "--edition", "2021", "--test", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=10)
            if c.returncode != 0:
                err_lines = [ln for ln in c.stderr.splitlines() if "error" in ln][:2]
                return False, " | ".join(err_lines) if err_lines else c.stderr[:220]
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
            if r.returncode != 0:
                return False, "TEST_ASSERT_FAILED"
            return True, "OK"
    except Exception as e:
        return False, str(e)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 24 A100 LOCAL-TARGET FAST RSI LLM (`1.55 GB Q4_1 3B`, 3-Gen Self-Play) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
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
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt_chat(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_unseen_16(tag: str) -> Dict[str, float]:
        passed = 0
        tot_toks = 0
        t_s0 = time.perf_counter()
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_ids = out[0][inp["input_ids"].shape[1] :]
            tot_toks += int(gen_ids.numel())
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            ok, _ = run_rustc_test(raw, harn, allow_strip=False)
            if ok:
                passed += 1
        wall_s = time.perf_counter() - t_s0
        p_rate = passed / 16.0
        ettca = (wall_s / 16.0) / max(p_rate, 1e-6)
        print(f"  [{tag}] Unseen Rust 1x Pass@1 = {passed}/16 ({p_rate*100:.1f}%) | Wall={wall_s:.1f}s | E[TTCA]={ettca:.2f}s", flush=True)
        return {"passed": passed, "pass_pct": round(p_rate * 100.0, 2), "wall_s": round(wall_s, 2), "ettca_s": round(ettca, 2), "tokens": tot_toks}

    @torch.no_grad()
    def eval_gen0_bo4_early_stop() -> Dict[str, float]:
        passed = 0
        calls = 0
        t_b0 = time.perf_counter()
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            won = False
            for k_i in range(4):
                calls += 1
                out = host.generate(
                    **inp,
                    max_new_tokens=128,
                    do_sample=(k_i > 0),
                    temperature=0.65 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                ok, _ = run_rustc_test(raw, harn, allow_strip=False)
                if ok:
                    won = True
                    break  # Early-stop immediately on first compiler pass!
            if won:
                passed += 1
        wall_s = time.perf_counter() - t_b0
        return {"passed": passed, "pass_pct": round(passed / 16.0 * 100.0, 2), "wall_s": round(wall_s, 2), "calls": calls}

    gen0_res = eval_unseen_16("Gen0_Base_1x")
    gen0_bo4 = eval_gen0_bo4_early_stop()
    print(f"  [Gen0_Bo4_EarlyStop] Unseen Rust = {gen0_bo4['passed']}/16 ({gen0_bo4['pass_pct']}%) | Calls={gen0_bo4['calls']}/64 | Wall={gen0_bo4['wall_s']}s", flush=True)

    # Self-Play Replay Buffer across 3 RSI Generations (0 human labels, 0 external teacher!)
    replay_triples: List[Tuple[str, str, str]] = []
    seen_ids = set()
    gen_history = [{"gen": 0, **gen0_res, "core_drift_pct": 0.0, "harvested_total": 0}]

    for gen in (1, 2, 3):
        print("\n" + "-" * 94)
        print(f"[MB-182 Gen {gen}/3] Self-Play Harvest (Early-Stop Bo4 + `rustc` Trace Feedback) -> In-Loop Null-Space DPO")
        print("-" * 94, flush=True)

        newly_harvested = 0
        with torch.no_grad():
            for tid, buggy, harn in RSI_TRAIN_16:
                p_txt = fmt_chat(buggy)
                inp = tok(p_txt, return_tensors="pt").to(device)
                # Step 1: Greedy attempt (also captures own failing negative if it fails!)
                out_g = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                raw_g = tok.decode(out_g[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok_g, err_g = run_rustc_test(raw_g, harn, allow_strip=False)
                neg_code = f"```rust\n{buggy}\n```" if ok_g else raw_g
                winner_code: Optional[str] = raw_g if ok_g else None

                # Step 2: If greedy failed, run up to 3 discrepancy-guided / sampled self-repair candidates (early stop on pass!)
                if winner_code is None:
                    # Try compiler-diagnostic-conditioned 1-shot reflection first, then T=0.70 samples
                    diag_prompt = fmt_chat(f"{buggy}\n// Previous attempt failed `rustc --test` with: {err_g}\n// Fix cleanly with zero markdown fences.")
                    inp_d = tok(diag_prompt, return_tensors="pt").to(device)
                    for k_i in range(4):
                        src_inp = inp_d if k_i == 0 else inp
                        out_c = host.generate(
                            **src_inp,
                            max_new_tokens=128,
                            do_sample=(k_i > 0),
                            temperature=0.72 if k_i > 0 else 1.0,
                            top_p=0.92,
                            pad_token_id=tok.eos_token_id,
                        )
                        cand = tok.decode(out_c[0][src_inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                        # Strip fences ONLY if model accidentally emitted them during exploration, then validate strictly!
                        cand_clean = "\n".join(ln for ln in cand.splitlines() if not ln.strip().startswith("```")).strip()
                        ok_c, _ = run_rustc_test(cand_clean, harn, allow_strip=False)
                        if ok_c:
                            winner_code = cand_clean
                            break

                if winner_code is not None and tid not in seen_ids:
                    seen_ids.add(tid)
                    replay_triples.append((p_txt, winner_code, neg_code))
                    if "```" not in neg_code:
                        # Also reinforce strict zero-fence rule explicitly
                        replay_triples.append((p_txt, winner_code, f"```rust\n{winner_code}\n```"))
                    newly_harvested += 1

        print(f"  [Gen {gen} Harvest] Newly self-solved={newly_harvested} | Cumulative RSI buffer={len(seen_ids)}/16", flush=True)
        if replay_triples:
            c_gen = distill_nullspace_dpo_cartridge(
                host, tok, device, replay_triples, target_layers, wide_basis, rank=4, steps=44 + gen * 14, lr=3.6e-3
            )
            c_scaled = {k: (A * 0.78, B) for k, (A, B) in c_gen.items()}
            cart_path = f"/tmp/rsi-rust-gen{gen}-r4.soma_cart"
            nb, crc = pack_soma_cart(c_scaled, cart_path)
            apply_svd_guarded_hive(host, base_weights, [load_soma_cart(cart_path, device)[0]], orthogonal=True)
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        else:
            nb, crc, drift = 0, 0, 0.0

        ev = eval_unseen_16(f"Gen{gen}_RSI_1x")
        print(f"  [Gen {gen} Gate] Drift={drift:+.4f}% | Size={nb/1024:.1f} KB | CRC=0x{crc:08X}", flush=True)
        gen_history.append({"gen": gen, **ev, "core_drift_pct": round(drift, 4), "harvested_total": len(seen_ids), "crc32": f"0x{crc:08X}"})

    # MB-183: Lossless `MB-115` Block-Trie Speculative Verify on Gen-3 RSI Model (`16` Unseen Rust Bugs)!
    # Build tiny `< 16 KB` token n-gram table strictly from RSI_TRAIN_16 self-play winners (0 unseen leakage!)
    ngram2: Dict[Tuple[int, int], List[int]] = {}
    ngram1: Dict[int, List[int]] = {}
    for _p, win_c, _n in replay_triples:
        ts = tok(win_c, add_special_tokens=False).input_ids
        for i in range(len(ts) - 1):
            if ts[i] not in ngram1:
                ngram1[ts[i]] = ts[i + 1 : i + 6]
            if i >= 1 and (ts[i - 1], ts[i]) not in ngram2:
                ngram2[(ts[i - 1], ts[i])] = ts[i + 1 : i + 6]

    ar_fwds = spec_fwds = bit_exact = 0
    ar_s = spec_s = 0.0
    with torch.no_grad():
        for _tid, buggy, _harn in RSI_UNSEEN_16:
            p_ids = tok(fmt_chat(buggy), return_tensors="pt").input_ids.to(device)
            # A. Standard AR
            torch.cuda.synchronize()
            t_a0 = time.perf_counter()
            o_a = host(input_ids=p_ids, use_cache=True)
            ar_fwds += 1
            kv_a = o_a.past_key_values
            seq_a = [int(o_a.logits[0, -1, :].argmax().item())]
            while len(seq_a) < 96 and seq_a[-1] != tok.eos_token_id:
                o_a = host(input_ids=torch.tensor([[seq_a[-1]]], device=device), past_key_values=kv_a, use_cache=True)
                ar_fwds += 1
                seq_a.append(int(o_a.logits[0, -1, :].argmax().item()))
                kv_a = o_a.past_key_values
            torch.cuda.synchronize()
            ar_s += time.perf_counter() - t_a0

            # B. Lossless Block-5 Parallel Verify
            torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            ctx = p_ids[0].tolist()
            o_s = host(input_ids=p_ids, use_cache=False)
            spec_fwds += 1
            seq_s = [int(o_s.logits[0, -1, :].argmax().item())]
            ctx.append(seq_s[-1])
            while len(seq_s) < 96 and seq_s[-1] != tok.eos_token_id:
                draft = list(ngram2.get((ctx[-2], ctx[-1]), ngram1.get(ctx[-1], [])))[:5]
                if not draft:
                    ov = host(input_ids=torch.tensor([ctx], device=device), use_cache=False)
                    spec_fwds += 1
                    nt = int(ov.logits[0, -1, :].argmax().item())
                    seq_s.append(nt); ctx.append(nt)
                    continue
                ov = host(input_ids=torch.tensor([ctx + draft], device=device), use_cache=False)
                spec_fwds += 1
                bp = len(ctx) - 1
                preds = ov.logits[0, bp : bp + len(draft) + 1, :].argmax(dim=-1).tolist()
                acc_all = True
                for j, dt in enumerate(draft):
                    tt = preds[j]
                    seq_s.append(tt); ctx.append(tt)
                    if tt != dt or len(seq_s) >= 96 or tt == tok.eos_token_id:
                        acc_all = False
                        break
                if acc_all and len(seq_s) < 96 and seq_s[-1] != tok.eos_token_id:
                    bt = preds[len(draft)]
                    seq_s.append(bt); ctx.append(bt)
            torch.cuda.synchronize()
            spec_s += time.perf_counter() - t_s0
            if seq_s[: len(seq_a)] == seq_a:
                bit_exact += 1

    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
    gen3 = gen_history[-1]
    lift_pp = gen3["pass_pct"] - gen0_res["pass_pct"]
    mb182_keep = (lift_pp >= 25.0) and (gen3["passed"] >= gen0_bo4["passed"]) and (abs(gen3["core_drift_pct"]) <= 0.30)
    fwd_cut_pct = (1.0 - spec_fwds / max(ar_fwds, 1)) * 100.0
    wall_cut_pct = (1.0 - spec_s / max(ar_s, 1e-6)) * 100.0
    mb183_keep = (bit_exact == 16) and (fwd_cut_pct >= 20.0)

    out = {
        "wave": "Wave24_LocalTarget_Fast_RSI_LLM",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "gen0_bo4_early_stop": gen0_bo4,
        "generations": gen_history,
        "mb182_rsi_3gen": {
            "gen0_1x_16": gen0_res["passed"],
            "gen0_bo4_16": gen0_bo4["passed"],
            "gen3_1x_16": gen3["passed"],
            "lift_pp": round(lift_pp, 2),
            "gen3_core_drift_pct": gen3["core_drift_pct"],
            "verdict": "KEEP" if mb182_keep else "KILL",
        },
        "mb183_rsi_block_verify": {
            "bit_exact_16": bit_exact,
            "ar_forwards": ar_fwds,
            "spec_forwards": spec_fwds,
            "forward_cut_pct": round(fwd_cut_pct, 2),
            "wall_cut_pct": round(wall_cut_pct, 2),
            "verdict": "KEEP" if mb183_keep else "KILL",
        },
    }
    Path("/tmp/wave24_rsi_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 24 SUMMARY ({out['elapsed_s']}s):\n"
        f"  MB-182 (3-Gen RSI 1.55GB 3B): {out['mb182_rsi_3gen']['verdict']} | Gen0={gen0_res['passed']}/16 (Bo4={gen0_bo4['passed']}/16) -> "
        f"Gen3 1x={gen3['passed']}/16 ({lift_pp:+.1f} pp!) | Drift={gen3['core_drift_pct']:+.4f}%\n"
        f"  MB-183 (RSI Block-Trie Verify): {out['mb183_rsi_block_verify']['verdict']} | BitExact={bit_exact}/16 | "
        f"Forwards {ar_fwds}->{spec_fwds} (-{fwd_cut_pct:.1f}%, Wall -{wall_cut_pct:.1f}%)"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

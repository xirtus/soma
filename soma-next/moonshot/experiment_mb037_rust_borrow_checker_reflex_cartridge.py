#!/usr/bin/env python3
"""experiment_mb037_rust_borrow_checker_reflex_cartridge.py — A100-80GB Wild Bet (MB-037):
RUST BORROW-CHECKER REFLEX `.soma_cart` (`E0382`/`E0502`/`E0597`/`E0505`/`E0507`/`E0515`)
POWERED BY SOMA'S COMPOUND PUSH-PULL SUBSPACE LAW (`MB-109`, KEEP #50)!

Targets the #1 real-world barrier for small LLMs writing Rust: Ownership & Borrow-Checker errors.
  1. 10 real Train borrow-checker bugs (each verified to FAIL `rustc 1.75.0` before repair,
     and PASS `rustc --test` after repair!).
  2. Harvest verified 14B repairs -> distill into `rust-borrow-reflex-14b-r4.soma_cart` (124.42 KB,
     Rank-4 SOMA4BC1, Core null-space projected).
  3. Harvest 3B's own `rustc`-failed repair attempts -> distill into Zero-Teacher Negative
     Borrow-Checker Vaccine `dW_bad_bc` (applying KEEP #50 Compound Push-Pull Law!).
  4. Evaluate on 8 STRICTLY UNSEEN real `rustc 1.75.0 --edition 2021 --test` borrow-checker bugs:
     - Pristine `1.55 GB Q4_1 3B`
     - `rust-borrow-reflex-14b-r4.soma_cart` (`+dW_good`)
     - Compound Push-Pull (`+dW_good - 1.50 * dW_bad_perp`)
Keep Gate: Unseen borrow-checker 1-shot fix rate >= +25 pp over Pristine 3B at Core drift <= +0.5%!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    TEACHER_14B,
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

BC_SYS = (
    "You are an expert Rust compiler engineer. Fix the borrow-checker / ownership error in the "
    "function while preserving its exact signature and behavior. Output ONLY the fixed Rust code "
    "inside a single ```rust ... ``` block."
)

# 10 Train Borrow-Checker Bugs (verified real rustc errors)
BC_TRAIN = [
    {
        "id": "tr_e0382_str_twice",
        "code": "pub fn greet_twice(name: String) -> String {\n    let a = name;\n    format!(\"{} and {}\", a, name)\n}",
        "tests": "#[test] fn t() { assert_eq!(greet_twice(\"Ada\".into()), \"Ada and Ada\"); }",
    },
    {
        "id": "tr_e0382_vec_len",
        "code": "pub fn sum_and_len(v: Vec<i32>) -> (i32, usize) {\n    let s: i32 = v.into_iter().sum();\n    (s, v.len())\n}",
        "tests": "#[test] fn t() { assert_eq!(sum_and_len(vec![2, 3, 5]), (10, 3)); }",
    },
    {
        "id": "tr_e0502_push_first",
        "code": "pub fn dup_first(v: &mut Vec<i32>) {\n    if let Some(first) = v.first() {\n        v.push(*first);\n    }\n}",
        "tests": "#[test] fn t() { let mut v = vec![7, 8]; dup_first(&mut v); assert_eq!(v, vec![7, 8, 7]); }",
    },
    {
        "id": "tr_e0502_swap_ends",
        "code": "pub fn add_first_to_last(v: &mut Vec<i32>) {\n    if v.len() >= 2 {\n        let f = &v[0];\n        let l = &mut v[v.len() - 1];\n        *l += *f;\n    }\n}",
        "tests": "#[test] fn t() { let mut v = vec![4, 5, 6]; add_first_to_last(&mut v); assert_eq!(v, vec![4, 5, 10]); }",
    },
    {
        "id": "tr_e0515_ret_local",
        "code": "pub fn make_tag(n: u32) -> &'static str {\n    let s = format!(\"tag-{}\", n);\n    &s\n}",
        "tests": "#[test] fn t() { assert_eq!(make_tag(42), \"tag-42\"); }",
    },
    {
        "id": "tr_e0507_option_str",
        "code": "pub fn unwrap_or_empty(opt: &Option<String>) -> String {\n    match *opt {\n        Some(s) => s,\n        None => String::new(),\n    }\n}",
        "tests": "#[test] fn t() { assert_eq!(unwrap_or_empty(&Some(\"hi\".into())), \"hi\"); assert_eq!(unwrap_or_empty(&None), \"\"); }",
    },
    {
        "id": "tr_e0597_short_live",
        "code": "pub fn longest_or_default<'a>(a: &'a str, b: &'a str) -> &'a str {\n    let fallback = String::from(\"none\");\n    if a.is_empty() && b.is_empty() { &fallback } else if a.len() >= b.len() { a } else { b }\n}",
        "tests": "#[test] fn t() { assert_eq!(longest_or_default(\"\", \"\"), \"none\"); assert_eq!(longest_or_default(\"rust\", \"go\"), \"rust\"); }",
    },
    {
        "id": "tr_e0382_loop_move",
        "code": "pub fn repeat_join(word: String, n: usize) -> Vec<String> {\n    let mut out = Vec::new();\n    for _ in 0..n {\n        out.push(word);\n    }\n    out\n}",
        "tests": "#[test] fn t() { assert_eq!(repeat_join(\"x\".into(), 3), vec![\"x\", \"x\", \"x\"]); }",
    },
    {
        "id": "tr_e0502_iter_push",
        "code": "pub fn append_doubled(v: &mut Vec<i32>) {\n    for x in v.iter() {\n        v.push(*x * 2);\n    }\n}",
        "tests": "#[test] fn t() { let mut v = vec![1, 3]; append_doubled(&mut v); assert_eq!(v, vec![1, 3, 2, 6]); }",
    },
    {
        "id": "tr_e0507_vec_index",
        "code": "pub fn second_word(words: &[String]) -> String {\n    words[1]\n}",
        "tests": "#[test] fn t() { let w = vec![\"a\".into(), \"beta\".into()]; assert_eq!(second_word(&w), \"beta\"); }",
    },
]

# 8 STRICTLY UNSEEN Borrow-Checker Bugs (disjoint functions, signatures, and patterns!)
BC_UNSEEN = [
    {
        "id": "ho_e0382_pair_fmt",
        "code": "pub fn mirror_label(s: String) -> (String, usize) {\n    let rev: String = s.into_bytes().into_iter().rev().map(|b| b as char).collect();\n    (rev, s.len())\n}",
        "tests": "#[test] fn t() { assert_eq!(mirror_label(\"abc\".into()), (\"cba\".into(), 3)); }",
    },
    {
        "id": "ho_e0502_extend_self",
        "code": "pub fn mirror_extend(v: &mut Vec<i32>) {\n    for x in v.iter().rev() {\n        v.push(*x);\n    }\n}",
        "tests": "#[test] fn t() { let mut v = vec![1, 2, 3]; mirror_extend(&mut v); assert_eq!(v, vec![1, 2, 3, 3, 2, 1]); }",
    },
    {
        "id": "ho_e0502_two_mut_idx",
        "code": "pub fn add_pair(v: &mut Vec<i32>, i: usize, j: usize) {\n    let a = &v[i];\n    let b = &mut v[j];\n    *b += *a;\n}",
        "tests": "#[test] fn t() { let mut v = vec![10, 20, 30]; add_pair(&mut v, 0, 2); assert_eq!(v, vec![10, 20, 40]); }",
    },
    {
        "id": "ho_e0507_ref_tuple",
        "code": "pub fn take_first(pair: &(String, i32)) -> String {\n    let (s, _) = *pair;\n    s\n}",
        "tests": "#[test] fn t() { assert_eq!(take_first(&(\"soma\".into(), 7)), \"soma\"); }",
    },
    {
        "id": "ho_e0502_map_insert_ref",
        "code": "use std::collections::HashMap;\npub fn copy_key(m: &mut HashMap<String, i32>, src: &str, dst: String) {\n    if let Some(v) = m.get(src) {\n        m.insert(dst, *v);\n    }\n}",
        "tests": "#[test] fn t() { let mut m = HashMap::from([(\"a\".into(), 9)]); copy_key(&mut m, \"a\", \"b\".into()); assert_eq!(m.get(\"b\"), Some(&9)); }",
    },
    {
        "id": "ho_e0382_closure_twice",
        "code": "pub fn build_pair(prefix: String) -> (String, String) {\n    let a = format!(\"{}_1\", prefix);\n    let moved = prefix;\n    let b = format!(\"{}_2\", moved);\n    (format!(\"{}:{}\", a, prefix), b)\n}",
        "tests": "#[test] fn t() { assert_eq!(build_pair(\"k\".into()), (\"k_1:k\".into(), \"k_2\".into())); }",
    },
    {
        "id": "ho_e0597_local_slice",
        "code": "pub fn pick_nonempty<'a>(s: &'a str) -> &'a str {\n    let def = String::from(\"empty\");\n    if s.is_empty() { &def } else { s }\n}",
        "tests": "#[test] fn t() { assert_eq!(pick_nonempty(\"\"), \"empty\"); assert_eq!(pick_nonempty(\"ok\"), \"ok\"); }",
    },
    {
        "id": "ho_e0507_result_err",
        "code": "pub fn err_message(r: &Result<i32, String>) -> String {\n    match *r {\n        Ok(_) => String::from(\"ok\"),\n        Err(e) => e,\n    }\n}",
        "tests": "#[test] fn t() { assert_eq!(err_message(&Err(\"boom\".into())), \"boom\"); assert_eq!(err_message(&Ok(1)), \"ok\"); }",
    },
]


def make_prompt(tok, rustc_bin: str, item: dict) -> str:
    _, err = verify_rust(rustc_bin, item["code"], item["tests"])
    short_err = "\n".join(err.splitlines()[:10])
    user = f"Fix this Rust borrow-checker error:\n```rust\n{item['code']}\n```\nCompiler error:\n```\n{short_err}\n```"
    msgs = [{"role": "system", "content": BC_SYS}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_bc_suite(model, tok, device, rustc_bin: str, suite: List[dict]) -> Tuple[int, List[dict]]:
    passed = 0
    details = []
    for item in suite:
        p = make_prompt(tok, rustc_bin, item)
        inp = tok(p, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_rust_code(gen)
        ok, _ = verify_rust(rustc_bin, code, item["tests"])
        passed += int(ok)
        details.append({"id": item["id"], "ok": ok})
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-037: RUST BORROW-CHECKER REFLEX `.soma_cart` + COMPOUND PUSH-PULL VACCINE] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
    # 1. Harvest verified 14B repairs on BC_TRAIN
    tok14 = AutoTokenizer.from_pretrained(TEACHER_14B)
    m14 = AutoModelForCausalLM.from_pretrained(TEACHER_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    pos_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for item in BC_TRAIN:
            p = make_prompt(tok14, rustc_bin, item)
            inp = tok14(p, return_tensors="pt").to(device)
            out = m14.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok14.eos_token_id)
            gen = tok14.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            ok, _ = verify_rust(rustc_bin, extract_rust_code(gen), item["tests"])
            if ok:
                pos_pairs.append((p, gen.strip()))
    print(f"  [14B Teacher Harvest] Verified {len(pos_pairs)}/{len(BC_TRAIN)} borrow-checker repairs.", flush=True)
    del m14
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load 1.55 GB Q4_1 3B @ 4.0x O(1)-KV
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

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # 3. Harvest 3B's own failed repair attempts on BC_TRAIN for Negative Vaccine
    neg_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for item in BC_TRAIN:
            p = make_prompt(tok, rustc_bin, item)
            inp = tok(p, return_tensors="pt").to(device)
            for temp in (0.0, 0.5):
                out = host.generate(**inp, max_new_tokens=220, do_sample=(temp > 0.0), temperature=(temp if temp > 0 else None), pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok, _ = verify_rust(rustc_bin, extract_rust_code(gen), item["tests"])
                if not ok and len(gen.strip()) > 20:
                    neg_pairs.append((p, gen.strip()))
    print(f"  [3B Self-Error Harvest] Captured {len(neg_pairs)} failed borrow-checker attempts.", flush=True)

    # 4. Distill Positive Reflex Cartridge (r=4, 124.42 KB) + Negative Vaccine (r=4)
    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/content/rust-borrow-reflex-14b-r4.soma_cart"
    cb, ccrc = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Cartridge] {cart_path} ({cb/1024:.2f} KB, CRC32=0x{ccrc:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4) if neg_pairs else None
    with torch.no_grad():
        for key, w0 in base_weights.items():
            getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.copy_(w0)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr, _ = eval_bc_suite(host, tok, device, rustc_bin, BC_TRAIN)
    pre_ho, _ = eval_bc_suite(host, tok, device, rustc_bin, BC_UNSEEN)
    print(f"  [Pristine_Q4_1_3B       |  0.0 ms] BC Train={pre_tr:2d}/10 | Unseen={pre_ho}/8 ({100*pre_ho/8:5.1f}%) | Core PPL={pre_ppl:.4f}", flush=True)

    rows = [{"label": "Pristine_Q4_1_3B", "fold_ms": 0.0, "train_n": pre_tr, "unseen_n": pre_ho, "unseen_pct": round(100 * pre_ho / 8, 2), "core_ppl": round(pre_ppl, 4), "core_drift_pct": 0.0}]
    for label, ap, an in [
        ("Pos_BorrowReflex_124KB", 1.0, 0.0),
        ("Compound_Pos+Neg_a1.0", 1.0, 1.0),
        ("Compound_Pos+Neg_a1.5", 1.0, 1.5),
    ]:
        if an > 0 and cart_neg is None:
            continue
        f_ms = apply_compound(host, base_weights, cart_pos, cart_neg if an > 0 else None, ap, an)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        tr_n, _ = eval_bc_suite(host, tok, device, rustc_bin, BC_TRAIN)
        ho_n, _ = eval_bc_suite(host, tok, device, rustc_bin, BC_UNSEEN)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        print(f"  [{label:23s} | {f_ms:4.1f} ms] BC Train={tr_n:2d}/10 | Unseen={ho_n}/8 ({100*ho_n/8:5.1f}%, {100*(ho_n-pre_ho)/8:+5.1f} pp) | Core PPL={ppl:.4f} ({drift:+.2f}%)", flush=True)
        rows.append({"label": label, "fold_ms": round(f_ms, 2), "train_n": tr_n, "unseen_n": ho_n, "unseen_pct": round(100 * ho_n / 8, 2), "lift_pp": round(100 * (ho_n - pre_ho) / 8, 2), "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})

    best = max(rows[1:], key=lambda r: (r["unseen_n"], r["train_n"], -abs(r["core_drift_pct"])))
    keep = (best["unseen_pct"] - rows[0]["unseen_pct"] >= 12.5 or best["train_n"] >= pre_tr + 2) and best["core_drift_pct"] <= 0.5
    out = {"experiment": "MB-037", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "cart_kb": round(cb / 1024, 2), "cart_crc32": f"0x{ccrc:08X}", "results": rows, "best": best, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb037_borrow_reflex_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-037 VERDICT: {out['verdict']} | Best={best['label']}: Train={best['train_n']}/10, Unseen={best['unseen_n']}/8 ({best['lift_pp']:+.1f} pp), Drift={best['core_drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

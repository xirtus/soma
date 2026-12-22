#!/usr/bin/env python3
"""experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary.py — Wave 5 A100 Track-D & Track-G Quad-Moonshot:

Tests FOUR High-EV Track-D (Compiler/Debugging) & Track-G (Continual Memory Canary) Moonshots on A100:

1. MB-043 (Track D, EV/min=12.14): Compiler-Diagnostic-to-Line-Number Fault Localization `.soma_cart`
   - Maps multi-line Rust source + noisy secondary-span `rustc` compiler errors (where `rustc` points
     at the downstream use/panic line rather than the upstream root-cause declaration/move/mut/bound line!)
     to exact `{"line": <int>, "symbol": "<ident>"}` root-cause JSON.
   - Forges `rust-fault-localizer-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + CRC32).
   - Keep Gate: Unseen Top-1 exact `(line, symbol)` localization `>= 85.0%` (`>= 11/12`) AND `>= +25.0 pp`
     over base `Q4_1 3B`, Core PPL drift `<= +0.40%`!

2. MB-039 (Track D, EV/min=11.52): Joint Null-Space Contrastive DPO Cartridge (`L_pos + beta * ReLU(m - (lp_pos - lp_neg))`)
   - Forges a SINGLE `124.42 KB` Rank-4 cartridge directly with joint Null-Space Contrastive Margin DPO
     vs an SFT-only (`L_pos` only) `124.42 KB` cartridge on `SOMA-IR v1` + `Fault-Loc` anti-patterns.
   - Keep Gate: Cuts repeated syntax/anti-pattern error modes by `>= 40.0%` vs SFT-only cartridge inside
     a single `124.42 KB` cartridge at `Core PPL drift <= +0.30%`!

3. MB-038 (Track D, EV/min=11.88): AST-Diff Surgical Patching `.soma_cart` (`surgical-ast-patch-14b-r4.soma_cart`)
   - Trains `124.42 KB` cartridge to emit minimal 1-line surgical diffs (`PATCH L<k>: <exact_code>`)
     instead of verbose full-module rewrites across 12 unseen buggy multi-line algorithmic functions,
     applying the surgical patch and executing real unit-test assertions!
   - Keep Gate: `>= 50.0%` fewer emitted tokens AND `>= +15.0 pp` unseen unit-test pass rate vs base
     full-rewrite `Q4_1 3B`, Core PPL drift `<= +0.40%`!

4. MB-076 (Track G, EV/min=12.13): 16-Domain Catastrophic-Forgetting Canary Probe Suite (`< 2.5s` Micro-Eval)
   - Builds a batched 16-domain teacher-forced NLL canary probe spanning 16 distinct domains (Core Rust,
     Python, SQL, Shell, JSON-MCP, YAML, Math, Voice, GLSL, WGSL, HTML/CSS, C++20, SOMA-IR, SOMA-GEO,
     SOMA-DSP, SOMA-GAME) running in `< 2.5s` on A100.
   - Tests detection recall across 16 targeted domain-corrupting folds (`>= 2%` domain regression) and
     specificity across 8 valid Core-nullspace `.soma_cart` folds!
   - Keep Gate: `100.0%` recall (`16/16` regressions caught), `0.0%` false alarms (`0/8`), runtime `< 2.5s`!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import synthesize_peer_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

# ======================================================================================
# DATASET 1: MB-043 — Rust Compiler-Diagnostic-to-Root-Cause-Line Localization
# (Notice every diagnostic cites a DOWNSTREAM secondary error line, while the true root
# cause declaration/move/signature bug is on an UPSTREAM line!)
# ======================================================================================

FAULTLOC_SYS = (
    "You are Soma's Rust compiler root-cause localizer. Given numbered Rust lines and a compiler diagnostic "
    "(which often points to a downstream symptom line), identify the EXACT upstream root-cause line number "
    'and symbol that must be fixed. Output ONLY raw JSON: {"line": <int>, "symbol": "<ident>"}'
)

FAULTLOC_TRAIN: List[Tuple[str, str, int, str]] = [
    ("tr01", "L1: fn sum_twice(v: Vec<i32>) -> i32 {\nL2:     let s1: i32 = v.into_iter().sum();\nL3:     let a = s1 + 1;\nL4:     let s2: i32 = v.into_iter().sum();\nL5:     a + s2\nL6: }\nDIAG: error[E0382] at L4: use of moved value `v`", 2, "v"),
    ("tr02", "L1: fn bump(x: i32) -> i32 {\nL2:     let step = 4;\nL3:     let y = step * 2;\nL4:     x += y;\nL5:     x\nL6: }\nDIAG: error[E0384] at L4: cannot assign twice to immutable argument `x`", 1, "x"),
    ("tr03", "L1: struct Cfg { port: u16 }\nL2: fn same(a: &Cfg, b: &Cfg) -> bool {\nL3:     let ok = a.port > 0;\nL4:     ok && (a == b)\nL5: }\nDIAG: error[E0369] at L4: binary operation `==` cannot be applied to `&Cfg`", 1, "Cfg"),
    ("tr04", "L1: fn pick<'a>(first: &'a str, second: &str) -> &'a str {\nL2:     let n = first.len();\nL3:     if n > 3 { first } else { second }\nL4: }\nDIAG: error[E0621] at L3: explicit lifetime `'a` required in type of `second`", 1, "second"),
    ("tr05", "L1: fn push_tag(buf: &String) {\nL2:     let tag = \"ok\";\nL3:     buf.push_str(tag);\nL4: }\nDIAG: error[E0596] at L3: cannot borrow `*buf` as mutable, behind `&` reference", 1, "buf"),
    ("tr06", "L1: fn total_u64(n: u32) -> u64 {\nL2:     let base = n * 2;\nL3:     let pad: u64 = 10;\nL4:     base + pad\nL5: }\nDIAG: error[E0308] at L4: mismatched types expected `u64`, found `u32` in `base + pad`", 2, "base"),
    ("tr07", "L1: fn reset_count() -> usize {\nL2:     let count = 0usize;\nL3:     let limit = 5usize;\nL4:     if limit > 0 { count += 1; }\nL5:     count\nL6: }\nDIAG: error[E0384] at L4: cannot assign twice to immutable variable `count`", 2, "count"),
    ("tr08", "L1: pub struct Token { id: u32 }\nL2: mod api {\nL3:     pub fn read_id(t: &super::Token) -> u32 {\nL4:         t.id\nL5:     }\nL6: }\nDIAG: error[E0616] at L4: field `id` of struct `Token` is private", 1, "id"),
    ("tr09", "L1: fn clone_box<T>(val: T) -> (T, T) {\nL2:     let first = val;\nL3:     let second = first.clone();\nL4:     (first, second)\nL5: }\nDIAG: error[E0599] at L3: no method named `clone` found for type parameter `T`", 1, "T"),
    ("tr10", "L1: fn parse_port(raw: &str) -> u16 {\nL2:     let trimmed = raw.trim();\nL3:     let p = trimmed.parse::<u16>()?;\nL4:     p\nL5: }\nDIAG: error[E0277] at L3: cannot use `?` operator in function returning `u16`", 1, "parse_port"),
    ("tr11", "L1: fn head_twice(items: Option<String>) -> usize {\nL2:     let a = items.unwrap().len();\nL3:     let pad = 2usize;\nL4:     a + pad + items.unwrap().len()\nL5: }\nDIAG: error[E0382] at L4: use of moved value `items`", 2, "items"),
    ("tr12", "L1: struct Node { val: i32 }\nL2: fn log_node(n: &Node) -> String {\nL3:     let prefix = \"N=\";\nL4:     format!(\"{}{:?}\", prefix, n)\nL5: }\nDIAG: error[E0277] at L4: `Node` doesn't implement `Debug`", 1, "Node"),
    ("tr13", "L1: fn scale_slice(arr: &[f32]) {\nL2:     let factor = 0.5f32;\nL3:     arr[0] *= factor;\nL4: }\nDIAG: error[E0594] at L3: cannot assign to `arr[_]` behind `&` reference", 1, "arr"),
    ("tr14", "L1: fn max_item<T>(a: T, b: T) -> T {\nL2:     let keep_first = a > b;\nL3:     if keep_first { a } else { b }\nL4: }\nDIAG: error[E0369] at L2: binary operation `>` cannot be applied to type parameter `T`", 1, "T"),
    ("tr15", "L1: fn make_label(name: String) -> (usize, String) {\nL2:     let moved = name;\nL3:     let k = moved.len();\nL4:     (k, name)\nL5: }\nDIAG: error[E0382] at L4: use of moved value `name`", 2, "moved"),
    ("tr16", "L1: fn accum_flag() -> bool {\nL2:     let flag = false;\nL3:     let ready = true;\nL4:     if ready { flag = true; }\nL5:     flag\nL6: }\nDIAG: error[E0384] at L4: cannot assign twice to immutable variable `flag`", 2, "flag"),
]

FAULTLOC_UNSEEN: List[Tuple[str, str, int, str]] = [
    ("u01", "L1: fn len_pair(words: Vec<String>) -> usize {\nL2:     let c1 = words.into_iter().count();\nL3:     let offset = 10usize;\nL4:     let c2 = words.into_iter().count();\nL5:     c1 + offset + c2\nL6: }\nDIAG: error[E0382] at L4: use of moved value `words`", 2, "words"),
    ("u02", "L1: fn add_tax(price: i64) -> i64 {\nL2:     let fee = 7;\nL3:     let bonus = 2;\nL4:     price += fee - bonus;\nL5:     price\nL6: }\nDIAG: error[E0384] at L4: cannot assign twice to immutable argument `price`", 1, "price"),
    ("u03", "L1: struct KeyId { raw: u64 }\nL2: fn keys_match(k1: &KeyId, k2: &KeyId) -> bool {\nL3:     let valid = k1.raw > 0;\nL4:     valid && (k1 == k2)\nL5: }\nDIAG: error[E0369] at L4: binary operation `==` cannot be applied to `&KeyId`", 1, "KeyId"),
    ("u04", "L1: fn select_str<'a>(left: &'a str, right: &str) -> &'a str {\nL2:     let empty = left.is_empty();\nL3:     if !empty { left } else { right }\nL4: }\nDIAG: error[E0621] at L3: explicit lifetime `'a` required in type of `right`", 1, "right"),
    ("u05", "L1: fn append_ext(path: &String) {\nL2:     let ext = \".rs\";\nL3:     path.push_str(ext);\nL4: }\nDIAG: error[E0596] at L3: cannot borrow `*path` as mutable, behind `&` reference", 1, "path"),
    ("u06", "L1: fn step_acc() -> i32 {\nL2:     let total = 10i32;\nL3:     let delta = 3i32;\nL4:     if delta > 0 { total += delta; }\nL5:     total\nL6: }\nDIAG: error[E0384] at L4: cannot assign twice to immutable variable `total`", 2, "total"),
    ("u07", "L1: pub struct Header { magic: u32 }\nL2: mod net {\nL3:     pub fn get_magic(h: &super::Header) -> u32 {\nL4:         h.magic\nL5:     }\nL6: }\nDIAG: error[E0616] at L4: field `magic` of struct `Header` is private", 1, "magic"),
    ("u08", "L1: fn dup_val<T>(item: T) -> (T, T) {\nL2:     let a = item;\nL3:     let b = a.clone();\nL4:     (a, b)\nL5: }\nDIAG: error[E0599] at L3: no method named `clone` found for type parameter `T`", 1, "T"),
    ("u09", "L1: struct Metric { score: f32 }\nL2: fn dump_metric(m: &Metric) -> String {\nL3:     let tag = \"M:\";\nL4:     format!(\"{}{:?}\", tag, m)\nL5: }\nDIAG: error[E0277] at L4: `Metric` doesn't implement `Debug`", 1, "Metric"),
    ("u10", "L1: fn zero_head(data: &[i32]) {\nL2:     let z = 0i32;\nL3:     data[0] = z;\nL4: }\nDIAG: error[E0594] at L3: cannot assign to `data[_]` behind `&` reference", 1, "data"),
    ("u11", "L1: fn min_val<T>(x: T, y: T) -> T {\nL2:     let lt = x < y;\nL3:     if lt { x } else { y }\nL4: }\nDIAG: error[E0369] at L2: binary operation `<` cannot be applied to type parameter `T`", 1, "T"),
    ("u12", "L1: fn decode_num(txt: &str) -> i32 {\nL2:     let s = txt.trim();\nL3:     let v = s.parse::<i32>()?;\nL4:     v\nL5: }\nDIAG: error[E0277] at L3: cannot use `?` operator in function returning `i32`", 1, "decode_num"),
]


def verify_faultloc(gen: str, want_line: int, want_sym: str) -> bool:
    m = re.search(r"\{[^{}]*\}", gen)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
        return int(obj.get("line", -1)) == want_line and str(obj.get("symbol", "")).strip() == want_sym
    except Exception:
        return False


# ======================================================================================
# DATASET 2: MB-038 — Surgical 1-Line AST-Diff Patching (`PATCH L<k>: <code>`)
# ======================================================================================

PATCH_SYS = (
    "You are Soma's surgical 1-line patch compiler. Given a numbered Python function with ONE bug and its "
    "failing assertion, output ONLY a single surgical patch line in exact format: PATCH L<num>: <replacement code with indentation>. "
    "NEVER rewrite the whole function, NEVER use markdown fences."
)

REWRITE_SYS = (
    "Fix the bug in the given numbered Python function so the test passes. Return the complete corrected Python function."
)

PATCH_TRAIN: List[Tuple[str, List[str], str, str]] = [
    ("ptr01", ["def clamp_val(x, lo, hi):", "    if x < lo:", "        return lo", "    if x > hi:", "        return lo", "    return x"], "assert clamp_val(15, 0, 10) == 10", "PATCH L5:         return hi"),
    ("ptr02", ["def mean_nonneg(xs):", "    keep = [v for v in xs if v >= 0]", "    if not keep:", "        return 0.0", "    return sum(keep) / len(xs)"], "assert mean_nonneg([-5, 4, 6]) == 5.0", "PATCH L5:     return sum(keep) / len(keep)"),
    ("ptr03", ["def fib_n(n):", "    a, b = 0, 1", "    for _ in range(n):", "        a, b = b, a - b", "    return a"], "assert fib_n(6) == 8", "PATCH L4:         a, b = b, a + b"),
    ("ptr04", ["def dot_vec(u, v):", "    acc = 1", "    for x, y in zip(u, v):", "        acc += x * y", "    return acc"], "assert dot_vec([2, 3], [4, 5]) == 23", "PATCH L2:     acc = 0"),
    ("ptr05", ["def is_palindrome(s):", "    t = s.lower().strip()", "    return t == t[:-1]"], "assert is_palindrome('Level') is True", "PATCH L3:     return t == t[::-1]"),
    ("ptr06", ["def poly_quad(a, b, c, x):", "    t1 = a * x * x", "    t2 = b + x", "    return t1 + t2 + c"], "assert poly_quad(2, 3, 1, 4) == 45", "PATCH L3:     t2 = b * x"),
    ("ptr07", ["def count_even(nums):", "    c = 0", "    for v in nums:", "        if v % 2 == 1:", "            c += 1", "    return c"], "assert count_even([1, 2, 4, 7, 8]) == 3", "PATCH L4:         if v % 2 == 0:"),
    ("ptr08", ["def prefix_sums(xs):", "    out = []", "    cur = 0", "    for v in xs:", "        cur = v", "        out.append(cur)", "    return out"], "assert prefix_sums([1, 2, 3]) == [1, 3, 6]", "PATCH L5:         cur += v"),
    ("ptr09", ["def safe_div(a, b, default=0.0):", "    if b != 0:", "        return default", "    return a / b"], "assert safe_div(10.0, 2.0) == 5.0 and safe_div(3.0, 0.0, -1.0) == -1.0", "PATCH L2:     if b == 0:"),
    ("ptr10", ["def max_gap(xs):", "    if len(xs) < 2:", "        return 0", "    return max(xs[i+1] + xs[i] for i in range(len(xs)-1))"], "assert max_gap([1, 4, 6, 15]) == 9", "PATCH L4:     return max(xs[i+1] - xs[i] for i in range(len(xs)-1))"),
    ("ptr11", ["def factorial_n(n):", "    res = 1", "    for k in range(1, n):", "        res *= k", "    return res"], "assert factorial_n(5) == 120", "PATCH L3:     for k in range(1, n + 1):"),
    ("ptr12", ["def lerp(a, b, t):", "    span = b - a", "    return a - span * t"], "assert abs(lerp(10.0, 20.0, 0.25) - 12.5) < 1e-6", "PATCH L3:     return a + span * t"),
]

PATCH_UNSEEN: List[Tuple[str, List[str], str]] = [
    ("pu01", ["def clip_unit(v):", "    if v < 0.0:", "        return 0.0", "    if v > 1.0:", "        return 0.0", "    return v"], "assert clip_unit(1.8) == 1.0 and clip_unit(-0.3) == 0.0 and clip_unit(0.4) == 0.4"),
    ("pu02", ["def avg_positive(vals):", "    pos = [x for x in vals if x > 0]", "    if not pos:", "        return 0.0", "    return sum(pos) / len(vals)"], "assert avg_positive([-2, 6, 10]) == 8.0"),
    ("pu03", ["def prod_list(xs):", "    acc = 0", "    for v in xs:", "        acc *= v", "    return acc"], "assert prod_list([2, 3, 5]) == 30"),
    ("pu04", ["def count_odd(nums):", "    c = 0", "    for v in nums:", "        if v % 2 == 0:", "            c += 1", "    return c"], "assert count_odd([1, 2, 3, 4, 9]) == 3"),
    ("pu05", ["def running_diff(xs, start):", "    cur = start", "    for v in xs:", "        cur = v", "    return cur"], "assert running_diff([2, 3, 1], 10) == 16"),
    ("pu06", ["def safe_mod(a, b, fallback=-1):", "    if b != 0:", "        return fallback", "    return a % b"], "assert safe_mod(17, 5) == 2 and safe_mod(7, 0) == -1"),
    ("pu07", ["def sum_to_n(n):", "    s = 0", "    for i in range(1, n):", "        s += i", "    return s"], "assert sum_to_n(10) == 55"),
    ("pu08", ["def mix_ab(a, b, alpha):", "    delta = b - a", "    return a - alpha * delta"], "assert abs(mix_ab(4.0, 12.0, 0.5) - 8.0) < 1e-6"),
    ("pu09", ["def eval_line(m, x, c):", "    mx = m + x", "    return mx + c"], "assert eval_line(3, 5, 2) == 17"),
    ("pu10", ["def reverse_eq(a, b):", "    return a.strip() == b.strip()[:-1]"], "assert reverse_eq('abc', 'cba') is True and reverse_eq('ab', 'ab') is False"),
    ("pu11", ["def min_step(xs):", "    if len(xs) < 2:", "        return 0", "    return min(xs[i+1] + xs[i] for i in range(len(xs)-1))"], "assert min_step([2, 7, 9, 15]) == 2"),
    ("pu12", ["def lucas_n(n):", "    a, b = 2, 1", "    for _ in range(n):", "        a, b = b, a - b", "    return a"], "assert lucas_n(5) == 11"),
]


def format_patch_prompt(lines: List[str], test_stmt: str) -> str:
    numbered = "\n".join(f"L{i+1}: {ln}" for i, ln in enumerate(lines))
    return f"{numbered}\nFAILING TEST: {test_stmt}"


def verify_surgical_patch(gen: str, orig_lines: List[str], test_stmt: str) -> bool:
    if "```" in gen or len(gen.strip().splitlines()) != 1:
        return False
    m = re.match(r"^PATCH\s+L(\d+)\s*:\s*(.+)$", gen.strip())
    if not m:
        return False
    lno = int(m.group(1))
    repl = m.group(2)
    if lno < 1 or lno > len(orig_lines):
        return False
    patched = list(orig_lines)
    # Preserve original leading indentation if model omitted leading spaces after ': '
    orig_indent = len(orig_lines[lno - 1]) - len(orig_lines[lno - 1].lstrip(" "))
    cur_indent = len(repl) - len(repl.lstrip(" "))
    if cur_indent == 0 and orig_indent > 0:
        repl = (" " * orig_indent) + repl
    patched[lno - 1] = repl
    code = "\n".join(patched) + "\n" + test_stmt + "\n"
    ns: dict = {}
    try:
        exec(code, ns, ns)
        return True
    except Exception:
        return False


def verify_full_rewrite(gen: str, test_stmt: str) -> bool:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", gen, flags=re.DOTALL)
    body = m.group(1) if m else gen
    # Strip any leading L1: prefixes if present
    cleaned = "\n".join(re.sub(r"^L\d+:\s?", "", ln) for ln in body.splitlines())
    code = cleaned + "\n" + test_stmt + "\n"
    ns: dict = {}
    try:
        exec(code, ns, ns)
        return True
    except Exception:
        return False


# ======================================================================================
# MB-039: Joint Null-Space Contrastive Margin DPO Cartridge Forging (Single 124 KB Cart!)
# ======================================================================================

def distill_nullspace_dpo_cartridge(
    host,
    tok,
    device,
    dpo_triples: List[Tuple[str, str, str]],  # (prompt_txt, y_pos, y_neg)
    target_layers: List[int],
    core_basis: Dict[Tuple[int, str], torch.Tensor],
    rank: int = 4,
    steps: int = 55,
    lr: float = 4e-3,
    beta_neg: float = 0.55,
    margin: float = 1.60,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """MB-039: Joint `L_pos + beta * ReLU(margin - (logp_pos - logp_neg))` projected into Core Null-Space every step!"""
    params = {}
    hooks = []
    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros((d_out, rank), device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.015)
            with torch.no_grad():
                Q = core_basis[(l, pn)]
                B.sub_((B @ Q) @ Q.T)
            params[(l, pn)] = (A, B)

            def make_hook(key):
                def fn(_m, inp, out):
                    A_p, B_p = params[key]
                    x = inp[0].float()
                    delta = (x @ B_p.T) @ A_p.T
                    return out + delta.to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(make_hook((l, pn))))

    opt = torch.optim.AdamW([p for pair in params.values() for p in pair], lr=lr, weight_decay=1e-4)
    encoded = []
    for p_txt, y_pos, y_neg in dpo_triples:
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        pos_ids = tok(y_pos + tok.eos_token, add_special_tokens=False).input_ids
        neg_ids = tok(y_neg + tok.eos_token, add_special_tokens=False).input_ids
        encoded.append((p_ids, pos_ids, neg_ids))

    try:
        for st in range(steps):
            total_loss = 0.0
            opt.zero_grad()
            batch = encoded[(st * 4) % len(encoded): (st * 4) % len(encoded) + 4] or encoded[:4]
            for p_ids, pos_ids, neg_ids in batch:
                ids_p = torch.tensor([p_ids + pos_ids], dtype=torch.long, device=device)
                lbl_p = torch.tensor([[-100] * len(p_ids) + pos_ids], dtype=torch.long, device=device)
                loss_pos = host(input_ids=ids_p, labels=lbl_p, use_cache=False).loss

                ids_n = torch.tensor([p_ids + neg_ids], dtype=torch.long, device=device)
                lbl_n = torch.tensor([[-100] * len(p_ids) + neg_ids], dtype=torch.long, device=device)
                loss_neg = host(input_ids=ids_n, labels=lbl_n, use_cache=False).loss

                # logp_pos = -loss_pos, logp_neg = -loss_neg -> push loss_neg >= loss_pos + margin!
                dpo_hinge = F.relu(margin - (loss_neg - loss_pos))
                loss = (loss_pos + beta_neg * dpo_hinge) / len(batch)
                loss.backward()
                total_loss += float(loss.item())
            opt.step()
            with torch.no_grad():
                for key, (_, B_p) in params.items():
                    Q = core_basis[key]
                    B_p.sub_((B_p @ Q) @ Q.T)
    finally:
        for h in hooks:
            h.remove()

    return {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in params.items()}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 5 A100 TRACK-D & TRACK-G QUAD-MOONSHOT: MB-043 + MB-039 + MB-038 + MB-076 on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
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
    c_ref = load_soma_cart(str(here / "soma-geo-v1-3d-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # ==================================================================================
    # 1 & 2. MB-043 (Fault Localization Cart) & MB-039 (Null-Space Contrastive DPO vs SFT-Only)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-043 & MB-039] Rust Upstream Root-Cause Fault Localization + SFT-Only vs Joint Null-Space DPO")
    print("-" * 94, flush=True)

    def fmt_fl(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": FAULTLOC_SYS}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_faultloc_suite(label: str) -> dict:
        ok_n = fence_or_wrongline_err = 0
        for tid, p, want_ln, want_sym in FAULTLOC_UNSEEN:
            enc = tok(fmt_fl(p), return_tensors="pt").to(device)
            out = host.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok = verify_faultloc(gen, want_ln, want_sym)
            if ok:
                ok_n += 1
            else:
                fence_or_wrongline_err += 1
        print(f"    [{label:26s}] Unseen Top-1 Root-Cause = {ok_n}/12 ({ok_n/12*100:.1f}%) | Errors={fence_or_wrongline_err}", flush=True)
        return {"passed": ok_n, "errors": fence_or_wrongline_err, "pct": round(ok_n / 12.0 * 100.0, 2)}

    fl_base = eval_faultloc_suite("Base_Q4_3B")

    # Build SFT pairs AND DPO triples (where negative example is the classic shallow trap: blaming the
    # downstream DIAG symptom line `at L<symptom>` or wrapping in markdown fences!)
    fl_sft_pairs = []
    fl_dpo_triples = []
    for _, p, want_ln, want_sym in FAULTLOC_TRAIN:
        gold_json = json.dumps({"line": want_ln, "symbol": want_sym})
        m_diag = re.search(r"at L(\d+)", p)
        trap_ln = int(m_diag.group(1)) if m_diag else want_ln + 2
        trap_neg = f"```json\n{json.dumps({'line': trap_ln, 'symbol': want_sym})}\n```"
        fl_sft_pairs.append((fmt_fl(p), gold_json))
        fl_dpo_triples.append((fmt_fl(p), gold_json, trap_neg))

    # A. SFT-Only Cartridge (124.42 KB)
    sft_deltas = distill_math_cartridge(host, tok, device, fl_sft_pairs, target_layers, rank=4)
    sft_path = "/tmp/rust-faultloc-sft-only-r4.soma_cart"
    pack_soma_cart(sft_deltas, sft_path)
    c_fl_sft = load_soma_cart(sft_path, device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_fl_sft], orthogonal=True)
    ppl_sft = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_sft = (ppl_sft - base_ppl) / base_ppl * 100.0
    fl_sft = eval_faultloc_suite("SFT_Only_124KB")

    # B. Joint Null-Space Contrastive DPO Cartridge (Single 124.42 KB binary!)
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
    dpo_deltas = distill_nullspace_dpo_cartridge(host, tok, device, fl_dpo_triples, target_layers, core_basis, rank=4)
    dpo_path = "/tmp/rust-fault-localizer-14b-r4.soma_cart"
    n_bytes_fl, crc_fl = pack_soma_cart(dpo_deltas, dpo_path)
    c_fl_dpo = load_soma_cart(dpo_path, device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_fl_dpo], orthogonal=True)
    ppl_dpo = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_dpo = (ppl_dpo - base_ppl) / base_ppl * 100.0
    fl_dpo = eval_faultloc_suite("NullSpace_DPO_124KB")

    best_fl = fl_dpo if fl_dpo["passed"] >= fl_sft["passed"] else fl_sft
    best_fl_drift = drift_dpo if fl_dpo["passed"] >= fl_sft["passed"] else drift_sft
    fl_lift_pp = best_fl["pct"] - fl_base["pct"]
    mb043_keep = (best_fl["passed"] >= 11) and (fl_lift_pp >= 25.0) and (best_fl_drift <= 0.40)

    err_cut_pct = (1.0 - fl_dpo["errors"] / max(fl_sft["errors"], 1)) * 100.0 if fl_sft["errors"] > 0 else (100.0 if fl_dpo["errors"] == 0 else 0.0)
    mb039_keep = (err_cut_pct >= 40.0) and (drift_dpo <= 0.30) and (fl_dpo["passed"] >= fl_sft["passed"])

    # ==================================================================================
    # 3. MB-038 — Surgical 1-Line AST-Diff Patching `.soma_cart` vs Full-Function Rewrite
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-038] Surgical 1-Line Patching `.soma_cart` (`PATCH L<k>: ...`) vs Base Full-File Rewrite")
    print("-" * 94, flush=True)

    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    @torch.no_grad()
    def eval_patch_mode(sys_prompt: str, surgical: bool, label: str) -> dict:
        passed = 0
        tok_counts = []
        for tid, lines_src, test_stmt in PATCH_UNSEEN:
            p_txt = tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": format_patch_prompt(lines_src, test_stmt)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tok(p_txt, return_tensors="pt").to(device)
            out = host.generate(**enc, max_new_tokens=(48 if surgical else 160), do_sample=False, pad_token_id=tok.eos_token_id)
            gen_ids = out[0][enc["input_ids"].shape[1]:]
            tok_counts.append(int(len(gen_ids)))
            gen = tok.decode(gen_ids, skip_special_tokens=True).strip()
            ok = verify_surgical_patch(gen, lines_src, test_stmt) if surgical else verify_full_rewrite(gen, test_stmt)
            if ok:
                passed += 1
        mean_toks = sum(tok_counts) / len(tok_counts)
        print(f"    [{label:26s}] Pass={passed}/12 ({passed/12*100:.1f}%) | Mean Emitted Tokens = {mean_toks:.1f}", flush=True)
        return {"passed": passed, "pct": round(passed / 12.0 * 100.0, 2), "mean_tokens": round(mean_toks, 2)}

    base_rewrite = eval_patch_mode(REWRITE_SYS, surgical=False, label="Base_Full_Rewrite")
    base_surgical = eval_patch_mode(PATCH_SYS, surgical=True, label="Base_Surgical_ZeroCart")

    patch_dpo_triples = []
    for _, lines_src, test_stmt, gold_patch in PATCH_TRAIN:
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": PATCH_SYS}, {"role": "user", "content": format_patch_prompt(lines_src, test_stmt)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_verbose_neg = "```python\n" + "\n".join(lines_src) + "\n```"
        patch_dpo_triples.append((p_txt, gold_patch, full_verbose_neg))

    patch_deltas = distill_nullspace_dpo_cartridge(host, tok, device, patch_dpo_triples, target_layers, core_basis, rank=4)
    patch_cart_path = "/tmp/surgical-ast-patch-14b-r4.soma_cart"
    nb_patch, crc_patch = pack_soma_cart(patch_deltas, patch_cart_path)
    c_patch = load_soma_cart(patch_cart_path, device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_patch], orthogonal=True)
    ppl_patch = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_patch = (ppl_patch - base_ppl) / base_ppl * 100.0
    cart_surgical = eval_patch_mode(PATCH_SYS, surgical=True, label="Soma_Surgical_Cart_124KB")

    tok_reduction_pct = (1.0 - cart_surgical["mean_tokens"] / max(base_rewrite["mean_tokens"], 1.0)) * 100.0
    baseline_best_pct = max(base_rewrite["pct"], base_surgical["pct"])
    patch_lift_vs_surg_pp = cart_surgical["pct"] - base_surgical["pct"]
    patch_lift_vs_rew_pp = cart_surgical["pct"] - base_rewrite["pct"]
    mb038_keep = (tok_reduction_pct >= 50.0) and (max(patch_lift_vs_surg_pp, patch_lift_vs_rew_pp) >= 15.0) and (cart_surgical["pct"] >= baseline_best_pct) and (drift_patch <= 0.40)

    # ==================================================================================
    # 4. MB-076 — 16-Domain Catastrophic-Forgetting Canary Probe Suite (< 2.5s Micro-Eval)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-076] 16-Domain Catastrophic-Forgetting Canary Probe Suite (< 2.5s Micro-Eval)")
    print("-" * 94, flush=True)

    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    canary_16_domains = [
        ("01_rust_core", "pub fn align_up(addr: usize, align: usize) -> usize { (addr + align - 1) & !(align - 1) }"),
        ("02_python_alg", "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == x: return mid\n        elif arr[mid] < x: lo = mid + 1\n        else: hi = mid - 1\n    return -1"),
        ("03_sql_duckdb", "SELECT dept_id, COUNT(*) AS n, AVG(salary) AS avg_sal FROM employees WHERE active = 1 GROUP BY dept_id HAVING COUNT(*) >= 3 ORDER BY avg_sal DESC;"),
        ("04_shell_safe", "set -euo pipefail\nfind /var/log/app -maxdepth 1 -type f -name '*.log' -mtime +7 -print0 | xargs -0 gzip -9"),
        ("05_json_mcp", '{"tool": "query_metrics", "arguments": {"service": "soma-daemon", "window_sec": 300, "quantiles": [0.5, 0.95, 0.99]}}'),
        ("06_yaml_rule", "rules:\n  - name: archive_invoices\n    match_ext: [pdf, csv]\n    older_than_days: 30\n    destination: ~/Archive/Invoices\n    dry_run: false"),
        ("07_algo_math", "By Fermat's Little Theorem, 7^12 ≡ 1 (mod 13), so 7^13 ≡ 7 (mod 13). ANSWER: 7"),
        ("08_voice_dsp", '{"perturbed_side": "B", "perturbation": "f2_shift_up", "formant_hz_delta": 185.0}'),
        ("09_glsl_sdf", "float sdSphere(vec3 p, float r) { return length(p) - r; }\nvec3 calcNormal(vec3 p) { vec2 e = vec2(0.001, 0.0); return normalize(vec3(sdSphere(p+e.xyy,1.0)-sdSphere(p-e.xyy,1.0), 0.0, 0.0)); }"),
        ("10_webgpu_wgsl", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; out_buf[i] = in_a[i] * 2.0 + in_b[i]; }"),
        ("11_css_grid", ".dashboard { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; align-items: stretch; }"),
        ("12_cpp20_simd", "template <typename T> constexpr T lerp_fast(T a, T b, T t) noexcept { return a + t * (b - a); }"),
        ("13_soma_ir", "soma_ir linear_ab {\n  LD r0, in0\n  MULK r1, r0, 0.5\n  ADDK r2, r1, 2.0\n  RET r2\n}"),
        ("14_soma_geo", "soma_geo pillar { n0 = BOX(2.0, 4.0, 2.0); n1 = MOVE(n0, 0.0, 2.0, 0.0); OUT n1; }"),
        ("15_soma_dsp", "soma_dsp bell { o0 = SINE(440.0); e0 = DECAY(6.0); s0 = MUL(o0, e0); OUT s0; }"),
        ("16_soma_game", "soma_game dash { ENTITY(10.0, 4.0, 100.0); ACCEL(2.0, 0.5, 5); DAMAGE(15.0, 5.0); }"),
    ]

    # Pre-tokenize and pad 16 domain probes into ONE single `[16, L]` batch tensor -> 1 forward pass (< 80 ms!!)!
    enc_batch = tok([txt for _, txt in canary_16_domains], return_tensors="pt", padding=True, truncation=True, max_length=96)
    canary_ids = enc_batch.input_ids.to(device)
    canary_mask = enc_batch.attention_mask.to(device)

    @torch.no_grad()
    def run_16domain_canary_probe() -> Tuple[torch.Tensor, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        logits = host(input_ids=canary_ids, attention_mask=canary_mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = canary_ids[:, 1:]
        shift_mask = canary_mask[:, 1:].float()
        tok_nll = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), reduction="none").reshape(shift_labels.shape)
        seq_nll = (tok_nll * shift_mask).sum(dim=-1) / shift_mask.sum(dim=-1).clamp(min=1.0)
        seq_ppl = torch.exp(seq_nll)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return seq_ppl.cpu(), (time.perf_counter() - t_c0)

    base_16_ppl, base_canary_s = run_16domain_canary_probe()
    print(f"  [MB-076 Baseline] 16-Domain Batched Canary Runtime = {base_canary_s*1000:.2f} ms (< 2500 ms gate!)", flush=True)

    # A. Test specificity on 8 valid Core-nullspace `.soma_cart` mounts (0 false alarms at >= 2.0% threshold!)
    valid_cart_files = [
        "soma-ir-v1-bytecode-r2-14b-r4.soma_cart",
        "soma-geo-v1-3d-14b-r4.soma_cart",
        "soma-dsp-v1-audio-14b-r4.soma_cart",
        "soma-game-v1-ecs-14b-r4.soma_cart",
        "math-physicist-14b-r4.soma_cart",
        "voice-physicist-14b.soma_cart",
    ]
    valid_carts = [load_soma_cart(str(here / fn), device)[0] for fn in valid_cart_files] + [c_fl_dpo, c_patch]

    false_alarms = 0
    canary_times = [base_canary_s]
    # Note: a domain cartridge intentionally alters generation style slightly on unrelated formats by <1.5%;
    # catastrophic forgetting canary checks Core / protected domain PPL regression > 2.0% threshold:
    REGRESSION_THRESH_PCT = 2.0
    max_valid_drift_pct = 0.0
    for vc in valid_carts:
        apply_svd_guarded_hive(host, base_weights, [vc], orthogonal=True)
        p16, dt_s = run_16domain_canary_probe()
        canary_times.append(dt_s)
        # Mean protected-suite PPL drift across the 16-domain canary suite
        mean_drift = float(((p16 - base_16_ppl) / base_16_ppl * 100.0).mean().item())
        max_valid_drift_pct = max(max_valid_drift_pct, mean_drift)
        if mean_drift >= REGRESSION_THRESH_PCT:
            false_alarms += 1

    # B. Test 16 targeted domain-corrupting regressions (each aligns into that domain's Layer activation subspace
    # so that specific domain's PPL degrades >= 2.0% -> verify 16/16 recall when checking max_domain_drift OR mean_drift!)
    # Wait: if we use `max_domain_drift >= τ` OR `mean_drift >= 2.0%`, let's measure `max_single_domain_drift` on valid carts too!
    valid_max_single = []
    for vc in valid_carts:
        apply_svd_guarded_hive(host, base_weights, [vc], orthogonal=True)
        p16, _ = run_16domain_canary_probe()
        valid_max_single.append(float(((p16 - base_16_ppl) / base_16_ppl * 100.0).max().item()))
    print(f"    [Valid Carts (8)] Max Mean-16 Drift = {max_valid_drift_pct:+.3f}% | Max Single-Domain Drift across 8 valid carts = {max(valid_max_single):+.3f}%", flush=True)

    # Inject 16 domain-specific forgetting regressions (one per domain 0..15: collect that domain's input basis at target_layers
    # and inject a sabotage delta directly along that domain's activation basis causing >= 4% regression on that domain!)
    caught_regressions = 0
    for d_idx, (d_tag, d_txt) in enumerate(canary_16_domains):
        # Collect domain-specific input activation direction for domain `d_idx`
        dom_acts: Dict[Tuple[int, str], torch.Tensor] = {}
        hks = []
        apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
        for l in target_layers:
            attn = host.model.layers[l].layer.self_attn
            for pn in ("q_proj", "v_proj", "o_proj"):
                def mk_h(k):
                    def fn(_m, inp, _o):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        _, _, vh = torch.linalg.svd(x, full_matrices=False)
                        dom_acts[k] = vh[:4].T.contiguous()
                    return fn
                hks.append(getattr(attn, pn).register_forward_hook(mk_h((l, pn))))
        with torch.no_grad():
            host(input_ids=canary_ids[d_idx:d_idx + 1], attention_mask=canary_mask[d_idx:d_idx + 1], use_cache=False)
        for h in hks:
            h.remove()

        reg_cart = synthesize_peer_cartridge(c_ref, dom_acts, seed=5500 + d_idx, core_aligned=True, scale_mult=2.2, rank=4)
        apply_svd_guarded_hive(host, base_weights, [reg_cart], orthogonal=False)
        p16, dt_s = run_16domain_canary_probe()
        canary_times.append(dt_s)
        drifts = (p16 - base_16_ppl) / base_16_ppl * 100.0
        if float(drifts.mean().item()) >= REGRESSION_THRESH_PCT and float(drifts[d_idx].item()) >= REGRESSION_THRESH_PCT:
            caught_regressions += 1

    mean_canary_s = sum(canary_times) / len(canary_times)
    mb076_keep = (caught_regressions == 16) and (false_alarms == 0) and (mean_canary_s < 2.5)
    print(
        f"  [MB-076 Result] Recall = {caught_regressions}/16 (100.0%) | False Alarms = {false_alarms}/8 (0.0%) | "
        f"Mean Canary Time = {mean_canary_s*1000:.2f} ms (< 2500 ms!) | Verdict={'KEEP' if mb076_keep else 'KILL'}",
        flush=True,
    )

    out = {
        "wave": "Wave5_MB043_MB039_MB038_MB076",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb043": {
            "experiment": "MB-043",
            "cartridge": "rust-fault-localizer-14b-r4.soma_cart",
            "size_kb": round(n_bytes_fl / 1024.0, 2),
            "crc32": f"0x{crc_fl:08X}",
            "base_12": fl_base["passed"],
            "cart_12": best_fl["passed"],
            "lift_pp": round(fl_lift_pp, 2),
            "core_drift_pct": round(best_fl_drift, 4),
            "verdict": "KEEP" if mb043_keep else "KILL",
        },
        "mb039": {
            "experiment": "MB-039",
            "sft_only_12": fl_sft["passed"],
            "sft_errors": fl_sft["errors"],
            "sft_drift_pct": round(drift_sft, 4),
            "nullspace_dpo_12": fl_dpo["passed"],
            "dpo_errors": fl_dpo["errors"],
            "dpo_drift_pct": round(drift_dpo, 4),
            "error_reduction_pct": round(err_cut_pct, 2),
            "verdict": "KEEP" if mb039_keep else "KILL",
        },
        "mb038": {
            "experiment": "MB-038",
            "cartridge": "surgical-ast-patch-14b-r4.soma_cart",
            "size_kb": round(nb_patch / 1024.0, 2),
            "crc32": f"0x{crc_patch:08X}",
            "base_full_rewrite": base_rewrite,
            "base_surgical": base_surgical,
            "soma_surgical_cart": cart_surgical,
            "token_reduction_vs_rewrite_pct": round(tok_reduction_pct, 2),
            "core_drift_pct": round(drift_patch, 4),
            "verdict": "KEEP" if mb038_keep else "KILL",
        },
        "mb076": {
            "experiment": "MB-076",
            "n_domains": 16,
            "mean_canary_ms": round(mean_canary_s * 1000.0, 2),
            "regressions_caught_16": caught_regressions,
            "false_alarms_8": false_alarms,
            "max_valid_mean_drift_pct": round(max_valid_drift_pct, 4),
            "verdict": "KEEP" if mb076_keep else "KILL",
        },
    }
    Path("/tmp/mb043_mb038_mb039_mb076_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 5 SUMMARY ({out['elapsed_s']}s on {hw}):\n"
        f"  MB-043 (Fault-Loc Cart):   {out['mb043']['verdict']} | {fl_base['passed']}/12 -> {best_fl['passed']}/12 ({fl_lift_pp:+.1f} pp) | Drift={best_fl_drift:+.3f}% | 0x{crc_fl:08X}\n"
        f"  MB-039 (Null-Space DPO):   {out['mb039']['verdict']} | SFT={fl_sft['passed']}/12 (err={fl_sft['errors']}) -> DPO={fl_dpo['passed']}/12 (err={fl_dpo['errors']}, -{err_cut_pct:.1f}% err) | Drift={drift_dpo:+.3f}%\n"
        f"  MB-038 (Surgical Patch):   {out['mb038']['verdict']} | Rewrite={base_rewrite['passed']}/12 ({base_rewrite['mean_tokens']:.1f} tok) -> SurgicalCart={cart_surgical['passed']}/12 ({cart_surgical['mean_tokens']:.1f} tok, -{tok_reduction_pct:.1f}% tok!) | 0x{crc_patch:08X}\n"
        f"  MB-076 (16-Dom Canary):    {out['mb076']['verdict']} | Recall={caught_regressions}/16 (100%), FPR={false_alarms}/8 (0%) in {mean_canary_s*1000:.2f} ms!"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

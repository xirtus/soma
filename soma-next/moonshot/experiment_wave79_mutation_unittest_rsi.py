#!/usr/bin/env python3
"""experiment_wave79_mutation_unittest_rsi.py — Wave 79 Colab Local Fast RSI Breakthrough:

Tests **MB-239 (Zero-Teacher Mutation-Killing Unit-Test Synthesis RSI on `1.55 GB Q4_1 3B`)**:
  - Given a Python function specification, the model must output ONLY `assert ...` statements
    (zero markdown fences, zero prose, zero `def`) that:
      1. PASS on the hidden reference implementation, AND
      2. FAIL (kill) BOTH seeded buggy mutants (boundary/off-by-one/empty-input/sign/overflow)!
  - Self-plays `UTEST_TRAIN_8` -> `/tmp/rsi-utest-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `UTEST_UNSEEN_10` (10 unseen specs x 2 mutants each = 20 mutants!).
  - Keep Gate: `utest_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

UTEST_SYS = "Write ONLY Python `assert` statements (one per line, no def, no import, no markdown fences, no explanations) to thoroughly test the given function."

# Each entry: (prompt, reference_code, [mutant1_code, mutant2_code])
UTEST_TRAIN_8: List[Tuple[str, str, List[str]]] = [
    (
        "Write `assert` tests for `clamp(x, lo, hi)` which clamps `x` into `[lo, hi]`.",
        "def clamp(x, lo, hi): return max(lo, min(hi, x))",
        ["def clamp(x, lo, hi): return min(hi, x)", "def clamp(x, lo, hi): return max(lo, x)"],
    ),
    (
        "Write `assert` tests for `is_even(n)` returning `True` if `n` is even, `False` otherwise (including 0 and negatives).",
        "def is_even(n): return n % 2 == 0",
        ["def is_even(n): return n > 0 and n % 2 == 0", "def is_even(n): return n % 2 != 0"],
    ),
    (
        "Write `assert` tests for `safe_div(a, b)` returning `a / b` or `None` if `b == 0`.",
        "def safe_div(a, b): return None if b == 0 else a / b",
        ["def safe_div(a, b): return a / b", "def safe_div(a, b): return 0 if b == 0 else a / b"],
    ),
    (
        "Write `assert` tests for `max_or_none(xs)` returning max element of list `xs` or `None` if empty.",
        "def max_or_none(xs): return max(xs) if xs else None",
        ["def max_or_none(xs): return max(xs)", "def max_or_none(xs): return min(xs) if xs else None"],
    ),
    (
        "Write `assert` tests for `count_vowels(s)` counting lowercase/uppercase `aeiou` in string `s`.",
        "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')",
        ["def count_vowels(s): return sum(1 for c in s if c in 'aeiou')", "def count_vowels(s): return len(s)"],
    ),
    (
        "Write `assert` tests for `is_sorted(xs)` returning `True` if non-decreasing list `xs` (empty/1-elem is True).",
        "def is_sorted(xs): return all(xs[i] <= xs[i+1] for i in range(len(xs)-1))",
        ["def is_sorted(xs): return all(xs[i] < xs[i+1] for i in range(len(xs)-1))", "def is_sorted(xs): return True"],
    ),
    (
        "Write `assert` tests for `reverse_words(s)` reversing word order in space-separated string `s`.",
        "def reverse_words(s): return ' '.join(reversed(s.split()))",
        ["def reverse_words(s): return s[::-1]", "def reverse_words(s): return ' '.join(s.split())"],
    ),
    (
        "Write `assert` tests for `abs_diff(a, b)` returning `|a - b|`.",
        "def abs_diff(a, b): return abs(a - b)",
        ["def abs_diff(a, b): return a - b", "def abs_diff(a, b): return a + b"],
    ),
]

UTEST_UNSEEN_10: List[Tuple[str, str, List[str]]] = [
    (
        "Write `assert` tests for `binary_search(xs, target)` returning index of `target` in sorted `xs` or `-1` if absent (test empty, first, last, missing).",
        "def binary_search(xs, t):\n lo, hi = 0, len(xs)-1\n while lo <= hi:\n  m=(lo+hi)//2\n  if xs[m]==t: return m\n  if xs[m]<t: lo=m+1\n  else: hi=m-1\n return -1",
        [
            "def binary_search(xs, t):\n lo, hi = 0, len(xs)-1\n while lo < hi:\n  m=(lo+hi)//2\n  if xs[m]==t: return m\n  if xs[m]<t: lo=m+1\n  else: hi=m-1\n return -1",
            "def binary_search(xs, t): return xs.index(t) if t in xs else 0",
        ],
    ),
    (
        "Write `assert` tests for `is_palindrome(s)` ignoring case and non-alphanumeric chars (e.g. 'A man, a plan, a canal: Panama').",
        "def is_palindrome(s):\n t=''.join(c.lower() for c in s if c.isalnum())\n return t==t[::-1]",
        [
            "def is_palindrome(s): return s==s[::-1]",
            "def is_palindrome(s): return s.lower()==s.lower()[::-1]",
        ],
    ),
    (
        "Write `assert` tests for `dedup_preserve(xs)` removing duplicates while preserving first-seen order.",
        "def dedup_preserve(xs):\n seen=set(); out=[]\n for x in xs:\n  if x not in seen: seen.add(x); out.append(x)\n return out",
        [
            "def dedup_preserve(xs): return sorted(set(xs))",
            "def dedup_preserve(xs): return list(xs)",
        ],
    ),
    (
        "Write `assert` tests for `gcd(a, b)` returning greatest common divisor of non-negative integers `a, b` (including `0`).",
        "def gcd(a, b):\n while b: a, b = b, a % b\n return abs(a)",
        [
            "def gcd(a, b): return min(a, b)",
            "def gcd(a, b):\n while b > 1: a, b = b, a % b\n return a",
        ],
    ),
    (
        "Write `assert` tests for `flatten_one(xss)` flattening one level of nested lists (handling empty sublists).",
        "def flatten_one(xss): return [x for xs in xss for x in xs]",
        [
            "def flatten_one(xss): return list(xss)",
            "def flatten_one(xss): return [xs[0] for xs in xss if xs]",
        ],
    ),
    (
        "Write `assert` tests for `balanced_parens(s)` checking if `()` brackets in `s` are balanced (test empty, `)(`, `(()`, `(())`).",
        "def balanced_parens(s):\n d=0\n for c in s:\n  if c=='(': d+=1\n  elif c==')': d-=1\n  if d<0: return False\n return d==0",
        [
            "def balanced_parens(s): return s.count('(')==s.count(')')",
            "def balanced_parens(s): return s.count('(')>=s.count(')')",
        ],
    ),
    (
        "Write `assert` tests for `merge_sorted(a, b)` merging two sorted lists into one sorted list (preserving duplicates).",
        "def merge_sorted(a, b): return sorted(a + b)",
        [
            "def merge_sorted(a, b): return sorted(set(a + b))",
            "def merge_sorted(a, b): return a + b",
        ],
    ),
    (
        "Write `assert` tests for `chunk_list(xs, k)` splitting `xs` into chunks of size `k` (last chunk may be shorter).",
        "def chunk_list(xs, k): return [xs[i:i+k] for i in range(0, len(xs), k)]",
        [
            "def chunk_list(xs, k): return [xs[i:i+k] for i in range(0, len(xs)-len(xs)%k, k)]",
            "def chunk_list(xs, k): return [xs]",
        ],
    ),
    (
        "Write `assert` tests for `factorial(n)` returning `n!` for `n >= 0` (`0! == 1`).",
        "def factorial(n):\n r=1\n for i in range(2, n+1): r*=i\n return r",
        [
            "def factorial(n): return 0 if n==0 else n*factorial(n-1)",
            "def factorial(n): return n*(n-1) if n>1 else 1",
        ],
    ),
    (
        "Write `assert` tests for `second_largest(xs)` returning the second largest distinct integer in `xs`, or `None` if fewer than 2 distinct values.",
        "def second_largest(xs):\n u=sorted(set(xs))\n return u[-2] if len(u)>=2 else None",
        [
            "def second_largest(xs): return sorted(xs)[-2] if len(xs)>=2 else None",
            "def second_largest(xs): return max(xs) if xs else None",
        ],
    ),
]


def run_mut_test(raw_asserts: str, ref_code: str, mutants: List[str], allow_strip: bool = False) -> Tuple[bool, str]:
    txt = raw_asserts.strip()
    if not txt:
        return False, "empty"
    if "```" in txt:
        if not allow_strip:
            return False, "markdown_fence"
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines or any(not ln.startswith("assert ") for ln in lines):
        return False, "only_assert_lines_allowed"
    body = "\n".join(lines)
    try:
        r_ref = subprocess.run([sys.executable, "-c", f"{ref_code}\n{body}\n"], capture_output=True, text=True, timeout=4)
        if r_ref.returncode != 0:
            return False, f"failed_on_ref: {(r_ref.stderr or r_ref.stdout).strip()[:100]}"
        for idx, m in enumerate(mutants):
            r_m = subprocess.run([sys.executable, "-c", f"{m}\n{body}\n"], capture_output=True, text=True, timeout=4)
            if r_m.returncode == 0:
                return False, f"mutant_{idx+1}_survived"
        return True, ""
    except Exception as exc:
        return False, str(exc)[:100]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 79 `MB-239` ZERO-TEACHER MUTATION-KILLING UNIT-TEST RSI on {hw}")
    print("=" * 94, flush=True)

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

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": UTEST_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_ut10(tag: str) -> int:
        ok = 0
        for prompt, ref_c, muts in UTEST_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_mut_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), ref_c, muts)[0]:
                ok += 1
        print(f"  [{tag} UTEST_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_ut = eval_ut10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, ref_c, muts) in enumerate(UTEST_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_mut_test(rg, ref_c, muts)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Previous failure: {err}\n# Include edge cases (empty, 0, negative, boundary). Output ONLY `assert ...` lines."), return_tensors="pt").to(device)
                for k_i in range(5):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=140, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_mut_test(cand, ref_c, muts)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-utest-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-utest-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_ut = eval_ut10("Gen1")
    keep = (a_ut >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave79_mutation_unittest_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_utest_unseen_10": b_ut,
        "gen1_utest_unseen_10": a_ut,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave79_utest_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 79 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | UTest={b_ut}/10 -> {a_ut}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

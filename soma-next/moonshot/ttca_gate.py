#!/usr/bin/env python3
"""TTCA-M1: Frozen Expected Time-to-Correct-Answer (E[TTCA]) & Overthinking-Tax Verifier.

Zero external dependencies (Python stdlib only; optional torch for tensor helpers).
Replaces static next-token PPL and raw TPS with deterministic verifier-gated metrics:
  - pass@1 (p_pass)
  - E[N_think], E[N_ans], E[N_tok]
  - v_tps (tokens/second)
  - TPCS (Tokens Per Correct Solution = E[N_tok] / p_pass)
  - E[TTCA] = (1 / p_pass) * (E[T_prefill] + E[N_tok] / v_tps)
  - Overthinking-Tax: Right -> Wrong flip rate, Wrong -> Right flip rate,
    and overthinking_ratio (fraction of tokens emitted after first correct state).

Stratified 3-tier frozen benchmark suite (12 tasks: 4 Easy, 4 Medium, 4 Hard),
combining deterministic `rustc --test` verification and exact algorithmic math.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ============================================================================
# Data Structures
# ============================================================================

@dataclass(frozen=True)
class TTCATask:
    task_id: str
    tier: str  # "easy" | "medium" | "hard"
    kind: str  # "math" | "rust"
    prompt: str
    reference_solution: str
    expected_answer: Optional[str] = None
    test_harness: Optional[str] = None


@dataclass
class TaskVerification:
    task_id: str
    tier: str
    kind: str
    passed: bool
    extracted_answer: str
    error: str = ""
    verifier_ms: float = 0.0
    # Overthinking-Tax diagnostics
    right_to_wrong_flip: bool = False
    wrong_to_right_flip: bool = False
    first_correct_checkpoint: Optional[int] = None
    total_checkpoints: int = 1
    overthinking_ratio: float = 0.0


@dataclass
class TTCARecord:
    task_id: str
    tier: str
    kind: str
    response_text: str
    n_think: int
    n_ans: int
    prefill_s: float
    decode_s: float
    rho_depth: float = 1.0
    verification: Optional[TaskVerification] = None

    @property
    def n_tok(self) -> int:
        return self.n_think + self.n_ans

    @property
    def tps(self) -> float:
        return (self.n_tok / self.decode_s) if self.decode_s > 1e-9 else 0.0


@dataclass
class TierMetrics:
    tier: str
    n_tasks: int
    n_passed: int
    pass_at_1: float
    e_n_think: float
    e_n_ans: float
    e_n_tok: float
    e_prefill_s: float
    v_tps: float
    mean_rho_depth: float
    tpcs: float
    e_ttca_s: float
    right_to_wrong_flips: int
    wrong_to_right_flips: int
    r2w_flip_rate: float
    mean_overthinking_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in ("tpcs", "e_ttca_s"):
            if math.isinf(d[k]) or math.isnan(d[k]):
                d[k] = None
        return d


# ============================================================================
# Stratified 3-Tier Frozen Task Suite (4 Easy, 4 Medium, 4 Hard)
# ============================================================================

def get_frozen_suite(tiers: Optional[Sequence[str]] = None) -> List[TTCATask]:
    """Return the deterministic 12-task stratified TTCA-M1 suite."""
    suite: List[TTCATask] = [
        # ---------------- EASY (4 tasks: 2 math, 2 rust) ----------------
        TTCATask(
            task_id="easy_math_linear",
            tier="easy",
            kind="math",
            prompt=(
                "Solve for x: 7x - 19 = 30. "
                "Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="7",
            reference_solution="<think>7x = 30 + 19 = 49, so x = 7.</think>\n\\boxed{7}",
        ),
        TTCATask(
            task_id="easy_math_pow2_sum",
            tier="easy",
            kind="math",
            prompt=(
                "Compute the exact sum 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128. "
                "Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="255",
            reference_solution="<think>Sum of 2^0..2^7 is 2^8 - 1 = 255.</think>\n\\boxed{255}",
        ),
        TTCATask(
            task_id="easy_rust_pow2",
            tier="easy",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn is_pow2(n: u64) -> bool` that returns true "
                "if and only if `n` is a power of two (0 is not a power of two). "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>n > 0 && (n & (n - 1)) == 0.</think>\n"
                "```rust\npub fn is_pow2(n: u64) -> bool {\n    n != 0 && (n & (n - 1)) == 0\n}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_is_pow2() {\n"
                "        assert!(!is_pow2(0));\n"
                "        assert!(is_pow2(1));\n"
                "        assert!(is_pow2(2));\n"
                "        assert!(!is_pow2(3));\n"
                "        assert!(is_pow2(1u64 << 63));\n"
                "        assert!(!is_pow2((1u64 << 63) + 1));\n"
                "    }\n}\n"
            ),
        ),
        TTCATask(
            task_id="easy_rust_align_up",
            tier="easy",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn align_up(addr: usize, align: usize) -> usize` "
                "where `align` is a power of two, returning the smallest multiple of `align` >= `addr` "
                "(using wrapping/saturating-safe arithmetic for normal addresses). "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>(addr + align - 1) & !(align - 1).</think>\n"
                "```rust\npub fn align_up(addr: usize, align: usize) -> usize {\n"
                "    (addr + align - 1) & !(align - 1)\n}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_align_up() {\n"
                "        assert_eq!(align_up(0, 64), 0);\n"
                "        assert_eq!(align_up(1, 64), 64);\n"
                "        assert_eq!(align_up(64, 64), 64);\n"
                "        assert_eq!(align_up(65, 64), 128);\n"
                "        assert_eq!(align_up(4097, 4096), 8192);\n"
                "    }\n}\n"
            ),
        ),
        # ---------------- MEDIUM (4 tasks: 2 math, 2 rust) ----------------
        TTCATask(
            task_id="med_math_mod_exp",
            tier="medium",
            kind="math",
            prompt=(
                "Compute the remainder when 3^20 is divided by 17. "
                "Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="13",
            reference_solution=(
                "<think>By Fermat's Little Theorem, 3^16 == 1 (mod 17). "
                "So 3^20 == 3^4 = 81 (mod 17). 81 = 4*17 + 13, remainder is 13.</think>\n"
                "\\boxed{13}"
            ),
        ),
        TTCATask(
            task_id="med_math_grid_paths",
            tier="medium",
            kind="math",
            prompt=(
                "How many shortest lattice paths go from (0, 0) to (6, 4) moving only right (+1, 0) "
                "or up (0, +1)? Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="210",
            reference_solution=(
                "<think>Total steps = 6 + 4 = 10. Choose 4 up steps: C(10, 4) = 10*9*8*7 / 24 = 210.</think>\n"
                "\\boxed{210}"
            ),
        ),
        TTCATask(
            task_id="med_rust_uleb128",
            tier="medium",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)>` "
                "that decodes an unsigned LEB128 varint from `bytes`, returning `Some((value, bytes_consumed))`, "
                "or `None` if the input is truncated or overflows 64 bits. "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>Read 7 bits per byte until MSB (0x80) is 0; reject shift >= 64 or overflow.</think>\n"
                "```rust\n"
                "pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)> {\n"
                "    let mut val: u64 = 0;\n"
                "    let mut shift: u32 = 0;\n"
                "    for (i, &b) in bytes.iter().enumerate() {\n"
                "        if shift >= 64 { return None; }\n"
                "        let low = (b & 0x7F) as u64;\n"
                "        if shift == 63 && low > 1 { return None; }\n"
                "        val |= low << shift;\n"
                "        if (b & 0x80) == 0 { return Some((val, i + 1)); }\n"
                "        shift += 7;\n"
                "    }\n"
                "    None\n"
                "}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_uleb128() {\n"
                "        assert_eq!(decode_uleb128(&[0x00]), Some((0, 1)));\n"
                "        assert_eq!(decode_uleb128(&[0x7F]), Some((127, 1)));\n"
                "        assert_eq!(decode_uleb128(&[0xE5, 0x8E, 0x26]), Some((624485, 3)));\n"
                "        assert_eq!(decode_uleb128(&[0x80]), None);\n"
                "        assert_eq!(decode_uleb128(&[]), None);\n"
                "    }\n}\n"
            ),
        ),
        TTCATask(
            task_id="med_rust_crc16",
            tier="medium",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn crc16_ccitt(data: &[u8]) -> u16` implementing "
                "CRC-16/CCITT-FALSE (init=0xFFFF, poly=0x1021, no reflection, no final xor). "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>Init 0xFFFF, xor byte << 8, 8 shifts with poly 0x1021.</think>\n"
                "```rust\n"
                "pub fn crc16_ccitt(data: &[u8]) -> u16 {\n"
                "    let mut crc: u16 = 0xFFFF;\n"
                "    for &b in data {\n"
                "        crc ^= (b as u16) << 8;\n"
                "        for _ in 0..8 {\n"
                "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };\n"
                "        }\n"
                "    }\n"
                "    crc\n"
                "}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_crc16() {\n"
                "        assert_eq!(crc16_ccitt(b\"123456789\"), 0x29B1);\n"
                "        assert_eq!(crc16_ccitt(b\"\"), 0xFFFF);\n"
                "    }\n}\n"
            ),
        ),
        # ---------------- HARD (4 tasks: 2 math, 2 rust) ----------------
        TTCATask(
            task_id="hard_math_crt",
            tier="hard",
            kind="math",
            prompt=(
                "Find the smallest positive integer N such that:\n"
                "  N ≡ 2 (mod 5)\n"
                "  N ≡ 3 (mod 7)\n"
                "  N ≡ 4 (mod 11)\n"
                "Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="367",
            reference_solution=(
                "<think>N = 5a + 2. Mod 7: 5a + 2 == 3 => 5a == 1 => a == 3 (mod 7), so N = 35b + 17. "
                "Mod 11: 35b + 17 == 4 => 2b + 6 == 4 => 2b == 9 == 20 => b == 10 (mod 11). "
                "So N = 35*10 + 17 = 367. Check: 367%5=2, 367%7=3, 367%11=4.</think>\n"
                "\\boxed{367}"
            ),
        ),
        TTCATask(
            task_id="hard_math_derangements",
            tier="hard",
            kind="math",
            prompt=(
                "How many permutations of {1, 2, 3, 4, 5, 6} have NO fixed points "
                "(i.e., derangement number !6)? "
                "Give your final integer answer inside \\boxed{...}."
            ),
            expected_answer="265",
            reference_solution=(
                "<think>D_0=1, D_1=0, D_2=1, D_3=2, D_4=9, D_5=44, D_6=5*(44+9)=265.</think>\n"
                "\\boxed{265}"
            ),
        ),
        TTCATask(
            task_id="hard_rust_lis_len",
            tier="hard",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn lis_len(nums: &[i32]) -> usize` that computes the "
                "length of the longest STRICTLY increasing subsequence of `nums` in O(n log n) time. "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>Maintain tails array with binary search (partition_point(|&x| x < v)).</think>\n"
                "```rust\n"
                "pub fn lis_len(nums: &[i32]) -> usize {\n"
                "    let mut tails: Vec<i32> = Vec::new();\n"
                "    for &v in nums {\n"
                "        let idx = tails.partition_point(|&x| x < v);\n"
                "        if idx == tails.len() {\n"
                "            tails.push(v);\n"
                "        } else {\n"
                "            tails[idx] = v;\n"
                "        }\n"
                "    }\n"
                "    tails.len()\n"
                "}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_lis() {\n"
                "        assert_eq!(lis_len(&[]), 0);\n"
                "        assert_eq!(lis_len(&[7, 7, 7, 7]), 1);\n"
                "        assert_eq!(lis_len(&[10, 9, 2, 5, 3, 7, 101, 18]), 4);\n"
                "        assert_eq!(lis_len(&[0, 1, 0, 3, 2, 3]), 4);\n"
                "        assert_eq!(lis_len(&[5, 4, 3, 2, 1]), 1);\n"
                "    }\n}\n"
            ),
        ),
        TTCATask(
            task_id="hard_rust_merge_intervals",
            tier="hard",
            kind="rust",
            prompt=(
                "Write a Rust function `pub fn merge_intervals(intervals: &[(i32, i32)]) -> Vec<(i32, i32)>` "
                "that merges all overlapping or touching closed intervals `[start, end]` and returns "
                "them sorted by start. Input may be unsorted or empty. "
                "Output the Rust code inside a ```rust ... ``` block."
            ),
            reference_solution=(
                "<think>Sort by (start, end), then sweep and merge if next.0 <= cur.1.</think>\n"
                "```rust\n"
                "pub fn merge_intervals(intervals: &[(i32, i32)]) -> Vec<(i32, i32)> {\n"
                "    if intervals.is_empty() { return Vec::new(); }\n"
                "    let mut sorted = intervals.to_vec();\n"
                "    sorted.sort_unstable();\n"
                "    let mut out: Vec<(i32, i32)> = Vec::with_capacity(sorted.len());\n"
                "    for (s, e) in sorted {\n"
                "        if let Some(last) = out.last_mut() {\n"
                "            if s <= last.1 {\n"
                "                if e > last.1 { last.1 = e; }\n"
                "                continue;\n"
                "            }\n"
                "        }\n"
                "        out.push((s, e));\n"
                "    }\n"
                "    out\n"
                "}\n```"
            ),
            test_harness=(
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn test_merge_intervals() {\n"
                "        assert_eq!(merge_intervals(&[]), vec![]);\n"
                "        assert_eq!(merge_intervals(&[(1, 3), (2, 6), (8, 10), (15, 18)]), vec![(1, 6), (8, 10), (15, 18)]);\n"
                "        assert_eq!(merge_intervals(&[(5, 7), (1, 4), (4, 5)]), vec![(1, 7)]);\n"
                "        assert_eq!(merge_intervals(&[(1, 10), (2, 3), (4, 8)]), vec![(1, 10)]);\n"
                "    }\n}\n"
            ),
        ),
    ]
    if tiers is None:
        return suite
    allowed = {t.lower() for t in tiers}
    return [t for t in suite if t.tier in allowed]


# ============================================================================
# Extraction & Deterministic Verification Helpers
# ============================================================================

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FINAL_ANS_RE = re.compile(r"(?:FINAL_ANSWER|Final Answer|Answer)\s*[:=]\s*([-+]?\d+(?:/\d+|\.\d+)?)", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:/\d+|\.\d+)?")
_RUST_FENCE_RE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def split_think_and_answer(text: str) -> Tuple[str, str]:
    """Split a response into (think_text, answer_text) around `</think>`."""
    if "</think>" in text:
        think, ans = text.split("</think>", 1)
        think = think.replace("<think>", "").strip()
        return think, ans.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def estimate_token_split(text: str, total_tokens: Optional[int] = None) -> Tuple[int, int]:
    """Estimate (n_think, n_ans) token counts proportionally when tokenizer isn't passed."""
    think, ans = split_think_and_answer(text)
    if total_tokens is not None and total_tokens > 0:
        t_len = len(think)
        a_len = len(ans)
        denom = max(1, t_len + a_len)
        n_think = int(round(total_tokens * (t_len / denom)))
        n_ans = max(0, total_tokens - n_think)
        return n_think, n_ans
    # Heuristic ~4 chars / token when exact count unavailable
    n_think = max(0, (len(think) + 3) // 4) if think else 0
    n_ans = max(1, (len(ans) + 3) // 4) if ans else 0
    return n_think, n_ans


def normalize_math_answer(raw: str) -> str:
    s = raw.strip().replace(",", "").replace("$", "").replace(" ", "")
    try:
        frac = Fraction(s)
        if frac.denominator == 1:
            return str(frac.numerator)
        return f"{frac.numerator}/{frac.denominator}"
    except Exception:
        return s.lower()


def extract_math_answer(text: str) -> str:
    _, ans = split_think_and_answer(text)
    search_space = ans if ans else text
    boxed = _BOXED_RE.findall(search_space)
    if boxed:
        return normalize_math_answer(boxed[-1])
    boxed_all = _BOXED_RE.findall(text)
    if boxed_all:
        return normalize_math_answer(boxed_all[-1])
    m = _FINAL_ANS_RE.findall(search_space)
    if m:
        return normalize_math_answer(m[-1])
    nums = _NUM_RE.findall(search_space)
    if nums:
        return normalize_math_answer(nums[-1])
    return ""


def extract_rust_code(text: str) -> str:
    _, ans = split_think_and_answer(text)
    search_space = ans if ans else text
    blocks = _RUST_FENCE_RE.findall(search_space)
    if blocks:
        return blocks[-1].strip()
    blocks_all = _RUST_FENCE_RE.findall(text)
    if blocks_all:
        return blocks_all[-1].strip()
    # Fallback: extract from first `pub fn` or `fn `
    m = re.search(r"((?:pub\s+)?fn\s+\w+.*)", search_space, re.DOTALL)
    if m:
        return m.group(1).strip()
    return search_space.strip()


def verify_rust_code(code: str, test_harness: str, timeout_s: float = 15.0) -> Tuple[bool, str]:
    """Compile and run `code + test_harness` using `rustc --test`."""
    if not code.strip():
        return False, "empty_code"
    rustc = shutil.which("rustc")
    if rustc is None:
        return False, "rustc_not_found"

    # Strip any `fn main()` or `#[cfg(test)]` module the model may have emitted
    cleaned = re.sub(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{.*$", "", code, flags=re.DOTALL)
    full_src = f"#![allow(dead_code, unused_variables, unused_imports)]\n{cleaned}\n\n{test_harness}\n"

    with tempfile.TemporaryDirectory(prefix="ttca_rust_") as tmpdir:
        src_path = os.path.join(tmpdir, "lib.rs")
        bin_path = os.path.join(tmpdir, "test_bin")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(full_src)
        try:
            comp = subprocess.run(
                [rustc, "--test", "--edition=2021", src_path, "-o", bin_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if comp.returncode != 0:
                err_line = (comp.stderr.strip().splitlines() or ["compile_error"])[0]
                return False, f"compile_error: {err_line[:160]}"
            run = subprocess.run(
                [bin_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if run.returncode != 0:
                err_line = (run.stdout + "\n" + run.stderr).strip().splitlines()
                return False, f"test_failed: {(err_line[-1] if err_line else '')[:160]}"
            return True, ""
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"verifier_exception: {exc}"


def _extract_math_checkpoints(text: str) -> List[Tuple[int, str]]:
    """Extract intermediate candidate answers across `<think>` paragraphs / discourse markers."""
    think, ans = split_think_and_answer(text)
    if not think:
        return []
    # Split on paragraph breaks or classic self-doubt discourse pivots
    chunks = re.split(r"\n\n+|(?=\b(?:Wait,|Actually,|Hold on|Let me double[- ]check|No,)\b)", think)
    checkpoints: List[Tuple[int, str]] = []
    pos = 0
    for chunk in chunks:
        chunk_s = chunk.strip()
        if not chunk_s:
            pos += len(chunk)
            continue
        pos += len(chunk)
        # Look for explicit candidate answers in this checkpoint
        boxed = _BOXED_RE.findall(chunk_s)
        if boxed:
            checkpoints.append((pos, normalize_math_answer(boxed[-1])))
            continue
        m_ans = _FINAL_ANS_RE.findall(chunk_s)
        if m_ans:
            checkpoints.append((pos, normalize_math_answer(m_ans[-1])))
            continue
        # Look for "= <number>" or "is <number>" conclusions
        m_eq = re.findall(r"(?:=|is|equals|answer is|so [a-zA-Z]\s*=)\s*([-+]?\d+(?:/\d+)?)", chunk_s)
        if m_eq:
            checkpoints.append((pos, normalize_math_answer(m_eq[-1])))
    return checkpoints


def verify_task(task: TTCATask, response_text: str, timeout_s: float = 15.0) -> TaskVerification:
    """Deterministically verify a model response and compute Overthinking-Tax diagnostics."""
    t0 = time.perf_counter()
    if task.kind == "math":
        assert task.expected_answer is not None
        expected = normalize_math_answer(task.expected_answer)
        extracted = extract_math_answer(response_text)
        passed = (extracted == expected)
        err = "" if passed else f"expected={expected}, got={extracted or '<empty>'}"

        # Overthinking-Tax & Right -> Wrong flip tracking over <think> checkpoints
        checkpoints = _extract_math_checkpoints(response_text)
        first_correct_idx: Optional[int] = None
        first_correct_char: Optional[int] = None
        had_wrong_before_right = False
        for idx, (char_pos, cand) in enumerate(checkpoints):
            if cand == expected:
                if first_correct_idx is None:
                    first_correct_idx = idx
                    first_correct_char = char_pos
            else:
                if first_correct_idx is None:
                    had_wrong_before_right = True

        right_to_wrong = (first_correct_idx is not None) and (not passed)
        wrong_to_right = had_wrong_before_right and passed
        total_chars = max(1, len(response_text))
        overthinking_ratio = (
            max(0.0, (total_chars - first_correct_char) / total_chars)
            if (passed and first_correct_char is not None)
            else 0.0
        )
        return TaskVerification(
            task_id=task.task_id,
            tier=task.tier,
            kind=task.kind,
            passed=passed,
            extracted_answer=extracted,
            error=err,
            verifier_ms=(time.perf_counter() - t0) * 1000.0,
            right_to_wrong_flip=right_to_wrong,
            wrong_to_right_flip=wrong_to_right,
            first_correct_checkpoint=first_correct_idx,
            total_checkpoints=max(1, len(checkpoints)),
            overthinking_ratio=overthinking_ratio,
        )

    elif task.kind == "rust":
        assert task.test_harness is not None
        code = extract_rust_code(response_text)
        passed, err = verify_rust_code(code, task.test_harness, timeout_s=timeout_s)

        # Check if an earlier fenced Rust block inside <think> already passed (Right -> Wrong flip!)
        think, _ = split_think_and_answer(response_text)
        think_blocks = _RUST_FENCE_RE.findall(think) if think else []
        first_correct_idx = None
        had_wrong_before = False
        for idx, blk in enumerate(think_blocks):
            ok_blk, _ = verify_rust_code(blk.strip(), task.test_harness, timeout_s=timeout_s)
            if ok_blk and first_correct_idx is None:
                first_correct_idx = idx
            elif not ok_blk and first_correct_idx is None:
                had_wrong_before = True

        right_to_wrong = (first_correct_idx is not None) and (not passed)
        wrong_to_right = had_wrong_before and passed
        overthinking_ratio = (
            max(0.0, 1.0 - (first_correct_idx + 1) / (len(think_blocks) + 1))
            if (passed and first_correct_idx is not None)
            else 0.0
        )
        return TaskVerification(
            task_id=task.task_id,
            tier=task.tier,
            kind=task.kind,
            passed=passed,
            extracted_answer=code[:120],
            error=err,
            verifier_ms=(time.perf_counter() - t0) * 1000.0,
            right_to_wrong_flip=right_to_wrong,
            wrong_to_right_flip=wrong_to_right,
            first_correct_checkpoint=first_correct_idx,
            total_checkpoints=max(1, len(think_blocks) + 1),
            overthinking_ratio=overthinking_ratio,
        )

    raise ValueError(f"Unknown task kind: {task.kind}")


# ============================================================================
# Aggregation: pass@1, E[N_think], E[N_ans], v_tps, TPCS, E[TTCA], Flip Tax
# ============================================================================

def compute_ttca_metrics(
    pass_rate: float,
    e_n_tok: float,
    v_tps: float,
    e_prefill_s: float = 0.0,
) -> Tuple[float, float]:
    """Closed-form (TPCS, E[TTCA]) from Section 1.1 of TTCA_LATENT_LOOP_MOONSHOTS.md."""
    if pass_rate <= 0.0:
        return math.inf, math.inf
    tpcs = e_n_tok / pass_rate
    decode_wait = (e_n_tok / v_tps) if v_tps > 1e-9 else math.inf
    e_ttca = (e_prefill_s + decode_wait) / pass_rate
    return tpcs, e_ttca


def aggregate_records(records: Sequence[TTCARecord], tier_label: str = "all") -> TierMetrics:
    n = len(records)
    if n == 0:
        return TierMetrics(
            tier=tier_label, n_tasks=0, n_passed=0, pass_at_1=0.0,
            e_n_think=0.0, e_n_ans=0.0, e_n_tok=0.0, e_prefill_s=0.0,
            v_tps=0.0, mean_rho_depth=1.0, tpcs=math.inf, e_ttca_s=math.inf,
            right_to_wrong_flips=0, wrong_to_right_flips=0,
            r2w_flip_rate=0.0, mean_overthinking_ratio=0.0,
        )

    n_passed = sum(1 for r in records if r.verification and r.verification.passed)
    p_pass = n_passed / n
    e_think = sum(r.n_think for r in records) / n
    e_ans = sum(r.n_ans for r in records) / n
    e_tok = e_think + e_ans
    e_prefill = sum(r.prefill_s for r in records) / n
    total_toks = sum(r.n_tok for r in records)
    total_dec_s = sum(r.decode_s for r in records)
    v_tps = (total_toks / total_dec_s) if total_dec_s > 1e-9 else 0.0
    mean_rho = sum(r.rho_depth for r in records) / n
    tpcs, e_ttca = compute_ttca_metrics(p_pass, e_tok, v_tps, e_prefill)

    r2w = sum(1 for r in records if r.verification and r.verification.right_to_wrong_flip)
    w2r = sum(1 for r in records if r.verification and r.verification.wrong_to_right_flip)
    ov_vals = [r.verification.overthinking_ratio for r in records if r.verification]
    mean_ov = sum(ov_vals) / max(1, len(ov_vals))

    return TierMetrics(
        tier=tier_label,
        n_tasks=n,
        n_passed=n_passed,
        pass_at_1=p_pass,
        e_n_think=e_think,
        e_n_ans=e_ans,
        e_n_tok=e_tok,
        e_prefill_s=e_prefill,
        v_tps=v_tps,
        mean_rho_depth=mean_rho,
        tpcs=tpcs,
        e_ttca_s=e_ttca,
        right_to_wrong_flips=r2w,
        wrong_to_right_flips=w2r,
        r2w_flip_rate=r2w / n,
        mean_overthinking_ratio=mean_ov,
    )


def evaluate_records_stratified(records: Sequence[TTCARecord]) -> Dict[str, TierMetrics]:
    """Return stratified metrics for `all`, `easy`, `medium`, `hard`."""
    out: Dict[str, TierMetrics] = {"all": aggregate_records(records, "all")}
    for tier in ("easy", "medium", "hard"):
        subset = [r for r in records if r.tier == tier]
        if subset:
            out[tier] = aggregate_records(subset, tier)
    return out


# ============================================================================
# Self-Test (Zero-CU Local Verification)
# ============================================================================

def run_self_test() -> int:
    print("=== TTCA-M1 (`ttca_gate.py`) Self-Test ===")
    suite = get_frozen_suite()
    assert len(suite) == 12, f"Expected 12 frozen tasks, got {len(suite)}"
    tiers = {t.tier for t in suite}
    assert tiers == {"easy", "medium", "hard"}

    # 1. Verify all 12 reference solutions pass deterministically (math + rustc --test)
    pass_records: List[TTCARecord] = []
    for task in suite:
        ver = verify_task(task, task.reference_solution)
        assert ver.passed, f"Reference solution FAILED on {task.task_id}: {ver.error}"
        n_think, n_ans = estimate_token_split(task.reference_solution)
        pass_records.append(
            TTCARecord(
                task_id=task.task_id,
                tier=task.tier,
                kind=task.kind,
                response_text=task.reference_solution,
                n_think=n_think,
                n_ans=n_ans,
                prefill_s=0.02,
                decode_s=(n_think + n_ans) / 100.0,
                rho_depth=1.0,
                verification=ver,
            )
        )
    summary_ref = evaluate_records_stratified(pass_records)
    assert summary_ref["all"].pass_at_1 == 1.0
    print(
        f"[OK] 12/12 frozen tasks verified (rustc --test + exact math) | "
        f"E[N_think]={summary_ref['all'].e_n_think:.1f}, "
        f"E[N_ans]={summary_ref['all'].e_n_ans:.1f}, "
        f"TPCS={summary_ref['all'].tpcs:.1f}, "
        f"E[TTCA]={summary_ref['all'].e_ttca_s:.3f}s"
    )

    # 2. Verify broken solutions fail
    bad_math = verify_task(suite[0], "<think>7x = 49 -> x = 999</think>\n\\boxed{999}")
    assert not bad_math.passed
    bad_rust = verify_task(suite[2], "```rust\npub fn is_pow2(_n: u64) -> bool { false }\n```")
    assert not bad_rust.passed
    print("[OK] Broken math & Rust solutions cleanly rejected.")

    # 3. Verify Overthinking-Tax (Right -> Wrong flip tracker)
    overthink_trace = (
        "<think>By Fermat's Little Theorem, 3^16 == 1 (mod 17), so 3^20 == 3^4 = 81 (mod 17). "
        "81 - 68 = 13, so the answer is 13.\n\n"
        "Wait, let me double check 4 * 17 = 72? Then 81 - 72 = 9. So the answer is 9.</think>\n"
        "\\boxed{9}"
    )
    med_mod = [t for t in suite if t.task_id == "med_math_mod_exp"][0]
    ver_flip = verify_task(med_mod, overthink_trace)
    assert not ver_flip.passed, "Overthinking trace should fail final answer"
    assert ver_flip.right_to_wrong_flip, "Must detect Right -> Wrong overthinking flip!"
    assert ver_flip.first_correct_checkpoint == 0
    print(
        f"[OK] Overthinking-Tax detector caught Right->Wrong flip "
        f"(first_correct_checkpoint={ver_flip.first_correct_checkpoint}/{ver_flip.total_checkpoints})."
    )

    # 4. Verify Speed-Trap Math (Section 1.2 of TTCA_LATENT_LOOP_MOONSHOTS.md)
    tpcs_stock, ttca_stock = compute_ttca_metrics(pass_rate=0.40, e_n_tok=3000.0, v_tps=100.0)
    tpcs_soma, ttca_soma = compute_ttca_metrics(pass_rate=0.70, e_n_tok=1400.0, v_tps=96.4)
    speedup = ttca_stock / ttca_soma
    assert abs(ttca_stock - 75.0) < 1e-6
    assert abs(tpcs_stock - 7500.0) < 1e-6
    assert abs(tpcs_soma - 2000.0) < 1e-6
    assert speedup > 3.5, f"Expected >3.5x E[TTCA] speedup, got {speedup:.2f}x"
    print(
        f"[OK] Speed-Trap math verified: Stock E[TTCA]={ttca_stock:.2f}s (TPCS={tpcs_stock:.0f}) "
        f"vs Soma Selective Think-Twice E[TTCA]={ttca_soma:.2f}s (TPCS={tpcs_soma:.0f}) -> {speedup:.2f}x faster!"
    )
    print("=== TTCA-M1 SELF-TEST PASSED ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TTCA-M1 E[TTCA] & Overthinking-Tax Verifier")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic local self-test")
    parser.add_argument("--list-tasks", action="store_true", help="Print frozen task IDs and tiers")
    args = parser.parse_args()

    if args.list_tasks:
        for t in get_frozen_suite():
            print(f"{t.tier:6s} | {t.kind:4s} | {t.task_id}")
        return 0
    if args.self_test:
        return run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""12-task real executable Rust (`rustc --test`) benchmark suite for Soma-Core v4 RSI.

Splits:
- 6 RSI Evolution Generations (`GEN_TASKS`)
- 4 Strictly Held-Out Transfer Tasks (`HELD_OUT_TASKS`)
- 2 Core Regression Tasks (`CORE_TASKS`)

Every task includes:
- `prompt`: function signature + doc comment (what the model sees)
- `reference`: verified passing implementation (used ONLY for corpus self-check, NEVER shown at eval)
- `tests`: real `#[cfg(test)] mod tests` harness executed by `rustc --test --edition 2021`
"""
from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass(frozen=True)
class RustTask:
    task_id: str
    split: str  # "gen" | "held_out" | "core"
    prompt: str
    reference: str
    tests: str


ALL_TASKS: List[RustTask] = [
    # ================= 6 RSI EVOLUTION GENERATIONS =================
    RustTask(
        task_id="g1_align_up_4k",
        split="gen",
        prompt=(
            "/// Align `addr` upward to the nearest 4096-byte page boundary.\n"
            "pub fn align_up_4k(addr: usize) -> usize {\n"
        ),
        reference="    (addr + 4095) & !4095\n}\n",
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(align_up_4k(0), 0);\n"
            "        assert_eq!(align_up_4k(1), 4096);\n"
            "        assert_eq!(align_up_4k(4096), 4096);\n"
            "        assert_eq!(align_up_4k(4097), 8192);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="g2_fnv1a_64",
        split="gen",
        prompt=(
            "/// Compute 64-bit FNV-1a hash (offset=0xcbf29ce484222325, prime=0x100000001b3).\n"
            "pub fn fnv1a_64(data: &[u8]) -> u64 {\n"
        ),
        reference=(
            "    let mut h: u64 = 0xcbf29ce484222325;\n"
            "    for &b in data {\n"
            "        h ^= b as u64;\n"
            "        h = h.wrapping_mul(0x00000100000001b3);\n"
            "    }\n"
            "    h\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(fnv1a_64(b\"\"), 0xcbf29ce484222325);\n"
            "        assert_eq!(fnv1a_64(b\"a\"), 0xaf63dc4c8601ec8c);\n"
            "        assert_eq!(fnv1a_64(b\"foobar\"), 0x85944171f73967e8);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="g3_decode_uleb128",
        split="gen",
        prompt=(
            "/// Decode an unsigned LEB128 varint from `bytes`, returning `Some((value, bytes_read))` or `None`.\n"
            "pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)> {\n"
        ),
        reference=(
            "    let (mut val, mut shift) = (0u64, 0u32);\n"
            "    for (i, &b) in bytes.iter().enumerate() {\n"
            "        if shift >= 64 { return None; }\n"
            "        val |= ((b & 0x7F) as u64) << shift;\n"
            "        if (b & 0x80) == 0 { return Some((val, i + 1)); }\n"
            "        shift += 7;\n"
            "    }\n"
            "    None\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(decode_uleb128(&[0x00]), Some((0, 1)));\n"
            "        assert_eq!(decode_uleb128(&[0x7F]), Some((127, 1)));\n"
            "        assert_eq!(decode_uleb128(&[0xE5, 0x8E, 0x26]), Some((624485, 3)));\n"
            "        assert_eq!(decode_uleb128(&[0x80]), None);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="g4_parse_tlv",
        split="gen",
        prompt=(
            "/// Parse a big-endian TLV frame `[tag: u8, len: u16 BE, payload: [u8; len]]`.\n"
            "/// Return `Some((tag, payload, rest))` or `None` if truncated.\n"
            "pub fn parse_tlv(buf: &[u8]) -> Option<(u8, &[u8], &[u8])> {\n"
        ),
        reference=(
            "    if buf.len() < 3 { return None; }\n"
            "    let tag = buf[0];\n"
            "    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;\n"
            "    if buf.len() < 3 + len { return None; }\n"
            "    Some((tag, &buf[3..3 + len], &buf[3 + len..]))\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(parse_tlv(&[1, 0, 2, 0xAA, 0xBB, 0xCC]), Some((1, &[0xAA, 0xBB][..], &[0xCC][..])));\n"
            "        assert_eq!(parse_tlv(&[1, 0]), None);\n"
            "        assert_eq!(parse_tlv(&[1, 0, 5, 1, 2]), None);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="g5_q15_mix",
        split="gen",
        prompt=(
            "/// Mix `a` with `b * gain_q15 >> 15` (rounded by +16384), saturating to `i16::MIN..=i16::MAX`.\n"
            "pub fn q15_mix(a: i16, b: i16, gain_q15: i16) -> i16 {\n"
        ),
        reference=(
            "    let prod = (b as i32) * (gain_q15 as i32);\n"
            "    let scaled = (prod + (1 << 14)) >> 15;\n"
            "    (a as i32 + scaled).clamp(i16::MIN as i32, i16::MAX as i32) as i16\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(q15_mix(1000, 2000, 16384), 2000);\n"
            "        assert_eq!(q15_mix(30000, 30000, 16384), i16::MAX);\n"
            "        assert_eq!(q15_mix(-30000, -30000, 16384), i16::MIN);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="g6_crc16_ccitt",
        split="gen",
        prompt=(
            "/// Compute CRC-16/CCITT-FALSE (init=0xFFFF, poly=0x1021, MSB-first).\n"
            "pub fn crc16_ccitt(data: &[u8]) -> u16 {\n"
        ),
        reference=(
            "    let mut crc: u16 = 0xFFFF;\n"
            "    for &b in data {\n"
            "        crc ^= (b as u16) << 8;\n"
            "        for _ in 0..8 {\n"
            "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };\n"
            "        }\n"
            "    }\n"
            "    crc\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(crc16_ccitt(b\"123456789\"), 0x29B1);\n"
            "        assert_eq!(crc16_ccitt(b\"\"), 0xFFFF);\n"
            "    }\n"
            "}\n"
        ),
    ),

    # ================= 4 STRICTLY HELD-OUT TRANSFER TASKS =================
    RustTask(
        task_id="h1_bloom64_check",
        split="held_out",
        prompt=(
            "/// Return true iff both bit `(h1 & 63)` and bit `(h2 & 63)` are set in `bits`.\n"
            "pub fn bloom64_may_contain(bits: u64, h1: u64, h2: u64) -> bool {\n"
        ),
        reference=(
            "    let mask = (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n"
            "    (bits & mask) == mask\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        let b = (1u64 << 3) | (1u64 << 61);\n"
            "        assert!(bloom64_may_contain(b, 3, 61));\n"
            "        assert!(bloom64_may_contain(b, 67, 125));\n"
            "        assert!(!bloom64_may_contain(b, 3, 4));\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="h2_dma_burst_len",
        split="held_out",
        prompt=(
            "/// Return the max DMA burst length (capped at 256 bytes) from `addr` without crossing a 4096-byte page boundary.\n"
            "pub fn dma_burst_len(addr: usize, remaining: usize) -> usize {\n"
        ),
        reference=(
            "    let page_rem = 4096 - (addr & 4095);\n"
            "    remaining.min(page_rem).min(256)\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(dma_burst_len(0, 1000), 256);\n"
            "        assert_eq!(dma_burst_len(4000, 500), 96);\n"
            "        assert_eq!(dma_burst_len(4000, 32), 32);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="h3_next_pow2",
        split="held_out",
        prompt=(
            "/// Return the smallest power of two >= `n` (returns 1 for n == 0).\n"
            "pub fn next_pow2(n: usize) -> usize {\n"
        ),
        reference=(
            "    if n <= 1 { return 1; }\n"
            "    n.next_power_of_two()\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(next_pow2(0), 1);\n"
            "        assert_eq!(next_pow2(1), 1);\n"
            "        assert_eq!(next_pow2(5), 8);\n"
            "        assert_eq!(next_pow2(16), 16);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="h4_xor_checksum",
        split="held_out",
        prompt=(
            "/// Compute the XOR fold checksum of all bytes in `data`.\n"
            "pub fn xor_checksum(data: &[u8]) -> u8 {\n"
        ),
        reference=(
            "    let mut acc = 0u8;\n"
            "    for &b in data { acc ^= b; }\n"
            "    acc\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(xor_checksum(&[]), 0);\n"
            "        assert_eq!(xor_checksum(&[0xAA, 0x55]), 0xFF);\n"
            "        assert_eq!(xor_checksum(&[0x12, 0x34, 0x12]), 0x34);\n"
            "    }\n"
            "}\n"
        ),
    ),

    # ================= 2 CORE REGRESSION TASKS =================
    RustTask(
        task_id="c1_binary_search_u32",
        split="core",
        prompt=(
            "/// Binary search sorted slice `xs` for `target`, returning its index or `None`.\n"
            "pub fn bsearch_u32(xs: &[u32], target: u32) -> Option<usize> {\n"
        ),
        reference=(
            "    let (mut lo, mut hi) = (0usize, xs.len());\n"
            "    while lo < hi {\n"
            "        let mid = lo + (hi - lo) / 2;\n"
            "        if xs[mid] == target { return Some(mid); }\n"
            "        if xs[mid] < target { lo = mid + 1; } else { hi = mid; }\n"
            "    }\n"
            "    None\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(bsearch_u32(&[1, 3, 5, 7, 9], 5), Some(2));\n"
            "        assert_eq!(bsearch_u32(&[1, 3, 5, 7, 9], 4), None);\n"
            "        assert_eq!(bsearch_u32(&[], 1), None);\n"
            "    }\n"
            "}\n"
        ),
    ),
    RustTask(
        task_id="c2_gcd_u64",
        split="core",
        prompt=(
            "/// Compute greatest common divisor of `a` and `b` using Euclid's algorithm.\n"
            "pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {\n"
        ),
        reference=(
            "    while b != 0 {\n"
            "        let t = a % b;\n"
            "        a = b;\n"
            "        b = t;\n"
            "    }\n"
            "    a\n"
            "}\n"
        ),
        tests=(
            "#[cfg(test)] mod tests {\n"
            "    use super::*;\n"
            "    #[test] fn t() {\n"
            "        assert_eq!(gcd_u64(48, 18), 6);\n"
            "        assert_eq!(gcd_u64(0, 7), 7);\n"
            "        assert_eq!(gcd_u64(13, 17), 1);\n"
            "    }\n"
            "}\n"
        ),
    ),
]


def verify_rust_candidate(prompt: str, completion: str, tests: str, timeout_s: float = 8.0) -> Tuple[bool, bool, float]:
    """Compile & execute a Rust completion with real `rustc --test`.

    Returns: `(compiled_ok, tests_passed, wall_ms)`
    """
    t0 = time.perf_counter()
    # Trim completion cleanly at the end of the function body (matching brace depth)
    body = _extract_fn_body(completion)
    src = f"{prompt}{body}\n\n{tests}\n"
    with tempfile.TemporaryDirectory(prefix="soma_v4_rustc_") as td:
        rs_path = Path(td) / "cand.rs"
        bin_path = Path(td) / "cand_test"
        rs_path.write_text(src)
        try:
            comp = subprocess.run(
                ["rustc", "--test", "--edition", "2021", str(rs_path), "-o", str(bin_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, False, (time.perf_counter() - t0) * 1000.0
        if comp.returncode != 0:
            return False, False, (time.perf_counter() - t0) * 1000.0
        try:
            run = subprocess.run(
                [str(bin_path), "--quiet"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return True, False, (time.perf_counter() - t0) * 1000.0
        return True, (run.returncode == 0), (time.perf_counter() - t0) * 1000.0


def _extract_fn_body(text: str) -> str:
    """Stop cleanly when the opening `{` of `prompt` closes (depth reaches 0)."""
    # Strip markdown fences if model emits them
    if "```" in text:
        text = text.split("```")[0]
    depth = 1
    out_chars = []
    for ch in text:
        out_chars.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
    body = "".join(out_chars)
    if depth > 0:
        body += "\n}\n"
    return body


if __name__ == "__main__":
    passed = 0
    for t in ALL_TASKS:
        ok_c, ok_t, ms = verify_rust_candidate(t.prompt, t.reference, t.tests)
        status = "PASS" if (ok_c and ok_t) else "FAIL"
        print(f"  [{status}] {t.task_id:20s} ({t.split:8s}) {ms:6.1f} ms")
        if ok_c and ok_t:
            passed += 1
    print(f"Corpus self-check: {passed}/{len(ALL_TASKS)} PASSED")
    assert passed == len(ALL_TASKS)

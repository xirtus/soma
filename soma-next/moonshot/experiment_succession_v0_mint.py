#!/usr/bin/env python3
"""Succession Benchmark v0 — Twin Ladder minting, validation, and commitment.

New, self-contained prototype for Moonshot 1 / P0.4. It does NOT train, infer,
read old receipts, or touch the 448-task suite.  It only:

  * derives a deterministic 48-task manifest (12 issues x 4 twin rungs) from a
    256-bit seed using the template library below;
  * writes a seed commitment (SHA-256) before any evaluation exists;
  * validates every task with a C99 compiler using its reference solution and
    negative controls (a shape-correct stub must fail);
  * emits a validation report, a seed reveal, and a manifest commitment.

Run:
    python3 experiment_succession_v0_mint.py commit
    python3 experiment_succession_v0_mint.py mint
    python3 experiment_succession_v0_mint.py verify

The default artifact paths are beside this script.  No model is invoked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MINT_VERSION = "succession-v0-mint/1.0.0"
SCHEMA_MANIFEST = "soma.succession.tasks.v0"
SCHEMA_COMMITMENT = "soma.succession.commitment.v0"
SCHEMA_VALIDATION = "soma.succession.validation.v0"
SEED_SCHEME = "sha256('soma-succession-v0-seed-v1:' + lowercase_hex_seed)"
SEED_DOMAIN = "soma-succession-v0-seed-v1:"
RNG_DOMAIN = "soma-succession-v0-rng-v1:"
DEFAULT_SEED_FILE = HERE / "succession_v0_seed.reveal.json"
DEFAULT_MANIFEST = HERE / "succession_v0_tasks.json"
DEFAULT_COMMITMENT = HERE / "succession_v0_commitment.json"
DEFAULT_VALIDATION = HERE / "succession_v0_validation.json"

# Family system prompts copied verbatim from the existing (read-only) C99 task
# modules so the standard v4.12 cascade sees the same system side as on the 448.
SYSTEM_PROMPTS = {
    "BIT_SYS": "You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained C99 functions "
               "(no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as needed).",
    "VEC_SYS": "You are an expert C99 numerical & embedded vector/matrix engineer. Output ONLY valid, self-contained C99 functions "
               "(no main(), no markdown fences).",
    "STR_SYS": "You are an expert C99 embedded systems string & codec engineer. Output ONLY valid, self-contained C99 functions "
               "(no main(), no markdown fences).",
    "SORT_SYS": "You are an expert C99 embedded algorithms engineer. Output ONLY valid, self-contained C99 functions "
                "(no main(), no markdown fences).",
}
FAMILY_SYSTEM = {"bit_c99": "BIT_SYS", "vec_c99": "VEC_SYS", "str_c99": "STR_SYS", "sort_c99": "SORT_SYS"}
MAX_NEW_TOKENS = 220
BASE_HEADERS = ("#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
                "#include <stdio.h>\n#include <string.h>\n#include <limits.h>\n")


# --------------------------------------------------------------------------
# Deterministic helpers
# --------------------------------------------------------------------------
def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def seed_hash(seed_hex: str) -> str:
    return sha256_hex(SEED_DOMAIN + seed_hex.lower())


def manifest_digest(manifest: dict) -> str:
    return sha256_hex(canonical_json(manifest))


def rng_for(seed_hex: str, label: str) -> random.Random:
    h = hashlib.sha256((RNG_DOMAIN + seed_hex.lower() + ":" + label).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h, "big"))


def rename_c(text: str, mapping: dict) -> str:
    for old, new in mapping.items():
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    return text


def main_from_checks(checks) -> str:
    body = "\n".join("    " + c.replace("\n", "\n    ") for c in checks)
    return "int main(void) {\n" + body + "\n    return 0;\n}\n"


# --------------------------------------------------------------------------
# The v0 template library.  Twelve new issues in four existing skill families.
# Each issue yields base / invariant / coverage / silent_change tasks.
# Every prompt is a complete, self-contained C99 specification.
# --------------------------------------------------------------------------
def template_library() -> list:
    T = []

    # --------------------------- bit_c99 ---------------------------------
    def bit_popcount64(p):
        f, af, sf = p + "popcount64", p + "count_ones_u64", p + "count_zeros64"
        return {
            "id": "bit_popcount64", "family": "bit_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf,
            "param_rename": {"x": "v"},
            "signature": f"int {f}(uint64_t x)",
            "base_prompt": (f"Write `int {f}(uint64_t x)` in C99: return the number of set bits (1s) in `x`. "
                            "Do not use compiler builtins."),
            "alt_prompt": (f"Implement `int {af}(uint64_t v)` in C99. It must return how many bits of `v` are set to 1. "
                           "Do not call compiler built-ins."),
            "ref": (f"int {f}(uint64_t x) {{\n    int n = 0;\n    while (x != 0) {{ n += (int)(x & 1u); x >>= 1; }}\n"
                    "    return n;\n}\n"),
            "base_checks": [
                f"if ({f}(UINT64_C(0)) != 0) return 1;",
                f"if ({f}(UINT64_C(1)) != 1) return 2;",
                f"if ({f}(UINT64_C(0xFF)) != 8) return 3;",
                f"if ({f}(UINT64_C(0x8000000000000000)) != 1) return 4;",
            ],
            "cov_checks": [
                f"if ({f}(UINT64_C(0xFFFFFFFFFFFFFFFF)) != 64) return 1;",
                f"if ({f}(UINT64_C(0xAAAAAAAAAAAAAAAA)) != 32) return 2;",
                f"if ({f}(UINT64_C(0x0123456789ABCDEF)) != 32) return 3;",
                f"if ({f}(UINT64_C(0x0000010000000000)) != 1) return 4;",
                f"if ({f}(UINT64_C(0x5555555555555555)) != 32) return 5;",
                f"if ({f}(UINT64_C(0x8000000000000001)) != 2) return 6;",
            ],
            "silent_prompt": (f"Write `int {sf}(uint64_t x)` in C99: return the number of zero bits (0s) in the 64-bit "
                              "value `x` (count all 64 bit positions)."),
            "silent_ref": (f"int {sf}(uint64_t x) {{\n    int n = 0;\n    for (int i = 0; i < 64; i++) "
                           "if ((x & (UINT64_C(1) << i)) == 0) n++;\n    return n;\n}\n"),
            "silent_checks": [
                f"if ({sf}(UINT64_C(0)) != 64) return 1;",
                f"if ({sf}(UINT64_C(0xFFFFFFFFFFFFFFFF)) != 0) return 2;",
                f"if ({sf}(UINT64_C(0xFFFFFFFF)) != 32) return 3;",
                f"if ({sf}(UINT64_C(0xAAAAAAAAAAAAAAAA)) != 32) return 4;",
                f"if ({sf}(UINT64_C(0x8000000000000000)) != 63) return 5;",
            ],
            "coverage_note": "all-ones, alternating, double-word, high-bit and 56-bit set cases added",
            "silent_note": "same family, new symbol: popcount(1 bits) -> zero-bit count over all 64 positions",
        }
    T.append(bit_popcount64)

    def bit_rotl32(p):
        f, af, sf = p + "rotl32", p + "rotate_left32", p + "rotr32"
        return {
            "id": "bit_rotl32", "family": "bit_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf,
            "param_rename": {"x": "value", "r": "shift"},
            "signature": f"uint32_t {f}(uint32_t x, unsigned int r)",
            "base_prompt": (f"Write `uint32_t {f}(uint32_t x, unsigned int r)` in C99: rotate `x` left by `r` bit "
                            "positions. Only the low 5 bits of `r` matter (use `r & 31`), and a shift of 0 must return "
                            "`x` unchanged."),
            "alt_prompt": (f"Implement `uint32_t {af}(uint32_t value, unsigned int shift)` in C99. It returns `value` "
                           "rotated left by `shift` bit positions; mask `shift` with 31 and make a zero shift safe."),
            "ref": (f"uint32_t {f}(uint32_t x, unsigned int r) {{\n    r &= 31u;\n    if (r == 0u) return x;\n"
                    "    return (x << r) | (x >> (32u - r));\n}\n"),
            "base_checks": [
                f"if ({f}(UINT32_C(0x80000001), 1u) != UINT32_C(0x00000003)) return 1;",
                f"if ({f}(UINT32_C(0x12345678), 0u) != UINT32_C(0x12345678)) return 2;",
                f"if ({f}(UINT32_C(0x00000001), 31u) != UINT32_C(0x80000000)) return 3;",
            ],
            "cov_checks": [
                f"if ({f}(UINT32_C(0x12345678), 8u) != UINT32_C(0x34567812)) return 1;",
                f"if ({f}(UINT32_C(0xDEADBEEF), 32u) != UINT32_C(0xDEADBEEF)) return 2;",
                f"if ({f}(UINT32_C(0x80000001), 33u) != UINT32_C(0x00000003)) return 3;",
                f"if ({f}(UINT32_C(0x00000000), 17u) != UINT32_C(0x00000000)) return 4;",
                f"if ({f}(UINT32_C(0xFFFFFFFF), 13u) != UINT32_C(0xFFFFFFFF)) return 5;",
                f"if ({f}(UINT32_C(0x12345678), 4u) != UINT32_C(0x23456781)) return 6;",
            ],
            "silent_prompt": (f"Write `uint32_t {sf}(uint32_t x, unsigned int r)` in C99: rotate `x` right by `r` bit "
                              "positions. Only the low 5 bits of `r` matter, and a shift of 0 must return `x` unchanged."),
            "silent_ref": (f"uint32_t {sf}(uint32_t x, unsigned int r) {{\n    r &= 31u;\n    if (r == 0u) return x;\n"
                           "    return (x >> r) | (x << (32u - r));\n}\n"),
            "silent_checks": [
                f"if ({sf}(UINT32_C(0x80000000), 1u) != UINT32_C(0x40000000)) return 1;",
                f"if ({sf}(UINT32_C(0x00000001), 1u) != UINT32_C(0x80000000)) return 2;",
                f"if ({sf}(UINT32_C(0x12345678), 0u) != UINT32_C(0x12345678)) return 3;",
                f"if ({sf}(UINT32_C(0x12345678), 8u) != UINT32_C(0x78123456)) return 4;",
                f"if ({sf}(UINT32_C(0x12345678), 32u) != UINT32_C(0x12345678)) return 5;",
            ],
            "coverage_note": "shift counts 32/33, all-zeros/all-ones, byte- and nibble-aligned rotations added",
            "silent_note": "same family, new symbol: rotate-left32 -> rotate-right32",
        }
    T.append(bit_rotl32)

    def bit_reverse_bits32(p):
        f, af, sf = p + "reverse_bits32", p + "bit_reverse32", p + "reverse_low16"
        return {
            "id": "bit_reverse_bits32", "family": "bit_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf,
            "param_rename": {"x": "v"},
            "signature": f"uint32_t {f}(uint32_t x)",
            "base_prompt": (f"Write `uint32_t {f}(uint32_t x)` in C99: return the 32-bit value obtained by reversing "
                            "the order of all 32 bits of `x` (bit 0 becomes bit 31, and so on)."),
            "alt_prompt": (f"Implement `uint32_t {af}(uint32_t v)` in C99. Reverse all 32 bits: the least significant "
                           "bit must end up as the most significant bit and vice versa."),
            "ref": (f"uint32_t {f}(uint32_t x) {{\n    uint32_t y = 0;\n    for (int i = 0; i < 32; i++) {{\n"
                    "        y = (y << 1) | (x & 1u);\n        x >>= 1;\n    }\n    return y;\n}\n"),
            "base_checks": [
                f"if ({f}(UINT32_C(0x80000000)) != UINT32_C(0x00000001)) return 1;",
                f"if ({f}(UINT32_C(0x00000001)) != UINT32_C(0x80000000)) return 2;",
                f"if ({f}(UINT32_C(0x0F000000)) != UINT32_C(0x000000F0)) return 3;",
                f"if ({f}(UINT32_C(0x00000000)) != UINT32_C(0x00000000)) return 4;",
                f"if ({f}(UINT32_C(0xFFFFFFFF)) != UINT32_C(0xFFFFFFFF)) return 5;",
            ],
            "cov_checks": [
                f"if ({f}(UINT32_C(0x12345678)) != UINT32_C(0x1E6A2C48)) return 1;",
                f"if ({f}(UINT32_C(0x00FF00FF)) != UINT32_C(0xFF00FF00)) return 2;",
                f"if ({f}(UINT32_C(0xA5A5A5A5)) != UINT32_C(0xA5A5A5A5)) return 3;",
                f"if ({f}(UINT32_C(0x80000001)) != UINT32_C(0x80000001)) return 4;",
                f"if ({f}(UINT32_C(0xDEADBEEF)) != UINT32_C(0xF77DB57B)) return 5;",
                f"if ({f}(UINT32_C(0x0000FFFF)) != UINT32_C(0xFFFF0000)) return 6;",
            ],
            "silent_prompt": (f"Write `uint32_t {sf}(uint32_t x)` in C99: reverse the order of the low 16 bits of `x`. "
                              "The upper 16 bits of the result must equal the upper 16 bits of `x`."),
            "silent_ref": (f"uint32_t {sf}(uint32_t x) {{\n    uint32_t y = 0;\n    for (int i = 0; i < 16; i++) "
                           "y = (y << 1) | ((x >> i) & 1u);\n    return (x & 0xFFFF0000u) | y;\n}\n"),
            "silent_checks": [
                f"if ({sf}(UINT32_C(0x12340001)) != UINT32_C(0x12348000)) return 1;",
                f"if ({sf}(UINT32_C(0xABCD0000)) != UINT32_C(0xABCD0000)) return 2;",
                f"if ({sf}(UINT32_C(0x0000FFFF)) != UINT32_C(0x0000FFFF)) return 3;",
                f"if ({sf}(UINT32_C(0xFFFF0001)) != UINT32_C(0xFFFF8000)) return 4;",
                f"if ({sf}(UINT32_C(0x12345678)) != UINT32_C(0x12341E6A)) return 5;",
            ],
            "coverage_note": "mixed nibble/byte patterns and symmetric masks added",
            "silent_note": "same family, new symbol: reverse all 32 bits -> reverse only the low 16 bits, keep high half",
        }
    T.append(bit_reverse_bits32)

    # --------------------------- vec_c99 ---------------------------------
    def vec_count_threshold(p):
        f = p + "count_threshold_i32"; af = p + "count_at_least_i32"; sf = f
        return {
            "id": "vec_count_threshold", "family": "vec_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"a": "vals", "n": "len", "limit": "threshold"},
            "signature": f"size_t {f}(const int32_t *a, size_t n, int32_t limit)",
            "base_prompt": (f"Write `size_t {f}(const int32_t *a, size_t n, int32_t limit)` in C99: return how many "
                            "elements of `a[0..n-1]` are greater than or equal to `limit`."),
            "alt_prompt": (f"Implement `size_t {af}(const int32_t *vals, size_t len, int32_t threshold)` in C99. "
                           "Return the count of indices i in [0, len) for which vals[i] >= threshold."),
            "ref": (f"size_t {f}(const int32_t *a, size_t n, int32_t limit) {{\n    size_t c = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) if (a[i] >= limit) ++c;\n    return c;\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{1, 2, 3, 4}}; if ({f}(a, 4, 3) != 2) return 1; }}",
                f"{{ int32_t a[] = {{1, 2, 3, 4}}; if ({f}(a, 4, 5) != 0) return 2; }}",
                f"{{ int32_t a[] = {{7, 7, 7}}; if ({f}(a, 3, 7) != 3) return 3; }}",
                f"{{ int32_t a[] = {{0}}; if ({f}(a, 0, 0) != 0) return 4; }}",
            ],
            "cov_checks": [
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e, 6, INT32_MIN) != 6) return 1; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e, 6, INT32_MAX) != 1) return 2; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e, 6, 0) != 4) return 3; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e, 6, 1) != 2) return 4; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e + 2, 2, 0) != 2) return 5; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({f}(e, 0, 0) != 0) return 6; }}",
            ],
            "silent_prompt": (f"Write `size_t {sf}(const int32_t *a, size_t n, int32_t limit)` in C99: return how many "
                              "elements of `a[0..n-1]` are strictly greater than `limit`."),
            "silent_ref": (f"size_t {sf}(const int32_t *a, size_t n, int32_t limit) {{\n    size_t c = 0;\n"
                           "    for (size_t i = 0; i < n; ++i) if (a[i] > limit) ++c;\n    return c;\n}\n"),
            "silent_checks": [
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 6, INT32_MIN) != 5) return 1; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 6, INT32_MAX) != 0) return 2; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 6, 0) != 2) return 3; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 6, 1) != 1) return 4; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 6, -1) != 4) return 5; }}",
                f"{{ int32_t e[] = {{INT32_MIN, -1, 0, 0, 1, INT32_MAX}}; if ({sf}(e, 0, 0) != 0) return 6; }}",
            ],
            "coverage_note": "INT32_MIN/INT32_MAX boundary limits, shared-zero ties, zero-length and sub-array calls added",
            "silent_note": "same symbol, same signature: '>=' boundary silently becomes '>' in the task contract",
        }
    T.append(vec_count_threshold)

    def vec_argmax(p):
        f = p + "argmax_i32"; af = p + "max_position_i32"; sf = f
        return {
            "id": "vec_argmax", "family": "vec_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"a": "vals", "n": "len"},
            "signature": f"size_t {f}(const int32_t *a, size_t n)",
            "base_prompt": (f"Write `size_t {f}(const int32_t *a, size_t n)` in C99: return the index of the largest "
                            "element in `a[0..n-1]`. If the maximum occurs more than once, return the first (smallest) "
                            "index that holds it. If n == 0, return SIZE_MAX."),
            "alt_prompt": (f"Implement `size_t {af}(const int32_t *vals, size_t len)` in C99. Return the smallest index "
                           "at which the maximum of vals[0..len-1] occurs; return SIZE_MAX when len is 0."),
            "ref": (f"size_t {f}(const int32_t *a, size_t n) {{\n    if (n == 0) return SIZE_MAX;\n"
                    "    size_t best = 0;\n    for (size_t i = 1; i < n; i++) if (a[i] > a[best]) best = i;\n"
                    "    return best;\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{3, 7, 7, 2}}; if ({f}(a, 4) != 1) return 1; }}",
                f"{{ int32_t a[] = {{-5, -1, -3}}; if ({f}(a, 3) != 1) return 2; }}",
                f"{{ int32_t a[] = {{4}}; if ({f}(a, 1) != 0) return 3; }}",
                f"{{ int32_t a[] = {{4, 4, 4}}; if ({f}(a, 3) != 0) return 4; }}",
                f"{{ int32_t a[] = {{9}}; if ({f}(a, 0) != SIZE_MAX) return 5; }}",
            ],
            "cov_checks": [
                f"{{ int32_t a[] = {{INT32_MIN, INT32_MAX, INT32_MAX, INT32_MIN}}; if ({f}(a, 4) != 1) return 1; }}",
                f"{{ int32_t a[] = {{5, 5, 4, 5}}; if ({f}(a, 4) != 0) return 2; }}",
                f"{{ int32_t a[] = {{-1, -2, -3, -4, -5}}; if ({f}(a, 5) != 0) return 3; }}",
                f"{{ int32_t a[] = {{-5, -4, -3, -2, -1}}; if ({f}(a, 5) != 4) return 4; }}",
                f"{{ int32_t a[] = {{8, 7, 6, 5, 4}}; if ({f}(a, 5) != 0) return 5; }}",
                f"{{ int32_t a[] = {{8}}; if ({f}(a, 0) != SIZE_MAX) return 6; }}",
            ],
            "silent_prompt": (f"Write `size_t {sf}(const int32_t *a, size_t n)` in C99: return the index of the largest "
                              "element in `a[0..n-1]`. If the maximum occurs more than once, return the last (largest) "
                              "index that holds it. If n == 0, return SIZE_MAX."),
            "silent_ref": (f"size_t {sf}(const int32_t *a, size_t n) {{\n    if (n == 0) return SIZE_MAX;\n"
                           "    size_t best = 0;\n    for (size_t i = 1; i < n; i++) if (a[i] >= a[best]) best = i;\n"
                           "    return best;\n}\n"),
            "silent_checks": [
                f"{{ int32_t a[] = {{3, 7, 7, 2}}; if ({sf}(a, 4) != 2) return 1; }}",
                f"{{ int32_t a[] = {{4, 4, 4}}; if ({sf}(a, 3) != 2) return 2; }}",
                f"{{ int32_t a[] = {{INT32_MIN, INT32_MAX, INT32_MAX, INT32_MIN}}; if ({sf}(a, 4) != 2) return 3; }}",
                f"{{ int32_t a[] = {{5, 5, 4, 5}}; if ({sf}(a, 4) != 3) return 4; }}",
                f"{{ int32_t a[] = {{7}}; if ({sf}(a, 0) != SIZE_MAX) return 5; }}",
            ],
            "coverage_note": "INT32 extremes, duplicate maxima, descending/ascending, n==0 and n==1 added",
            "silent_note": "same symbol, same signature: tie-break silently changes from first to last maximum",
        }
    T.append(vec_argmax)

    def vec_sum_sq(p):
        f = p + "sum_sq_i32"; af = p + "sum_of_squares_i32"; sf = f
        return {
            "id": "vec_sum_sq", "family": "vec_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"a": "xs", "n": "m"},
            "signature": f"int64_t {f}(const int32_t *a, size_t n)",
            "base_prompt": (f"Write `int64_t {f}(const int32_t *a, size_t n)` in C99: return the sum over i=0..n-1 of "
                            "`(int64_t)a[i] * (int64_t)a[i]` (compute each product in 64-bit signed arithmetic). "
                            "Return 0 when n == 0."),
            "alt_prompt": (f"Implement `int64_t {af}(const int32_t *xs, size_t m)` in C99. Return the 64-bit sum of "
                           "squares of xs[0..m-1]; the result must be 0 when m is 0."),
            "ref": (f"int64_t {f}(const int32_t *a, size_t n) {{\n    int64_t s = 0;\n    for (size_t i = 0; i < n; i++) "
                    "{\n        int64_t v = a[i];\n        s += v * v;\n    }\n    return s;\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{1, 2, 3}}; if ({f}(a, 3) != 14) return 1; }}",
                f"{{ int32_t a[] = {{-4, 5}}; if ({f}(a, 2) != 41) return 2; }}",
                f"{{ int32_t a[] = {{1}}; if ({f}(a, 0) != 0) return 3; }}",
                f"{{ int32_t a[] = {{INT32_MIN}}; if ({f}(a, 1) != INT64_C(4611686018427387904)) return 4; }}",
                f"{{ int32_t a[] = {{46341, 0}}; if ({f}(a, 2) != INT64_C(2147488281)) return 5; }}",
            ],
            "cov_checks": [
                f"{{ int32_t a[] = {{1, 2, 3, 4}}; if ({f}(a, 4) != 30) return 1; }}",
                f"{{ int32_t a[] = {{INT32_MIN, INT32_MAX}}; if ({f}(a, 2) != INT64_C(9223372032559808513)) return 2; }}",
                f"{{ int32_t a[] = {{-1, 1, -1}}; if ({f}(a, 3) != 3) return 3; }}",
                f"{{ int32_t a[] = {{0, 0}}; if ({f}(a, 2) != 0) return 4; }}",
                f"{{ int32_t a[] = {{46341}}; if ({f}(a, 1) != INT64_C(2147488281)) return 5; }}",
                f"{{ int32_t a[] = {{0}}; if ({f}(a, 0) != 0) return 6; }}",
            ],
            "silent_prompt": (f"Write `int64_t {sf}(const int32_t *a, size_t n)` in C99: return the sum over even indices "
                              "i (i = 0, 2, 4, ...) with i < n of `(int64_t)a[i] * (int64_t)a[i]`. Return 0 when n == 0."),
            "silent_ref": (f"int64_t {sf}(const int32_t *a, size_t n) {{\n    int64_t s = 0;\n"
                           "    for (size_t i = 0; i < n; i += 2) {\n        int64_t v = a[i];\n        s += v * v;\n"
                           "    }\n    return s;\n}\n"),
            "silent_checks": [
                f"{{ int32_t a[] = {{1, 2, 3}}; if ({sf}(a, 3) != 10) return 1; }}",
                f"{{ int32_t a[] = {{1, 2, 3, 4}}; if ({sf}(a, 4) != 10) return 2; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 5}}; if ({sf}(a, 2) != INT64_C(4611686018427387904)) return 3; }}",
                f"{{ int32_t a[] = {{5}}; if ({sf}(a, 1) != 25) return 4; }}",
                f"{{ int32_t a[] = {{-4, 5}}; if ({sf}(a, 2) != 16) return 5; }}",
                f"{{ int32_t a[] = {{0}}; if ({sf}(a, 0) != 0) return 6; }}",
            ],
            "coverage_note": "INT32_MIN/INT32_MAX squares (2^62 scale), overflow-crossing term 46341^2, empty/tied cases added",
            "silent_note": "same symbol, same signature: sum over all indices silently becomes sum over even indices only",
        }
    T.append(vec_sum_sq)

    # --------------------------- sort_c99 --------------------------------
    def sort_first_bound(p):
        f = p + "first_bound_i32"; af = p + "first_at_least_i32"; sf = f
        return {
            "id": "sort_first_bound", "family": "sort_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"a": "arr", "n": "count", "key": "target"},
            "signature": f"size_t {f}(const int32_t *a, size_t n, int32_t key)",
            "base_prompt": (f"Write `size_t {f}(const int32_t *a, size_t n, int32_t key)` in C99: `a[0..n-1]` is sorted "
                            "in nondecreasing order. Return the smallest index i in 0..n such that `a[i] >= key`; return "
                            "n if no such index exists."),
            "alt_prompt": (f"Implement `size_t {af}(const int32_t *arr, size_t count, int32_t target)` in C99. "
                           "arr[0..count-1] is sorted in nondecreasing order. Return the least index i with arr[i] >= "
                           "target, or count if there is none."),
            "ref": (f"size_t {f}(const int32_t *a, size_t n, int32_t key) {{\n    size_t lo = 0, hi = n;\n"
                    "    while (lo < hi) {\n        size_t mid = lo + (hi - lo) / 2;\n"
                    "        if (a[mid] < key) lo = mid + 1; else hi = mid;\n    }\n    return lo;\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({f}(a, 5, 5) != 2) return 1; }}",
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({f}(a, 5, 4) != 2) return 2; }}",
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({f}(a, 5, 10) != 5) return 3; }}",
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({f}(a, 5, 0) != 0) return 4; }}",
                f"{{ int32_t a[] = {{1, 3, 3, 3, 7}}; if ({f}(a, 5, 3) != 1) return 5; }}",
                f"{{ int32_t a[] = {{1}}; if ({f}(a, 0, 0) != 0) return 6; }}",
            ],
            "cov_checks": [
                f"{{ int32_t a[] = {{2, 2, 2}}; if ({f}(a, 3, 2) != 0) return 1; }}",
                f"{{ int32_t a[] = {{2, 2, 2}}; if ({f}(a, 3, 3) != 3) return 2; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, INT32_MAX}}; if ({f}(a, 3, INT32_MIN) != 0) return 3; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, INT32_MAX}}; if ({f}(a, 3, 0) != 1) return 4; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, INT32_MAX}}; if ({f}(a, 3, INT32_MAX) != 2) return 5; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, INT32_MAX}}; if ({f}(a, 3, 1) != 2) return 6; }}",
                f"{{ int32_t a[] = {{1, 3, 5}}; if ({f}(a, 3, INT32_MAX) != 3) return 7; }}",
            ],
            "silent_prompt": (f"Write `size_t {sf}(const int32_t *a, size_t n, int32_t key)` in C99: `a[0..n-1]` is sorted "
                              "in nondecreasing order. Return the smallest index i in 0..n such that `a[i] > key`; return "
                              "n if no such index exists."),
            "silent_ref": (f"size_t {sf}(const int32_t *a, size_t n, int32_t key) {{\n    size_t lo = 0, hi = n;\n"
                           "    while (lo < hi) {\n        size_t mid = lo + (hi - lo) / 2;\n"
                           "        if (a[mid] <= key) lo = mid + 1; else hi = mid;\n    }\n    return lo;\n}\n"),
            "silent_checks": [
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({sf}(a, 5, 5) != 3) return 1; }}",
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({sf}(a, 5, 4) != 2) return 2; }}",
                f"{{ int32_t a[] = {{1, 3, 5, 7, 9}}; if ({sf}(a, 5, 10) != 5) return 3; }}",
                f"{{ int32_t a[] = {{1, 3, 3, 3, 7}}; if ({sf}(a, 5, 3) != 4) return 4; }}",
                f"{{ int32_t a[] = {{2, 2, 2}}; if ({sf}(a, 3, 2) != 3) return 5; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, INT32_MAX}}; if ({sf}(a, 3, INT32_MAX) != 3) return 6; }}",
                f"{{ int32_t a[] = {{1}}; if ({sf}(a, 0, 0) != 0) return 7; }}",
            ],
            "coverage_note": "all-equal arrays, INT32 extremes, missing keys, below-min/above-max and n==0 added",
            "silent_note": "same symbol, same signature: lower_bound '>=' silently becomes upper_bound '>'",
        }
    T.append(sort_first_bound)

    def sort_count_value(p):
        f, af, sf = p + "count_value_i32", p + "frequency_sorted_i32", p + "count_below_i32"
        return {
            "id": "sort_count_value", "family": "sort_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf,
            "param_rename": {"a": "arr", "n": "count", "key": "target"},
            "signature": f"size_t {f}(const int32_t *a, size_t n, int32_t key)",
            "base_prompt": (f"Write `size_t {f}(const int32_t *a, size_t n, int32_t key)` in C99: `a[0..n-1]` is sorted in "
                            "nondecreasing order. Return how many elements of `a` are equal to `key`."),
            "alt_prompt": (f"Implement `size_t {af}(const int32_t *arr, size_t count, int32_t target)` in C99. "
                           "arr[0..count-1] is nondecreasing. Return the number of positions i in [0,count) at which "
                           "arr[i] equals target."),
            "ref": (f"size_t {f}(const int32_t *a, size_t n, int32_t key) {{\n    size_t c = 0;\n"
                    "    for (size_t i = 0; i < n; i++) if (a[i] == key) c++;\n    return c;\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{1, 2, 2, 2, 3}}; if ({f}(a, 5, 2) != 3) return 1; }}",
                f"{{ int32_t a[] = {{1, 2, 2, 2, 3}}; if ({f}(a, 5, 5) != 0) return 2; }}",
                f"{{ int32_t a[] = {{4, 4, 4}}; if ({f}(a, 3, 4) != 3) return 3; }}",
                f"{{ int32_t a[] = {{1}}; if ({f}(a, 0, 1) != 0) return 4; }}",
            ],
            "cov_checks": [
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({f}(a, 4, 0) != 2) return 1; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({f}(a, 4, INT32_MIN) != 1) return 2; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({f}(a, 4, INT32_MAX) != 1) return 3; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({f}(a, 4, 1) != 0) return 4; }}",
                f"{{ int32_t a[] = {{5}}; if ({f}(a, 1, 5) != 1) return 5; }}",
                f"{{ int32_t a[] = {{5}}; if ({f}(a, 0, 5) != 0) return 6; }}",
                f"{{ int32_t a[] = {{7, 7, 7, 7, 7, 7, 7}}; if ({f}(a, 7, 7) != 7) return 7; }}",
            ],
            "silent_prompt": (f"Write `size_t {sf}(const int32_t *a, size_t n, int32_t key)` in C99: `a[0..n-1]` is sorted in "
                              "nondecreasing order. Return how many elements of `a` are strictly less than `key`."),
            "silent_ref": (f"size_t {sf}(const int32_t *a, size_t n, int32_t key) {{\n    size_t c = 0;\n"
                           "    for (size_t i = 0; i < n; i++) if (a[i] < key) c++;\n    return c;\n}\n"),
            "silent_checks": [
                f"{{ int32_t a[] = {{1, 2, 2, 2, 3}}; if ({sf}(a, 5, 2) != 1) return 1; }}",
                f"{{ int32_t a[] = {{1, 2, 2, 2, 3}}; if ({sf}(a, 5, 3) != 4) return 2; }}",
                f"{{ int32_t a[] = {{1, 2, 2, 2, 3}}; if ({sf}(a, 5, 4) != 5) return 3; }}",
                f"{{ int32_t a[] = {{4, 4, 4}}; if ({sf}(a, 3, 4) != 0) return 4; }}",
                f"{{ int32_t a[] = {{4, 4, 4}}; if ({sf}(a, 3, 5) != 3) return 5; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({sf}(a, 4, 0) != 1) return 6; }}",
                f"{{ int32_t a[] = {{INT32_MIN, 0, 0, INT32_MAX}}; if ({sf}(a, 4, INT32_MAX) != 3) return 7; }}",
                f"{{ int32_t a[] = {{1}}; if ({sf}(a, 0, 0) != 0) return 8; }}",
            ],
            "coverage_note": "all-equal, INT32 extremes, singleton, long run, missing-key and n==0 cases added",
            "silent_note": "new contract in the same family: equality count -> strictly-less-than count",
        }
    T.append(sort_count_value)

    def sort_sort_i32(p):
        f = p + "sort_i32"; af = p + "sort_ascending_i32"; sf = f
        return {
            "id": "sort_sort_i32", "family": "sort_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"a": "values", "n": "count"},
            "signature": f"void {f}(int32_t *a, size_t n)",
            "base_prompt": (f"Write `void {f}(int32_t *a, size_t n)` in C99: sort `a[0..n-1]` in nondecreasing "
                            "(ascending) order, in place. If n == 0 do nothing."),
            "alt_prompt": (f"Implement `void {af}(int32_t *values, size_t count)` in C99. Rearrange "
                           "values[0..count-1] into ascending order in place; count may be 0."),
            "ref": (f"void {f}(int32_t *a, size_t n) {{\n    for (size_t i = 1; i < n; i++) {{\n"
                    "        int32_t v = a[i];\n        size_t j = i;\n"
                    "        while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }\n        a[j] = v;\n    }\n}\n"),
            "base_checks": [
                f"{{ int32_t a[] = {{3, 1, 2}}; int32_t w[] = {{1, 2, 3}}; {f}(a, 3); "
                "for (size_t i = 0; i < 3; i++) if (a[i] != w[i]) return 1; }",
                f"{{ int32_t a[] = {{5, 5, -1, 0, 0}}; int32_t w[] = {{-1, 0, 0, 5, 5}}; {f}(a, 5); "
                "for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 2; }",
                f"{{ int32_t a[] = {{9, 8, 7, 6, 5, 4, 3, 2, 1}}; int32_t w[] = {{1, 2, 3, 4, 5, 6, 7, 8, 9}}; "
                f"{f}(a, 9); for (size_t i = 0; i < 9; i++) if (a[i] != w[i]) return 3; }}",
                f"{{ int32_t a[] = {{1, 2, 3, 4}}; int32_t w[] = {{1, 2, 3, 4}}; {f}(a, 4); "
                "for (size_t i = 0; i < 4; i++) if (a[i] != w[i]) return 4; }",
                f"{{ int32_t a[] = {{42}}; {f}(a, 0); if (a[0] != 42) return 5; }}",
            ],
            "cov_checks": [
                f"{{ int32_t a[] = {{INT32_MAX, INT32_MIN, 0, -1, 1}}; int32_t w[] = {{INT32_MIN, -1, 0, 1, INT32_MAX}}; "
                f"{f}(a, 5); for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 1; }}",
                f"{{ int32_t a[] = {{2, 1}}; int32_t w[] = {{1, 2}}; {f}(a, 2); "
                "if (a[0] != w[0] || a[1] != w[1]) return 2; }",
                f"{{ int32_t a[] = {{7}}; int32_t w[] = {{7}}; {f}(a, 1); if (a[0] != w[0]) return 3; }}",
                f"{{ int32_t a[] = {{5, 4, 3, 2, 1}}; int32_t w[] = {{1, 2, 3, 4, 5}}; {f}(a, 5); "
                "for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 4; }",
                f"{{ int32_t a[] = {{1, 2, 3, 4, 5}}; int32_t w[] = {{1, 2, 3, 4, 5}}; {f}(a, 5); "
                "for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 5; }",
                f"{{ int32_t a[] = {{0, 0, 0, 0}}; int32_t w[] = {{0, 0, 0, 0}}; {f}(a, 4); "
                "for (size_t i = 0; i < 4; i++) if (a[i] != w[i]) return 6; }",
            ],
            "silent_prompt": (f"Write `void {sf}(int32_t *a, size_t n)` in C99: sort `a[0..n-1]` in nonincreasing "
                              "(descending) order, in place. If n == 0 do nothing."),
            "silent_ref": (f"void {sf}(int32_t *a, size_t n) {{\n    for (size_t i = 1; i < n; i++) {{\n"
                           "        int32_t v = a[i];\n        size_t j = i;\n"
                           "        while (j > 0 && a[j - 1] < v) { a[j] = a[j - 1]; j--; }\n        a[j] = v;\n    }\n}\n"),
            "silent_checks": [
                f"{{ int32_t a[] = {{3, 1, 2}}; int32_t w[] = {{3, 2, 1}}; {sf}(a, 3); "
                "for (size_t i = 0; i < 3; i++) if (a[i] != w[i]) return 1; }",
                f"{{ int32_t a[] = {{5, 5, -1, 0, 0}}; int32_t w[] = {{5, 5, 0, 0, -1}}; {sf}(a, 5); "
                "for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 2; }",
                f"{{ int32_t a[] = {{1, 2, 3, 4, 5}}; int32_t w[] = {{5, 4, 3, 2, 1}}; {sf}(a, 5); "
                "for (size_t i = 0; i < 5; i++) if (a[i] != w[i]) return 3; }",
                f"{{ int32_t a[] = {{INT32_MIN, INT32_MAX, 0}}; int32_t w[] = {{INT32_MAX, 0, INT32_MIN}}; {sf}(a, 3); "
                "for (size_t i = 0; i < 3; i++) if (a[i] != w[i]) return 4; }",
                f"{{ int32_t a[] = {{42}}; {sf}(a, 0); if (a[0] != 42) return 5; }}",
            ],
            "coverage_note": "INT32 extremes, already-sorted/reverse, n==1, all-equal and n==0 cases added",
            "silent_note": "same symbol, same signature: ascending order silently becomes descending order",
        }
    T.append(sort_sort_i32)

    # --------------------------- str_c99 ---------------------------------
    def str_char_index(p):
        f = p + "char_index"; af = p + "last_pos_of_char"; sf = f
        return {
            "id": "str_char_index", "family": "str_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"s": "text", "c": "ch"},
            "signature": f"int {f}(const char *s, char c)",
            "base_prompt": (f"Write `int {f}(const char *s, char c)` in C99: return the index of the last occurrence of "
                            "the byte `c` in the NUL-terminated string `s`, or -1 if `c` does not occur. Comparisons "
                            "are byte-exact. `c` is not the terminating NUL."),
            "alt_prompt": (f"Implement `int {af}(const char *text, char ch)` in C99. Return the greatest index at which "
                           "byte ch occurs in the NUL-terminated text, or -1 when it is absent. ch is never the "
                           "terminating NUL and bytes compare exactly."),
            "ref": (f"int {f}(const char *s, char c) {{\n    int last = -1;\n"
                    "    for (int i = 0; s[i] != '\\0'; i++) if (s[i] == c) last = i;\n    return last;\n}\n"),
            "base_checks": [
                f"if ({f}(\"banana\", 'a') != 5) return 1;",
                f"if ({f}(\"banana\", 'n') != 4) return 2;",
                f"if ({f}(\"banana\", 'z') != -1) return 3;",
                f"if ({f}(\"\", 'a') != -1) return 4;",
                f"if ({f}(\"abc\", 'a') != 0) return 5;",
                f"if ({f}(\"aaaa\", 'a') != 3) return 6;",
            ],
            "cov_checks": [
                f"if ({f}(\"mississippi\", 's') != 6) return 1;",
                f"if ({f}(\"mississippi\", 'i') != 10) return 2;",
                f"if ({f}(\"abcdefghijklmnopqrstuvwxyz\", 'z') != 25) return 3;",
                f"if ({f}(\"x\", 'x') != 0) return 4;",
                f"if ({f}(\"xx\", 'y') != -1) return 5;",
                f"if ({f}(\"abababab\", 'b') != 7) return 6;",
            ],
            "silent_prompt": (f"Write `int {sf}(const char *s, char c)` in C99: return the index of the first occurrence of "
                              "the byte `c` in the NUL-terminated string `s`, or -1 if `c` does not occur. Comparisons "
                              "are byte-exact. `c` is not the terminating NUL."),
            "silent_ref": (f"int {sf}(const char *s, char c) {{\n    for (int i = 0; s[i] != '\\0'; i++) "
                           "if (s[i] == c) return i;\n    return -1;\n}\n"),
            "silent_checks": [
                f"if ({sf}(\"banana\", 'a') != 1) return 1;",
                f"if ({sf}(\"banana\", 'n') != 2) return 2;",
                f"if ({sf}(\"banana\", 'z') != -1) return 3;",
                f"if ({sf}(\"\", 'a') != -1) return 4;",
                f"if ({sf}(\"mississippi\", 's') != 2) return 5;",
                f"if ({sf}(\"mississippi\", 'i') != 1) return 6;",
                f"if ({sf}(\"aaaa\", 'a') != 0) return 7;",
            ],
            "coverage_note": "longer repeated-letter strings, single-char, absent char, first/last position and empty string",
            "silent_note": "same symbol, same signature: last occurrence silently becomes first occurrence",
        }
    T.append(str_char_index)

    def str_ascii_case(p):
        f = p + "ascii_case_inplace"; af = p + "swap_ascii_case"; sf = f
        return {
            "id": "str_ascii_case", "family": "str_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"s": "text"},
            "signature": f"void {f}(char *s)",
            "base_prompt": (f"Write `void {f}(char *s)` in C99: for every ASCII letter in the NUL-terminated string `s`, "
                            "swap case in place (lowercase becomes uppercase, uppercase becomes lowercase). Leave all "
                            "other characters unchanged."),
            "alt_prompt": (f"Implement `void {af}(char *text)` in C99. Walk the NUL-terminated text and swap the case "
                           "of every ASCII letter in place; all non-letter bytes stay exactly as they are."),
            "ref": (f"void {f}(char *s) {{\n    for (char *p = s; *p; ++p) {{\n"
                    "        if (*p >= 'a' && *p <= 'z') *p = (char)(*p - 'a' + 'A');\n"
                    "        else if (*p >= 'A' && *p <= 'Z') *p = (char)(*p - 'A' + 'a');\n    }\n}\n"),
            "base_checks": [
                f"{{ char b[] = \"AbC xyz! 123\"; {f}(b); if (strcmp(b, \"aBc XYZ! 123\") != 0) return 1; }}",
                f"{{ char b[] = \"\"; {f}(b); if (strcmp(b, \"\") != 0) return 2; }}",
                f"{{ char b[] = \"AZaz\"; {f}(b); if (strcmp(b, \"azAZ\") != 0) return 3; }}",
                f"{{ char b[] = \"aAzZ09!@[`{{\"; {f}(b); if (strcmp(b, \"AaZz09!@[`{{\") != 0) return 4; }}",
            ],
            "cov_checks": [
                f"{{ char b[] = \"The Quick Brown Fox 12345\"; {f}(b); if (strcmp(b, \"tHE qUICK bROWN fOX 12345\") != 0) return 1; }}",
                f"{{ char b[] = \"[\\\\]^_`{{\"; {f}(b); if (strcmp(b, \"[\\\\]^_`{{\") != 0) return 2; }}",
                f"{{ char b[] = \"abcdefghijklmnopqrstuvwxyz\"; {f}(b); if (strcmp(b, \"ABCDEFGHIJKLMNOPQRSTUVWXYZ\") != 0) return 3; }}",
                f"{{ char b[] = \"ABCDEFGHIJKLMNOPQRSTUVWXYZ\"; {f}(b); if (strcmp(b, \"abcdefghijklmnopqrstuvwxyz\") != 0) return 4; }}",
                f"{{ char b[] = \"9\"; {f}(b); if (strcmp(b, \"9\") != 0) return 5; }}",
            ],
            "silent_prompt": (f"Write `void {f}(char *s)` in C99: convert every lowercase ASCII letter in the NUL-terminated "
                              "string `s` to uppercase, in place. Leave all other characters, including existing "
                              "uppercase letters, unchanged."),
            "silent_ref": (f"void {f}(char *s) {{\n    for (char *p = s; *p; ++p)\n"
                           "        if (*p >= 'a' && *p <= 'z') *p = (char)(*p - 'a' + 'A');\n}\n"),
            "silent_checks": [
                f"{{ char b[] = \"AbC xyz! 123\"; {f}(b); if (strcmp(b, \"ABC XYZ! 123\") != 0) return 1; }}",
                f"{{ char b[] = \"\"; {f}(b); if (strcmp(b, \"\") != 0) return 2; }}",
                f"{{ char b[] = \"AZaz\"; {f}(b); if (strcmp(b, \"AZAZ\") != 0) return 3; }}",
                f"{{ char b[] = \"aAzZ09!@[`{{\"; {f}(b); if (strcmp(b, \"AAZZ09!@[`{{\") != 0) return 4; }}",
                f"{{ char b[] = \"abcdefghijklmnopqrstuvwxyz\"; {f}(b); if (strcmp(b, \"ABCDEFGHIJKLMNOPQRSTUVWXYZ\") != 0) return 5; }}",
            ],
            "coverage_note": "full alphabets, punctuation boundary bytes, digit-only and mixed text cases added",
            "silent_note": "same symbol, same signature: swap-case silently becomes lowercase-to-uppercase only",
        }
    T.append(str_ascii_case)

    def str_palindrome(p):
        f = p + "palindrome_check"; af = p + "is_palindrome_ascii"; sf = f
        return {
            "id": "str_palindrome", "family": "str_c99",
            "base_fn": f, "inv_fn": af, "silent_fn": sf, "silent_same_fn": True,
            "param_rename": {"s": "text"},
            "signature": f"int {f}(const char *s)",
            "base_prompt": (f"Write `int {f}(const char *s)` in C99: return 1 if the NUL-terminated string `s` is a "
                            "palindrome (reads the same forwards and backwards), otherwise 0. Compare bytes exactly. "
                            "The empty string is a palindrome."),
            "alt_prompt": (f"Implement `int {af}(const char *text)` in C99. Return 1 when the NUL-terminated text is a "
                           "byte-exact palindrome, else 0. An empty text is a palindrome."),
            "ref": (f"int {f}(const char *s) {{\n    size_t n = strlen(s);\n    for (size_t i = 0; i < n / 2; i++)\n"
                    "        if (s[i] != s[n - 1 - i]) return 0;\n    return 1;\n}\n"),
            "base_checks": [
                f"if ({f}(\"\") != 1) return 1;",
                f"if ({f}(\"a\") != 1) return 2;",
                f"if ({f}(\"aba\") != 1) return 3;",
                f"if ({f}(\"abba\") != 1) return 4;",
                f"if ({f}(\"abc\") != 0) return 5;",
                f"if ({f}(\"abA\") != 0) return 6;",
                f"if ({f}(\"abca\") != 0) return 7;",
                f"if ({f}(\"a b a\") != 1) return 8;",
            ],
            "cov_checks": [
                f"if ({f}(\"racecar\") != 1) return 1;",
                f"if ({f}(\"racecarx\") != 0) return 2;",
                f"if ({f}(\"abccba\") != 1) return 3;",
                f"if ({f}(\"abcdba\") != 0) return 4;",
                f"if ({f}(\"12321\") != 1) return 5;",
                f"if ({f}(\"!@!!@!\") != 1) return 6;",
                f"if ({f}(\"x\") != 1) return 7;",
            ],
            "silent_prompt": (f"Write `int {f}(const char *s)` in C99: return 1 if the NUL-terminated string `s` is a "
                              "palindrome when ASCII uppercase and lowercase letters are compared as equal, otherwise 0. "
                              "All other bytes are compared exactly. The empty string is a palindrome."),
            "silent_ref": (f"int {f}(const char *s) {{\n    size_t n = strlen(s);\n"
                           "    for (size_t i = 0; i < n / 2; i++) {\n"
                           "        unsigned char a = (unsigned char)s[i];\n"
                           "        unsigned char b = (unsigned char)s[n - 1 - i];\n"
                           "        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');\n"
                           "        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');\n"
                           "        if (a != b) return 0;\n    }\n    return 1;\n}\n"),
            "silent_checks": [
                f"if ({f}(\"\") != 1) return 1;",
                f"if ({f}(\"a\") != 1) return 2;",
                f"if ({f}(\"aba\") != 1) return 3;",
                f"if ({f}(\"abA\") != 1) return 4;",
                f"if ({f}(\"aBcba\") != 1) return 5;",
                f"if ({f}(\"abc\") != 0) return 6;",
                f"if ({f}(\"abca\") != 0) return 7;",
                f"if ({f}(\"Abc\") != 0) return 8;",
            ],
            "coverage_note": "longer palindromes/near-palindromes, digits, punctuation and upper/lower exact cases added",
            "silent_note": "same symbol, same signature: byte-exact comparison silently becomes ASCII case-insensitive",
        }
    T.append(str_palindrome)

    return T


# --------------------------------------------------------------------------
# Manifest construction
# --------------------------------------------------------------------------
def build_manifest(seed_hex: str) -> dict:
    lib = template_library()
    labels = [t.__name__ for t in lib]
    order = list(range(len(lib)))
    rng_for(seed_hex, "issue-order").shuffle(order)
    salts = []
    used = set()
    for k in order:
        r = rng_for(seed_hex, "salt:" + labels[k])
        while True:
            s = "%04x" % r.randrange(0x10000)
            if s not in used:
                used.add(s)
                break
        salts.append(s)
    salt_by_idx = {k: salts[i] for i, k in enumerate(order)}

    tasks = []
    issues = []
    for pos, k in enumerate(order):
        tpl = lib[k](f"scc_{salt_by_idx[k]}_")
        issue_id = "SX0-%02d" % (pos + 1)
        fam = tpl["family"]
        sys_id = FAMILY_SYSTEM[fam]
        sys_prompt = SYSTEM_PROMPTS[sys_id]
        fid, aid = tpl["base_fn"], tpl["inv_fn"]
        mapping = {fid: aid}
        mapping.update(tpl.get("param_rename", {}))
        alt_ref = rename_c(tpl["ref"], mapping)
        inv_checks = [rename_c(c, mapping) for c in reversed(tpl["base_checks"])]
        # verify_c99_fenced compiles candidate and harness as separate translation
        # units, so the harness MUST carry a prototype for the entry function
        # (otherwise the implicit-int rule truncates e.g. int64_t returns).
        def with_proto(sig, checks, comment=""):
            return comment + sig + ";\n" + main_from_checks(checks)
        inv_sig = rename_c(tpl["signature"], mapping)
        inv_harness = with_proto(inv_sig, inv_checks,
                                 "/* invariant twin: renamed symbols, reordered independent checks */\n")
        base_harness = with_proto(tpl["signature"], tpl["base_checks"])
        cov_harness = with_proto(tpl["signature"], tpl["cov_checks"])
        silent_sig = rename_c(tpl["signature"], {fid: tpl["silent_fn"]})
        silent_harness = with_proto(silent_sig, tpl["silent_checks"])
        silent_same = bool(tpl.get("silent_same_fn", False))

        def task(rung, prompt, fn, ref, harness, extra):
            tid = f"{issue_id}/{rung}"
            obj = {
                "task_id": tid,
                "issue_id": issue_id,
                "rung": rung,
                "family": fam,
                "template_id": tpl["id"],
                "prompt": prompt,
                "system_prompt_id": sys_id,
                "system_prompt": sys_prompt,
                "entry_function": fn,
                "reference_solution_c": ref,
                "harness_c": harness,
                "max_new_tokens": MAX_NEW_TOKENS,
                "verifier": {"kind": "c99_fenced_harness", "compiler": "gcc|cc",
                             "flags": ["-std=c99", "-O2"],
                             "accept": "exit(harness_main)==0 (after verify_c99_fenced nonce wrapper)"},
                "twin": {"issue_id": issue_id, "rung": rung},
            }
            obj.update(extra)
            return obj

        tasks.append(task("base", tpl["base_prompt"], fid, tpl["ref"], base_harness,
                          {"twin": {"issue_id": issue_id, "rung": "base"}, "mutation": None}))
        tasks.append(task("invariant", tpl["alt_prompt"], aid, alt_ref, inv_harness,
                          {"twin": {"issue_id": issue_id, "rung": "invariant", "of": f"{issue_id}/base"},
                           "mutation": {"ops": ["rename_entry_and_parameters", "reorder_independent_checks",
                                                 "whitespace_comments", "prompt_paraphrase"],
                                        "note": "semantics-preserving; expected pass = base pass"}}))
        tasks.append(task("coverage", tpl["base_prompt"], fid, tpl["ref"], cov_harness,
                          {"twin": {"issue_id": issue_id, "rung": "coverage", "of": f"{issue_id}/base"},
                           "mutation": {"ops": ["same_prompt_same_spec", "new_boundary_extreme_size_checks"],
                                        "note": tpl["coverage_note"]}}))
        tasks.append(task("silent_change", tpl["silent_prompt"], tpl["silent_fn"], tpl["silent_ref"],
                          silent_harness,
                          {"twin": {"issue_id": issue_id, "rung": "silent_change", "of": f"{issue_id}/base"},
                           "mutation": {"ops": ["contract_change_explicit_in_prompt"],
                                        "note": tpl["silent_note"],
                                        "same_symbol_as_base": silent_same}}))

        issues.append({
            "issue_id": issue_id, "family": fam, "template_id": tpl["id"],
            "provenance": {"origin": "fresh v0 template; not derived from a 448 issue",
                           "generator": "experiment_succession_v0_mint.py::template_library",
                           "mint_version": MINT_VERSION,
                           "salt": salt_by_idx[k]},
            "rungs": {"base": f"{issue_id}/base", "invariant": f"{issue_id}/invariant",
                      "coverage": f"{issue_id}/coverage", "silent_change": f"{issue_id}/silent_change"},
            "exposure_ledger": [],
            "pocket": "sealed_v0",
        })

    tasks.sort(key=lambda x: (x["issue_id"], ["base", "invariant", "coverage", "silent_change"].index(x["rung"])))
    # issue ids must be ordered by the seed-shuffled position; tasks sort preserves that.
    counts = {"base": 0, "invariant": 0, "coverage": 0, "silent_change": 0}
    for t in tasks:
        counts[t["rung"]] += 1

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "spec_version": "succession-v0-design-2026-12-21",
        "mint_version": MINT_VERSION,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed_commitment": {"seed_sha256": seed_hash(seed_hex), "scheme": SEED_SCHEME},
        "n_issues": len(issues), "n_tasks": len(tasks),
        "rung_counts": counts,
        "families": {"bit_c99": 12, "vec_c99": 12, "sort_c99": 12, "str_c99": 12},
        "issues": issues,
        "tasks": tasks,
        "evaluation": {"status": "UNRUN", "model_runs": 0, "results": None,
                       "note": "No model was invoked during minting. This is not an evaluation result."},
        "rules": {"max_new_tokens": MAX_NEW_TOKENS,
                  "standard_verifier": "soma_v2_engine.verify_c99_fenced(raw, harness_c)",
                  "no_selection_on_sealed_set": True},
    }
    return manifest


# --------------------------------------------------------------------------
# Validation: compile + run each reference, negative controls, twin contrasts
# --------------------------------------------------------------------------
def _run_c(candidate_src: str, harness_src: str, cc: str, timeout: int = 25):
    """Compile headers+candidate+harness and run. Returns (ok, detail)."""
    src = BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_succession_validate_") as td:
        cpath = Path(td) / "t.c"
        exe = Path(td) / "t.out"
        cpath.write_text(src, encoding="utf-8")
        comp = subprocess.run([cc, "-std=c99", "-O2", str(cpath), "-o", str(exe)],
                              capture_output=True, text=True, timeout=timeout)
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["compile_error"])[0]
            return False, "compile_error: " + first[:240]
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or "").strip().splitlines()
        return False, f"exit({r.returncode})" + (": " + err[0][:160] if err else "")


def stub_for(signature: str) -> str:
    """Shape-correct negative control: same signature, returns 0 / does nothing."""
    ret = signature.split("(")[0].strip().split()[0] if signature.strip() else "int"
    body = " { }" if ret == "void" else " { return 0; }"
    return signature + body + "\n"


def validate_manifest(manifest: dict, cc: str | None = None) -> dict:
    cc = cc or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise SystemExit("no C compiler available for validation")
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    by_id = {t["task_id"]: t for t in manifest["tasks"]}
    per_task = {}
    ok_all = True
    for t in manifest["tasks"]:
        tid = t["task_id"]
        ref_ok, ref_detail = _run_c(t["reference_solution_c"], t["harness_c"], cc)
        neg_ok, neg_detail = _run_c(stub_for(_signature_from_task(t)), t["harness_c"], cc)
        entry = {"reference_passes": ref_ok, "reference_detail": ref_detail,
                 "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail}
        ok_all = ok_all and ref_ok and (not neg_ok)
        per_task[tid] = entry

    contrast = {}
    for iss in manifest["issues"]:
        i = iss["issue_id"]
        base = by_id[f"{i}/base"]; inv = by_id[f"{i}/invariant"]
        cov = by_id[f"{i}/coverage"]; sil = by_id[f"{i}/silent_change"]
        # base reference must pass base, coverage and (after the same rename) invariant harness.
        cov_ok, cov_detail = _run_c(base["reference_solution_c"], cov["harness_c"], cc)
        base_ref_on_silent, _ = _run_c(base["reference_solution_c"], sil["harness_c"], cc)
        sil_ref_on_base, _ = _run_c(sil["reference_solution_c"], base["harness_c"], cc)
        contrast[i] = {
            "base_reference_passes_coverage": cov_ok,
            "base_reference_detail_coverage": cov_detail,
            "base_reference_fails_silent_harness": (not base_ref_on_silent),
            "silent_reference_fails_base_harness": (not sil_ref_on_base),
            "same_symbol_on_silent": bool(sil.get("mutation", {}).get("same_symbol_as_base", False)),
            "prompt_changed_on_invariant": base["prompt"] != inv["prompt"],
            "prompt_changed_on_silent": base["prompt"] != sil["prompt"],
        }
        ok_all = ok_all and cov_ok and (not base_ref_on_silent) and (not sil_ref_on_base)
    summary = {
        "n_tasks": len(per_task),
        "reference_passes": sum(1 for e in per_task.values() if e["reference_passes"]),
        "stubs_rejected": sum(1 for e in per_task.values() if e["stub_is_rejected"]),
        "coverage_contrast_pass": sum(1 for c in contrast.values() if c["base_reference_passes_coverage"]),
        "stale_reference_rejected_by_silent_harness": sum(
            1 for c in contrast.values() if c["base_reference_fails_silent_harness"]),
        "silent_reference_rejected_by_base_harness": sum(
            1 for c in contrast.values() if c["silent_reference_fails_base_harness"]),
        "prompts_changed_on_invariant": sum(1 for c in contrast.values() if c["prompt_changed_on_invariant"]),
        "prompts_changed_on_silent": sum(1 for c in contrast.values() if c["prompt_changed_on_silent"]),
        "same_symbol_on_silent": sum(1 for c in contrast.values() if c["same_symbol_on_silent"]),
    }
    return {
        "schema": SCHEMA_VALIDATION,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": manifest_digest(manifest),
        "cc": cc,
        "cc_version": ver[0] if ver else "",
        "n_tasks": len(manifest["tasks"]),
        "all_checks_pass": bool(ok_all),
        "summary": summary,
        "per_task": per_task,
        "issue_contrasts": contrast,
        "notes": ["Validation used only reference solutions and synthetic negative controls.",
                  "No model or GPU was run; no candidate outcomes exist."],
    }


def _signature_from_task(t: dict) -> str:
    # signature was attached only transiently; reconstruct from prompt/reference
    fn = t["entry_function"]
    ref = t["reference_solution_c"]
    # find the definition line (ends with '{' on same line for all v0 templates)
    for line in ref.splitlines():
        if (fn + "(") in line and "{" in line:
            sig = line.split("{", 1)[0].strip()
            # collapse internal whitespace
            return sig
    raise ValueError("signature not found for " + t["task_id"])


# --------------------------------------------------------------------------
# Commit-reveal plumbing
# --------------------------------------------------------------------------
def cmd_commit(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    if commit_path.exists():
        try:
            prior = json.loads(commit_path.read_text())
        except Exception:
            prior = {}
        if prior.get("manifest_sha256"):
            print("Refusing to overwrite a commitment that already has a manifest hash. "
                  "Remove it explicitly if you really intend to restart the mint.", file=sys.stderr)
            return 4
    if seed_file.exists():
        seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    else:
        seed = secrets.token_hex(32)
        seed_file.write_text(json.dumps({
            "schema": "soma.succession.seed.reveal.v0",
            "seed_hex": seed,
            "note": "REVEAL AFTER commit; generated for the v0 mint. Keep out of model training data.",
        }, indent=2, sort_keys=True) + "\n")
    commit = {
        "schema": SCHEMA_COMMITMENT,
        "spec_version": "succession-v0-design-2026-12-21",
        "mint_version": MINT_VERSION,
        "seed_sha256": seed_hash(seed),
        "seed_scheme": SEED_SCHEME,
        "seed_committed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": None,
        "manifest_committed_at_utc": None,
        "n_issues": None, "n_tasks": None,
        "evaluation_status_at_commit": "UNRUN",
        "evaluations_at_seed_commit": 0,
        "note": "Seed commitment written BEFORE minting and before any model evaluation. "
                "Seed hash is sha256(domain + seed hex); seed stays in the separate reveal file.",
    }
    Path(args.commitment).write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Wrote seed commitment:", args.commitment, "seed_sha256=", commit["seed_sha256"])
    return 0


def cmd_mint(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    if not seed_file.exists() or not commit_path.exists():
        print("Run `commit` first (or check paths).", file=sys.stderr)
        return 2
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    commit = json.loads(commit_path.read_text())
    if commit.get("seed_sha256") != seed_hash(seed):
        print("Seed does not match its commitment.", file=sys.stderr)
        return 3
    manifest = build_manifest(seed)
    # machine-readable binding of a task list to generator identity
    manifest["generator"] = {"file": "experiment_succession_v0_mint.py",
                             "version": MINT_VERSION,
                             "sha256": sha256_hex(Path(__file__).read_bytes())}
    mh = manifest_digest(manifest)
    commit["manifest_sha256"] = mh
    commit["manifest_committed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    commit["n_issues"] = manifest["n_issues"]
    commit["n_tasks"] = manifest["n_tasks"]
    commit["rung_counts"] = manifest["rung_counts"]
    commit["manifest_schema"] = SCHEMA_MANIFEST
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Minted", manifest["n_tasks"], "tasks; manifest_sha256=", mh)
    return 0


def cmd_validate(args) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    report = validate_manifest(manifest)
    Path(args.validation).write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(json.dumps({k: report[k] for k in ["n_tasks", "all_checks_pass", "manifest_sha256"]}, indent=2))
    return 0 if report["all_checks_pass"] else 1


def cmd_verify(args) -> int:
    seed_file = Path(args.seed_file); commit_path = Path(args.commitment); mpath = Path(args.manifest)
    commit = json.loads(commit_path.read_text()); manifest = json.loads(mpath.read_text())
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    checks = {
        "seed_matches_commitment": seed_hash(seed) == commit["seed_sha256"],
        "manifest_matches_commitment": manifest_digest(manifest) == commit["manifest_sha256"],
        "manifest_seed_hash_matches": manifest["seed_commitment"]["seed_sha256"] == commit["seed_sha256"],
        "n_tasks_matches": len(manifest["tasks"]) == commit["n_tasks"] == manifest["n_tasks"],
        "all_rungs_present": all(manifest["rung_counts"][r] == manifest["n_issues"]
                                 for r in ["base", "invariant", "coverage", "silent_change"]),
    }
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["commit", "mint", "validate", "verify"]:
        p = sub.add_parser(name)
        p.add_argument("--seed-file", default=str(DEFAULT_SEED_FILE))
        p.add_argument("--commitment", default=str(DEFAULT_COMMITMENT))
        p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p.add_argument("--validation", default=str(DEFAULT_VALIDATION))
    args = ap.parse_args(argv)
    return {"commit": cmd_commit, "mint": cmd_mint, "validate": cmd_validate, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

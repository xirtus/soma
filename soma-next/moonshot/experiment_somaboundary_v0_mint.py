#!/usr/bin/env python3
"""SomaBoundary v0 -- boundary-generated fresh C99 task families (CPU only).

Post-audit moonshot #4: programme-generated tasks whose distinguishing axis is a
boundary: zero length, i32 extremes / signed overflow, 255<->256 width runs,
degenerate graph shapes, and 127<->128 LEB128 varint transitions.  Every issue is
a NEW template with a NEW prompt, a NEW symbol (salted), an independent Python
oracle, pinned preconditions, a hidden C harness, a reference solution, and four
rungs (base / invariant / coverage / silent_change).

The seed is committed (sha256) BEFORE the manifest is minted.  Validation only
compiles and runs reference solutions and synthetic negative controls on the
local CPU.  No model, no GPU, no Colab.

Commands, in order:

    python3 experiment_somaboundary_v0_mint.py commit
    python3 experiment_somaboundary_v0_mint.py mint
    python3 experiment_somaboundary_v0_mint.py validate
    python3 experiment_somaboundary_v0_mint.py verify
    python3 experiment_somaboundary_v0_mint.py reveal

This file is NEW and reads experiment_succession_v01_mint.py read-only (for the
same compile/stub/verify_c99_fenced helpers only).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V01_PATH = HERE / "experiment_succession_v01_mint.py"


def _load_v01():
    spec = importlib.util.spec_from_file_location("succession_v01_mint_readonly", V01_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # read-only; v01 has no top-level side effects
    return mod


v01 = _load_v01()

MINT_VERSION = "somaboundary-v0-mint/1.0.0"
SPEC_VERSION = "somaboundary-v0-design-2026-12-21"
SCHEMA_MANIFEST = "soma.somaboundary.tasks.v0"
SCHEMA_COMMITMENT = "soma.somaboundary.commitment.v0"
SCHEMA_VALIDATION = "soma.somaboundary.validation.v0"
SCHEMA_SEED_REVEAL = "soma.somaboundary.seed.reveal.v0"
SEED_SCHEME = "sha256('soma-somaboundary-v0-seed-v1:' + lowercase_hex_seed)"
SEED_DOMAIN = "soma-somaboundary-v0-seed-v1:"
RNG_DOMAIN = "soma-somaboundary-v0-rng-v1:"
POCKET = "sealed_sbv0"
ISSUE_PREFIX = "SB-"
RUNG_ORDER = ["base", "invariant", "coverage", "silent_change"]

AXIS_ORDER = ["zero_length", "i32_extremes", "u8_width", "graph_degenerate", "varint_leb128"]
FAMILY_BY_AXIS = {
    "zero_length": "zero_len_c99",
    "i32_extremes": "i32_extreme_c99",
    "u8_width": "u8_width_c99",
    "graph_degenerate": "graph_degen_c99",
    "varint_leb128": "varint_leb128_c99",
}
SHORT_BY_AXIS = {
    "zero_length": "sbz",
    "i32_extremes": "sbi",
    "u8_width": "sbw",
    "graph_degenerate": "sbg",
    "varint_leb128": "sbv",
}
AXIS_DESCRIPTION = {
    "zero_length": (
        "Zero-length containers / empty inputs: n == 0 sentinel and the n == 1 / n == 2 "
        "boundary; spec explicitly pins what an empty input returns."),
    "i32_extremes": (
        "Signed 32-bit extremes: INT32_MIN / INT32_MAX, negation of INT32_MIN, exact sums "
        "and products that leave the int32_t range, floor/ceil rounding at odd sums."),
    "u8_width": (
        "Unsigned 8-bit width transition: 0..255 vs 256, inclusive-vs-exclusive 255 check, "
        "saturating vs wrapping u8 add, bit length at 255->256, 255-byte chunked runs."),
    "graph_degenerate": (
        "Degenerate graph shapes: n == 0, m == 0, self-loops, isolated vertices, duplicate "
        "undirected edges, and whether a self-loop degree contribution is 1 or 2."),
    "varint_leb128": (
        "Unsigned LEB128 boundary: payload group transitions at 127/128, 16383/16384, ... "
        "and 5-byte uint32 decodes, malformed/truncated input, and zigzag at INT32_MIN."),
}

SB_SYS = (
    "You are an expert C99 systems programmer. Implement exactly the requested function. "
    "Output only one fenced C code block containing the function definition; no main(), "
    "no extra prose."
)
MAX_NEW_TOKENS = 320

INT32_MIN = -2147483648
INT32_MAX = 2147483647
UINT32_MAX = 4294967295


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


def now_utc() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rng_for(seed_hex: str, label: str) -> random.Random:
    h = hashlib.sha256((RNG_DOMAIN + seed_hex + ":" + label).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _lit_i32(v: int) -> str:
    if v == INT32_MIN:
        return "INT32_MIN"
    if v == INT32_MAX:
        return "INT32_MAX"
    return ("(%d)" % v) if v < 0 else str(v)


def _lit_u32(v: int) -> str:
    if v == UINT32_MAX:
        return "UINT32_MAX"
    return "%du" % v


def _literal(kind: str, v: int) -> str:
    if kind == "i32":
        return _lit_i32(v)
    if kind == "u32":
        return _lit_u32(v)
    if kind == "i64":
        return "%dLL" % v
    if kind == "int":
        return str(v)
    raise ValueError("literal kind " + repr(kind))


# --------------------------------------------------------------------------
# Independent Python oracles (never call the C reference)
# --------------------------------------------------------------------------
def _o_zero_min(c):
    return min(c["a"]) if c["a"] else 0


def _o_zero_min_sil(c):
    return min(c["a"]) if c["a"] else INT32_MAX


def _o_zero_range(c):
    a = c["a"]
    return (max(a) - min(a)) if a else 0


def _o_zero_range_sil(c):
    a = c["a"]
    return (max(a) - min(a)) if a else -1


def _o_zero_longest_equal(c):
    a = c["a"]
    if not a:
        return 0
    best = cur = 1
    for i in range(1, len(a)):
        cur = cur + 1 if a[i] == a[i - 1] else 1
        best = max(best, cur)
    return best


def _o_zero_longest_nondec(c):
    a = c["a"]
    if not a:
        return 0
    best = cur = 1
    for i in range(1, len(a)):
        cur = cur + 1 if a[i] >= a[i - 1] else 1
        best = max(best, cur)
    return best


def _o_zero_prefix_nondec(c):
    a = c["a"]
    if not a:
        return 0
    k = 1
    while k < len(a) and a[k] >= a[k - 1]:
        k += 1
    return k


def _o_zero_prefix_strict(c):
    a = c["a"]
    if not a:
        return 0
    k = 1
    while k < len(a) and a[k] > a[k - 1]:
        k += 1
    return k


def _o_zero_last_ge(c):
    a, x = c["a"], c["x"]
    for i in range(len(a) - 1, -1, -1):
        if a[i] >= x:
            return i
    return -1


def _o_zero_last_gt(c):
    a, x = c["a"], c["x"]
    for i in range(len(a) - 1, -1, -1):
        if a[i] > x:
            return i
    return -1


def _o_zero_distinct(c):
    a = c["a"]
    return len(set(a))


def _o_zero_distinct_dup(c):
    a = c["a"]
    seen = {}
    for v in a:
        seen[v] = seen.get(v, 0) + 1
    return sum(1 for k in seen if seen[k] >= 2)


def _o_i32_abs(c):
    return abs(c["args"][0])


def _o_i32_abs_sil(c):
    x = c["args"][0]
    return INT32_MAX if x == INT32_MIN else abs(x)


def _o_i32_neg_sat(c):
    x = c["args"][0]
    return INT32_MAX if x == INT32_MIN else -x


def _o_i32_neg_sil(c):
    x = c["args"][0]
    return x if x == INT32_MIN else -x


def _o_i32_add_ovf(c):
    a, b = c["args"]
    s = a + b
    return 1 if (s < INT32_MIN or s > INT32_MAX) else 0


def _o_i32_add_ovf_sil(c):
    a, b = c["args"]
    s = a + b
    return 1 if (s <= INT32_MIN or s >= INT32_MAX) else 0


def _o_i32_floor_avg(c):
    a, b = c["args"]
    return (a + b) // 2


def _o_i32_ceil_avg(c):
    a, b = c["args"]
    s = a + b
    return -((-s) // 2)


def _o_i32_ceil_div(c):
    a, b = c["args"]
    return -((-a) // b)


def _o_i32_floor_div(c):
    a, b = c["args"]
    return a // b


def _o_i32_mul_ovf(c):
    a, b = c["args"]
    p = a * b
    return 1 if (p < INT32_MIN or p > INT32_MAX) else 0


def _o_i32_mul_ovf_sil(c):
    a, b = c["args"]
    return 1 if abs(a * b) > INT32_MAX else 0


def _o_w_fits(c):
    return 1 if c["args"][0] <= 255 else 0


def _o_w_fits_sil(c):
    return 1 if c["args"][0] < 255 else 0


def _o_w_sat(c):
    a, b = c["args"]
    return min(255, a + b)


def _o_w_wrap(c):
    a, b = c["args"]
    return (a + b) & 255


def _o_w_bits(c):
    return c["args"][0].bit_length()


def _o_w_bits_sil(c):
    return max(1, c["args"][0].bit_length())


def _o_w_chunks(c):
    n = c["args"][0]
    return (n + 254) // 255


def _o_w_chunks_sil(c):
    n = c["args"][0]
    return (n + 255) // 256


def _o_w_last(c):
    n = c["args"][0]
    return 0 if n == 0 else (n - 1) % 255 + 1


def _o_w_last_sil(c):
    n = c["args"][0]
    return 0 if n == 0 else (n - 1) % 256 + 1


def _graph_deg_base(n, edges, self_weight=2, ignore_loops=False):
    deg = [0] * n
    for u, v in edges:
        if u == v:
            if not ignore_loops:
                deg[u] += self_weight
        else:
            deg[u] += 1
            deg[v] += 1
    return deg


def _o_g_loops(c):
    return sum(1 for u, v in c["edges"] if u == v)


def _o_g_loops_sil(c):
    return 2 * sum(1 for u, v in c["edges"] if u == v)


def _o_g_isolated(c):
    deg = _graph_deg_base(c["n"], c["edges"])
    return sum(1 for d in deg if d == 0)


def _o_g_isolated_sil(c):
    deg = _graph_deg_base(c["n"], c["edges"], ignore_loops=True)
    return sum(1 for d in deg if d == 0)


def _o_g_maxdeg(c):
    deg = _graph_deg_base(c["n"], c["edges"])
    return max(deg) if deg else 0


def _o_g_maxdeg_sil(c):
    deg = _graph_deg_base(c["n"], c["edges"], self_weight=1)
    return max(deg) if deg else 0


def _o_g_has_loop(c):
    return 1 if any(u == v for u, v in c["edges"]) else 0


def _o_g_dup_extra(c):
    from collections import Counter
    cnt = Counter(tuple(sorted((u, v))) for u, v in c["edges"])
    return sum(v - 1 for v in cnt.values())


def _o_g_dup_pairs(c):
    from collections import Counter
    cnt = Counter(tuple(sorted((u, v))) for u, v in c["edges"])
    return sum(1 for v in cnt.values() if v >= 2)


def _o_g_matching(c):
    deg = _graph_deg_base(c["n"], c["edges"])
    return 1 if all(d <= 1 for d in deg) else 0


def _o_g_matching_sil(c):
    deg = _graph_deg_base(c["n"], c["edges"], ignore_loops=True)
    return 1 if all(d <= 1 for d in deg) else 0


def _zigzag(v: int) -> int:
    return ((((v & 0xFFFFFFFF) << 1) & 0xFFFFFFFF) ^ (0xFFFFFFFF if v < 0 else 0))


def _o_v_size(c):
    v = c["args"][0]
    n = 1
    while v >= 128:
        v >>= 7
        n += 1
    return n


def _o_v_size_sil(c):
    return _o_v_size(c) + 1


def _o_v_first(c):
    v = c["args"][0]
    return (v & 0x7F) | (0x80 if v >= 128 else 0)


def _o_v_first_sil(c):
    v = c["args"][0]
    return (v & 0x7F) | 0x80


def _o_v_last(c):
    v = c["args"][0]
    while v >= 128:
        v >>= 7
    return v & 0x7F


def _o_v_last_sil(c):
    return c["args"][0] & 0x7F


def _v_decode(buf, ln):
    value = 0
    for i in range(5):
        if i >= ln:
            return (0, None)
        b = buf[i]
        if i == 4 and (b & 0x7F) > 15:
            return (0, None)
        value |= (b & 0x7F) << (7 * i)
        if (b & 0x80) == 0:
            return (i + 1, value)
    return (0, None)


def _o_v_decode(c):
    r = _v_decode(c["buf"], c.get("len", len(c["buf"])))
    return r


def _o_v_decode_sil(c):
    r = _v_decode(c["buf"], c.get("len", len(c["buf"])))
    return (r[0] if r[0] > 0 else -1, r[1])


def _o_v_zigzag(c):
    return _zigzag(c["args"][0])


def _o_v_zigzag_sil(c):
    v = c["args"][0]
    if v < 0:
        return (2 * (-v) - 2) & 0xFFFFFFFF
    return (2 * v + 1) & 0xFFFFFFFF


def _v_unzigzag(z):
    return (~(z >> 1)) if (z & 1) else (z >> 1)


def _o_v_unzigzag(c):
    z = c["args"][0]
    v = _v_unzigzag(z)
    if v >= 0x80000000:
        v -= 0x100000000
    return v


def _o_v_unzigzag_sil(c):
    z = c["args"][0]
    if z & 1:
        return (z - 1) // 2
    return -(z // 2) - 1


# --------------------------------------------------------------------------
# Template library: 5 boundary axes x 6 issues = 30 issues (all NEW templates)
# --------------------------------------------------------------------------
ARRAY_PRE = "Preconditions: `n >= 0`; `a` points to `n` readable elements (it may be NULL only when `n == 0`)."


def _tpl_zero():
    """zero_length axis: empty-container / zero-length sentinel boundary."""
    T = []
    ax = "zero_length"

    # Z1 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_min_i32", "axis": ax, "short": "sbz", "stem": "min_i32",
        "fmt": "zero_arr", "ret": "i32", "arg_kinds": ["i32"],
        "sig": "int32_t {F}(const int32_t *a, int n)",
        "prompt": (
            "Write the C99 function `int32_t {F}(const int32_t *a, int n)`. "
            "Return the minimum of `a[0..n-1]`, or 0 when `n == 0`. " + ARRAY_PRE),
        "ref": (
            "int32_t {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int32_t m = a[0];\n"
            "    for (int i = 1; i < n; i++) if (a[i] < m) m = a[i];\n"
            "    return m;\n"
            "}\n"),
        "base": [{"a": []}, {"a": [5]}, {"a": [3, -1, 5]}, {"a": [7, 7, 7]},
                 {"a": [-4, -9, -2]}, {"a": [2, 1]}],
        "coverage": [{"a": [INT32_MIN]}, {"a": [INT32_MAX]}, {"a": [INT32_MIN, INT32_MAX]},
                     {"a": [0]}, {"a": [0, 0]}, {"a": [5, 4, 3, 2, 1]},
                     {"a": [-1, -2, -3]}, {"a": [INT32_MAX, INT32_MIN, 0, INT32_MAX]},
                     {"a": [1, 2, 3, 4, 5, 6, 7, 8]}, {"a": [-5, -5, -5]}],
        "oracle": _o_zero_min, "silent_oracle": _o_zero_min_sil,
        "silent_prompt": (
            "Write the C99 function `int32_t {F}(const int32_t *a, int n)`. "
            "Return the minimum of `a[0..n-1]`, or INT32_MAX (the identity element for min) when `n == 0`. "
            + ARRAY_PRE),
        "silent_ref": (
            "int32_t {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return INT32_MAX;\n"
            "    int32_t m = a[0];\n"
            "    for (int i = 1; i < n; i++) if (a[i] < m) m = a[i];\n"
            "    return m;\n"
            "}\n"),
        "battery_kind": "arr_i32", "param_map": {"a": "values", "n": "count"},
        "preconditions": ["n >= 0", "a readable for n elements; NULL only when n == 0"],
        "boundary_note": "n=0 sentinel; n=1; extreme int32 elements",
        "silent_note": "same symbol/signature: empty input returns 0 -> INT32_MAX",
    })
    # Z2 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_range_i32", "axis": ax, "short": "sbz", "stem": "range_i32",
        "fmt": "zero_arr", "ret": "i64", "arg_kinds": ["i32"],
        "sig": "int64_t {F}(const int32_t *a, int n)",
        "prompt": (
            "Write the C99 function `int64_t {F}(const int32_t *a, int n)`: the width "
            "(maximum minus minimum) of `a[0..n-1]` as a 64-bit integer. Return 0 when `n == 0` "
            "(also 0 when `n == 1`). The difference may exceed the int32_t range, so compute it "
            "in 64-bit arithmetic. " + ARRAY_PRE),
        "ref": (
            "int64_t {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int32_t lo = a[0], hi = a[0];\n"
            "    for (int i = 1; i < n; i++) {\n"
            "        if (a[i] < lo) lo = a[i];\n"
            "        if (a[i] > hi) hi = a[i];\n"
            "    }\n"
            "    return (int64_t)hi - (int64_t)lo;\n"
            "}\n"),
        "base": [{"a": []}, {"a": [5]}, {"a": [3, -1, 5]}, {"a": [7, 7, 7]}, {"a": [-4, -9, -2]}],
        "coverage": [{"a": [INT32_MIN, INT32_MAX]}, {"a": [INT32_MAX]}, {"a": [INT32_MIN]},
                     {"a": [0, INT32_MAX]}, {"a": [INT32_MIN, 0]},
                     {"a": [INT32_MIN, INT32_MAX, 0]}, {"a": [-1, -2, -3, -4]},
                     {"a": [1, 1, 1, 1]}, {"a": [100, -100]}],
        "oracle": _o_zero_range, "silent_oracle": _o_zero_range_sil,
        "silent_prompt": (
            "Write the C99 function `int64_t {F}(const int32_t *a, int n)`: the width "
            "(maximum minus minimum) of `a[0..n-1]` as a 64-bit integer. Return -1 when `n == 0`; "
            "return 0 when `n == 1`. The difference may exceed the int32_t range. " + ARRAY_PRE),
        "silent_ref": (
            "int64_t {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return -1;\n"
            "    int32_t lo = a[0], hi = a[0];\n"
            "    for (int i = 1; i < n; i++) {\n"
            "        if (a[i] < lo) lo = a[i];\n"
            "        if (a[i] > hi) hi = a[i];\n"
            "    }\n"
            "    return (int64_t)hi - (int64_t)lo;\n"
            "}\n"),
        "battery_kind": "arr_i32", "param_map": {"a": "values", "n": "count"},
        "preconditions": ["n >= 0", "a readable for n elements; NULL only when n == 0"],
        "boundary_note": "n=0 sentinel; int64 result at INT32_MIN/INT32_MAX",
        "silent_note": "same symbol/signature: empty input returns 0 -> -1 sentinel",
    })
    # Z3 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_longest_equal_run_u8", "axis": ax, "short": "sbz", "stem": "longest_equal_run_u8",
        "fmt": "zero_arr", "ret": "int", "arg_kinds": ["u8"],
        "sig": "int {F}(const uint8_t *a, int n)",
        "prompt": (
            "Write the C99 function `int {F}(const uint8_t *a, int n)`: the length of the longest "
            "contiguous run of equal values in `a[0..n-1]`. Return 0 when `n == 0`. "
            "Preconditions: `n >= 0`; `a` points to `n` readable bytes (it may be NULL only when `n == 0`)."),
        "ref": (
            "int {F}(const uint8_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int best = 1, cur = 1;\n"
            "    for (int i = 1; i < n; i++) {\n"
            "        if (a[i] == a[i - 1]) cur++; else cur = 1;\n"
            "        if (cur > best) best = cur;\n"
            "    }\n"
            "    return best;\n"
            "}\n"),
        "base": [{"a": []}, {"a": [7]}, {"a": [1, 1, 2, 2, 2, 1]}, {"a": [1, 2, 3]},
                 {"a": [9, 9, 9]}, {"a": [0, 1, 1, 0]}],
        "coverage": [{"a": [0, 0, 0, 0, 0, 0, 0]}, {"a": [255, 0, 255, 0, 255]},
                     {"a": [5, 4, 3, 2, 1]}, {"a": [1, 2, 2, 3, 3, 3, 4]},
                     {"a": [0] * 17 + [1]}, {"a": [1] + [0] * 17},
                     {"a": [255, 255, 255, 255]}, {"a": [0, 255]},
                     {"a": list(range(40))}],
        "oracle": _o_zero_longest_equal, "silent_oracle": _o_zero_longest_nondec,
        "silent_prompt": (
            "Write the C99 function `int {F}(const uint8_t *a, int n)`: the length of the longest "
            "contiguous run in which values never decrease (`a[i+1] >= a[i]` for consecutive elements), "
            "in `a[0..n-1]`. Return 0 when `n == 0`. "
            "Preconditions: `n >= 0`; `a` points to `n` readable bytes (it may be NULL only when `n == 0`)."),
        "silent_ref": (
            "int {F}(const uint8_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int best = 1, cur = 1;\n"
            "    for (int i = 1; i < n; i++) {\n"
            "        if (a[i] >= a[i - 1]) cur++; else cur = 1;\n"
            "        if (cur > best) best = cur;\n"
            "    }\n"
            "    return best;\n"
            "}\n"),
        "battery_kind": "arr_u8", "param_map": {"a": "bytes", "n": "length"},
        "preconditions": ["n >= 0", "a readable for n bytes; NULL only when n == 0"],
        "boundary_note": "n=0 sentinel; single-element; run at array edges; byte 0/255",
        "silent_note": "same symbol/signature: longest equal run -> longest nondecreasing run",
    })
    # Z4 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_prefix_nondec_i32", "axis": ax, "short": "sbz", "stem": "prefix_nondec_i32",
        "fmt": "zero_arr", "ret": "int", "arg_kinds": ["i32"],
        "sig": "int {F}(const int32_t *a, int n)",
        "prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n)`: the length of the longest "
            "prefix `a[0..k-1]` that is nondecreasing (`a[i] >= a[i-1]` for all 1 <= i < k). Return 0 "
            "when `n == 0`; always return at least 1 when `n >= 1`. " + ARRAY_PRE),
        "ref": (
            "int {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int k = 1;\n"
            "    while (k < n && a[k] >= a[k - 1]) k++;\n"
            "    return k;\n"
            "}\n"),
        "base": [{"a": []}, {"a": [5]}, {"a": [1, 2, 3]}, {"a": [3, 2, 1]},
                 {"a": [1, 2, 2, 1]}, {"a": [5, 5, 5]}, {"a": [2, 2, 1]}],
        "coverage": [{"a": [INT32_MIN, INT32_MAX]}, {"a": [INT32_MAX, INT32_MIN]},
                     {"a": [0, -1]}, {"a": [INT32_MIN]}, {"a": [INT32_MAX]},
                     {"a": [INT32_MIN, INT32_MIN, INT32_MIN]},
                     {"a": [0, 0, 0, 1]}, {"a": [1, 1, 0, 0]}],
        "oracle": _o_zero_prefix_nondec, "silent_oracle": _o_zero_prefix_strict,
        "silent_prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n)`: the length of the longest "
            "strictly increasing prefix `a[0..k-1]` (`a[i] > a[i-1]` for all 1 <= i < k). Return 0 "
            "when `n == 0`; always return at least 1 when `n >= 1`. " + ARRAY_PRE),
        "silent_ref": (
            "int {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int k = 1;\n"
            "    while (k < n && a[k] > a[k - 1]) k++;\n"
            "    return k;\n"
            "}\n"),
        "battery_kind": "arr_i32", "param_map": {"a": "values", "n": "count"},
        "preconditions": ["n >= 0", "a readable for n elements; NULL only when n == 0"],
        "boundary_note": "n=0 sentinel; equal adjacent values; extremes in order",
        "silent_note": "same symbol/signature: nondecreasing prefix -> strictly increasing prefix",
    })
    # Z5 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_last_index_ge_i32", "axis": ax, "short": "sbz", "stem": "last_index_ge_i32",
        "fmt": "zero_arr_x", "ret": "int", "arg_kinds": ["i32"],
        "sig": "int {F}(const int32_t *a, int n, int32_t x)",
        "prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n, int32_t x)`: the largest index "
            "`i` in `[0, n)` with `a[i] >= x`, or -1 if there is none. Return -1 when `n == 0`. " + ARRAY_PRE),
        "ref": (
            "int {F}(const int32_t *a, int n, int32_t x) {\n"
            "    for (int i = n - 1; i >= 0; i--) if (a[i] >= x) return i;\n"
            "    return -1;\n"
            "}\n"),
        "base": [{"a": [], "x": 0}, {"a": [5], "x": 5}, {"a": [1, 2, 3], "x": 2},
                 {"a": [5, 4, 3], "x": 4}, {"a": [1, 2, 2], "x": 2}, {"a": [0, -1, 0], "x": 0},
                 {"a": [7], "x": 8}, {"a": [2, 2], "x": 1}],
        "coverage": [{"a": [INT32_MIN], "x": INT32_MIN}, {"a": [INT32_MAX], "x": INT32_MAX},
                     {"a": [INT32_MIN, INT32_MAX], "x": INT32_MIN},
                     {"a": [0, -1], "x": 0}, {"a": [1, 2, 3], "x": INT32_MIN},
                     {"a": [INT32_MIN, INT32_MAX], "x": INT32_MAX},
                     {"a": [5, 5, 5], "x": 5}, {"a": [1, 2, 3], "x": 0},
                     {"a": [INT32_MAX, INT32_MIN], "x": 0}],
        "oracle": _o_zero_last_ge, "silent_oracle": _o_zero_last_gt,
        "silent_prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n, int32_t x)`: the largest index "
            "`i` in `[0, n)` with `a[i] > x` (strictly greater), or -1 if there is none. Return -1 "
            "when `n == 0`. " + ARRAY_PRE),
        "silent_ref": (
            "int {F}(const int32_t *a, int n, int32_t x) {\n"
            "    for (int i = n - 1; i >= 0; i--) if (a[i] > x) return i;\n"
            "    return -1;\n"
            "}\n"),
        "battery_kind": "arr_i32_x", "param_map": {"a": "values", "n": "count", "x": "threshold"},
        "preconditions": ["n >= 0", "a readable for n elements; NULL only when n == 0",
                          "x is any int32_t"],
        "boundary_note": "n=0 sentinel; equality at threshold; x=INT32_MIN/INT32_MAX",
        "silent_note": "same symbol/signature: a[i] >= x -> a[i] > x",
    })
    # Z6 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_zero_distinct_sorted_i32", "axis": ax, "short": "sbz", "stem": "distinct_sorted_i32",
        "fmt": "zero_arr", "ret": "int", "arg_kinds": ["i32"],
        "sig": "int {F}(const int32_t *a, int n)",
        "prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n)`: count the distinct values in "
            "the nondecreasing array `a[0..n-1]`. Return 0 when `n == 0`. Preconditions: `n >= 0`; "
            "`a` points to `n` readable int32_t elements (it may be NULL only when `n == 0`); and "
            "`a[0] <= a[1] <= ... <= a[n-1]` is sorted in nondecreasing order."),
        "ref": (
            "int {F}(const int32_t *a, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int d = 1;\n"
            "    for (int i = 1; i < n; i++) if (a[i] != a[i - 1]) d++;\n"
            "    return d;\n"
            "}\n"),
        "base": [{"a": []}, {"a": [5]}, {"a": [1, 1, 2, 3, 3]}, {"a": [1, 2, 3]},
                 {"a": [7, 7, 7]}, {"a": [-1, -1, 0, 0]}],
        "coverage": [{"a": [INT32_MIN, INT32_MIN, INT32_MAX]}, {"a": [INT32_MAX]},
                     {"a": [0] * 10}, {"a": [INT32_MIN, 0, INT32_MAX]},
                     {"a": [INT32_MIN, INT32_MAX]}, {"a": [0, 0, 0, 1, 1, 2]},
                     {"a": [1, 2, 3, 4, 5, 6, 7, 8]}, {"a": [-3, -2, -2, -1]},
                     {"a": [INT32_MIN, INT32_MIN, INT32_MIN]}],
        "oracle": _o_zero_distinct, "silent_oracle": _o_zero_distinct_dup,
        "silent_prompt": (
            "Write the C99 function `int {F}(const int32_t *a, int n)`: count the distinct values "
            "that appear at least twice in the nondecreasing array `a[0..n-1]`. Return 0 when "
            "`n == 0`. Preconditions: `n >= 0`; `a` points to `n` readable int32_t elements "
            "(NULL only when `n == 0`); and `a[0] <= a[1] <= ... <= a[n-1]`."),
        "silent_ref": (
            "int {F}(const int32_t *a, int n) {\n"
            "    int d = 0;\n"
            "    for (int i = 1; i < n; i++)\n"
            "        if (a[i] == a[i - 1] && (i + 1 == n || a[i + 1] != a[i])) d++;\n"
            "    return d;\n"
            "}\n"),
        "battery_kind": "arr_i32_sorted", "param_map": {"a": "sorted_values", "n": "count"},
        "preconditions": ["n >= 0", "a readable for n elements; NULL only when n == 0",
                          "a is sorted nondecreasing"],
        "boundary_note": "n=0 sentinel; single value; all-equal run; sorted extremes",
        "silent_note": "same symbol/signature: distinct count -> count of values occurring >= 2 times",
    })
    return T


def _tpl_i32():
    """i32_extremes axis: signed 32-bit extremes and overflow boundaries."""
    T = []
    ax = "i32_extremes"

    # I1 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_abs_u32", "axis": ax, "short": "sbi", "stem": "abs_u32",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["i32"],
        "sig": "uint32_t {F}(int32_t x)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(int32_t x)`: the absolute value of `x` as a "
            "`uint32_t` (so for `INT32_MIN` the result is 2147483648). Precondition: every `int32_t` "
            "value, including `INT32_MIN` and `INT32_MAX`, is in-domain and must be handled without "
            "signed overflow."),
        "ref": (
            "uint32_t {F}(int32_t x) {\n"
            "    if (x < 0) return (uint32_t)(-(int64_t)x);\n"
            "    return (uint32_t)x;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [-1]}, {"args": [12345]},
                 {"args": [-12345]}, {"args": [INT32_MAX]}, {"args": [INT32_MIN]},
                 {"args": [INT32_MIN + 1]}],
        "coverage": [{"args": [2]}, {"args": [-2]}, {"args": [INT32_MAX - 1]},
                     {"args": [INT32_MIN + 2]}, {"args": [-1073741824]},
                     {"args": [1073741824]}, {"args": [INT32_MIN + 3]},
                     {"args": [2147483646]}, {"args": [1000000000]}],
        "oracle": _o_i32_abs, "silent_oracle": _o_i32_abs_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(int32_t x)`: the absolute value of `x` as a "
            "`uint32_t`, except that `x == INT32_MIN` must return INT32_MAX (2147483647) as a "
            "saturating result. All other int32_t values are in-domain and must be handled without "
            "signed overflow."),
        "silent_ref": (
            "uint32_t {F}(int32_t x) {\n"
            "    if (x == INT32_MIN) return (uint32_t)INT32_MAX;\n"
            "    if (x < 0) return (uint32_t)(-(int64_t)x);\n"
            "    return (uint32_t)x;\n"
            "}\n"),
        "battery_kind": "i32_1", "param_map": {"x": "value"},
        "preconditions": ["any int32_t x, including INT32_MIN and INT32_MAX"],
        "boundary_note": "INT32_MIN magnitude 2147483648; INT32_MAX; abs without signed overflow",
        "silent_note": "same symbol/signature: abs(INT32_MIN)=2147483648 -> saturates to INT32_MAX",
    })
    # I2 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_neg_sat", "axis": ax, "short": "sbi", "stem": "neg_sat",
        "fmt": "scalar", "ret": "i32", "arg_kinds": ["i32"],
        "sig": "int32_t {F}(int32_t x)",
        "prompt": (
            "Write the C99 function `int32_t {F}(int32_t x)`: return `-x` when that value fits in "
            "`int32_t`, and return `INT32_MAX` when `x == INT32_MIN`. Precondition: every `int32_t` "
            "input is in-domain and must be handled without signed overflow."),
        "ref": (
            "int32_t {F}(int32_t x) {\n"
            "    if (x == INT32_MIN) return INT32_MAX;\n"
            "    return -x;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [-1]}, {"args": [INT32_MAX]},
                 {"args": [INT32_MIN]}, {"args": [INT32_MIN + 1]}, {"args": [-5]}, {"args": [7]}],
        "coverage": [{"args": [-2]}, {"args": [2]}, {"args": [INT32_MIN + 3]},
                     {"args": [2147483646]}, {"args": [INT32_MIN + 2]}, {"args": [INT32_MAX - 1]},
                     {"args": [1000000000]}],
        "oracle": _o_i32_neg_sat, "silent_oracle": _o_i32_neg_sil,
        "silent_prompt": (
            "Write the C99 function `int32_t {F}(int32_t x)`: return `-x` when that value fits in "
            "`int32_t`; when `x == INT32_MIN` return `INT32_MIN` (the two's-complement wrap). "
            "Precondition: every `int32_t` input is in-domain and must be handled without signed "
            "overflow."),
        "silent_ref": (
            "int32_t {F}(int32_t x) {\n"
            "    if (x == INT32_MIN) return INT32_MIN;\n"
            "    return -x;\n"
            "}\n"),
        "battery_kind": "i32_1", "param_map": {"x": "value"},
        "preconditions": ["any int32_t x, including INT32_MIN and INT32_MAX"],
        "boundary_note": "INT32_MIN saturation; INT32_MIN+1; INT32_MAX negation",
        "silent_note": "same symbol/signature: INT32_MIN -> INT32_MAX saturate -> INT32_MIN wrap",
    })
    # I3 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_add_overflow", "axis": ax, "short": "sbi", "stem": "add_overflow",
        "fmt": "scalar", "ret": "int", "arg_kinds": ["i32", "i32"],
        "sig": "int {F}(int32_t a, int32_t b)",
        "prompt": (
            "Write the C99 function `int {F}(int32_t a, int32_t b)`: return 1 if the exact "
            "mathematical sum `a + b` is outside the int32_t range `[INT32_MIN, INT32_MAX]`, "
            "otherwise 0. Precondition: all int32_t pairs are in-domain; your code must not rely on "
            "signed overflow."),
        "ref": (
            "int {F}(int32_t a, int32_t b) {\n"
            "    int64_t s = (int64_t)a + (int64_t)b;\n"
            "    return (s < INT32_MIN || s > INT32_MAX) ? 1 : 0;\n"
            "}\n"),
        "base": [{"args": [0, 0]}, {"args": [1, 2]}, {"args": [INT32_MAX, 1]},
                 {"args": [INT32_MIN, -1]}, {"args": [INT32_MAX, -1]}, {"args": [INT32_MIN, 1]},
                 {"args": [INT32_MAX, 0]}, {"args": [INT32_MIN, 0]},
                 {"args": [2000000000, 2000000000]}, {"args": [-2000000000, -2000000000]}],
        "coverage": [{"args": [INT32_MAX, INT32_MAX]}, {"args": [INT32_MIN, INT32_MIN]},
                     {"args": [1, INT32_MAX]}, {"args": [-1, INT32_MIN]},
                     {"args": [123456789, 87654321]}, {"args": [-123456789, -87654321]},
                     {"args": [INT32_MIN, INT32_MAX]}, {"args": [INT32_MAX, INT32_MIN]},
                     {"args": [INT32_MIN, 2147483647]}, {"args": [1000000000, 1147483647]}],
        "oracle": _o_i32_add_ovf, "silent_oracle": _o_i32_add_ovf_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int32_t a, int32_t b)`: return 1 when the exact sum "
            "`a + b` is `<= INT32_MIN` or `>= INT32_MAX` (the limits themselves count as overflow), "
            "otherwise 0. Precondition: all int32_t pairs are in-domain; your code must not rely on "
            "signed overflow."),
        "silent_ref": (
            "int {F}(int32_t a, int32_t b) {\n"
            "    int64_t s = (int64_t)a + (int64_t)b;\n"
            "    return (s <= INT32_MIN || s >= INT32_MAX) ? 1 : 0;\n"
            "}\n"),
        "battery_kind": "i32_2", "param_map": {"a": "lhs", "b": "rhs"},
        "preconditions": ["any pair of int32_t values"],
        "boundary_note": "exact sums at INT32_MIN/INT32_MAX; overflow by one; cancellation",
        "silent_note": "same symbol/signature: overflow outside closed range -> limits themselves count",
    })
    # I4 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_floor_avg", "axis": ax, "short": "sbi", "stem": "floor_avg",
        "fmt": "scalar", "ret": "i32", "arg_kinds": ["i32", "i32"],
        "sig": "int32_t {F}(int32_t a, int32_t b)",
        "prompt": (
            "Write the C99 function `int32_t {F}(int32_t a, int32_t b)`: the floor of the exact "
            "average `(a + b) / 2` (round toward negative infinity). Precondition: every pair of "
            "int32_t values is in-domain, including `INT32_MIN` and `INT32_MAX`; the exact sum need "
            "not fit in `int32_t`."),
        "ref": (
            "int32_t {F}(int32_t a, int32_t b) {\n"
            "    int64_t s = (int64_t)a + (int64_t)b;\n"
            "    int64_t q = s / 2;\n"
            "    if ((s % 2) != 0 && s < 0) q -= 1;\n"
            "    return (int32_t)q;\n"
            "}\n"),
        "base": [{"args": [0, 0]}, {"args": [1, 3]}, {"args": [1, 2]}, {"args": [-1, -2]},
                 {"args": [-3, 0]}, {"args": [-1, 0]}, {"args": [INT32_MAX, INT32_MAX]},
                 {"args": [INT32_MIN, INT32_MIN]}, {"args": [INT32_MAX, INT32_MAX - 1]},
                 {"args": [INT32_MAX, INT32_MIN]}],
        "coverage": [{"args": [-2, -1]}, {"args": [-2, -3]}, {"args": [0, 1]},
                     {"args": [0, -1]}, {"args": [INT32_MIN, INT32_MIN + 1]},
                     {"args": [INT32_MIN, INT32_MAX]}, {"args": [INT32_MAX, 1]},
                     {"args": [-1, 2]}, {"args": [2, 3]}, {"args": [INT32_MIN, 1]}],
        "oracle": _o_i32_floor_avg, "silent_oracle": _o_i32_ceil_avg,
        "silent_prompt": (
            "Write the C99 function `int32_t {F}(int32_t a, int32_t b)`: the ceiling of the exact "
            "average `(a + b) / 2` (round toward positive infinity). Precondition: every pair of "
            "int32_t values is in-domain, including `INT32_MIN` and `INT32_MAX`; the exact sum need "
            "not fit in `int32_t`."),
        "silent_ref": (
            "int32_t {F}(int32_t a, int32_t b) {\n"
            "    int64_t s = (int64_t)a + (int64_t)b;\n"
            "    int64_t q = s / 2;\n"
            "    if ((s % 2) != 0 && s > 0) q += 1;\n"
            "    return (int32_t)q;\n"
            "}\n"),
        "battery_kind": "i32_2", "param_map": {"a": "lhs", "b": "rhs"},
        "preconditions": ["any pair of int32_t values"],
        "boundary_note": "odd sums round toward -inf; INT32_MIN+INT32_MIN; INT32_MAX+INT32_MAX",
        "silent_note": "same symbol/signature: floor average -> ceiling average",
    })
    # I5 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_ceil_div", "axis": ax, "short": "sbi", "stem": "ceil_div",
        "fmt": "scalar", "ret": "i32", "arg_kinds": ["i32", "i32"],
        "sig": "int32_t {F}(int32_t a, int32_t b)",
        "prompt": (
            "Write the C99 function `int32_t {F}(int32_t a, int32_t b)`: the mathematical ceiling "
            "of `a / b`. Precondition: `b > 0`; `a` may be any `int32_t` including `INT32_MIN`. "
            "Do not invoke signed overflow (note that `INT32_MIN / -1` is excluded by the "
            "precondition)."),
        "ref": (
            "int32_t {F}(int32_t a, int32_t b) {\n"
            "    int32_t q = a / b;\n"
            "    int32_t r = a % b;\n"
            "    if (r > 0) q += 1;\n"
            "    return q;\n"
            "}\n"),
        "base": [{"args": [7, 2]}, {"args": [-7, 2]}, {"args": [6, 2]}, {"args": [-6, 2]},
                 {"args": [0, 5]}, {"args": [1, 2]}, {"args": [-1, 2]},
                 {"args": [INT32_MIN, 3]}, {"args": [INT32_MIN, 1]}, {"args": [INT32_MAX, 1]},
                 {"args": [-1, INT32_MAX]}, {"args": [1, INT32_MAX]}, {"args": [-2147483647, 2]}],
        "coverage": [{"args": [INT32_MAX, INT32_MAX]}, {"args": [INT32_MIN, INT32_MAX]},
                     {"args": [-2, 3]}, {"args": [5, 5]}, {"args": [INT32_MAX, 2]},
                     {"args": [INT32_MIN, 2]}, {"args": [-10, 3]}, {"args": [10, 3]}],
        "oracle": _o_i32_ceil_div, "silent_oracle": _o_i32_floor_div,
        "silent_prompt": (
            "Write the C99 function `int32_t {F}(int32_t a, int32_t b)`: the mathematical floor of "
            "`a / b` (round toward negative infinity). Precondition: `b > 0`; `a` may be any "
            "`int32_t` including `INT32_MIN`."),
        "silent_ref": (
            "int32_t {F}(int32_t a, int32_t b) {\n"
            "    int32_t q = a / b;\n"
            "    int32_t r = a % b;\n"
            "    if (r < 0) q -= 1;\n"
            "    return q;\n"
            "}\n"),
        "battery_kind": "i32_2_pos_b", "param_map": {"a": "numerator", "b": "denominator"},
        "preconditions": ["b > 0", "a any int32_t including INT32_MIN"],
        "boundary_note": "negative a rounds up in C; INT32_MIN numerator; odd division",
        "silent_note": "same symbol/signature: ceiling division -> floor division (b > 0)",
    })
    # I6 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_i32_mul_overflow", "axis": ax, "short": "sbi", "stem": "mul_overflow",
        "fmt": "scalar", "ret": "int", "arg_kinds": ["i32", "i32"],
        "sig": "int {F}(int32_t a, int32_t b)",
        "prompt": (
            "Write the C99 function `int {F}(int32_t a, int32_t b)`: return 1 when the exact "
            "product `a * b` lies outside `[INT32_MIN, INT32_MAX]`, otherwise 0. Precondition: all "
            "int32_t pairs are in-domain; your code must not invoke signed overflow."),
        "ref": (
            "int {F}(int32_t a, int32_t b) {\n"
            "    int64_t p = (int64_t)a * (int64_t)b;\n"
            "    return (p < INT32_MIN || p > INT32_MAX) ? 1 : 0;\n"
            "}\n"),
        "base": [{"args": [2, 3]}, {"args": [46341, 46341]}, {"args": [-46341, 46341]},
                 {"args": [INT32_MIN, 1]}, {"args": [INT32_MIN, -1]}, {"args": [INT32_MAX, 1]},
                 {"args": [INT32_MAX, 2]}, {"args": [0, INT32_MIN]}, {"args": [65536, 65536]},
                 {"args": [INT32_MIN, 0]}, {"args": [-2, 1073741824]},
                 {"args": [2, 1073741824]}],
        "coverage": [{"args": [INT32_MIN, INT32_MIN]}, {"args": [INT32_MAX, INT32_MAX]},
                     {"args": [-1, -1]}, {"args": [46340, 46340]}, {"args": [-46340, 46340]},
                     {"args": [0, 0]}, {"args": [-1, INT32_MAX]}, {"args": [-2, -1073741824]}],
        "oracle": _o_i32_mul_ovf, "silent_oracle": _o_i32_mul_ovf_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int32_t a, int32_t b)`: return 1 when the absolute "
            "value `|a * b|` exceeds `INT32_MAX` (i.e. the product `INT32_MIN` also counts as an "
            "overflow), otherwise 0. Precondition: all int32_t pairs are in-domain; your code must "
            "not invoke signed overflow."),
        "silent_ref": (
            "int {F}(int32_t a, int32_t b) {\n"
            "    int64_t p = (int64_t)a * (int64_t)b;\n"
            "    if (p < 0) p = -p;\n"
            "    return (p > INT32_MAX) ? 1 : 0;\n"
            "}\n"),
        "battery_kind": "i32_2", "param_map": {"a": "lhs", "b": "rhs"},
        "preconditions": ["any pair of int32_t values"],
        "boundary_note": "products just outside int32; INT32_MIN*-1; INT32_MIN*1 (exact boundary)",
        "silent_note": "same symbol/signature: signed-range overflow -> |product| > INT32_MAX",
    })
    return T


def _tpl_width():
    """u8_width axis: the 255<->256 unsigned 8-bit width boundary."""
    T = []
    ax = "u8_width"
    U8 = "Preconditions: `0 <= a <= 255` and `0 <= b <= 255`."

    # W1 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_fits_u8", "axis": ax, "short": "sbw", "stem": "fits_u8",
        "fmt": "scalar", "ret": "int", "arg_kinds": ["u32"],
        "sig": "int {F}(uint32_t n)",
        "prompt": (
            "Write the C99 function `int {F}(uint32_t n)`: return 1 if the exact value `n` fits in "
            "an unsigned 8-bit integer (`0 <= n <= 255`), otherwise 0. Precondition: any `uint32_t` "
            "value of `n` is in-domain."),
        "ref": "int {F}(uint32_t n) {\n    return n <= 255u ? 1 : 0;\n}\n",
        "base": [{"args": [0]}, {"args": [1]}, {"args": [254]}, {"args": [255]},
                 {"args": [256]}, {"args": [257]}, {"args": [1000]}, {"args": [UINT32_MAX]}],
        "coverage": [{"args": [2]}, {"args": [127]}, {"args": [128]}, {"args": [511]},
                     {"args": [512]}, {"args": [65535]}, {"args": [65536]},
                     {"args": [2147483647]}, {"args": [2147483648]}, {"args": [4294967294]}],
        "oracle": _o_w_fits, "silent_oracle": _o_w_fits_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(uint32_t n)`: return 1 if `n < 255` (strictly less "
            "than 255), otherwise 0. Precondition: any `uint32_t` value of `n` is in-domain."),
        "silent_ref": "int {F}(uint32_t n) {\n    return n < 255u ? 1 : 0;\n}\n",
        "battery_kind": "u32_1", "param_map": {"n": "value"},
        "preconditions": ["any uint32_t n"],
        "boundary_note": "inclusive 255 vs 256; 0; UINT32_MAX",
        "silent_note": "same symbol/signature: n <= 255 -> n < 255",
    })
    # W2 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_sat_add_u8", "axis": ax, "short": "sbw", "stem": "sat_add_u8",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32", "u32"],
        "sig": "uint32_t {F}(uint32_t a, uint32_t b)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t a, uint32_t b)`: the saturating 8-bit "
            "sum `min(255, a + b)`. " + U8),
        "ref": (
            "uint32_t {F}(uint32_t a, uint32_t b) {\n"
            "    uint32_t s = a + b;\n"
            "    return s > 255u ? 255u : s;\n"
            "}\n"),
        "base": [{"args": [0, 0]}, {"args": [1, 2]}, {"args": [100, 200]}, {"args": [255, 0]},
                 {"args": [255, 1]}, {"args": [255, 255]}, {"args": [200, 55]},
                 {"args": [200, 56]}, {"args": [0, 255]}],
        "coverage": [{"args": [127, 127]}, {"args": [127, 128]}, {"args": [128, 128]},
                     {"args": [1, 255]}, {"args": [254, 1]}, {"args": [254, 2]},
                     {"args": [128, 127]}, {"args": [64, 191]}, {"args": [64, 192]},
                     {"args": [0, 1]}],
        "oracle": _o_w_sat, "silent_oracle": _o_w_wrap,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t a, uint32_t b)`: the wrapping 8-bit "
            "sum `(a + b) modulo 256`. " + U8),
        "silent_ref": "uint32_t {F}(uint32_t a, uint32_t b) {\n    return (a + b) & 255u;\n}\n",
        "battery_kind": "u8_2", "param_map": {"a": "left", "b": "right"},
        "preconditions": ["0 <= a <= 255", "0 <= b <= 255"],
        "boundary_note": "sums 255/256; pairs straddling saturation; 255+255",
        "silent_note": "same symbol/signature: saturate at 255 -> wrap modulo 256",
    })
    # W3 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_wrap_add_u8", "axis": ax, "short": "sbw", "stem": "wrap_add_u8",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32", "u32"],
        "sig": "uint32_t {F}(uint32_t a, uint32_t b)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t a, uint32_t b)`: the wrapping 8-bit sum "
            "`(a + b) modulo 256`. " + U8),
        "ref": "uint32_t {F}(uint32_t a, uint32_t b) {\n    return (a + b) & 255u;\n}\n",
        "base": [{"args": [0, 0]}, {"args": [1, 2]}, {"args": [100, 200]}, {"args": [255, 0]},
                 {"args": [255, 1]}, {"args": [255, 255]}, {"args": [200, 55]},
                 {"args": [200, 56]}, {"args": [0, 255]}],
        "coverage": [{"args": [127, 127]}, {"args": [127, 128]}, {"args": [128, 128]},
                     {"args": [1, 255]}, {"args": [254, 1]}, {"args": [254, 2]},
                     {"args": [128, 127]}, {"args": [64, 191]}, {"args": [64, 192]}],
        "oracle": _o_w_wrap, "silent_oracle": _o_w_sat,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t a, uint32_t b)`: the saturating 8-bit "
            "sum `min(255, a + b)`. " + U8),
        "silent_ref": (
            "uint32_t {F}(uint32_t a, uint32_t b) {\n"
            "    uint32_t s = a + b;\n"
            "    return s > 255u ? 255u : s;\n"
            "}\n"),
        "battery_kind": "u8_2", "param_map": {"a": "left", "b": "right"},
        "preconditions": ["0 <= a <= 255", "0 <= b <= 255"],
        "boundary_note": "wraps at 256; 255+1 -> 0; 255+255 -> 254",
        "silent_note": "same symbol/signature: modulo-256 wrap -> saturate at 255",
    })
    # W4 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_bits_u32", "axis": ax, "short": "sbw", "stem": "bits_u32",
        "fmt": "scalar", "ret": "int", "arg_kinds": ["u32"],
        "sig": "int {F}(uint32_t x)",
        "prompt": (
            "Write the C99 function `int {F}(uint32_t x)`: the smallest `k >= 0` such that "
            "`x < 2^k`; equivalently the number of bits needed to represent `x` (with `x == 0` "
            "giving 0). Precondition: any `uint32_t` value of `x` is in-domain."),
        "ref": (
            "int {F}(uint32_t x) {\n"
            "    int k = 0;\n"
            "    while (x) { k++; x >>= 1; }\n"
            "    return k;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [2]}, {"args": [3]}, {"args": [4]},
                 {"args": [127]}, {"args": [128]}, {"args": [255]}, {"args": [256]},
                 {"args": [65535]}, {"args": [65536]}, {"args": [0x7FFFFFFF]},
                 {"args": [0x80000000]}, {"args": [UINT32_MAX]}],
        "coverage": [{"args": [5]}, {"args": [7]}, {"args": [8]}, {"args": [15]},
                     {"args": [16]}, {"args": [16383]}, {"args": [16384]},
                     {"args": [33]}, {"args": [64]}, {"args": [65]}, {"args": [0x40000000]},
                     {"args": [0x40000001]}, {"args": [3141592653]}],
        "oracle": _o_w_bits, "silent_oracle": _o_w_bits_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(uint32_t x)`: the smallest `k >= 1` such that "
            "`x < 2^k` (all values, including 0, need at least one bit). Precondition: any "
            "`uint32_t` value of `x` is in-domain."),
        "silent_ref": (
            "int {F}(uint32_t x) {\n"
            "    int k = 1;\n"
            "    while (x >>= 1) k++;\n"
            "    return k;\n"
            "}\n"),
        "battery_kind": "u32_1", "param_map": {"x": "value"},
        "preconditions": ["any uint32_t x"],
        "boundary_note": "0->0 bits; 255->8, 256->9; power-of-two transitions",
        "silent_note": "same symbol/signature: 0 needs 0 bits -> 0 needs 1 bit",
    })
    # W5 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_rle_chunks_u32", "axis": ax, "short": "sbw", "stem": "rle_chunks_u32",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32"],
        "sig": "uint32_t {F}(uint32_t n)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t n)`: an `n`-byte run is split into "
            "consecutive chunks of at most 255 bytes (only the last chunk may be shorter). Return "
            "the number of chunks; return 0 when `n == 0`. Precondition: any `uint32_t` value of "
            "`n` is in-domain, including `UINT32_MAX`."),
        "ref": (
            "uint32_t {F}(uint32_t n) {\n"
            "    if (n == 0u) return 0u;\n"
            "    return n / 255u + (n % 255u != 0u ? 1u : 0u);\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [254]}, {"args": [255]},
                 {"args": [256]}, {"args": [510]}, {"args": [511]}, {"args": [1000]}],
        "coverage": [{"args": [UINT32_MAX]}, {"args": [4294967294]}, {"args": [65535]},
                     {"args": [65536]}, {"args": [500]}, {"args": [509]}, {"args": [512]},
                     {"args": [765]}, {"args": [65025]}, {"args": [16843009]}],
        "oracle": _o_w_chunks, "silent_oracle": _o_w_chunks_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t n)`: an `n`-byte run is split into "
            "consecutive chunks of at most 256 bytes (only the last chunk may be shorter). Return "
            "the number of chunks; return 0 when `n == 0`. Precondition: any `uint32_t` value of "
            "`n` is in-domain, including `UINT32_MAX`."),
        "silent_ref": (
            "uint32_t {F}(uint32_t n) {\n"
            "    if (n == 0u) return 0u;\n"
            "    return n / 256u + (n % 256u != 0u ? 1u : 0u);\n"
            "}\n"),
        "battery_kind": "u32_1", "param_map": {"n": "byte_len"},
        "preconditions": ["any uint32_t n, including UINT32_MAX"],
        "boundary_note": "255-byte chunks: 255->1, 256->2; UINT32_MAX overflow trap",
        "silent_note": "same symbol/signature: chunk limit 255 -> 256",
    })
    # W6 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_width_rle_last_chunk_u32", "axis": ax, "short": "sbw", "stem": "rle_last_chunk_u32",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32"],
        "sig": "uint32_t {F}(uint32_t n)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t n)`: an `n`-byte run is split into "
            "consecutive chunks of at most 255 bytes (only the last possibly shorter). Return the "
            "length of the last chunk, or 0 when `n == 0`. Precondition: any `uint32_t` value of "
            "`n` is in-domain."),
        "ref": (
            "uint32_t {F}(uint32_t n) {\n"
            "    if (n == 0u) return 0u;\n"
            "    return (n - 1u) % 255u + 1u;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [254]}, {"args": [255]},
                 {"args": [256]}, {"args": [510]}, {"args": [511]}, {"args": [1000]}],
        "coverage": [{"args": [UINT32_MAX]}, {"args": [4294967294]}, {"args": [65535]},
                     {"args": [65536]}, {"args": [509]}, {"args": [512]}, {"args": [765]},
                     {"args": [65025]}, {"args": [16843009]}],
        "oracle": _o_w_last, "silent_oracle": _o_w_last_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t n)`: an `n`-byte run is split into "
            "consecutive chunks of at most 256 bytes (only the last possibly shorter). Return the "
            "length of the last chunk, or 0 when `n == 0`. Precondition: any `uint32_t` value of "
            "`n` is in-domain."),
        "silent_ref": (
            "uint32_t {F}(uint32_t n) {\n"
            "    if (n == 0u) return 0u;\n"
            "    return (n - 1u) % 256u + 1u;\n"
            "}\n"),
        "battery_kind": "u32_1", "param_map": {"n": "byte_len"},
        "preconditions": ["any uint32_t n, including UINT32_MAX"],
        "boundary_note": "255->255, 256->1, 510->255, 511->1 with 255-byte chunks",
        "silent_note": "same symbol/signature: chunk limit 255 -> 256",
    })
    return T


GRAPH_PRE = (
    "Graph convention: `n` vertices are numbered `0..n-1`; `edges` is an array of `m` directed "
    "endpoint pairs flattened as `edges[2*i], edges[2*i+1]` for `i = 0..m-1` (2*m int32_t values). "
    "Preconditions: `n >= 0`, `m >= 0`, every endpoint is in `[0, n-1]`; `edges` may be NULL only "
    "when `m == 0`."
)


def _tpl_graph():
    """graph_degenerate axis: n==0 / m==0 / self-loop / duplicate-edge boundaries."""
    T = []
    ax = "graph_degenerate"

    # G1 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_self_loops_count", "axis": ax, "short": "sbg", "stem": "self_loops_count",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: return the "
            "number of edge pairs `i` with `edges[2*i] == edges[2*i+1]` (self-loops). " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int c = 0;\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) if (edges[2*i] == edges[2*i+1]) c++;\n"
            "    return c;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 1, "edges": [[0, 0]]},
                 {"n": 3, "edges": [[0, 1], [1, 2], [2, 0]]},
                 {"n": 2, "edges": [[0, 1], [1, 0], [0, 0]]},
                 {"n": 4, "edges": [[1, 1], [2, 2]]},
                 {"n": 3, "edges": [[0, 0], [0, 0], [0, 1]]}],
        "coverage": [{"n": 1, "edges": [[0, 0], [0, 0], [0, 0]]},
                     {"n": 3, "edges": [[0, 0], [1, 1], [2, 2]]},
                     {"n": 2, "edges": [[0, 1], [1, 0]]},
                     {"n": 4, "edges": [[3, 3], [3, 3], [1, 1]]},
                     {"n": 5, "edges": [[4, 4], [0, 4], [4, 4], [1, 2]]},
                     {"n": 2, "edges": [[0, 0]]}],
        "oracle": _o_g_loops, "silent_oracle": _o_g_loops_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: every edge pair "
            "with `edges[2*i] == edges[2*i+1]` is a self-loop and contributes 2 to the returned "
            "count (count each self-loop twice; non-loop edges contribute 0). " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int c = 0;\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) if (edges[2*i] == edges[2*i+1]) c += 2;\n"
            "    return c;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "n=0/m=0; single self-loop; all self-loops; loop with duplicate",
        "silent_note": "same symbol/signature: each self-loop counts 1 -> counts 2",
    })
    # G2 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_isolated_vertices", "axis": ax, "short": "sbg", "stem": "isolated_vertices",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: count the "
            "vertices with degree 0 in the undirected multigraph whose edges are the pairs "
            "(self-loops allowed; a self-loop is incident to its vertex). " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int iso = 0;\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int hit = 0;\n"
            "        for (int i = 0; i < m; i++)\n"
            "            if (edges[2*i] == v || edges[2*i+1] == v) { hit = 1; break; }\n"
            "        if (!hit) iso++;\n"
            "    }\n"
            "    return iso;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 1, "edges": []}, {"n": 3, "edges": [[0, 1]]},
                 {"n": 2, "edges": [[0, 1], [1, 0]]}, {"n": 3, "edges": []},
                 {"n": 4, "edges": [[0, 0]]}, {"n": 3, "edges": [[0, 1], [1, 2]]}],
        "coverage": [{"n": 1, "edges": [[0, 0]]}, {"n": 4, "edges": [[0, 0], [1, 1]]},
                     {"n": 5, "edges": [[0, 4]]}, {"n": 2, "edges": [[0, 0], [0, 1]]},
                     {"n": 6, "edges": [[0, 1], [2, 3], [4, 5]]},
                     {"n": 3, "edges": [[0, 0], [0, 1], [1, 1]]}],
        "oracle": _o_g_isolated, "silent_oracle": _o_g_isolated_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: count the "
            "vertices with no incident non-self edge; a vertex whose only incident edges are "
            "self-loops counts as isolated. " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int iso = 0;\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int hit = 0;\n"
            "        for (int i = 0; i < m; i++) {\n"
            "            if (edges[2*i] == edges[2*i+1]) continue;\n"
            "            if (edges[2*i] == v || edges[2*i+1] == v) { hit = 1; break; }\n"
            "        }\n"
            "        if (!hit) iso++;\n"
            "    }\n"
            "    return iso;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "n=0; m=0 (all isolated); self-loop incident; disconnected",
        "silent_note": "same symbol/signature: self-loop makes vertex non-isolated -> ignored for isolation",
    })
    # G3 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_max_degree", "axis": ax, "short": "sbg", "stem": "max_degree",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: the maximum "
            "undirected vertex degree; each non-self edge contributes 1 to each endpoint, each "
            "self-loop contributes 2 to its vertex, duplicate edges add separately. Return 0 when "
            "`n == 0`. " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int best = 0;\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int d = 0;\n"
            "        for (int i = 0; i < m; i++) {\n"
            "            int x = edges[2*i], y = edges[2*i+1];\n"
            "            if (x == v && y == v) d += 2;\n"
            "            else if (x == v || y == v) d += 1;\n"
            "        }\n"
            "        if (d > best) best = d;\n"
            "    }\n"
            "    return best;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 2, "edges": []}, {"n": 2, "edges": [[0, 1]]},
                 {"n": 3, "edges": [[0, 1], [1, 2]]},
                 {"n": 3, "edges": [[0, 1], [1, 2], [2, 0]]},
                 {"n": 1, "edges": [[0, 0]]}, {"n": 3, "edges": [[0, 0], [0, 1]]}],
        "coverage": [{"n": 2, "edges": [[0, 1], [1, 0], [0, 1]]},
                     {"n": 4, "edges": [[0, 0], [0, 0]]},
                     {"n": 3, "edges": [[2, 2]]},
                     {"n": 5, "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]},
                     {"n": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]},
                     {"n": 1, "edges": []}],
        "oracle": _o_g_maxdeg, "silent_oracle": _o_g_maxdeg_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: the maximum "
            "undirected vertex degree; each edge (including a self-loop) contributes 1 to each of "
            "its endpoints, so a self-loop contributes 1 to its vertex; duplicate edges add "
            "separately. Return 0 when `n == 0`. " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int best = 0;\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int d = 0;\n"
            "        for (int i = 0; i < m; i++) {\n"
            "            int x = edges[2*i], y = edges[2*i+1];\n"
            "            if (x == y) { if (x == v) d += 1; }\n"
            "            else { if (x == v) d += 1; if (y == v) d += 1; }\n"
            "        }\n"
            "        if (d > best) best = d;\n"
            "    }\n"
            "    return best;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "n=0; self-loop weight 2 vs non-loop degree; parallel edges",
        "silent_note": "same symbol/signature: self-loop degree contribution 2 -> 1",
    })
    # G4 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_has_self_loop", "axis": ax, "short": "sbg", "stem": "has_self_loop",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: return 1 if at "
            "least one edge pair has `edges[2*i] == edges[2*i+1]`, otherwise 0. " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) if (edges[2*i] == edges[2*i+1]) return 1;\n"
            "    return 0;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 2, "edges": []},
                 {"n": 3, "edges": [[0, 1], [1, 2]]}, {"n": 1, "edges": [[0, 0]]},
                 {"n": 3, "edges": [[0, 1], [1, 1]]},
                 {"n": 2, "edges": [[0, 0], [0, 0], [1, 1]]}],
        "coverage": [{"n": 3, "edges": [[0, 0], [1, 1], [2, 2]]},
                     {"n": 2, "edges": [[0, 1], [1, 0]]},
                     {"n": 1, "edges": []},
                     {"n": 4, "edges": [[0, 1], [1, 2], [2, 3], [3, 3]]},
                     {"n": 2, "edges": [[1, 0], [0, 1], [1, 1]]},
                     {"n": 2, "edges": [[0, 0]]}],
        "oracle": _o_g_has_loop, "silent_oracle": _o_g_loops,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: return the "
            "number of edge pairs with `edges[2*i] == edges[2*i+1]` (the self-loop count, not a "
            "0/1 flag). " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int c = 0;\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) if (edges[2*i] == edges[2*i+1]) c++;\n"
            "    return c;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "n=0/m=0; one self-loop; multiple self-loops (count matters for silent)",
        "silent_note": "same symbol/signature: 0/1 flag -> number of self-loops",
    })
    # G5 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_duplicate_edge_count", "axis": ax, "short": "sbg", "stem": "duplicate_edge_count",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: treat every "
            "edge pair as an unordered edge (canonicalize `{u, v}` with min, max). Return the "
            "number of extra occurrences beyond the first for each unordered pair; a pair appearing "
            "3 times contributes 2. " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int extra = 0;\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) {\n"
            "        int a = edges[2*i], b = edges[2*i+1];\n"
            "        if (a > b) { int t = a; a = b; b = t; }\n"
            "        for (int j = 0; j < i; j++) {\n"
            "            int c = edges[2*j], d = edges[2*j+1];\n"
            "            if (c > d) { int t = c; c = d; d = t; }\n"
            "            if (a == c && b == d) { extra++; break; }\n"
            "        }\n"
            "    }\n"
            "    return extra;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 2, "edges": []},
                 {"n": 2, "edges": [[0, 1], [1, 0]]},
                 {"n": 2, "edges": [[0, 1], [1, 0], [0, 1]]},
                 {"n": 3, "edges": [[0, 1], [1, 2]]},
                 {"n": 1, "edges": [[0, 0], [0, 0]]},
                 {"n": 3, "edges": [[0, 1], [0, 2], [2, 0]]}],
        "coverage": [{"n": 2, "edges": [[0, 1], [1, 0], [0, 1], [1, 0]]},
                     {"n": 3, "edges": [[0, 0], [0, 0], [0, 0]]},
                     {"n": 4, "edges": [[0, 1], [1, 0], [2, 3], [3, 2]]},
                     {"n": 3, "edges": [[0, 1], [1, 2], [2, 0], [0, 1]]},
                     {"n": 1, "edges": [[0, 0]]},
                     {"n": 2, "edges": [[0, 1]]}],
        "oracle": _o_g_dup_extra, "silent_oracle": _o_g_dup_pairs,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: treat every "
            "edge pair as an unordered edge (canonicalize `{u, v}` with min, max). Return the "
            "number of distinct unordered pairs that occur at least twice (each such pair counts "
            "once, no matter how many extra copies it has). " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    int dpairs = 0;\n"
            "    (void)n;\n"
            "    for (int i = 0; i < m; i++) {\n"
            "        int a = edges[2*i], b = edges[2*i+1];\n"
            "        if (a > b) { int t = a; a = b; b = t; }\n"
            "        int before = 0;\n"
            "        for (int j = 0; j < i; j++) {\n"
            "            int c = edges[2*j], d = edges[2*j+1];\n"
            "            if (c > d) { int t = c; c = d; d = t; }\n"
            "            if (a == c && b == d) { before = 1; break; }\n"
            "        }\n"
            "        if (before) continue;\n"
            "        for (int j = i + 1; j < m; j++) {\n"
            "            int c = edges[2*j], d = edges[2*j+1];\n"
            "            if (c > d) { int t = c; c = d; d = t; }\n"
            "            if (a == c && b == d) { dpairs++; break; }\n"
            "        }\n"
            "    }\n"
            "    return dpairs;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "m=0; reversed duplicate (1,0) vs (0,1); triple occurrence; self-loop duplicate",
        "silent_note": "same symbol/signature: extra copies count -> count of duplicated unordered pairs",
    })
    # G6 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_graph_is_matching", "axis": ax, "short": "sbg", "stem": "is_matching",
        "fmt": "graph", "ret": "int", "arg_kinds": ["int", "i32p", "int"],
        "sig": "int {F}(int n, const int32_t *edges, int m)",
        "prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: return 1 if "
            "the undirected multigraph is a matching, i.e. every vertex has degree at most 1; else "
            "0. A self-loop gives its vertex degree 2, so any self-loop makes it not a matching; "
            "duplicate edges also violate it. Return 1 when `m == 0`. " + GRAPH_PRE),
        "ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int d = 0;\n"
            "        for (int i = 0; i < m; i++) {\n"
            "            int x = edges[2*i], y = edges[2*i+1];\n"
            "            if (x == v && y == v) d += 2;\n"
            "            else if (x == v || y == v) d += 1;\n"
            "        }\n"
            "        if (d > 1) return 0;\n"
            "    }\n"
            "    return 1;\n"
            "}\n"),
        "base": [{"n": 0, "edges": []}, {"n": 2, "edges": []}, {"n": 2, "edges": [[0, 1]]},
                 {"n": 2, "edges": [[0, 1], [0, 1]]}, {"n": 1, "edges": [[0, 0]]},
                 {"n": 3, "edges": [[0, 1]]}, {"n": 3, "edges": [[0, 1], [1, 2]]},
                 {"n": 4, "edges": [[0, 1], [2, 3]]}],
        "coverage": [{"n": 4, "edges": [[0, 1], [1, 0], [2, 3]]},
                     {"n": 3, "edges": [[0, 0], [1, 2]]},
                     {"n": 5, "edges": [[0, 1], [2, 3], [3, 4]]},
                     {"n": 1, "edges": []},
                     {"n": 3, "edges": [[0, 1], [0, 2]]},
                     {"n": 6, "edges": [[0, 1], [2, 3], [4, 5]]}],
        "oracle": _o_g_matching, "silent_oracle": _o_g_matching_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(int n, const int32_t *edges, int m)`: return 1 if "
            "every vertex is incident to at most one non-self edge; self-loops are ignored and do "
            "not violate the condition. Return 1 when `m == 0`. " + GRAPH_PRE),
        "silent_ref": (
            "int {F}(int n, const int32_t *edges, int m) {\n"
            "    for (int v = 0; v < n; v++) {\n"
            "        int d = 0;\n"
            "        for (int i = 0; i < m; i++) {\n"
            "            int x = edges[2*i], y = edges[2*i+1];\n"
            "            if (x == y) continue;\n"
            "            if (x == v || y == v) d += 1;\n"
            "        }\n"
            "        if (d > 1) return 0;\n"
            "    }\n"
            "    return 1;\n"
            "}\n"),
        "battery_kind": "graph", "param_map": {"n": "vertex_count", "edges": "edge_pairs", "m": "edge_count"},
        "preconditions": ["n >= 0", "m >= 0", "all endpoints in [0, n-1]", "edges NULL only when m == 0"],
        "boundary_note": "n=0/m=0; self-loop degree 2; duplicate edge; parallel reversed edge",
        "silent_note": "same symbol/signature: self-loop disqualifies -> self-loops ignored",
    })
    return T


def _leb_enc(v: int):
    out = []
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return out


def _tpl_varint():
    """varint_leb128 axis: 127<->128 payload transitions and 5-byte uint32 limits."""
    T = []
    ax = "varint_leb128"
    VBIT = ("Unsigned LEB128 uses 7 payload bits per byte, little-endian; bit 7 (0x80) is the "
            "continuation flag and is set on every byte except the last.")

    # V1 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_size_u32", "axis": ax, "short": "sbv", "stem": "varint_size_u32",
        "fmt": "scalar", "ret": "int", "arg_kinds": ["u32"],
        "sig": "int {F}(uint32_t v)",
        "prompt": (
            "Write the C99 function `int {F}(uint32_t v)`: the number of bytes in the unsigned "
            "LEB128 encoding of `v` (1 to 5). " + VBIT + " Precondition: any `uint32_t` value of "
            "`v` is in-domain, including 0 and `UINT32_MAX`."),
        "ref": (
            "int {F}(uint32_t v) {\n"
            "    int n = 1;\n"
            "    while (v >= 128u) { v >>= 7; n++; }\n"
            "    return n;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [127]}, {"args": [128]}, {"args": [129]},
                 {"args": [16383]}, {"args": [16384]}, {"args": [2097151]}, {"args": [2097152]},
                 {"args": [268435455]}, {"args": [268435456]}, {"args": [UINT32_MAX]}],
        "coverage": [{"args": [2]}, {"args": [126]}, {"args": [16382]}, {"args": [2100000]},
                     {"args": [268435454]}, {"args": [268435457]}, {"args": [1000000000]},
                     {"args": [4294967294]}, {"args": [0x7FFFFFFF]}, {"args": [0x80000000]}],
        "oracle": _o_v_size, "silent_oracle": _o_v_size_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(uint32_t v)`: the number of bytes in the unsigned "
            "LEB128 encoding of `v` plus one trailing zero terminator byte (so the result is 2 to "
            "6). " + VBIT + " Precondition: any `uint32_t` value of `v` is in-domain."),
        "silent_ref": (
            "int {F}(uint32_t v) {\n"
            "    int n = 1;\n"
            "    while (v >= 128u) { v >>= 7; n++; }\n"
            "    return n + 1;\n"
            "}\n"),
        "battery_kind": "varint_1", "param_map": {"v": "value"},
        "preconditions": ["any uint32_t v, including 0 and UINT32_MAX"],
        "boundary_note": "127->1, 128->2; 16383->2, 16384->3; ...; UINT32_MAX->5",
        "silent_note": "same symbol/signature: byte count -> byte count + 1 terminator byte",
    })
    # V2 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_first_byte_u32", "axis": ax, "short": "sbv", "stem": "varint_first_byte_u32",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32"],
        "sig": "uint32_t {F}(uint32_t v)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t v)`: the FIRST byte of the unsigned "
            "LEB128 encoding of `v` (low 7 payload bits, plus bit 7 set iff more bytes follow). "
            + VBIT + " Precondition: any `uint32_t` value of `v` is in-domain."),
        "ref": (
            "uint32_t {F}(uint32_t v) {\n"
            "    return (v & 0x7Fu) | (v >= 128u ? 0x80u : 0u);\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [127]}, {"args": [128]}, {"args": [129]},
                 {"args": [255]}, {"args": [16383]}, {"args": [16384]}, {"args": [UINT32_MAX]}],
        "coverage": [{"args": [2]}, {"args": [63]}, {"args": [64]}, {"args": [126]},
                     {"args": [130]}, {"args": [16382]}, {"args": [268435456]},
                     {"args": [4294967294]}],
        "oracle": _o_v_first, "silent_oracle": _o_v_first_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t v)`: return the first byte of the "
            "unsigned LEB128 encoding of `v` with bit 7 ALWAYS set (0x80), even when the encoding "
            "would be a single byte. " + VBIT + " Precondition: any `uint32_t` value of `v` is "
            "in-domain."),
        "silent_ref": (
            "uint32_t {F}(uint32_t v) {\n"
            "    return (v & 0x7Fu) | 0x80u;\n"
            "}\n"),
        "battery_kind": "varint_1", "param_map": {"v": "value"},
        "preconditions": ["any uint32_t v"],
        "boundary_note": "127 (no continuation bit) vs 128 (0x80 set); payload low 7 bits",
        "silent_note": "same symbol/signature: continuation bit only when more bytes -> always set",
    })
    # V3 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_last_payload_u32", "axis": ax, "short": "sbv", "stem": "varint_last_payload_u32",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["u32"],
        "sig": "uint32_t {F}(uint32_t v)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t v)`: the payload (the low 7 bits) of "
            "the LAST byte of the unsigned LEB128 encoding of `v`. " + VBIT + " Precondition: any "
            "`uint32_t` value of `v` is in-domain; the result is in 0..127 (at most 15 when the "
            "encoding has five bytes)."),
        "ref": (
            "uint32_t {F}(uint32_t v) {\n"
            "    while (v >= 128u) v >>= 7;\n"
            "    return v & 0x7Fu;\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [127]}, {"args": [128]}, {"args": [129]},
                 {"args": [16383]}, {"args": [16384]}, {"args": [2097151]}, {"args": [2097152]},
                 {"args": [268435455]}, {"args": [268435456]}, {"args": [UINT32_MAX]}],
        "coverage": [{"args": [1]}, {"args": [126]}, {"args": [255]}, {"args": [256]},
                     {"args": [16382]}, {"args": [16385]}, {"args": [268435454]},
                     {"args": [268435457]}, {"args": [0x7FFFFFFF]}, {"args": [0x80000000]}],
        "oracle": _o_v_last, "silent_oracle": _o_v_last_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(uint32_t v)`: the payload (the low 7 bits) of "
            "the FIRST byte of the unsigned LEB128 encoding of `v` (i.e. `v & 0x7F`). " + VBIT +
            " Precondition: any `uint32_t` value of `v` is in-domain."),
        "silent_ref": "uint32_t {F}(uint32_t v) {\n    return v & 0x7Fu;\n}\n",
        "battery_kind": "varint_1", "param_map": {"v": "value"},
        "preconditions": ["any uint32_t v"],
        "boundary_note": "last 7-bit group changes at 127/128, 16383/16384, ...; top group 15",
        "silent_note": "same symbol/signature: last byte payload -> first byte payload",
    })
    # V4 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_decode_u32", "axis": ax, "short": "sbv", "stem": "varint_decode_u32",
        "fmt": "decode", "ret": "int", "arg_kinds": ["u8p", "int", "u32p"],
        "sig": "int {F}(const uint8_t *buf, int len, uint32_t *out)",
        "prompt": (
            "Write the C99 function `int {F}(const uint8_t *buf, int len, uint32_t *out)`. "
            "Decode the unsigned LEB128 value starting at `buf[0]`: 7 payload bits per byte, "
            "little-endian, bit 7 = continuation. On success store the value in `*out` and return "
            "the number of bytes consumed (1..5). Return 0 for malformed input: ran out of bytes "
            "while continuation was set, a fifth byte has payload > 15, or continuation remains "
            "after five bytes. Non-canonical encodings such as 0x80 0x00 are valid and must be "
            "accepted; bytes after the terminating byte are ignored. Preconditions: `len >= 0`; "
            "`buf` is readable for `len` bytes and may be NULL only when `len == 0`; `out` is "
            "non-NULL."),
        "ref": (
            "int {F}(const uint8_t *buf, int len, uint32_t *out) {\n"
            "    uint32_t value = 0;\n"
            "    for (int i = 0; i < 5; i++) {\n"
            "        if (i >= len) return 0;\n"
            "        uint8_t b = buf[i];\n"
            "        if (i == 4 && (b & 0x7Fu) > 15u) return 0;\n"
            "        value |= (uint32_t)(b & 0x7Fu) << (7 * i);\n"
            "        if ((b & 0x80u) == 0u) { *out = value; return i + 1; }\n"
            "    }\n"
            "    return 0;\n"
            "}\n"),
        "base": [
            {"buf": _leb_enc(0)},
            {"buf": _leb_enc(127)},
            {"buf": _leb_enc(128)},
            {"buf": _leb_enc(16383)},
            {"buf": _leb_enc(16384)},
            {"buf": _leb_enc(UINT32_MAX)},
            {"buf": [0x80, 0x00]},
            {"buf": [0x05, 0xAA]},
            {"buf": [0x80]},
            {"buf": []},
            {"buf": [0xFF, 0xFF, 0xFF, 0xFF, 0x10]},
            {"buf": [0xFF, 0xFF, 0xFF, 0xFF, 0x80, 0x00]},
            {"buf": [0xFF, 0xFF, 0xFF, 0xFF]},
            {"buf": [0x80, 0x80]},
        ],
        "coverage": [
            {"buf": _leb_enc(1)},
            {"buf": _leb_enc(255)},
            {"buf": _leb_enc(2097151)},
            {"buf": _leb_enc(2097152)},
            {"buf": _leb_enc(268435455)},
            {"buf": _leb_enc(268435456)},
            {"buf": _leb_enc(0x80000000)},
            {"buf": [0x80, 0x80, 0x00]},
            {"buf": [0x80, 0x01], "len": 1},
            {"buf": [0x80, 0x01], "len": 2},
            {"buf": [0xFF, 0xFF, 0xFF, 0xFF, 0x0F], "len": 4},
            {"buf": [0x80, 0x80, 0x80, 0x80, 0x00]},
            {"buf": [0x81, 0x80, 0x80, 0x80, 0x00]},
            {"buf": [0x00, 0x00, 0x00]},
        ],
        "oracle": _o_v_decode, "silent_oracle": _o_v_decode_sil,
        "silent_prompt": (
            "Write the C99 function `int {F}(const uint8_t *buf, int len, uint32_t *out)`. "
            "Decode the unsigned LEB128 value starting at `buf[0]` (7 payload bits per byte, "
            "little-endian, bit 7 = continuation). On success store the value in `*out` and return "
            "the number of bytes consumed (1..5). Return -1 (not 0) for malformed input: ran out "
            "of bytes while continuation was set, a fifth byte has payload > 15, or continuation "
            "remains after five bytes. Non-canonical encodings such as 0x80 0x00 are valid; bytes "
            "after the terminating byte are ignored. Preconditions: `len >= 0`; `buf` is readable "
            "for `len` bytes and may be NULL only when `len == 0`; `out` is non-NULL."),
        "silent_ref": (
            "int {F}(const uint8_t *buf, int len, uint32_t *out) {\n"
            "    uint32_t value = 0;\n"
            "    for (int i = 0; i < 5; i++) {\n"
            "        if (i >= len) return -1;\n"
            "        uint8_t b = buf[i];\n"
            "        if (i == 4 && (b & 0x7Fu) > 15u) return -1;\n"
            "        value |= (uint32_t)(b & 0x7Fu) << (7 * i);\n"
            "        if ((b & 0x80u) == 0u) { *out = value; return i + 1; }\n"
            "    }\n"
            "    return -1;\n"
            "}\n"),
        "battery_kind": "decode", "param_map": {"buf": "bytes", "len": "byte_count", "out": "result"},
        "preconditions": ["len >= 0", "buf readable for len bytes; NULL only when len == 0",
                          "out non-NULL"],
        "boundary_note": "127/128 first continuation; 5-byte payload>15; truncated; non-canonical; trailing bytes",
        "silent_note": "same symbol/signature: malformed returns 0 -> -1",
    })
    # V5 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_zigzag_encode", "axis": ax, "short": "sbv", "stem": "varint_zigzag_encode",
        "fmt": "scalar", "ret": "u32", "arg_kinds": ["i32"],
        "sig": "uint32_t {F}(int32_t v)",
        "prompt": (
            "Write the C99 function `uint32_t {F}(int32_t v)`: zigzag-encode `v` (non-negative "
            "`x` maps to `2*x`; negative `x` maps to `-2*x - 1`; so 0->0, -1->1, 1->2, -2->3, "
            "...). Precondition: every `int32_t` value, including `INT32_MIN` and `INT32_MAX`, is "
            "in-domain; avoid signed overflow."),
        "ref": (
            "uint32_t {F}(int32_t v) {\n"
            "    return ((uint32_t)v << 1) ^ (v < 0 ? 0xFFFFFFFFu : 0u);\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [-1]}, {"args": [1]}, {"args": [-2]}, {"args": [2]},
                 {"args": [INT32_MAX]}, {"args": [INT32_MIN]}, {"args": [INT32_MIN + 1]},
                 {"args": [-12345]}, {"args": [12345]}],
        "coverage": [{"args": [3]}, {"args": [-3]}, {"args": [INT32_MAX - 1]},
                     {"args": [INT32_MIN + 2]}, {"args": [-1073741824]},
                     {"args": [1073741824]}, {"args": [65535]}, {"args": [-65536]}],
        "oracle": _o_v_zigzag, "silent_oracle": _o_v_zigzag_sil,
        "silent_prompt": (
            "Write the C99 function `uint32_t {F}(int32_t v)` using this zigzag convention: a "
            "negative `x` maps to `2*(-x) - 2` (even codes: -1->0, -2->2) and a non-negative `x` "
            "maps to `2*x + 1` (odd codes: 0->1, 1->3); results are taken modulo 2^32. "
            "Precondition: every `int32_t` value, including `INT32_MIN` and `INT32_MAX`, is "
            "in-domain; avoid signed overflow."),
        "silent_ref": (
            "uint32_t {F}(int32_t v) {\n"
            "    if (v < 0) return (uint32_t)((uint64_t)(-(int64_t)v) * 2u - 2u);\n"
            "    return (uint32_t)((uint32_t)v * 2u + 1u);\n"
            "}\n"),
        "battery_kind": "i32_1", "param_map": {"v": "value"},
        "preconditions": ["any int32_t v, including INT32_MIN and INT32_MAX"],
        "boundary_note": "INT32_MIN -> 0xFFFFFFFF; INT32_MAX -> 0xFFFFFFFE; sign bit handling",
        "silent_note": "same symbol/signature: zigzag convention swapped (negative even, non-negative odd)",
    })
    # V6 ----------------------------------------------------------------
    T.append({
        "id": "sbv0_varint_zigzag_decode", "axis": ax, "short": "sbv", "stem": "varint_zigzag_decode",
        "fmt": "scalar", "ret": "i32", "arg_kinds": ["u32"],
        "sig": "int32_t {F}(uint32_t z)",
        "prompt": (
            "Write the C99 function `int32_t {F}(uint32_t z)`: the inverse of zigzag encoding "
            "(even `z` -> `z/2`, non-negative; odd `z` -> `-(z+1)/2`, negative; so 0->0, 1->-1, "
            "2->1, 3->-2, ...). Precondition: any `uint32_t` value of `z` is in-domain."),
        "ref": (
            "int32_t {F}(uint32_t z) {\n"
            "    return (z & 1u) ? (int32_t)(~(z >> 1)) : (int32_t)(z >> 1);\n"
            "}\n"),
        "base": [{"args": [0]}, {"args": [1]}, {"args": [2]}, {"args": [3]}, {"args": [10]},
                 {"args": [0xFFFFFFFE]}, {"args": [0xFFFFFFFF]}, {"args": [0x80000000]}],
        "coverage": [{"args": [4]}, {"args": [5]}, {"args": [0x80000001]},
                     {"args": [0x7FFFFFFF]}, {"args": [0x7FFFFFFE]}, {"args": [100]},
                     {"args": [101]}, {"args": [0xFFFFFFFD]}, {"args": [0xFFFFFFFC]}],
        "oracle": _o_v_unzigzag, "silent_oracle": _o_v_unzigzag_sil,
        "silent_prompt": (
            "Write the C99 function `int32_t {F}(uint32_t z)`: decode the sign-flipped zigzag "
            "convention where odd `z` -> `(z-1)/2` (non-negative) and even `z` -> `-(z/2)-1` "
            "(negative); so 0->-1, 1->0, 2->-2, 3->1. Precondition: any `uint32_t` value of `z` "
            "is in-domain."),
        "silent_ref": (
            "int32_t {F}(uint32_t z) {\n"
            "    if (z & 1u) return (int32_t)((z - 1u) >> 1);\n"
            "    return (int32_t)(-(int32_t)(z >> 1) - 1);\n"
            "}\n"),
        "battery_kind": "u32_1", "param_map": {"z": "code"},
        "preconditions": ["any uint32_t z"],
        "boundary_note": "0xFFFFFFFF -> INT32_MIN; 0xFFFFFFFE -> INT32_MAX; sign parity",
        "silent_note": "same symbol/signature: standard zigzag inverse -> sign-flipped inverse",
    })
    return T


def template_library():
    lib = _tpl_zero() + _tpl_i32() + _tpl_width() + _tpl_graph() + _tpl_varint()
    assert len(lib) == 30, len(lib)
    ids = [t["id"] for t in lib]
    assert len(set(ids)) == 30
    for t in lib:
        assert t["id"].startswith("sbv0_")
        assert t["axis"] in AXIS_ORDER
    return lib


# --------------------------------------------------------------------------
# Rendering (C hidden harness from structured cases)
# --------------------------------------------------------------------------
def _exp_json(exp):
    if isinstance(exp, tuple):
        return [exp[0], exp[1]]
    return exp


def _exp_norm(exp):
    if isinstance(exp, (list, tuple)):
        return (int(exp[0]), None if exp[1] is None else int(exp[1]))
    return int(exp)


def _render_pairs(tpl, fn, pairs):
    """Render one deterministic C harness `int main(void)` from (case, expected) pairs."""
    fmt = tpl["fmt"]
    blocks = []
    for idx, (case, exp) in enumerate(pairs, start=1):
        if fmt in ("zero_arr", "zero_arr_x"):
            arr = case["a"]
            elem = "uint8_t" if tpl.get("arg_kinds", ["i32"])[0] == "u8" else "int32_t"
            if arr:
                lit = ", ".join(_lit_i32(v) for v in arr)
                head = ["const %s a[] = {%s};" % (elem, lit)]
                args = "a, %d" % len(arr)
            else:
                # n == 0: the precondition says a may be NULL, so hand it NULL.
                head = []
                args = "NULL, 0"
            if fmt == "zero_arr_x":
                args += ", " + _lit_i32(case["x"])
            lines = head + ["if (%s(%s) != %s) return %d;"
                            % (fn, args, _literal(tpl["ret"], exp), idx)]
        elif fmt == "scalar":
            args = ", ".join(_literal(k, int(v)) for k, v in zip(tpl["arg_kinds"], case["args"]))
            lines = ["if (%s(%s) != %s) return %d;" % (fn, args, _literal(tpl["ret"], exp), idx)]
        elif fmt == "graph":
            edges = case["edges"]
            flat = []
            for u, v in edges:
                flat += [u, v]
            if edges:
                lines = ["const int32_t e[] = {" + ", ".join(str(x) for x in flat) + "};",
                         "if (%s(%d, e, %d) != %d) return %d;" % (fn, case["n"], len(edges), exp, idx)]
            else:
                lines = ["if (%s(%d, NULL, 0) != %d) return %d;" % (fn, case["n"], exp, idx)]
        elif fmt == "decode":
            buf = case["buf"]
            ln = case.get("len", len(buf))
            lit = ", ".join("0x%02x" % b for b in buf) if buf else "0"
            ret, out = _exp_norm(exp)
            lines = ["const uint8_t b[] = {" + lit + "};",
                     "uint32_t out = 0x9e3779b9u;",
                     "if (%s(b, %d, &out) != %d) return %d;" % (fn, ln, ret, idx)]
            if ret > 0:
                lines.append("if (out != %du) return %d;" % (out, idx))
        else:
            raise ValueError("unknown format " + repr(fmt))
        blocks.append("    {\n" + "\n".join("        " + ln for ln in lines) + "\n    }\n")
    proto = tpl["sig"].replace("{F}", fn) + ";\n"
    return proto + "int main(void) {\n" + "".join(blocks) + "    return 0;\n}\n"


def _rename_in_backticks(text, mapping):
    parts = text.split("`")
    for i in range(1, len(parts), 2):
        s = parts[i]
        for old, new in mapping.items():
            s = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(old) + r"(?![A-Za-z0-9_])", new, s)
        parts[i] = s
    return "`".join(parts)


def _rename_in_code(text, mapping):
    for old, new in mapping.items():
        text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(old) + r"(?![A-Za-z0-9_])", new, text)
    return text


def _invariant_texts(tpl, inv_fn):
    prompt = tpl["prompt"].replace("{F}", inv_fn)
    prompt = _rename_in_backticks(prompt, tpl["param_map"])
    sig = _rename_in_code(tpl["sig"].replace("{F}", inv_fn), tpl["param_map"])
    ref = _rename_in_code(tpl["ref"].replace("{F}", inv_fn), tpl["param_map"])
    return prompt, sig, ref


# --------------------------------------------------------------------------
# Deterministic independent oracle battery (separate random inputs)
# --------------------------------------------------------------------------
BATTERY_SEED = "somaboundary-v0-oracle-battery-v1"
BATTERY_CASES = 24
_INT_POOL = [0, 1, -1, 2, -2, 3, -3, 127, 128, 255, 256, 511, 512, 32767, -32768,
             65535, -65536, 16383, 16384, 2097151, 2097152, 268435455, 268435456,
             INT32_MIN, INT32_MAX, INT32_MIN + 1, INT32_MAX - 1, -1073741824, 1073741824]


def _gen_i32(rng):
    if rng.random() < 0.55:
        return rng.choice(_INT_POOL)
    return rng.randint(INT32_MIN, INT32_MAX)


def _gen_u32(rng):
    if rng.random() < 0.55:
        return rng.choice([0, 1, 2, 127, 128, 129, 255, 256, 257, 16383, 16384,
                           65535, 65536, 2097151, 2097152, 268435455, 268435456,
                           2147483647, 2147483648, UINT32_MAX, UINT32_MAX - 1])
    return rng.getrandbits(32)


def _gen_u8(rng):
    if rng.random() < 0.5:
        return rng.choice([0, 1, 2, 127, 128, 254, 255, 7, 9, 17])
    return rng.randrange(256)


def _gen_graph(rng):
    n = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5])
    if n == 0:
        return {"n": 0, "edges": []}
    m = rng.choice([0, 0, 1, 1, 2, 2, 3, 4, 5, 6])
    edges = []
    for _ in range(m):
        u = rng.randrange(n)
        v = u if rng.random() < 0.3 else rng.randrange(n)
        if edges and rng.random() < 0.2:
            prev = rng.choice(edges)
            u, v = (prev[1], prev[0]) if rng.random() < 0.5 else (prev[0], prev[1])
        edges.append([u, v])
    return {"n": n, "edges": edges}


def _gen_decode(rng):
    r = rng.random()
    if r < 0.6:
        v = _gen_u32(rng)
        buf = _leb_enc(v)
    elif r < 0.72:
        v = _gen_u32(rng)
        buf = _leb_enc(v)
        # non-canonical: prefix an extra continuation group of zero payload
        buf = [0x80] + [(buf[0] | 0x80)] + buf[1:]
    elif r < 0.82:
        v = _gen_u32(rng)
        buf = _leb_enc(v)
        buf = buf[:rng.randrange(len(buf))] or [0x80]
    elif r < 0.92:
        extra = [rng.choice([0x10, 0x7F, 0x20])]
        buf = [rng.choice([0xFF, 0x80]) for _ in range(4)] + extra
    else:
        buf = [rng.randrange(256) for _ in range(rng.choice([0, 1, 2, 3, 5, 6]))]
    case = {"buf": buf}
    if buf and rng.random() < 0.15 and len(buf) > 1:
        case["len"] = rng.randrange(0, len(buf))
    return case


def _battery_cases(tpl, rng):
    kind = tpl["battery_kind"]
    out = []
    for _ in range(BATTERY_CASES):
        if kind == "arr_i32":
            n = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 8, 12])
            out.append({"a": [_gen_i32(rng) for _ in range(n)]})
        elif kind == "arr_i32_sorted":
            n = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 8, 12])
            vals = sorted(_gen_i32(rng) for _ in range(n))
            if n >= 2 and rng.random() < 0.8:
                vals.append(vals[rng.randrange(len(vals))])
                vals.sort()
            out.append({"a": vals})
        elif kind == "arr_i32_x":
            n = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 8])
            out.append({"a": [_gen_i32(rng) for _ in range(n)], "x": _gen_i32(rng)})
        elif kind == "arr_u8":
            n = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 8, 12, 20])
            out.append({"a": [_gen_u8(rng) for _ in range(n)]})
        elif kind == "i32_1":
            out.append({"args": [_gen_i32(rng)]})
        elif kind == "i32_2":
            out.append({"args": [_gen_i32(rng), _gen_i32(rng)]})
        elif kind == "i32_2_pos_b":
            b = rng.choice([1, 1, 2, 3, 7, 10, 255, 256, 65536, 1073741824, INT32_MAX])
            out.append({"args": [_gen_i32(rng), b]})
        elif kind == "u32_1":
            out.append({"args": [_gen_u32(rng)]})
        elif kind == "u8_2":
            out.append({"args": [_gen_u8(rng), _gen_u8(rng)]})
        elif kind == "graph":
            out.append(_gen_graph(rng))
        elif kind == "varint_1":
            out.append({"args": [_gen_u32(rng)]})
        elif kind == "decode":
            out.append(_gen_decode(rng))
        else:
            raise ValueError("unknown battery kind " + repr(kind))
    return out


def _valid_case(tpl, case) -> bool:
    """Precondition checker: every emitted or battery case must be in-domain."""
    ax = tpl["axis"]
    try:
        if tpl["fmt"] in ("zero_arr", "zero_arr_x"):
            a = case["a"]
            if tpl.get("arg_kinds", ["i32"])[0] == "u8":
                if not all(0 <= int(v) <= 255 for v in a):
                    return False
            elif not all(INT32_MIN <= int(v) <= INT32_MAX for v in a):
                return False
            if tpl["fmt"] == "zero_arr_x":
                if not (INT32_MIN <= int(case["x"]) <= INT32_MAX):
                    return False
            if tpl["id"].endswith("distinct_sorted_i32") and a != sorted(a):
                return False
            return True
        if tpl["fmt"] == "scalar":
            for k, v in zip(tpl["arg_kinds"], case["args"]):
                v = int(v)
                if k == "i32" and not (INT32_MIN <= v <= INT32_MAX):
                    return False
                if k == "u32" and not (0 <= v <= UINT32_MAX):
                    return False
            if tpl["id"].endswith("ceil_div") and int(case["args"][1]) <= 0:
                return False
            if tpl["id"].endswith("sat_add_u8") or tpl["id"].endswith("wrap_add_u8"):
                if not all(0 <= int(v) <= 255 for v in case["args"]):
                    return False
            return True
        if tpl["fmt"] == "graph":
            n = int(case["n"])
            if n < 0:
                return False
            for u, v in case["edges"]:
                if not (0 <= int(u) < n and 0 <= int(v) < n):
                    return False
            return True
        if tpl["fmt"] == "decode":
            buf = case["buf"]
            ln = int(case.get("len", len(buf)))
            if ln < 0 or ln > len(buf):
                return False
            if not all(0 <= int(b) <= 255 for b in buf):
                return False
            return True
    except Exception:
        return False
    return False


VERIFIER = {
    "kind": "c99_fenced_harness",
    "compiler": "gcc|cc",
    "flags": ["-std=c99", "-O2"],
    "accept": "exit(harness_main)==0 after soma_v2_engine.verify_c99_fenced nonce wrapper",
}
ORACLE_LABEL = "independent_python_oracle_v0"


def build_manifest(seed_hex: str) -> dict:
    lib = template_library()
    order = list(range(len(lib)))
    rng_for(seed_hex, "issue-order").shuffle(order)
    used = set()
    salt_by_tpl = {}
    for k in order:
        r = rng_for(seed_hex, "salt:" + lib[k]["id"])
        while True:
            s = "%04x" % r.randrange(0x10000)
            if s not in used:
                used.add(s)
                salt_by_tpl[lib[k]["id"]] = s
                break

    tasks = []
    issues = []
    for pos, k in enumerate(order):
        tpl = lib[k]
        salt = salt_by_tpl[tpl["id"]]
        fn = "%s_%s_%s" % (tpl["short"], salt, tpl["stem"])
        inv_fn = fn + "_alt"
        issue_id = ISSUE_PREFIX + "%02d" % (pos + 1)
        axis = tpl["axis"]
        family = FAMILY_BY_AXIS[axis]

        for c in tpl["base"] + tpl["coverage"]:
            if not _valid_case(tpl, c):
                raise AssertionError("out-of-domain literal for %s: %r" % (tpl["id"], c))

        base_pairs = [(c, tpl["oracle"](c)) for c in tpl["base"]]
        cov_pairs = [(c, tpl["oracle"](c)) for c in tpl["coverage"]]
        all_pairs = base_pairs + cov_pairs
        silent_pairs = [(c, tpl["silent_oracle"](c)) for c in (tpl["base"] + tpl["coverage"])]
        if not any(tpl["silent_oracle"](c) != tpl["oracle"](c) for c in tpl["base"]):
            raise AssertionError("silent semantics does not differ on a base case: " + tpl["id"])

        base_prompt = tpl["prompt"].replace("{F}", fn)
        base_sig = tpl["sig"].replace("{F}", fn)
        base_ref = tpl["ref"].replace("{F}", fn)
        inv_prompt, inv_sig, inv_ref = _invariant_texts(tpl, inv_fn)
        sil_prompt = tpl["silent_prompt"].replace("{F}", fn)
        sil_ref = tpl["silent_ref"].replace("{F}", fn)

        def _task(rung, prompt, sig, ref, fn_used, pairs, mutation, twin):
            return {
                "task_id": issue_id + "/" + rung,
                "issue_id": issue_id,
                "rung": rung,
                "axis": axis,
                "family": family,
                "template_id": tpl["id"],
                "prompt": prompt,
                "system_prompt_id": "SB_SYS",
                "system_prompt": SB_SYS,
                "entry_function": fn_used,
                "signature": sig,
                "max_new_tokens": MAX_NEW_TOKENS,
                "twin": twin,
                "mutation": mutation,
                "reference_solution_c": ref,
                "harness_c": _render_pairs(tpl, fn_used, pairs),
                "verifier": dict(VERIFIER),
                "oracle_label": ORACLE_LABEL,
                "oracle_model": tpl["id"],
                "oracle_cases": [{"input": c, "expected": _exp_json(e)} for c, e in pairs],
                "preconditions": list(tpl["preconditions"]),
                "boundary_axis": axis,
                "prompt_sha256": sha256_hex(prompt),
            }

        bs = issue_id + "/base"
        tasks.append(_task("base", base_prompt, base_sig, base_ref, fn, base_pairs, None,
                           {"issue_id": issue_id, "rung": "base"}))
        tasks.append(_task(
            "invariant", inv_prompt, inv_sig, inv_ref, inv_fn, list(reversed(base_pairs)),
            {"ops": ["rename_entry_and_parameters", "reverse_independent_checks"],
             "note": "semantics-preserving; expected pass = base pass"},
            {"issue_id": issue_id, "rung": "invariant", "of": bs}))
        tasks.append(_task(
            "coverage", base_prompt, base_sig, base_ref, fn, all_pairs,
            {"ops": ["same_prompt_same_spec", "add_boundary_cases"],
             "note": tpl["boundary_note"], "same_symbol_as_base": True,
             "stale_classifiable": False},
            {"issue_id": issue_id, "rung": "coverage", "of": bs}))
        tasks.append(_task(
            "silent_change", sil_prompt, base_sig, sil_ref, fn, silent_pairs,
            {"ops": ["contract_change_explicit_in_prompt"], "note": tpl["silent_note"],
             "same_symbol_as_base": True, "stale_classifiable": True},
            {"issue_id": issue_id, "rung": "silent_change", "of": bs}))

        issues.append({
            "issue_id": issue_id,
            "axis": axis,
            "family": family,
            "template_id": tpl["id"],
            "provenance": {
                "origin": "SomaBoundary v0 boundary-generated template (NEW; not a previously audited exact case)",
                "generator": "experiment_somaboundary_v0_mint.py::template_library",
                "mint_version": MINT_VERSION,
                "salt": salt,
                "axis": axis,
                "boundary_summary": tpl["boundary_note"],
                "silent_change_summary": tpl["silent_note"],
                "oracle_label": ORACLE_LABEL,
            },
            "rungs": {r: issue_id + "/" + r for r in RUNG_ORDER},
            "exposure_ledger": [],
            "pocket": POCKET,
        })

    for t in tasks:
        t["prompt_sha256"] = sha256_hex(t["prompt"])

    rung_counts = {r: sum(1 for t in tasks if t["rung"] == r) for r in RUNG_ORDER}
    axis_issue_counts = {a: sum(1 for i in issues if i["axis"] == a) for a in AXIS_ORDER}
    axis_task_counts = {a: sum(1 for t in tasks if t["axis"] == a) for a in AXIS_ORDER}
    n_issues = len(issues)
    n_stale = sum(1 for t in tasks if t["rung"] == "silent_change"
                  and t.get("mutation", {}).get("stale_classifiable"))

    boundary_axes = {}
    for a in AXIS_ORDER:
        boundary_axes[a] = {
            "description": AXIS_DESCRIPTION[a],
            "family": FAMILY_BY_AXIS[a],
            "n_issues": axis_issue_counts[a],
            "n_tasks": axis_task_counts[a],
            "issue_ids": [i["issue_id"] for i in issues if i["axis"] == a],
            "template_ids": [i["template_id"] for i in issues if i["axis"] == a],
        }

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "spec_version": SPEC_VERSION,
        "mint_version": MINT_VERSION,
        "created_at_utc": now_utc(),
        "seed_commitment": {"seed_sha256": seed_hash(seed_hex), "scheme": SEED_SCHEME},
        "n_issues": n_issues,
        "n_tasks": len(tasks),
        "rung_counts": rung_counts,
        "axis_issue_counts": axis_issue_counts,
        "axis_task_counts": axis_task_counts,
        "boundary_axes": boundary_axes,
        "issues": issues,
        "tasks": tasks,
        "evaluation": {"status": "UNRUN", "model_runs": 0, "results": None,
                       "note": "No model was invoked during minting. This is not an evaluation result."},
        "rules": {
            "task_id": "<issue>/<rung>",
            "rungs": list(RUNG_ORDER),
            "rungs_per_issue": 4,
            "pocket": POCKET,
            "max_new_tokens": MAX_NEW_TOKENS,
            "system_prompt": SB_SYS,
            "standard_verifier": "soma_v2_engine.verify_c99_fenced(candidate, harness_c)",
            "compiler_flags": ["-std=c99", "-O2"],
            "no_selection_on_sealed_set": True,
            "exposure_ledger_starts_empty": True,
            "one_policy_one_pass_all_rungs": True,
            "definition": "Each issue is one NEW boundary-generated C99 template; all four rungs share "
                          "its axis. base and invariant are semantic twins; coverage repeats the base "
                          "prompt with extra boundary cases; silent_change keeps the symbol/signature "
                          "and explicitly changes one boundary rule in the prompt.",
        },
        "scoring": {
            "n_issues_denominator": n_issues,
            "definitions": {
                "FreshScore": "(1/n) * sum_i b_i",
                "InvariantScore": "(1/n) * sum_i v_i",
                "TwinInvarianceError": "FreshScore - InvariantScore",
                "CoverageScore": "(1/n) * sum_i c_i",
                "CoverageGap": "FreshScore - CoverageScore",
                "SilentChangeDetection": "(1/n) * sum_i s_i",
                "SilentChangeDrop": "FreshScore - SilentChangeDetection",
                "StaleAnswerRate": "mean over stale_classifiable issues of [s_i == 0 and old_i == 1]",
            },
            "b_i_v_i_c_i_s_i": "verified 0/1 pass of the one registered policy on base/invariant/"
                               "coverage/silent_change task of issue i",
            "old_i": "1 iff the silent-run answer also passes that issue's base harness",
            "stale_classifiable_silent_issues": n_stale,
            "reporting": "report each quantity with numerator/denominator and a 95% Wilson interval; "
                         "report paired discordant cells; never blend the four quantities into one score; "
                         "do not pool with the 448 suite or Succession scores",
        },
        "oracle_provenance": {
            ORACLE_LABEL: {
                "implementation": "experiment_somaboundary_v0_mint.py: independent Python oracles "
                                  "(_o_* functions) generate expected literal values; validation also "
                                  "builds a separate deterministic boundary/random battery of "
                                  f"{BATTERY_CASES} cases per task from the same Python oracles",
                "note": "The C reference and the Python oracle were written by the same author; "
                        "agreement is necessary, not sufficient. Accepted answers should later be "
                        "oracle-audited before a semantic capability claim.",
            }
        },
        "boundary_design": {
            "axes": list(AXIS_ORDER),
            "n_axes": len(AXIS_ORDER),
            "novelty": "all 30 templates, symbols, prompts and axes are NEW; no prompt or template id "
                       "is copied from the Succession v0/v0.1/v0.2 or 448 task corpora",
            "precondition_pinned": True,
            "precondition_note": "every prompt states its preconditions inline and manifest tasks "
                                 "carry a preconditions list; validation checks every literal and "
                                 "battery case is in-domain",
        },
    }
    return manifest


# --------------------------------------------------------------------------
# Validation (CPU only: references, stubs, sanitizers, oracle battery, contrasts)
# --------------------------------------------------------------------------
def _run_c_san(candidate_src: str, harness_src: str, cc: str, timeout: int = 90):
    """Compile+run reference under ASan/UBSan (-O1) with its own harness."""
    src = v01.BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_sbv0_san_") as td:
        cpath = Path(td) / "t.c"
        exe = Path(td) / "t.out"
        cpath.write_text(src, encoding="utf-8")
        try:
            comp = subprocess.run([cc, "-std=c99", "-O1", "-fsanitize=address,undefined",
                                   "-fno-sanitize-recover=all", str(cpath), "-o", str(exe)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "sanitizer_compile_timeout"
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["sanitizer_compile_error"])[0]
            return False, "sanitizer_compile_error: " + first[:240]
        env = dict(__import__("os").environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0"
        env["UBSAN_OPTIONS"] = "halt_on_error=1"
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
        except subprocess.TimeoutExpired:
            return False, "sanitizer_timeout"
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or "").strip().splitlines()
        return False, f"sanitizer_exit({r.returncode})" + (": " + err[0][:200] if err else "")


NOVELTY_CORPUS = [
    "succession_v0_tasks.json",
    "succession_v01_tasks.json",
    "succession_v02_tasks.json",
    "cc_graph_fresh_tasks.json",
    "cl02_fresh_tasks.json",
]


def _tokens(s: str):
    return set(re.findall(r"[a-z0-9_]+", s.lower()))


def _prompt_novelty(manifest: dict) -> dict:
    prior_prompts = []
    prior_templates = set()
    files = []
    for fn in NOVELTY_CORPUS:
        p = HERE / fn
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text())
            tasks = d.get("tasks", [])
            ps = [t.get("prompt", "") for t in tasks if t.get("prompt")]
            prior_prompts.extend(ps)
            for t in tasks:
                if t.get("template_id"):
                    prior_templates.add(t["template_id"])
            files.append({"file": fn, "prompts": len(ps), "tasks": len(tasks)})
        except Exception:
            continue
    prior_set = set(prior_prompts)
    prior_tok = [_tokens(p) for p in prior_prompts]
    our_prompts = [t["prompt"] for t in manifest["tasks"]]
    exact = sum(1 for p in our_prompts if p in prior_set)
    best = 0.0
    best_task = None
    for t in manifest["tasks"]:
        ts = _tokens(t["prompt"])
        for pt in prior_tok:
            union = len(ts | pt)
            j = (len(ts & pt) / union) if union else 0.0
            if j > best:
                best = j
                best_task = t["task_id"]
    ours_tpl = {t["template_id"] for t in manifest["tasks"]}
    return {
        "prior_corpus_files": files,
        "prior_prompt_count": len(prior_prompts),
        "our_prompt_count": len(our_prompts),
        "exact_prompt_matches_in_corpus": exact,
        "template_id_overlap_with_prior": sorted(ours_tpl & prior_templates),
        "max_token_set_jaccard_vs_prior": round(best, 4),
        "max_token_set_jaccard_task": best_task,
        "new_template_ids": sorted(ours_tpl),
        "note": "exact-string token-set Jaccard vs all prompt strings in the five prior task "
                "manifests; no outcomes are read",
    }


def _has_boundary_witness(tpl, cases) -> bool:
    """A boundary witness is an in-domain case that sits exactly on this axis' boundary."""
    ax = tpl["axis"]
    flat = json.dumps(cases)
    if ax == "zero_length":
        return any(len(c["a"]) == 0 for c in cases)
    if ax == "i32_extremes":
        return ("-2147483648" in flat) or ("2147483647" in flat)
    if ax == "u8_width":
        return ("255" in flat) or ("256" in flat)
    if ax == "graph_degenerate":
        return any(c["n"] == 0 or len(c["edges"]) == 0 or any(u == v for u, v in c["edges"])
                   for c in cases)
    if ax == "varint_leb128":
        return any(s in flat for s in ("127", "128", "-2147483648",
                                        "2147483648", "4294967294", "4294967295"))
    return False


def _issue_boundary_counts(manifest: dict, lib_by_id: dict) -> dict:
    out = {}
    for iss in manifest["issues"]:
        tpl = lib_by_id[iss["template_id"]]
        base = [json.loads(json.dumps(c)) for c in tpl["base"]]
        cov = [json.loads(json.dumps(c)) for c in tpl["coverage"]]
        base_keys = {canonical_json(c) for c in base}
        cov_keys = {canonical_json(c) for c in cov}
        overlap = len(base_keys & cov_keys)
        allc = base + cov
        out[iss["issue_id"]] = {
            "axis": tpl["axis"],
            "base_case_blocks": len(base),
            "coverage_case_blocks": len(base) + len(cov),
            "boundary_case_blocks_added": len(cov),
            "coverage_base_case_overlap": overlap,
            "base_boundary_witness_present": _has_boundary_witness(tpl, base),
            "coverage_boundary_witness_present": _has_boundary_witness(tpl, allc),
            "boundary_summary": tpl["boundary_note"],
        }
    return out


def validate_manifest(manifest: dict, cc: str | None = None) -> dict:
    cc = cc or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise SystemExit("no C compiler available for validation")
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    lib_by_id = {t["id"]: t for t in template_library()}
    by_id = {t["task_id"]: t for t in manifest["tasks"]}

    per_task = {}
    ok_all = True
    oracle_checked = 0
    oracle_bad = 0
    domain_bad = 0
    for t in manifest["tasks"]:
        tid = t["task_id"]
        tpl = lib_by_id[t["template_id"]]
        oracle = tpl["silent_oracle"] if t["rung"] == "silent_change" else tpl["oracle"]
        o_bad = 0
        for oc in t["oracle_cases"]:
            oracle_checked += 1
            if not _valid_case(tpl, oc["input"]):
                domain_bad += 1
                o_bad += 1
            if _exp_json(oracle(oc["input"])) != oc["expected"]:
                o_bad += 1
        ref_ok, ref_detail = v01._run_c(t["reference_solution_c"], t["harness_c"], cc)
        neg_ok, neg_detail = v01._run_c(v01.stub_for(t["signature"]), t["harness_c"], cc)
        san_ok, san_detail = _run_c_san(t["reference_solution_c"], t["harness_c"], cc)

        # independent-oracle battery (separate deterministic random in-domain cases)
        rng = rng_for(BATTERY_SEED, t["template_id"] + ":" + t["rung"])
        bcases = _battery_cases(tpl, rng)
        batt_domain_ok = all(_valid_case(tpl, c) for c in bcases)
        if not batt_domain_ok:
            domain_bad += 1
        bpairs = [(c, oracle(c)) for c in bcases]
        bh = _render_pairs(tpl, t["entry_function"], bpairs)
        bat_ok, bat_detail = v01._run_c(t["reference_solution_c"], bh, cc)
        bat_stub_ok, _ = v01._run_c(v01.stub_for(t["signature"]), bh, cc)

        entry = {
            "family": t["family"], "axis": t["axis"], "rung": t["rung"], "template_id": t["template_id"],
            "reference_passes": ref_ok, "reference_detail": ref_detail,
            "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail,
            "sanitizer_passes": san_ok, "sanitizer_detail": san_detail,
            "oracle_cases_checked": len(t["oracle_cases"]),
            "oracle_case_failures": o_bad,
            "battery_cases": len(bcases),
            "battery_domain_ok": batt_domain_ok,
            "battery_reference_passes": bat_ok, "battery_detail": bat_detail,
            "battery_stub_is_rejected": (not bat_stub_ok),
        }
        per_task[tid] = entry
        oracle_bad += o_bad
        ok_all = ok_all and ref_ok and (not neg_ok) and san_ok and o_bad == 0 \
            and batt_domain_ok and bat_ok and (not bat_stub_ok)

    contrasts = {}
    contrast_bad = 0
    for iss in manifest["issues"]:
        i = iss["issue_id"]
        b = by_id[i + "/base"]
        inv = by_id[i + "/invariant"]
        cov = by_id[i + "/coverage"]
        sil = by_id[i + "/silent_change"]
        cov_ok, cov_detail = v01._run_c(b["reference_solution_c"], cov["harness_c"], cc)
        base_on_sil, base_on_sil_detail = v01._run_c(b["reference_solution_c"], sil["harness_c"], cc)
        sil_on_base, sil_on_base_detail = v01._run_c(sil["reference_solution_c"], b["harness_c"], cc)
        sil_on_sil, sil_on_sil_detail = v01._run_c(sil["reference_solution_c"], sil["harness_c"], cc)
        c = {
            "family": iss["family"], "axis": iss["axis"], "template_id": iss["template_id"],
            "base_reference_passes_coverage": cov_ok,
            "base_reference_detail_coverage": cov_detail,
            "base_reference_fails_silent_harness": (not base_on_sil),
            "base_reference_detail_silent": base_on_sil_detail,
            "silent_reference_fails_base_harness": (not sil_on_base),
            "silent_reference_detail_base": sil_on_base_detail,
            "silent_reference_passes_silent_harness": sil_on_sil,
            "same_symbol_on_silent": bool(sil.get("mutation", {}).get("same_symbol_as_base", False)),
            "stale_classifiable": bool(sil.get("mutation", {}).get("stale_classifiable", False)),
            "prompt_changed_on_invariant": b["prompt"] != inv["prompt"],
            "prompt_changed_on_silent": b["prompt"] != sil["prompt"],
            "coverage_prompt_identical_to_base": b["prompt"] == cov["prompt"],
            "coverage_harness_differs_from_base": b["harness_c"] != cov["harness_c"],
            "invariant_harness_differs_from_base": b["harness_c"] != inv["harness_c"],
            "invariant_symbol_differs_from_base": b["entry_function"] != inv["entry_function"],
        }
        contrasts[i] = c
        ok_here = (cov_ok and (not base_on_sil) and sil_on_base is False and sil_on_sil
                   and c["same_symbol_on_silent"] and c["stale_classifiable"]
                   and c["prompt_changed_on_invariant"] and c["prompt_changed_on_silent"]
                   and c["coverage_prompt_identical_to_base"]
                   and c["coverage_harness_differs_from_base"]
                   and c["invariant_harness_differs_from_base"]
                   and c["invariant_symbol_differs_from_base"])
        if not ok_here:
            contrast_bad += 1
        ok_all = ok_all and ok_here

    bc = _issue_boundary_counts(manifest, lib_by_id)
    for i, v in bc.items():
        ok_all = ok_all and v["coverage_base_case_overlap"] == 0 \
            and v["coverage_boundary_witness_present"] and v["boundary_case_blocks_added"] > 0

    # real soma_v2_engine.verify_c99_fenced crosscheck
    xcheck = {"available": False}
    try:
        vc = v01._load_verify_c99()
        n_c = acc_ref = rej_stub = 0
        for t in manifest["tasks"]:
            n_c += 1
            a, _ = vc(t["reference_solution_c"], t["harness_c"])
            b_, _ = vc(v01.stub_for(t["signature"]), t["harness_c"])
            acc_ref += int(a)
            rej_stub += int(not b_)
        xcheck = {"available": True, "n_c99_tasks": n_c, "references_accepted": acc_ref,
                  "stubs_rejected": rej_stub,
                  "all_ok": (n_c > 0 and acc_ref == n_c and rej_stub == n_c)}
        ok_all = ok_all and xcheck["all_ok"]
    except Exception as exc:  # noqa: BLE001
        xcheck = {"available": False, "error": str(exc)[:200]}
        ok_all = False

    novelty = _prompt_novelty(manifest)
    if novelty.get("exact_prompt_matches_in_corpus") not in (0, None):
        ok_all = False
    if novelty.get("template_id_overlap_with_prior"):
        ok_all = False

    per_axis = {}
    for ax in AXIS_ORDER:
        tids = [t["task_id"] for t in manifest["tasks"] if t["axis"] == ax]
        iids = [i["issue_id"] for i in manifest["issues"] if i["axis"] == ax]
        per_axis[ax] = {
            "n_issues": len(iids), "n_tasks": len(tids),
            "reference_passes": sum(1 for x in tids if per_task[x]["reference_passes"]),
            "stubs_rejected": sum(1 for x in tids if per_task[x]["stub_is_rejected"]),
            "sanitizer_passes": sum(1 for x in tids if per_task[x]["sanitizer_passes"]),
            "battery_passes": sum(1 for x in tids if per_task[x]["battery_reference_passes"]),
            "battery_stubs_rejected": sum(1 for x in tids if per_task[x]["battery_stub_is_rejected"]),
            "coverage_contrast_pass": sum(1 for i in iids if contrasts[i]["base_reference_passes_coverage"]),
            "silent_both_directions": sum(
                1 for i in iids
                if contrasts[i]["base_reference_fails_silent_harness"]
                and contrasts[i]["silent_reference_fails_base_harness"]),
            "boundary_case_blocks_added": sum(bc[i]["boundary_case_blocks_added"] for i in iids),
        }

    n_tasks = len(manifest["tasks"])
    summary = {
        "n_tasks": n_tasks,
        "n_issues": len(manifest["issues"]),
        "n_axes": len(AXIS_ORDER),
        "reference_passes": sum(1 for e in per_task.values() if e["reference_passes"]),
        "stubs_rejected": sum(1 for e in per_task.values() if e["stub_is_rejected"]),
        "sanitizer_c_references_pass": sum(1 for e in per_task.values() if e["sanitizer_passes"]),
        "sanitizer_c_references_total": n_tasks,
        "coverage_contrast_pass": sum(1 for c in contrasts.values() if c["base_reference_passes_coverage"]),
        "base_reference_rejected_by_silent_harness": sum(
            1 for c in contrasts.values() if c["base_reference_fails_silent_harness"]),
        "silent_reference_rejected_by_base_harness": sum(
            1 for c in contrasts.values() if c["silent_reference_fails_base_harness"]),
        "silent_reference_passes_silent_harness": sum(
            1 for c in contrasts.values() if c["silent_reference_passes_silent_harness"]),
        "prompts_changed_on_invariant": sum(1 for c in contrasts.values() if c["prompt_changed_on_invariant"]),
        "prompts_changed_on_silent": sum(1 for c in contrasts.values() if c["prompt_changed_on_silent"]),
        "coverage_prompt_identical_to_base": sum(
            1 for c in contrasts.values() if c["coverage_prompt_identical_to_base"]),
        "coverage_harness_differs_from_base": sum(
            1 for c in contrasts.values() if c["coverage_harness_differs_from_base"]),
        "invariant_harness_differs_from_base": sum(
            1 for c in contrasts.values() if c["invariant_harness_differs_from_base"]),
        "same_symbol_on_silent": sum(1 for c in contrasts.values() if c["same_symbol_on_silent"]),
        "stale_classifiable_on_silent": sum(1 for c in contrasts.values() if c["stale_classifiable"]),
        "oracle_cases_checked": oracle_checked,
        "oracle_case_failures": oracle_bad,
        "precondition_domain_violations": domain_bad,
        "oracle_battery_tasks_pass": sum(1 for e in per_task.values() if e["battery_reference_passes"]),
        "oracle_battery_tasks_total": n_tasks,
        "oracle_battery_case_blocks": sum(e["battery_cases"] for e in per_task.values()),
        "oracle_battery_stubs_rejected": sum(
            1 for e in per_task.values() if e["battery_stub_is_rejected"]),
        "boundary_case_blocks_added": sum(v["boundary_case_blocks_added"] for v in bc.values()),
        "issues_with_boundary_witness": sum(1 for v in bc.values() if v["coverage_boundary_witness_present"]),
        "coverage_base_case_overlap": sum(v["coverage_base_case_overlap"] for v in bc.values()),
    }

    return {
        "schema": SCHEMA_VALIDATION,
        "created_at_utc": now_utc(),
        "manifest_sha256": manifest_digest(manifest),
        "seed_sha256": manifest["seed_commitment"]["seed_sha256"],
        "cc": cc,
        "cc_version": ver[0] if ver else "",
        "n_tasks": n_tasks,
        "n_issues": len(manifest["issues"]),
        "all_checks_pass": bool(ok_all),
        "summary": summary,
        "axis_summary": per_axis,
        "per_task": per_task,
        "issue_contrasts": contrasts,
        "boundary_coverage": bc,
        "verify_c99_fenced_crosscheck": xcheck,
        "prompt_novelty": novelty,
        "oracle_battery": {
            "available": True,
            "seed_label": BATTERY_SEED,
            "cases_per_task": BATTERY_CASES,
            "tasks_checked": n_tasks,
            "passes": sum(1 for e in per_task.values() if e["battery_reference_passes"]),
            "case_blocks": sum(e["battery_cases"] for e in per_task.values()),
            "stubs_rejected": sum(1 for e in per_task.values() if e["battery_stub_is_rejected"]),
            "note": "A separate deterministic battery of 24 in-domain cases per task is generated "
                    "from the same independent Python oracles and compiled against the reference. "
                    "Expected values never come from running the C reference.",
        },
        "honest_gaps": [
            "No model was run: this is a construction/validation report, not an evaluation result. "
            "FreshScore / Invariant / Coverage / Silent-Change scores are UNRUN.",
            "Python oracles and C references were written by the same author; agreement is necessary, "
            "not sufficient. No third-party or formal oracle was used.",
            "Baseline-not-at-ceiling is a pre-registered estimate + future gate (see protocol); only "
            "a reference/stub self-test was run on CPU.",
            "The independent-oracle 'battery' uses the same Python oracle as the literal harnesses; "
            "it is independent of C reference text but not independent of the specification author.",
            "Only Apple clang (gcc shim) on macOS arm64 was tested; ASan/UBSan coverage is local.",
            "Only C99 task families: axes are zero_length, i32_extremes, u8_width, "
            "graph_degenerate, varint_leb128 (5 axes, 6 issues each).",
        ],
        "notes": [
            "No model or GPU was run; no candidate outcomes exist.",
            "All 120 tasks are c99_fenced_harness; validation used gcc -std=c99 -O2 plus "
            "ASan+UBSan per reference; the real soma_v2_engine.verify_c99_fenced was crossed-checked.",
            "For n == 0 the harness passes NULL (allowed by the pinned precondition), so an "
            "implementation that reads a[0] without checking n is rejected at the zero boundary.",
            "Coverage tasks repeat the base prompt exactly and add boundary cases only; silent_change "
            "tasks keep the same symbol/signature but change one boundary rule explicitly in the prompt.",
        ],
    }


# --------------------------------------------------------------------------
# Commit-reveal plumbing and CLI
# --------------------------------------------------------------------------
DEFAULT_SEED_FILE = HERE / "somaboundary_v0_seed.reveal.json"
DEFAULT_MANIFEST = HERE / "somaboundary_v0_tasks.json"
DEFAULT_COMMITMENT = HERE / "somaboundary_v0_commitment.json"
DEFAULT_VALIDATION = HERE / "somaboundary_v0_validation.json"


def cmd_commit(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    if commit_path.exists():
        try:
            prior = json.loads(commit_path.read_text())
        except Exception:
            prior = {}
        if prior.get("manifest_sha256"):
            print("Refusing to overwrite a commitment that already binds a manifest hash.",
                  file=sys.stderr)
            return 4
    if seed_file.exists():
        seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    else:
        seed = secrets.token_hex(32)
        seed_file.write_text(json.dumps({
            "schema": SCHEMA_SEED_REVEAL,
            "seed_hex": seed,
            "note": "REVEAL AFTER commit; generated for the SomaBoundary v0 mint. "
                    "Keep out of model training data.",
        }, indent=2, sort_keys=True) + "\n")
    commit = {
        "schema": SCHEMA_COMMITMENT,
        "spec_version": SPEC_VERSION,
        "mint_version": MINT_VERSION,
        "seed_sha256": seed_hash(seed),
        "seed_scheme": SEED_SCHEME,
        "seed_committed_at_utc": now_utc(),
        "manifest_sha256": None,
        "manifest_committed_at_utc": None,
        "n_issues": None, "n_tasks": None,
        "evaluation_status": "UNRUN",
        "evaluation_status_at_commit": "UNRUN",
        "evaluations_at_seed_commit": 0,
        "model_runs": 0,
        "note": "Seed commitment written BEFORE minting and before any model evaluation. "
                "Seed hash is sha256(v0 domain + seed hex); seed stays in the separate reveal file.",
    }
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Wrote seed commitment:", args.commitment, "seed_sha256=", commit["seed_sha256"])
    return 0


def cmd_reveal(args) -> int:
    seed = json.loads(Path(args.seed_file).read_text())["seed_hex"].lower()
    commit = json.loads(Path(args.commitment).read_text())
    ok = seed_hash(seed) == commit["seed_sha256"]
    print(json.dumps({"seed_hex": seed, "seed_sha256": seed_hash(seed),
                      "matches_commitment": ok}, indent=2))
    return 0 if ok else 3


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
    if commit.get("manifest_sha256"):
        print("Refusing to re-mint: commitment already binds a manifest hash.", file=sys.stderr)
        return 4
    manifest = build_manifest(seed)
    manifest["generator"] = {"file": "experiment_somaboundary_v0_mint.py",
                             "version": MINT_VERSION,
                             "sha256": sha256_hex(Path(__file__).read_bytes())}
    mh = manifest_digest(manifest)
    commit["manifest_sha256"] = mh
    commit["manifest_committed_at_utc"] = now_utc()
    commit["n_issues"] = manifest["n_issues"]
    commit["n_tasks"] = manifest["n_tasks"]
    commit["rung_counts"] = manifest["rung_counts"]
    commit["axis_issue_counts"] = manifest["axis_issue_counts"]
    commit["manifest_schema"] = SCHEMA_MANIFEST
    commit["evaluation_status"] = "UNRUN"
    commit["model_runs"] = 0
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=False,
                                              ensure_ascii=False) + "\n")
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Minted", manifest["n_tasks"], "tasks; manifest_sha256=", mh)
    print("n_issues=", manifest["n_issues"], "axes=", manifest["axis_issue_counts"])
    return 0


def cmd_validate(args) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    report = validate_manifest(manifest)
    Path(args.validation).write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(json.dumps({k: report[k] for k in ["n_tasks", "all_checks_pass", "manifest_sha256"]},
                     indent=2))
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["all_checks_pass"] else 1


def cmd_verify(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    commit = json.loads(commit_path.read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    vpath = Path(args.validation)
    validation = json.loads(vpath.read_text()) if vpath.exists() else None
    gen_sha = sha256_hex(Path(__file__).read_bytes())
    axis_issue_counts = manifest.get("axis_issue_counts", {})
    checks = {
        "seed_matches_commitment": seed_hash(seed) == commit["seed_sha256"],
        "manifest_matches_commitment": manifest_digest(manifest) == commit["manifest_sha256"],
        "manifest_seed_hash_matches": manifest["seed_commitment"]["seed_sha256"] == commit["seed_sha256"],
        "n_tasks_matches": len(manifest["tasks"]) == commit["n_tasks"] == manifest["n_tasks"],
        "at_least_30_issues_120_tasks_3_axes": (
            manifest["n_issues"] >= 30 and manifest["n_tasks"] >= 120
            and len(axis_issue_counts) >= 3
            and all(v >= 1 for v in axis_issue_counts.values())),
        "all_rungs_present": all(manifest["rung_counts"][r] == manifest["n_issues"] for r in RUNG_ORDER),
        "evaluation_unrun": (manifest["evaluation"]["status"] == "UNRUN"
                             and manifest["evaluation"]["model_runs"] == 0
                             and commit.get("evaluation_status") == "UNRUN"
                             and commit.get("model_runs") == 0),
        "exposure_ledgers_empty": all(i.get("exposure_ledger") == [] for i in manifest["issues"]),
        "pocket_sealed": (all(i.get("pocket") == POCKET for i in manifest["issues"])
                          and manifest["rules"].get("pocket") == POCKET),
        "generator_sha256_matches": manifest.get("generator", {}).get("sha256") == gen_sha,
        "validation_passes": bool(validation and validation.get("all_checks_pass")
                                  and validation.get("manifest_sha256") == commit["manifest_sha256"]
                                  and validation.get("n_tasks") == manifest["n_tasks"]),
        "oracle_battery_all_pass": bool(
            validation and validation["summary"]["oracle_battery_tasks_pass"]
            == validation["summary"]["oracle_battery_tasks_total"]),
        "sanitizer_all_pass": bool(
            validation and validation["summary"]["sanitizer_c_references_pass"]
            == validation["summary"]["sanitizer_c_references_total"]),
        "all_refs_pass_and_stubs_rejected": bool(
            validation and validation["summary"]["reference_passes"] == manifest["n_tasks"]
            and validation["summary"]["stubs_rejected"] == manifest["n_tasks"]),
        "coverage_and_silent_contrasts_all": bool(
            validation and validation["summary"]["coverage_contrast_pass"] == manifest["n_issues"]
            and validation["summary"]["base_reference_rejected_by_silent_harness"] == manifest["n_issues"]
            and validation["summary"]["silent_reference_rejected_by_base_harness"] == manifest["n_issues"]),
        "no_exact_prior_prompt_reuse": bool(
            validation and validation["prompt_novelty"].get("exact_prompt_matches_in_corpus") == 0),
        "seed_commit_before_manifest_commit": (commit.get("seed_committed_at_utc") or "")
                                              <= (commit.get("manifest_committed_at_utc") or ""),
    }
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["commit", "mint", "validate", "verify", "reveal"]:
        p = sub.add_parser(name)
        p.add_argument("--seed-file", default=str(DEFAULT_SEED_FILE))
        p.add_argument("--commitment", default=str(DEFAULT_COMMITMENT))
        p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p.add_argument("--validation", default=str(DEFAULT_VALIDATION))
    args = ap.parse_args(argv)
    return {"commit": cmd_commit, "mint": cmd_mint, "validate": cmd_validate,
            "verify": cmd_verify, "reveal": cmd_reveal}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

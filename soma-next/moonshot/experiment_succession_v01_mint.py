#!/usr/bin/env python3
"""Succession Benchmark v0.1 — residual-stratified Twin Ladder minting.

Extends v0 (``experiment_succession_v0_mint.py``) without modifying it.  New in
v0.1: 24 fresh issues x 4 rungs = 96 tasks across the six residual skill
buckets that v0 missed: math_int_c99, matrix_c99, graph_bfs_c99,
color_pixel_c99, sql, bug_rust.  Every issue carries a base / invariant /
coverage / silent_change twin, a hidden executable harness, a reference
solution, provenance, and an empty exposure ledger.

This file never trains, infers, loads a model, reads any outcome, or touches
Colab/GPU.  It only:

  * derives a deterministic 96-task manifest from a freshly committed 256-bit
    seed (seed is committed by SHA-256 *before* the manifest exists);
  * writes the manifest and binds its SHA-256 into the commitment file;
  * validates every task locally with a C99 compiler / sqlite3 / rustc using
    reference solutions and negative controls, plus the twin contrasts;
  * writes validation + a separate seed reveal.

Run, in this order:

    python3 experiment_succession_v01_mint.py commit
    python3 experiment_succession_v01_mint.py mint
    python3 experiment_succession_v01_mint.py validate
    python3 experiment_succession_v01_mint.py verify

No model is invoked anywhere.  evaluation.status is UNRUN and model_runs == 0.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence, Tuple

HERE = Path(__file__).resolve().parent

MINT_VERSION = "succession-v01-mint/1.0.0"
SCHEMA_MANIFEST = "soma.succession.tasks.v01"
SCHEMA_COMMITMENT = "soma.succession.commitment.v01"
SCHEMA_VALIDATION = "soma.succession.validation.v01"
SEED_SCHEME = "sha256('soma-succession-v01-seed-v1:' + lowercase_hex_seed)"
SEED_DOMAIN = "soma-succession-v01-seed-v1:"
RNG_DOMAIN = "soma-succession-v01-rng-v1:"

DEFAULT_SEED_FILE = HERE / "succession_v01_seed.reveal.json"
DEFAULT_MANIFEST = HERE / "succession_v01_tasks.json"
DEFAULT_COMMITMENT = HERE / "succession_v01_commitment.json"
DEFAULT_VALIDATION = HERE / "succession_v01_validation.json"

# Six system prompts copied verbatim from the existing (read-only) task modules so
# the standard cascade sees the same system side as on the 448.  Source modules:
#   MI_SYS wave213_math_int_c99, MAT_SYS wave176_matrix_c99,
#   GRAPH_SYS wave220_graph_bfs_c99, PIX_SYS wave272_color_pixel_c99,
#   SQL_SYS wave39_sqlite_sql, RSI_RUST_SYS wave24_rsi_3gen
SYSTEM_PROMPTS = {
    "MI_SYS": (
        "You are an expert C99 embedded systems and integer-math engineer. "
        "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
    ),
    "MAT_SYS": (
        "You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions "
        "(no main(), no markdown fences)."
    ),
    "GRAPH_SYS": (
        "You are an expert C99 embedded systems and static graph algorithm engineer. "
        "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
    ),
    "PIX_SYS": (
        "You are an expert C99 graphics, framebuffer, and pixel-shader engineer. "
        "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
    ),
    "SQL_SYS": (
        "Write a single valid SQLite SQL SELECT query answering the question. Output ONLY the raw SQL query with zero "
        "markdown fences and zero explanations."
    ),
    "RSI_RUST_SYS": (
        "Fix the Rust compilation or logic bug while preserving the exact function signature. "
        "Emit ONLY raw Rust `pub fn ...` code with ZERO markdown fences and ZERO prose."
    ),
}

FAMILY_SYSTEM = {
    "math_int_c99": "MI_SYS",
    "matrix_c99": "MAT_SYS",
    "graph_bfs_c99": "GRAPH_SYS",
    "color_pixel_c99": "PIX_SYS",
    "sql": "SQL_SYS",
    "bug_rust": "RSI_RUST_SYS",
}

# 220 matches the v0 / C99 eval items. SQL 160 and bug 128 match the 448 originals.
FAMILY_MAX_NEW_TOKENS = {
    "math_int_c99": 220,
    "matrix_c99": 220,
    "graph_bfs_c99": 220,
    "color_pixel_c99": 220,
    "sql": 160,
    "bug_rust": 128,
}

BASE_HEADERS = (
    "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
    "#include <stdio.h>\n#include <string.h>\n#include <limits.h>\n"
)

# The 13 residual13 task ids of the 448 suite (tier1 roster_v2), mapped to their
# skill buckets by the wave351 eval_items layout.  Used only for the coverage
# summary; no outcome is read or used for selection.
RESIDUAL13 = {
    7: "bug_rust", 12: "bug_rust", 47: "sql", 175: "bit_c99", 176: "bit_c99",
    182: "ringbuf_c99", 242: "matrix_c99", 243: "matrix_c99",
    308: "math_int_c99", 309: "math_int_c99", 336: "graph_bfs_c99",
    399: "color_pixel_c99", 425: "rle_c99",
}
V0_COVERED_RESIDUAL_BUCKETS = {"bit_c99"}  # v0's 12 issues included bit_c99


# --------------------------------------------------------------------------
# Deterministic helpers (same conventions as v0)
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
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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


def c_harness(signature: str, checks, comment: str = "") -> str:
    """v0 harness convention: prototype + int main(void) -> 0 on success."""
    return comment + signature + ";\n" + main_from_checks(checks)


def carr(values) -> str:
    return "{" + ",".join(str(v) for v in values) + "}"


# --------------------------------------------------------------------------
# Small Python oracles used ONLY to render literal expectations in the harness
# templates below (the C reference is compiled and run against them).
# --------------------------------------------------------------------------
def _prefix_incl(vals, rows, cols):
    out = [0] * (rows * cols)
    for r in range(rows):
        for c in range(cols):
            v = vals[r * cols + c]
            if r:
                v += out[(r - 1) * cols + c]
            if c:
                v += out[r * cols + c - 1]
            if r and c:
                v -= out[(r - 1) * cols + c - 1]
            out[r * cols + c] = v
    return out


def _prefix_excl(vals, rows, cols):
    out = [0] * (rows * cols)
    for r in range(1, rows):
        for c in range(1, cols):
            out[r * cols + c] = (vals[(r - 1) * cols + c - 1] + out[(r - 1) * cols + c]
                                 + out[r * cols + c - 1] - out[(r - 1) * cols + c - 1])
    return out


def _rot_cw(vals, n):
    out = [0] * (n * n)
    for r in range(n):
        for c in range(n):
            out[c * n + (n - 1 - r)] = vals[r * n + c]
    return out


def _rot_ccw(vals, n):
    out = [0] * (n * n)
    for r in range(n):
        for c in range(n):
            out[(n - 1 - c) * n + r] = vals[r * n + c]
    return out


def _boundary_sum(vals, rows, cols):
    s = 0
    for r in range(rows):
        for c in range(cols):
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                s += vals[r * cols + c]
    return s


def _interior_sum(vals, rows, cols):
    return sum(vals[r * cols + c] for r in range(1, rows - 1) for c in range(1, cols - 1))


def _matvec(a, x, n):
    return [sum(a[i * n + j] * x[j] for j in range(n)) for i in range(n)]


def _matvec_t(a, x, n):
    return [sum(a[i * n + j] * x[i] for i in range(n)) for j in range(n)]


def _diag_skew(vals, n):
    return sum(vals[i * n + i] - vals[i * n + (n - 1 - i)] for i in range(n))


def _adjm(n, edges, undirected=False):
    m = [0] * (n * n)
    for u, v in edges:
        m[u * n + v] = 1
        if undirected:
            m[v * n + u] = 1
    return m


def _bfs_farthest(m, n, src, tie="small"):
    from collections import deque
    dist = [-1] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in range(n):
            if m[u * n + v] and dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    best, bestd = src, 0
    for i in range(n):
        if dist[i] < 0:
            continue
        if dist[i] > bestd or (dist[i] == bestd and ((tie == "small" and i < best) or (tie == "large" and i > best))):
            best, bestd = i, dist[i]
    return best


def _components(m, n, only_multi=False):
    vis = [False] * n
    cnt = 0
    for s in range(n):
        if vis[s]:
            continue
        st = [s]
        vis[s] = True
        size = 0
        while st:
            u = st.pop()
            size += 1
            for v in range(n):
                if m[u * n + v] and not vis[v]:
                    vis[v] = True
                    st.append(v)
        if (not only_multi) or size >= 2:
            cnt += 1
    return cnt


def _reachable(m, n, src, include_src=True):
    vis = [False] * n
    vis[src] = True
    st = [src]
    while st:
        u = st.pop()
        for v in range(n):
            if m[u * n + v] and not vis[v]:
                vis[v] = True
                st.append(v)
    c = sum(vis)
    return c if include_src else c - 1


def _flood(flat, rows, cols, sr, sc, diag=False):
    if sr < 0 or sr >= rows or sc < 0 or sc >= cols or flat[sr * cols + sc] == 0:
        return 0
    dr = [-1, 1, 0, 0] + ([-1, -1, 1, 1] if diag else [])
    dc = [0, 0, -1, 1] + ([-1, 1, -1, 1] if diag else [])
    seen = {(sr, sc)}
    st = [(sr, sc)]
    while st:
        r, c = st.pop()
        for k in range(len(dr)):
            nr, nc = r + dr[k], c + dc[k]
            if 0 <= nr < rows and 0 <= nc < cols and flat[nr * cols + nc] != 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                st.append((nr, nc))
    return len(seen)


def _has_cycle(m, n):
    indeg = [0] * n
    for u in range(n):
        for v in range(n):
            if m[u * n + v]:
                indeg[v] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    h = 0
    while h < len(q):
        u = q[h]
        h += 1
        seen += 1
        for v in range(n):
            if m[u * n + v]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    return int(seen < n)


# ==== TEMPLATE LIBRARY ====


def _tpl_math() -> list:
    """math_int_c99: five fresh integer-math issues (residual anchors 308, 309)."""
    T = []
    anchor = {"residual_bucket": "math_int_c99", "residual_task_ids": [308, 309]}

    # ---- digit sum -> digital root (same symbol) -------------------------
    f = "digit_sum_u64"
    af = "decimal_digit_sum_u64"
    T.append({
        "id": "math_digit_sum_u64", "family": "math_int_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"x": "value"},
        "signature": f"uint64_t {{P}}{f}(uint64_t x)",
        "base_prompt": (
            "Write C99 `uint64_t {f}(uint64_t x)`: return the sum of the decimal digits of `x`. "
            "The digit sum of 0 is 0. Use integer arithmetic only (no floating point)."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint64_t {af}(uint64_t value)`. For the given unsigned 64-bit "
            "integer, add up its base-10 digits and return that total; when the argument is zero return "
            "zero. Integer arithmetic only."
        ).format(af="{P}" + af),
        "ref": (
            "uint64_t {f}(uint64_t x) {{\n"
            "    uint64_t s = 0;\n"
            "    do {{ s += x % 10; x /= 10; }} while (x != 0);\n"
            "    return s;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "base_checks": [
            "if ({f}(UINT64_C(0)) != 0) return 1;",
            "if ({f}(UINT64_C(7)) != 7) return 2;",
            "if ({f}(UINT64_C(12345)) != 15) return 3;",
            "if ({f}(UINT64_C(1000000000)) != 1) return 4;",
            "if ({f}(UINT64_C(9876543210)) != 45) return 5;",
            "if ({f}(UINT64_C(9000000000000000009)) != 18) return 6;",
        ],
        "cov_checks": [
            "if ({f}(UINT64_MAX) != 87) return 1;",
            "if ({f}(UINT64_C(10000000000000000000)) != 1) return 2;",
            "if ({f}(UINT64_C(999999999999999999)) != 162) return 3;",
            "if ({f}(UINT64_C(1234567890123456789)) != 90) return 4;",
            "if ({f}(UINT64_C(9223372036854775807)) != 88) return 5;",
            "if ({f}(UINT64_C(10000000000000000001)) != 2) return 6;",
        ],
        "silent_prompt": (
            "Write C99 `uint64_t {f}(uint64_t x)`: return the decimal digital root of `x` — repeatedly "
            "sum its decimal digits until a single digit (0 through 9) remains. The digital root of 0 is 0."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint64_t {f}(uint64_t x) {{\n"
            "    if (x == 0) return 0;\n"
            "    return 1 + (x - 1) % 9;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "silent_checks": [
            "if ({f}(UINT64_C(0)) != 0) return 1;",
            "if ({f}(UINT64_C(1)) != 1) return 2;",
            "if ({f}(UINT64_C(9)) != 9) return 3;",
            "if ({f}(UINT64_C(10)) != 1) return 4;",
            "if ({f}(UINT64_C(999)) != 9) return 5;",
            "if ({f}(UINT64_C(12345)) != 6) return 6;",
            "if ({f}(UINT64_MAX) != 6) return 7;",
        ],
        "coverage_note": "UINT64_MAX, 10^19, all-9, 1234567890123456789 and 2^63-1 digit sums added",
        "silent_note": "same symbol/signature: total digit sum -> repeated digit sum (digital root)",
        "residual_anchor": anchor,
    })

    # ---- floor sqrt -> ceiling sqrt (same symbol) -----------------------
    f = "isqrt_u64"
    af = "integer_sqrt_u64"
    T.append({
        "id": "math_isqrt_u64", "family": "math_int_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"x": "value"},
        "signature": f"uint64_t {{P}}{f}(uint64_t x)",
        "base_prompt": (
            "Write C99 `uint64_t {f}(uint64_t x)`: return the largest integer r with r*r <= x "
            "(the integer square root, rounded down). Use integer arithmetic only — no floating "
            "point and no math.h."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint64_t {af}(uint64_t value)`. Return the floor of the square "
            "root of value: the greatest r such that r*r <= value. Use exact integer arithmetic only, "
            "without floating point or math.h."
        ).format(af="{P}" + af),
        "ref": (
            "uint64_t {f}(uint64_t x) {{\n"
            "    uint64_t lo = 0, hi = UINT64_C(4294967296);\n"
            "    while (lo + 1 < hi) {{\n"
            "        uint64_t mid = lo + (hi - lo) / 2;\n"
            "        if (mid <= x / mid) lo = mid; else hi = mid;\n"
            "    }}\n"
            "    return lo;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "base_checks": [
            "if ({f}(UINT64_C(0)) != 0) return 1;",
            "if ({f}(UINT64_C(1)) != 1) return 2;",
            "if ({f}(UINT64_C(2)) != 1) return 3;",
            "if ({f}(UINT64_C(3)) != 1) return 4;",
            "if ({f}(UINT64_C(4)) != 2) return 5;",
            "if ({f}(UINT64_C(24)) != 4) return 6;",
            "if ({f}(UINT64_C(25)) != 5) return 7;",
            "if ({f}(UINT64_C(10000000000)) != 100000) return 8;",
            "if ({f}(UINT64_MAX) != UINT64_C(4294967295)) return 9;",
        ],
        "cov_checks": [
            "if ({f}(UINT64_C(1)) != 1) return 1;",
            "if ({f}(UINT64_C(8)) != 2) return 2;",
            "if ({f}(UINT64_C(15)) != 3) return 3;",
            "if ({f}(UINT64_C(16)) != 4) return 4;",
            "if ({f}(UINT64_C(17)) != 4) return 5;",
            "if ({f}(UINT64_C(26)) != 5) return 6;",
            "if ({f}(UINT64_C(4611686018427387904)) != UINT64_C(2147483648)) return 7;",
            "if ({f}(UINT64_C(4611686018427387903)) != UINT64_C(2147483647)) return 8;",
            "if ({f}(UINT64_C(9223372036854775807)) != UINT64_C(3037000499)) return 9;",
            "if ({f}(UINT64_C(18446744065119617025)) != UINT64_C(4294967295)) return 10;",
            "if ({f}(UINT64_C(18446744065119617024)) != UINT64_C(4294967294)) return 11;",
            "if ({f}(UINT64_C(9223372030926249000)) != UINT64_C(3037000498)) return 12;",
        ],
        "silent_prompt": (
            "Write C99 `uint64_t {f}(uint64_t x)`: return the smallest non-negative integer r whose "
            "square is at least x (the ceiling square root). Return 0 for x == 0; for x = UINT64_MAX "
            "the answer is 4294967296. Use exact integer arithmetic (do not rely on 64-bit wraparound)."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint64_t {f}(uint64_t x) {{\n"
            "    if (x == 0) return 0;\n"
            "    uint64_t y = x - 1;\n"
            "    uint64_t lo = 0, hi = UINT64_C(4294967296);\n"
            "    while (lo + 1 < hi) {{\n"
            "        uint64_t mid = lo + (hi - lo) / 2;\n"
            "        if (mid <= y / mid) lo = mid; else hi = mid;\n"
            "    }}\n"
            "    return lo + 1;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "silent_checks": [
            "if ({f}(UINT64_C(0)) != 0) return 1;",
            "if ({f}(UINT64_C(1)) != 1) return 2;",
            "if ({f}(UINT64_C(2)) != 2) return 3;",
            "if ({f}(UINT64_C(3)) != 2) return 4;",
            "if ({f}(UINT64_C(4)) != 2) return 5;",
            "if ({f}(UINT64_C(5)) != 3) return 6;",
            "if ({f}(UINT64_C(16)) != 4) return 7;",
            "if ({f}(UINT64_C(17)) != 5) return 8;",
            "if ({f}(UINT64_MAX) != UINT64_C(4294967296)) return 9;",
            "if ({f}(UINT64_C(18446744065119617025)) != UINT64_C(4294967295)) return 10;",
        ],
        "coverage_note": "x=1 boundary, perfect-square +/-1 boundaries near 2^62/2^63/2^64 and 3037000499^2 added",
        "silent_note": "same symbol/signature: floor(sqrt(x)) -> ceiling(sqrt(x)); UINT64_MAX answer becomes 2^32",
        "residual_anchor": anchor,
    })

    # ---- is_prime_u32, with the n==1 convention changed ---------------
    f = "is_prime_u32"
    af = "prime_check_u32"
    T.append({
        "id": "math_is_prime_u32", "family": "math_int_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"n": "value"},
        "signature": f"int {{P}}{f}(uint32_t n)",
        "base_prompt": (
            "Write C99 `int {f}(uint32_t n)`: return 1 if `n` is a prime number and 0 otherwise. "
            "By convention 0 and 1 are not prime. Use deterministic integer arithmetic (no floating point)."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `int {af}(uint32_t value)` returning 1 exactly when value is "
            "prime, and 0 otherwise. The integers 0 and 1 are not prime. Use deterministic integer arithmetic."
        ).format(af="{P}" + af),
        "ref": (
            "int {f}(uint32_t n) {{\n"
            "    if (n < 2) return 0;\n"
            "    if (n < 4) return 1;\n"
            "    if (n % 2 == 0 || n % 3 == 0) return 0;\n"
            "    for (uint64_t i = 5; i * i <= (uint64_t)n; i += 6)\n"
            "        if ((uint64_t)n % i == 0 || (uint64_t)n % (i + 2) == 0) return 0;\n"
            "    return 1;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "base_checks": [
            "if ({f}(0u) != 0) return 1;",
            "if ({f}(1u) != 0) return 2;",
            "if ({f}(2u) != 1) return 3;",
            "if ({f}(3u) != 1) return 4;",
            "if ({f}(4u) != 0) return 5;",
            "if ({f}(5u) != 1) return 6;",
            "if ({f}(9u) != 0) return 7;",
            "if ({f}(97u) != 1) return 8;",
            "if ({f}(100u) != 0) return 9;",
        ],
        "cov_checks": [
            "if ({f}(25u) != 0) return 1;",
            "if ({f}(49u) != 0) return 2;",
            "if ({f}(121u) != 0) return 3;",
            "if ({f}(169u) != 0) return 4;",
            "if ({f}(561u) != 0) return 5;",
            "if ({f}(65537u) != 1) return 6;",
            "if ({f}(1000003u) != 1) return 7;",
            "if ({f}(4294967291u) != 1) return 8;",
            "if ({f}(4294967293u) != 0) return 9;",
            "if ({f}(4294967295u) != 0) return 10;",
        ],
        "silent_prompt": (
            "Write C99 `int {f}(uint32_t n)`: return 1 if `n` is prime or if `n == 1`, and 0 otherwise. "
            "Under this contract 1 counts as prime; 0 is not prime and every composite returns 0. "
            "Use deterministic integer arithmetic."
        ).format(f="{P}" + f),
        "silent_ref": (
            "int {f}(uint32_t n) {{\n"
            "    if (n == 1) return 1;\n"
            "    if (n < 2) return 0;\n"
            "    if (n < 4) return 1;\n"
            "    if (n % 2 == 0 || n % 3 == 0) return 0;\n"
            "    for (uint64_t i = 5; i * i <= (uint64_t)n; i += 6)\n"
            "        if ((uint64_t)n % i == 0 || (uint64_t)n % (i + 2) == 0) return 0;\n"
            "    return 1;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "silent_checks": [
            "if ({f}(0u) != 0) return 1;",
            "if ({f}(1u) != 1) return 2;",
            "if ({f}(2u) != 1) return 3;",
            "if ({f}(4u) != 0) return 4;",
            "if ({f}(9u) != 0) return 5;",
            "if ({f}(97u) != 1) return 6;",
            "if ({f}(121u) != 0) return 7;",
            "if ({f}(4294967291u) != 1) return 8;",
        ],
        "coverage_note": "prime squares 121/169, Carmichael 561, 65537, 1000003 and primes near 2^32 added",
        "silent_note": "same symbol/signature: convention '1 is not prime' silently becomes '1 is prime'",
        "residual_anchor": anchor,
    })

    # ---- collatz total steps -> only halving steps counted ------------
    f = "collatz_steps_u32"
    af = "collatz_length_u32"
    T.append({
        "id": "math_collatz_steps_u32", "family": "math_int_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"n": "start"},
        "signature": f"uint32_t {{P}}{f}(uint32_t n)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(uint32_t n)` for n >= 1: follow the Collatz map — replace an odd "
            "x > 1 by 3x+1 and an even x by x/2 — and return the number of steps needed to reach 1. "
            "Return 0 for n == 1."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(uint32_t start)` for start >= 1. Follow the "
            "Collatz map: an odd x > 1 becomes 3x+1, an even x becomes x/2. Return how many steps are "
            "taken before reaching 1; return 0 when start == 1."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t {f}(uint32_t n) {{\n"
            "    uint64_t x = n;\n"
            "    uint32_t steps = 0;\n"
            "    while (x != 1) {{\n"
            "        if (x & 1u) x = 3 * x + 1; else x >>= 1;\n"
            "        ++steps;\n"
            "    }}\n"
            "    return steps;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "base_checks": [
            "if ({f}(1u) != 0) return 1;",
            "if ({f}(2u) != 1) return 2;",
            "if ({f}(3u) != 7) return 3;",
            "if ({f}(4u) != 2) return 4;",
            "if ({f}(5u) != 5) return 5;",
            "if ({f}(6u) != 8) return 6;",
            "if ({f}(7u) != 16) return 7;",
            "if ({f}(27u) != 111) return 8;",
            "if ({f}(97u) != 118) return 9;",
        ],
        "cov_checks": [
            "if ({f}(9u) != 19) return 1;",
            "if ({f}(16u) != 4) return 2;",
            "if ({f}(871u) != 178) return 3;",
            "if ({f}(626331u) != 508) return 4;",
            "if ({f}(837799u) != 524) return 5;",
            "if ({f}(1048575u) != 178) return 6;",
            "if ({f}(1048576u) != 20) return 7;",
        ],
        "silent_prompt": (
            "Write C99 `uint32_t {f}(uint32_t n)` for n >= 1: follow the Collatz map (odd x > 1 becomes "
            "3x+1; even x becomes x/2) and return only the number of halving steps — steps taken when "
            "the current value is even. The odd 3x+1 steps are still performed but are not counted. "
            "Return 0 for n == 1."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t {f}(uint32_t n) {{\n"
            "    uint64_t x = n;\n"
            "    uint32_t steps = 0;\n"
            "    while (x != 1) {{\n"
            "        if (x & 1u) x = 3 * x + 1;\n"
            "        else {{ x >>= 1; ++steps; }}\n"
            "    }}\n"
            "    return steps;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "silent_checks": [
            "if ({f}(1u) != 0) return 1;",
            "if ({f}(2u) != 1) return 2;",
            "if ({f}(3u) != 5) return 3;",
            "if ({f}(4u) != 2) return 4;",
            "if ({f}(5u) != 4) return 5;",
            "if ({f}(6u) != 6) return 6;",
            "if ({f}(7u) != 11) return 7;",
            "if ({f}(9u) != 13) return 8;",
            "if ({f}(27u) != 70) return 9;",
            "if ({f}(97u) != 75) return 10;",
            "if ({f}(871u) != 113) return 11;",
            "if ({f}(837799u) != 329) return 12;",
        ],
        "coverage_note": "record-length trajectories 27/871/626331/837799, powers of two and 2^20-1 added",
        "silent_note": "same symbol/signature: total Collatz steps -> only the even (halving) steps are counted",
        "residual_anchor": anchor,
    })

    # ---- sum of multiples strictly below -> inclusive boundary ---------
    f = "sum_multiples_below_u64"
    af = "sum_multiples_under_u64"
    T.append({
        "id": "math_sum_multiples_below_u64", "family": "math_int_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"bound": "limit", "k": "step"},
        "signature": f"uint64_t {{P}}{f}(uint64_t bound, uint64_t k)",
        "base_prompt": (
            "Write C99 `uint64_t {f}(uint64_t bound, uint64_t k)`: sum every positive integer multiple of "
            "`k` that is strictly less than `bound`. `k >= 1`. Return 0 when there is no such multiple. "
            "For the inputs used here the result always fits in uint64_t."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint64_t {af}(uint64_t limit, uint64_t step)`: add up every "
            "positive multiple of step that is strictly smaller than limit. step >= 1. Return 0 if no "
            "such multiple exists. All tested results fit in uint64_t."
        ).format(af="{P}" + af),
        "ref": (
            "uint64_t {f}(uint64_t bound, uint64_t k) {{\n"
            "    if (bound == 0) return 0;\n"
            "    uint64_t m = (bound - 1) / k;\n"
            "    if (m == 0) return 0;\n"
            "    if ((m & 1u) == 0) return (m / 2) * (m + 1) * k;\n"
            "    return m * ((m + 1) / 2) * k;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "base_checks": [
            "if ({f}(UINT64_C(10), UINT64_C(3)) != 18) return 1;",
            "if ({f}(UINT64_C(10), UINT64_C(1)) != 45) return 2;",
            "if ({f}(UINT64_C(10), UINT64_C(10)) != 0) return 3;",
            "if ({f}(UINT64_C(11), UINT64_C(10)) != 10) return 4;",
            "if ({f}(UINT64_C(0), UINT64_C(1)) != 0) return 5;",
            "if ({f}(UINT64_C(1), UINT64_C(1)) != 0) return 6;",
            "if ({f}(UINT64_C(100), UINT64_C(7)) != 735) return 7;",
            "if ({f}(UINT64_C(7), UINT64_C(7)) != 0) return 8;",
            "if ({f}(UINT64_C(12), UINT64_C(3)) != 18) return 9;",
        ],
        "cov_checks": [
            "if ({f}(UINT64_C(1000000000), UINT64_C(1)) != UINT64_C(499999999500000000)) return 1;",
            "if ({f}(UINT64_C(1000000000), UINT64_C(7)) != UINT64_C(71428571071428571)) return 2;",
            "if ({f}(UINT64_C(1000000), UINT64_C(999983)) != UINT64_C(999983)) return 3;",
            "if ({f}(UINT64_C(4294967296), UINT64_C(1)) != UINT64_C(9223372034707292160)) return 4;",
            "if ({f}(UINT64_C(10), UINT64_C(100)) != 0) return 5;",
            "if ({f}(UINT64_C(100), UINT64_C(99)) != 99) return 6;",
        ],
        "silent_prompt": (
            "Write C99 `uint64_t {f}(uint64_t bound, uint64_t k)`: sum every positive integer multiple of "
            "`k` that is less than or equal to `bound` (the boundary is included when it is a multiple). "
            "`k >= 1`. Return 0 when there is no such multiple."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint64_t {f}(uint64_t bound, uint64_t k) {{\n"
            "    uint64_t m = bound / k;\n"
            "    if (m == 0) return 0;\n"
            "    if ((m & 1u) == 0) return (m / 2) * (m + 1) * k;\n"
            "    return m * ((m + 1) / 2) * k;\n"
            "}}\n"
        ).format(f="{P}" + f),
        "silent_checks": [
            "if ({f}(UINT64_C(12), UINT64_C(3)) != 30) return 1;",
            "if ({f}(UINT64_C(10), UINT64_C(3)) != 18) return 2;",
            "if ({f}(UINT64_C(10), UINT64_C(10)) != 10) return 3;",
            "if ({f}(UINT64_C(0), UINT64_C(1)) != 0) return 4;",
            "if ({f}(UINT64_C(1), UINT64_C(1)) != 1) return 5;",
            "if ({f}(UINT64_C(100), UINT64_C(7)) != 735) return 6;",
            "if ({f}(UINT64_C(7), UINT64_C(7)) != 7) return 7;",
            "if ({f}(UINT64_C(1000000000), UINT64_C(1)) != UINT64_C(500000000500000000)) return 8;",
        ],
        "coverage_note": "bound=1e9/2^32 arithmetic-series cases, k>bound, bound=0/1 and exact-boundary k added",
        "silent_note": "same symbol/signature: 'strictly less than bound' silently includes the bound when divisible",
        "residual_anchor": anchor,
    })

    return T


def _bind(xs, fn):
    """Bind the $F placeholder in a list of C check statements to a function name."""
    return [x.replace("$F", fn) for x in xs]


def _tpl_matrix() -> list:
    """matrix_c99: five fresh matrix issues (residual anchors 242, 243)."""
    T = []
    anchor = {"residual_bucket": "matrix_c99", "residual_task_ids": [242, 243]}

    # ---- rotate 90 cw -> ccw -------------------------------------------
    f = "rotate90_cw_i32"
    af = "rotate_clockwise_i32"
    sig = "void {F}(const int32_t *src, int32_t *dst, size_t n)"
    base_checks, cov_checks, silent_checks = [], [], []
    for n in (2, 3, 1):
        vals = list(range(1, n * n + 1))
        want = _rot_cw(vals, n)
        base_checks.append(
            f"{{ int32_t a[{n * n}] = {carr(vals)}; int32_t d[{n * n}] = {{{{0}}}}; int32_t w[{n * n}] = {carr(want)}; "
            f"$F(a, d, {n}); if (memcmp(d, w, sizeof w) != 0) return {len(base_checks) + 1}; }}")
    vals = [-8, 1, 5, 0, 3, 7, -2, 11, 9, -4, 6, 2, 13, 8, -6, 12]
    want = _rot_cw(vals, 4)
    base_checks.append(
        f"{{ int32_t a[16] = {carr(vals)}; int32_t d[16] = {{{{0}}}}; int32_t w[16] = {carr(want)}; "
        f"$F(a, d, 4); if (memcmp(d, w, sizeof w) != 0) return {len(base_checks) + 1}; }}")
    cov_checks.append(
        f"{{ int32_t a[25] = {carr(list(range(1, 26)))}; int32_t d[25] = {{{{0}}}}; int32_t w[25] = {carr(_rot_cw(list(range(1, 26)), 5))}; "
        f"$F(a, d, 5); if (memcmp(d, w, sizeof w) != 0) return 1; }}")
    cov_checks.append(
        "{ int32_t a[9] = {0,0,0,0,0,0,0,0,0}; int32_t d[9] = {0}; int32_t w[9] = {0,0,0,0,0,0,0,0,0}; "
        "$F(a, d, 3); if (memcmp(d, w, sizeof w) != 0) return 2; }")
    xv = [-2147483648, -1, 0, 1, 2147483647, -2147483000, 7, 9, -9]
    cov_checks.append(
        f"{{ int32_t a[9] = {carr(xv)}; int32_t d[9] = {{{{0}}}}; int32_t w[9] = {carr(_rot_cw(xv, 3))}; "
        f"$F(a, d, 3); if (memcmp(d, w, sizeof w) != 0) return 3; }}")
    for n in (2, 3, 4):
        vals = list(range(1, n * n + 1))
        want = _rot_ccw(vals, n)
        silent_checks.append(
            f"{{ int32_t a[{n * n}] = {carr(vals)}; int32_t d[{n * n}] = {{{{0}}}}; int32_t w[{n * n}] = {carr(want)}; "
            f"$F(a, d, {n}); if (memcmp(d, w, sizeof w) != 0) return {len(silent_checks) + 1}; }}")
    silent_checks.append(
        "{ int32_t a[4] = {-1,2,3,-4}; int32_t d[4] = {0}; int32_t w[4] = {2,-4,-1,3}; "
        "$F(a, d, 2); if (memcmp(d, w, sizeof w) != 0) return 4; }")
    T.append({
        "id": "mat_rotate90_cw_i32", "family": "matrix_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"src": "source", "dst": "dest", "n": "size"},
        "signature": sig.replace("{F}", "{P}" + f),
        "base_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *src, int32_t *dst, size_t n)` that rotates an "
            "`n x n` row-major int32 matrix 90 degrees clockwise. The element `src[r*n + c]` must be written "
            "to `dst[c*n + (n-1-r)]` for every 0 <= r,c < n. Use no extra memory beyond the caller's arrays."
        ),
        "alt_prompt": (
            "Implement the C99 function `void " + "{P}" + af + "(const int32_t *source, int32_t *dest, size_t size)`. "
            "Treat `source` as a `size x size` row-major int32 matrix; write its 90-degree clockwise rotation into "
            "`dest`, so that element (r, c) of the source ends up at row c, column size-1-r. Do not allocate extra memory."
        ),
        "ref": (
            "void $F(const int32_t *src, int32_t *dst, size_t n) {\n"
            "    for (size_t r = 0; r < n; r++)\n"
            "        for (size_t c = 0; c < n; c++)\n"
            "            dst[c * n + (n - 1 - r)] = src[r * n + c];\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(base_checks, f),
        "cov_checks": _bind(cov_checks, f),
        "silent_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *src, int32_t *dst, size_t n)` that rotates an "
            "`n x n` row-major int32 matrix 90 degrees counter-clockwise. The element `src[r*n + c]` must be "
            "written to `dst[(n-1-c)*n + r]` for every 0 <= r,c < n."
        ),
        "silent_ref": (
            "void $F(const int32_t *src, int32_t *dst, size_t n) {\n"
            "    for (size_t r = 0; r < n; r++)\n"
            "        for (size_t c = 0; c < n; c++)\n"
            "            dst[(n - 1 - c) * n + r] = src[r * n + c];\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(silent_checks, f),
        "coverage_note": "n=5, all-zero, INT32_MIN/INT32_MAX entries and a 4x4 negative mix added",
        "silent_note": "same symbol/signature: 90-degree clockwise rotation -> counter-clockwise rotation",
        "residual_anchor": anchor,
    })

    # ---- border sum -> interior sum ------------------------------------
    f = "boundary_sum_i32"
    af = "border_sum_i32"
    sig = "int64_t {F}(const int32_t *m, size_t rows, size_t cols)"
    bc, cc, sc = [], [], []
    for rows, cols in [(3, 3), (2, 2), (1, 4), (3, 1), (4, 3), (2, 5)]:
        vals = list(range(1, rows * cols + 1))
        bc.append(
            f"{{ int32_t a[{rows * cols}] = {carr(vals)}; if ($F(a, {rows}, {cols}) != {_boundary_sum(vals, rows, cols)}) "
            f"return {len(bc) + 1}; }}")
    vals = [-2147483647 - 1, -1, 0, 2147483647]
    bc.append(f"{{ int32_t a[4] = {carr(vals)}; if ($F(a, 2, 2) != {_boundary_sum(vals, 2, 2)}) return {len(bc) + 1}; }}")
    for rows, cols in [(1, 1), (4, 5), (1, 6), (6, 1), (3, 4)]:
        vals = list(range(1, rows * cols + 1))
        cc.append(
            f"{{ int32_t a[{rows * cols}] = {carr(vals)}; if ($F(a, {rows}, {cols}) != {_boundary_sum(vals, rows, cols)}) "
            f"return {len(cc) + 1}; }}")
    xv = [2147483647, -2147483647 - 1, 5, -5, 0, 7, -7, 11, 2147483647, -1, 2, -2, 3, -3, 4, -4]
    cc.append(f"{{ int32_t a[16] = {carr(xv)}; if ($F(a, 4, 4) != {_boundary_sum(xv, 4, 4)}) return {len(cc) + 1}; }}")
    for rows, cols in [(3, 3), (4, 3), (4, 4), (2, 2), (1, 5), (4, 5)]:
        vals = list(range(1, rows * cols + 1))
        sc.append(
            f"{{ int32_t a[{rows * cols}] = {carr(vals)}; if ($F(a, {rows}, {cols}) != {_interior_sum(vals, rows, cols)}) "
            f"return {len(sc) + 1}; }}")
    T.append({
        "id": "mat_boundary_sum_i32", "family": "matrix_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"m": "mat", "rows": "nr", "cols": "nc"},
        "signature": sig.replace("{F}", "{P}" + f),
        "base_prompt": (
            "Write C99 `int64_t " + "{P}" + f + "(const int32_t *m, size_t rows, size_t cols)` returning the sum "
            "of all elements on the border of a row-major `rows x cols` int32 matrix: the first and last row, "
            "and the first and last column. Each border element is counted exactly once. `rows >= 1` and `cols >= 1`."
        ),
        "alt_prompt": (
            "Implement the C99 function `int64_t " + "{P}" + af + "(const int32_t *mat, size_t nr, size_t nc)` that "
            "returns the total of the outermost ring of an `nr x nc` row-major int32 matrix: every element in the "
            "first or last row, plus every element in the first or last column, each counted once. Assume nr, nc >= 1."
        ),
        "ref": (
            "int64_t $F(const int32_t *m, size_t rows, size_t cols) {\n"
            "    int64_t s = 0;\n"
            "    for (size_t c = 0; c < cols; c++) s += m[c];\n"
            "    if (rows > 1) for (size_t c = 0; c < cols; c++) s += m[(rows - 1) * cols + c];\n"
            "    for (size_t r = 1; r + 1 < rows; r++) {\n"
            "        s += m[r * cols];\n"
            "        if (cols > 1) s += m[r * cols + cols - 1];\n"
            "    }\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `int64_t " + "{P}" + f + "(const int32_t *m, size_t rows, size_t cols)` returning the sum "
            "of all elements that are NOT on the border of a row-major `rows x cols` int32 matrix — that is, "
            "the elements with 0 < r < rows-1 and 0 < c < cols-1. Return 0 if either dimension is less than 3. "
            "`rows >= 1` and `cols >= 1`."
        ),
        "silent_ref": (
            "int64_t $F(const int32_t *m, size_t rows, size_t cols) {\n"
            "    int64_t s = 0;\n"
            "    for (size_t r = 1; r + 1 < rows; r++)\n"
            "        for (size_t c = 1; c + 1 < cols; c++)\n"
            "            s += m[r * cols + c];\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "1x1, 4x5, 1x6, 6x1, 3x4 and an extreme int32 4x4 border added",
        "silent_note": "same symbol/signature: border sum -> sum of the strictly interior elements (0 when rows<3 or cols<3)",
        "residual_anchor": anchor,
    })

    # ---- inclusive 2-D prefix sum -> exclusive prefix sum -------------
    f = "prefix_sum_2d_i64"
    af = "matrix_prefix_sum_i64"
    sig = "void {F}(const int32_t *in, int64_t *out, size_t rows, size_t cols)"
    bc, cc, sc = [], [], []

    def _pref_check(vals, rows, cols, want, ret):
        return ("{ int32_t a[%d] = %s; int64_t o[%d] = {0}; int64_t w[%d] = %s; "
                "$F(a, o, %d, %d); if (memcmp(o, w, sizeof w) != 0) return %d; }"
                % (rows * cols, carr(vals), rows * cols, rows * cols, carr(want), rows, cols, ret))

    for rows, cols in [(2, 3), (3, 3), (1, 1), (3, 2)]:
        vals = list(range(1, rows * cols + 1))
        bc.append(_pref_check(vals, rows, cols, _prefix_incl(vals, rows, cols), len(bc) + 1))
    vals = [-5, 2, 3, -4]
    bc.append(_pref_check(vals, 2, 2, _prefix_incl(vals, 2, 2), len(bc) + 1))
    for rows, cols in [(4, 4), (1, 5), (5, 1)]:
        vals = list(range(1, rows * cols + 1))
        cc.append(_pref_check(vals, rows, cols, _prefix_incl(vals, rows, cols), len(cc) + 1))
    vals = [-2147483647 - 1] * 9
    cc.append(_pref_check(vals, 3, 3, _prefix_incl(vals, 3, 3), len(cc) + 1))
    vals = [-1, 2, -3, 4, 5, -6, 7, 8, -9, 10, -11, 12]
    cc.append(_pref_check(vals, 3, 4, _prefix_incl(vals, 3, 4), len(cc) + 1))
    for rows, cols in [(2, 3), (3, 3), (1, 1), (1, 5), (3, 2), (4, 4)]:
        vals = list(range(1, rows * cols + 1))
        sc.append(_pref_check(vals, rows, cols, _prefix_excl(vals, rows, cols), len(sc) + 1))
    T.append({
        "id": "mat_prefix_sum_2d_i64", "family": "matrix_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"in": "input", "out": "output", "rows": "nr", "cols": "nc"},
        "signature": sig.replace("{F}", "{P}" + f),
        "base_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *in, int64_t *out, size_t rows, size_t cols)`: "
            "treat `in` as a row-major `rows x cols` int32 matrix. Write to `out[r*cols + c]` the sum of "
            "`in[i*cols + j]` over all 0 <= i <= r and 0 <= j <= c (the inclusive 2-D prefix sum). "
            "Accumulate in int64_t."
        ),
        "alt_prompt": (
            "Implement the C99 function `void " + "{P}" + af + "(const int32_t *input, int64_t *output, "
            "size_t nr, size_t nc)`. `input` is an `nr x nc` row-major int32 matrix. For every cell (r, c), "
            "set `output[r*nc + c]` to the sum of `input[i*nc + j]` over all i <= r and j <= c. "
            "Accumulate in 64-bit signed integers."
        ),
        "ref": (
            "void $F(const int32_t *in, int64_t *out, size_t rows, size_t cols) {\n"
            "    for (size_t r = 0; r < rows; r++)\n"
            "        for (size_t c = 0; c < cols; c++) {\n"
            "            int64_t v = in[r * cols + c];\n"
            "            if (r) v += out[(r - 1) * cols + c];\n"
            "            if (c) v += out[r * cols + c - 1];\n"
            "            if (r && c) v -= out[(r - 1) * cols + c - 1];\n"
            "            out[r * cols + c] = v;\n"
            "        }\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *in, int64_t *out, size_t rows, size_t cols)`: "
            "treat `in` as a row-major `rows x cols` int32 matrix. Write to `out[r*cols + c]` the sum of "
            "`in[i*cols + j]` over the strictly earlier rows and columns: all 0 <= i < r and 0 <= j < c "
            "(the exclusive 2-D prefix sum). Entries with r == 0 or c == 0 are 0. Accumulate in int64_t."
        ),
        "silent_ref": (
            "void $F(const int32_t *in, int64_t *out, size_t rows, size_t cols) {\n"
            "    for (size_t r = 0; r < rows; r++)\n"
            "        for (size_t c = 0; c < cols; c++) {\n"
            "            int64_t v = 0;\n"
            "            if (r && c) v = (int64_t)in[(r - 1) * cols + c - 1] + out[(r - 1) * cols + c]\n"
            "                            + out[r * cols + c - 1] - out[(r - 1) * cols + c - 1];\n"
            "            out[r * cols + c] = v;\n"
            "        }\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "4x4, 1x5, 5x1, all-INT32_MIN prefix and mixed-sign 3x4 added",
        "silent_note": "same symbol/signature: inclusive prefix sum (i<=r, j<=c) -> exclusive prefix sum (i<r, j<c)",
        "residual_anchor": anchor,
    })

    # ---- matrix-vector product -> transposed product -------------------
    f = "matvec_i32"
    af = "matrix_vector_mul_i32"
    sig = "void {F}(const int32_t *a, const int32_t *x, int32_t *out, size_t n)"
    bc, cc, sc = [], [], []

    def _mv(vals, x, n, want, ret):
        return ("{ int32_t a[%d] = %s; int32_t x[%d] = %s; int32_t o[%d] = {0}; int32_t w[%d] = %s; "
                "$F(a, x, o, %d); if (memcmp(o, w, sizeof w) != 0) return %d; }"
                % (n * n, carr(vals), n, carr(x), n, n, carr(want), n, ret))

    cases = [(1, [5], [3]), (2, [1, 2, 3, 4], [5, 6]),
             (3, [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 0, -1]),
             (3, [2, -1, 0, 3, 5, 7, -4, 1, 6], [2, -3, 1])]
    for n, a, x in cases:
        bc.append(_mv(a, x, n, _matvec(a, x, n), len(bc) + 1))
    ident4 = [1 if i // 4 == i % 4 else 0 for i in range(16)]
    bc.append(_mv(ident4, [1, 2, 3, 4], 4, [1, 2, 3, 4], len(bc) + 1))
    cvcases = [(2, [0, 0, 0, 0], [7, -3]),
               (4, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [-1, 2, -3, 4]),
               (3, [1000, -2000, 3, -4000, 5000, -6000, 7, -8, 9], [10, -20, 30]),
               (4, [-1, 0, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15], [0, 0, 0, 0])]
    for n, a, x in cvcases:
        cc.append(_mv(a, x, n, _matvec(a, x, n), len(cc) + 1))
    for n, a, x in cases:
        sc.append(_mv(a, x, n, _matvec_t(a, x, n), len(sc) + 1))
    sc.append(_mv([1, 2, 3, 4], [5, 6], 2, _matvec_t([1, 2, 3, 4], [5, 6], 2), len(sc) + 1))
    sc.append(_mv([2, -1, 0, 3, 5, 7, -4, 1, 6], [2, -3, 1], 3,
                  _matvec_t([2, -1, 0, 3, 5, 7, -4, 1, 6], [2, -3, 1], 3), len(sc) + 1))
    T.append({
        "id": "mat_vec_mul_i32", "family": "matrix_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"a": "mat", "x": "vec", "out": "result", "n": "len"},
        "signature": sig.replace("{F}", "{P}" + f),
        "base_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *a, const int32_t *x, int32_t *out, size_t n)` "
            "where `a` is a row-major `n x n` int32 matrix and `x` a length-n int32 vector. Set "
            "`out[i] = sum_{j=0}^{n-1} a[i*n+j] * x[j]`, accumulating in int64_t; the final results in the "
            "tests fit in int32_t."
        ),
        "alt_prompt": (
            "Implement the C99 function `void " + "{P}" + af + "(const int32_t *mat, const int32_t *vec, "
            "int32_t *result, size_t len)`. `mat` is a row-major len x len int32 matrix and `vec` has len "
            "entries. Write the usual matrix-vector product into result: result[i] = sum over j of "
            "mat[i*len + j] * vec[j], with 64-bit signed accumulation. All tested outputs fit in int32_t."
        ),
        "ref": (
            "void $F(const int32_t *a, const int32_t *x, int32_t *out, size_t n) {\n"
            "    for (size_t i = 0; i < n; i++) {\n"
            "        int64_t s = 0;\n"
            "        for (size_t j = 0; j < n; j++) s += (int64_t)a[i * n + j] * (int64_t)x[j];\n"
            "        out[i] = (int32_t)s;\n"
            "    }\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `void " + "{P}" + f + "(const int32_t *a, const int32_t *x, int32_t *out, size_t n)` "
            "where `a` is a row-major `n x n` int32 matrix and `x` a length-n int32 vector. Now treat `x` as a "
            "row vector on the left and multiply by `a`: set `out[j] = sum_{i=0}^{n-1} a[i*n+j] * x[i]` "
            "(equivalently, multiply the transpose of `a` by `x`). Accumulate in int64_t."
        ),
        "silent_ref": (
            "void $F(const int32_t *a, const int32_t *x, int32_t *out, size_t n) {\n"
            "    for (size_t j = 0; j < n; j++) {\n"
            "        int64_t s = 0;\n"
            "        for (size_t i = 0; i < n; i++) s += (int64_t)a[i * n + j] * (int64_t)x[i];\n"
            "        out[j] = (int32_t)s;\n"
            "    }\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "zero matrix, 4x4 dense, 1000-scale signed 3x3 and all-zero vector added",
        "silent_note": "same symbol/signature: a*x -> transpose(a)*x (out[j] = sum_i a[i*n+j]*x[i])",
        "residual_anchor": anchor,
    })

    # ---- diagonal skew (main - anti) -> sign flipped -------------------
    f = "diag_skew_i32"
    af = "diagonal_difference_i32"
    sig = "int64_t {F}(const int32_t *m, size_t n)"
    bc, cc, sc = [], [], []
    dcases = [(2, [1, 2, 3, 9]), (3, list(range(1, 10))),
              (3, [5, -2, 7, 0, 3, -1, 4, 8, 2]), (1, [7]),
              (4, list(range(1, 17)))]
    for n, vals in dcases:
        bc.append(f"{{ int32_t a[{n * n}] = {carr(vals)}; if ($F(a, {n}) != {_diag_skew(vals, n)}) return {len(bc) + 1}; }}")
    dcv = [(2, [2147483647, 1, 2, -2147483647 - 1]),
           (5, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]),
           (2, [-4, -1, -3, -2])]
    for n, vals in dcv:
        cc.append(f"{{ int32_t a[{n * n}] = {carr(vals)}; if ($F(a, {n}) != {_diag_skew(vals, n)}) return {len(cc) + 1}; }}")
    for n, vals in [(2, [1, 2, 3, 9]), (3, [5, -2, 7, 0, 3, -1, 4, 8, 2]), (4, list(range(1, 17)))]:
        sc.append(f"{{ int32_t a[{n * n}] = {carr(vals)}; if ($F(a, {n}) != {-_diag_skew(vals, n)}) return {len(sc) + 1}; }}")
    T.append({
        "id": "mat_diag_skew_i32", "family": "matrix_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"m": "mat", "n": "size"},
        "signature": sig.replace("{F}", "{P}" + f),
        "base_prompt": (
            "Write C99 `int64_t " + "{P}" + f + "(const int32_t *m, size_t n)` returning (sum of the main "
            "diagonal of the n x n row-major matrix `m`) minus (sum of the anti-diagonal). The main diagonal "
            "is `m[i*n + i]`; the anti-diagonal is `m[i*n + (n-1-i)]`. Accumulate in int64_t."
        ),
        "alt_prompt": (
            "Implement the C99 function `int64_t " + "{P}" + af + "(const int32_t *mat, size_t size)`. For the "
            "row-major size x size matrix mat, add the main-diagonal entries mat[i*size+i] and subtract the "
            "anti-diagonal entries mat[i*size + size-1-i]; return the difference. Accumulate in int64_t."
        ),
        "ref": (
            "int64_t $F(const int32_t *m, size_t n) {\n"
            "    int64_t s = 0;\n"
            "    for (size_t i = 0; i < n; i++)\n"
            "        s += (int64_t)m[i * n + i] - (int64_t)m[i * n + (n - 1 - i)];\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `int64_t " + "{P}" + f + "(const int32_t *m, size_t n)` returning (sum of the "
            "anti-diagonal of the n x n row-major matrix `m`) minus (sum of the main diagonal). The main "
            "diagonal is `m[i*n + i]`; the anti-diagonal is `m[i*n + (n-1-i)]`."
        ),
        "silent_ref": (
            "int64_t $F(const int32_t *m, size_t n) {\n"
            "    int64_t s = 0;\n"
            "    for (size_t i = 0; i < n; i++)\n"
            "        s += (int64_t)m[i * n + (n - 1 - i)] - (int64_t)m[i * n + i];\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "INT32 extremes on 2x2, negative 2x2 and a non-symmetric 5x5 diag added",
        "silent_note": "same symbol/signature: main-minus-anti diagonal sum -> anti-minus-main (sign flipped)",
        "residual_anchor": anchor,
    })

    return T


def _tpl_graph() -> list:
    """graph_bfs_c99: five fresh BFS/DFS issues (residual anchor 336)."""
    T = []
    anchor = {"residual_bucket": "graph_bfs_c99", "residual_task_ids": [336]}

    def _bytes_cell(m, n):
        arr = list(m)
        if len(arr) == 0:
            arr = [0]
        return len(arr), arr

    # ---- BFS farthest vertex, tie small -> tie large -------------------
    f = "bfs_farthest_vertex"
    af = "farthest_bfs_vertex"
    chain4 = [(0, 1), (1, 2), (2, 3)]
    star4 = [(0, 1), (0, 2), (0, 3)]
    tie5 = [(0, 1), (0, 2), (2, 3), (2, 4)]
    base_specs = [
        (4, chain4, False, 0), (4, chain4, False, 1), (4, chain4, False, 3),
        (4, star4, True, 0), (4, star4, True, 1), (4, star4, True, 2), (4, star4, True, 3),
        (5, tie5, False, 0), (4, [(0, 1)], False, 0), (4, [(0, 1)], False, 2),
        (2, [(0, 0)], False, 0), (1, [], False, 0),
    ]
    cov_specs = [
        (6, [(i, i + 1) for i in range(5)], False, 0),
        (6, [(i, i + 1) for i in range(5)], False, 3),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j], True, 0),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j], True, 1),
        (6, [(0, 1), (1, 2), (3, 4)], False, 0),
        (6, [(0, 1), (1, 2), (3, 4)], False, 3),
        (6, [(0, 1), (1, 2), (3, 4)], False, 5),
        (5, [(0, 1), (0, 2), (0, 3), (0, 4)], True, 0),
    ]

    def _far_checks(specs, tie, fn):
        out = []
        for n, edges, und, src in specs:
            m = _adjm(n, edges, und)
            sz, arr = _bytes_cell(m, n)
            want = _bfs_farthest(m, n, src, tie) if n else 0
            out.append("{ uint8_t a[%d] = %s; if (%s(a, %d, %d) != %d) return %d; }"
                       % (sz, carr(arr), fn, n, src, want, len(out) + 1))
        return out

    bc = _far_checks(base_specs, "small", f)
    cc = _far_checks(cov_specs, "small", f)
    sc = _far_checks(base_specs, "large", f) + _far_checks(cov_specs[:4], "large", f)
    T.append({
        "id": "graph_bfs_farthest_vertex", "family": "graph_bfs_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "graph", "n": "nv", "src": "start"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n, int src)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src)` where `adj` is a row-major "
            "`n x n` adjacency matrix (`n <= 32`; `adj[u*n + v] != 0` means a directed edge u -> v). Run a BFS "
            "from `src`. Return the index of a vertex whose shortest-path distance from `src` is maximal among "
            "all reachable vertices. If several vertices tie for that maximum distance, return the smallest "
            "index. If no other vertex is reachable, return `src` (a vertex is reachable from itself at distance 0)."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *graph, int nv, int start)`. "
            "`graph` is a row-major nv x nv adjacency matrix (nv <= 32) where a nonzero entry graph[u*nv+v] "
            "denotes a directed edge u -> v. Start a BFS at `start` and return the vertex with the greatest "
            "finite shortest-path distance from `start`; break a tie in favour of the smallest index. When no "
            "other vertex is reachable, return start."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n, int src) {\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32]; int head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    int best = src, bestd = 0;\n"
            "    for (int i = 0; i < n; i++)\n"
            "        if (dist[i] > bestd) { bestd = dist[i]; best = i; }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src)` where `adj` is a row-major "
            "`n x n` adjacency matrix (`n <= 32`; `adj[u*n + v] != 0` means a directed edge u -> v). Run a BFS "
            "from `src`. Return the index of a vertex whose shortest-path distance from `src` is maximal among "
            "all reachable vertices. If several vertices tie for that maximum distance, return the LARGEST "
            "index this time. If no other vertex is reachable, return `src`."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n, int src) {\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32]; int head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    int best = src, bestd = 0;\n"
            "    for (int i = 0; i < n; i++)\n"
            "        if (dist[i] >= bestd && dist[i] >= 0) { bestd = dist[i]; best = i; }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "6-node chains, complete directed 4-graph, disconnected 3-component graph and a 4-leaf star tie added",
        "silent_note": "same symbol/signature: farthest-vertex tie break smallest index -> largest index",
        "residual_anchor": anchor,
    })

    # ---- count connected components -> only components with >=2 vertices
    f = "count_components_undirected"
    af = "undirected_component_count"
    base_specs = [(0, []), (1, []), (4, []), (4, [(0, 1), (1, 2), (2, 3)]),
                  (4, [(0, 1), (2, 3)]), (3, [(0, 1), (1, 2), (2, 0)]),
                  (5, [(0, 1), (3, 4)]), (3, [(0, 0), (1, 1), (2, 2)])]
    cov_specs = [(32, [(i, i + 1) for i in range(31)]), (32, []),
                 (5, [(i, j) for i in range(5) for j in range(i + 1, 5)]),
                 (8, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5)]),
                 (6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])]

    def _comp_checks(specs, fn, only_multi):
        out = []
        for n, edges in specs:
            m = _adjm(n, edges, True)
            sz, arr = _bytes_cell(m, n)
            want = _components(m, n, only_multi) if n else 0
            out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                       % (sz, carr(arr), fn, n, want, len(out) + 1))
        return out

    bc = _comp_checks(base_specs, f, False)
    cc = _comp_checks(cov_specs, f, False)
    sc = _comp_checks(base_specs, f, True) + _comp_checks(cov_specs[:2], f, True)
    T.append({
        "id": "graph_count_components_undirected", "family": "graph_bfs_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "graph", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` for an undirected graph given by a "
            "symmetric `n x n` adjacency matrix (`n <= 32`; a nonzero entry means an edge). Return the number "
            "of connected components, counting isolated vertices as components. `n == 0` returns 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *graph, int nv)` for an "
            "undirected graph whose nv x nv symmetric adjacency matrix is `graph` (nv <= 32; any nonzero "
            "entry is an edge). Count its connected components; a vertex with no edges is a component by "
            "itself. Return 0 when nv == 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    uint8_t seen[32] = {0};\n"
            "    int comps = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        if (seen[s]) continue;\n"
            "        comps++;\n"
            "        int st[32], top = 0; st[top++] = s; seen[s] = 1;\n"
            "        while (top) {\n"
            "            int u = st[--top];\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "    }\n"
            "    return comps;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` for an undirected graph given by a "
            "symmetric `n x n` adjacency matrix (`n <= 32`; a nonzero entry means an edge). Count only "
            "connected components that contain at least two vertices; ignore isolated vertices. `n == 0` "
            "returns 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    uint8_t seen[32] = {0};\n"
            "    int comps = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        if (seen[s]) continue;\n"
            "        int size = 0;\n"
            "        int st[32], top = 0; st[top++] = s; seen[s] = 1;\n"
            "        while (top) {\n"
            "            int u = st[--top]; size++;\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "        if (size >= 2) comps++;\n"
            "    }\n"
            "    return comps;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "32-node path, 32 isolated vertices, K5, two-cycle+pair and a 3/3 cycle graph added",
        "silent_note": "same symbol/signature: count all components -> count only components with at least 2 vertices",
        "residual_anchor": anchor,
    })

    # ---- count reachable including src -> excluding src ----------------
    f = "count_reachable"
    af = "reachable_vertex_count"
    base_specs = [(3, [(0, 1), (1, 2)]), (4, [(0, 1), (1, 2), (2, 0)]),
                  (3, [(0, 1), (0, 2), (1, 2)]), (2, [(0, 0)]), (1, [])]
    cov_specs = [(32, [(i, i + 1) for i in range(31)]),
                 (5, [(0, 1), (0, 2), (1, 3), (3, 4), (4, 2)]),
                 (5, [(0, 1), (2, 3)]),
                 (4, [(i, j) for i in range(4) for j in range(4) if i != j])]
    allsrc_base = [(n, e, s) for n, e in base_specs for s in range(n)]
    allsrc_cov = [(n, e, s) for n, e in cov_specs for s in range(n)]

    def _reach_checks(specs, fn, include):
        out = []
        for n, edges, src in specs:
            m = _adjm(n, edges, False)
            sz, arr = _bytes_cell(m, n)
            want = _reachable(m, n, src, include)
            out.append("{ uint8_t a[%d] = %s; if (%s(a, %d, %d) != %d) return %d; }"
                       % (sz, carr(arr), fn, n, src, want, len(out) + 1))
        return out

    bc = _reach_checks(allsrc_base, f, True)
    cc = _reach_checks(allsrc_cov, f, True)
    sc = _reach_checks(allsrc_base, f, False) + _reach_checks(allsrc_cov[:6], f, False)
    T.append({
        "id": "graph_count_reachable", "family": "graph_bfs_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "graph", "n": "nv", "src": "start"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n, int src)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src)` where `adj` is a row-major "
            "`n x n` directed adjacency matrix (`n <= 32`, 0 <= src < n; `adj[u*n + v] != 0` means an edge "
            "u -> v). Return the number of vertices reachable from `src` by following directed edges, "
            "including `src` itself. Use a BFS or DFS."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *graph, int nv, int start)`. "
            "graph is a row-major directed adjacency matrix with nv <= 32 and 0 <= start < nv; a nonzero "
            "graph[u*nv+v] means edge u -> v. Return how many vertices can be reached from start by "
            "directed paths, and include start in that count."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n, int src) {\n"
            "    uint8_t seen[32] = {0};\n"
            "    int st[32], top = 0, cnt = 0;\n"
            "    seen[src] = 1; st[top++] = src;\n"
            "    while (top) {\n"
            "        int u = st[--top]; cnt++;\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src)` where `adj` is a row-major "
            "`n x n` directed adjacency matrix (`n <= 32`, 0 <= src < n; `adj[u*n + v] != 0` means an edge "
            "u -> v). Return the number of vertices reachable from `src` by following directed edges, "
            "EXCLUDING `src` itself from the count."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n, int src) {\n"
            "    uint8_t seen[32] = {0};\n"
            "    int st[32], top = 0, cnt = 0;\n"
            "    seen[src] = 1; st[top++] = src;\n"
            "    while (top) {\n"
            "        int u = st[--top];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; cnt++; }\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "32-node path, 5-node cycle+tail, disconnected pair and complete directed 4-graph added",
        "silent_note": "same symbol/signature: reachable count includes src -> excludes src",
        "residual_anchor": anchor,
    })

    # ---- flood fill area, 4-connected -> 8-connected --------------------
    f = "flood_fill_area_u8"
    af = "region_area_u8"
    base_specs = [
        (3, 3, [1] * 9, 0, 0), (1, 1, [1], 0, 0), (2, 2, [0, 0, 0, 0], 0, 0),
        (2, 2, [1, 0, 0, 1], 0, 0), (1, 5, [1] * 5, 0, 2),
        (3, 4, [1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1], 0, 0),
        (2, 2, [1, 1, 1, 1], -1, 0), (3, 3, [0, 0, 0, 0, 0, 0, 0, 0, 0], 1, 1),
    ]
    cov_specs = [
        (5, 5, [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1], 0, 0),
        (5, 5, [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1], 1, 4),
        (5, 5, [7 if (r in (0, 4) or c in (0, 4)) else 0 for r in range(5) for c in range(5)], 0, 0),
        (1, 5, [0, 0, 0, 0, 0], 0, 4),
        (5, 1, [1, 1, 1, 1, 1], 4, 0),
        (4, 1, [1, 1, 1, 1], 0, 0),
        (3, 3, [1, 0, 1, 0, 1, 0, 1, 0, 1], 0, 0),
    ]

    def _flood_checks(specs, fn, diag):
        out = []
        for rows, cols, flat, sr, sc0 in specs:
            want = _flood(flat, rows, cols, sr, sc0, diag)
            out.append("{ uint8_t g[%d] = %s; if (%s(g, %d, %d, %d, %d) != %d) return %d; }"
                       % (rows * cols, carr(flat), fn, rows, cols, sr, sc0, want, len(out) + 1))
        return out

    bc = _flood_checks(base_specs, f, False)
    cc = _flood_checks(cov_specs, f, False)
    sc = _flood_checks(base_specs, f, True) + _flood_checks(cov_specs[:1] + [cov_specs[6]], f, True)
    T.append({
        "id": "graph_flood_fill_area_u8", "family": "graph_bfs_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"grid": "cells", "rows": "nrows", "cols": "ncols", "r0": "sr", "c0": "sc"},
        "signature": "int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0)`: "
            "`grid` is a row-major `rows x cols` byte map where 0 is blocked and any nonzero value is an open "
            "cell. Starting at (r0, c0), return the number of open cells reachable by steps to the four "
            "orthogonal neighbours (up/down/left/right) through open cells. Include the start cell. If the "
            "start cell is out of bounds or zero, return 0. Different nonzero values are all open and connected."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *cells, int nrows, int ncols, int sr, "
            "int sc)`. `cells` is an nrows x ncols row-major byte map: zero means blocked and any nonzero byte means "
            "open. Count the open cells in the 4-connected region containing (sr, sc) (up/down/left/right "
            "steps only); include the start cell. Return 0 when the start is outside the map or is blocked. "
            "All nonzero values belong to the same connectivity class."
        ),
        "ref": (
            "int $F(const uint8_t *grid, int rows, int cols, int r0, int c0) {\n"
            "    if (r0 < 0 || r0 >= rows || c0 < 0 || c0 >= cols) return 0;\n"
            "    if (grid[r0 * cols + c0] == 0) return 0;\n"
            "    int seen[1024]; int top = 0, cnt = 0;\n"
            "    seen[top++] = r0 * cols + c0; grid = grid;\n"
            "    uint8_t vis[1024] = {0}; vis[r0 * cols + c0] = 1;\n"
            "    while (top) {\n"
            "        int p = seen[--top]; int r = p / cols, c = p % cols; cnt++;\n"
            "        int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};\n"
            "        for (int k = 0; k < 4; k++) {\n"
            "            int nr = r + dr[k], nc = c + dc[k];\n"
            "            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "            int np = nr * cols + nc;\n"
            "            if (grid[np] != 0 && !vis[np]) { vis[np] = 1; seen[top++] = np; }\n"
            "        }\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0)`: "
            "`grid` is a row-major `rows x cols` byte map where 0 is blocked and any nonzero value is an open "
            "cell. Starting at (r0, c0), return the number of open cells reachable through open cells when "
            "steps may also move diagonally (8-connected: up/down/left/right and the four diagonals). Include "
            "the start cell; return 0 if the start cell is out of bounds or zero."
        ),
        "silent_ref": (
            "int $F(const uint8_t *grid, int rows, int cols, int r0, int c0) {\n"
            "    if (r0 < 0 || r0 >= rows || c0 < 0 || c0 >= cols) return 0;\n"
            "    if (grid[r0 * cols + c0] == 0) return 0;\n"
            "    int seen[1024]; int top = 0, cnt = 0;\n"
            "    uint8_t vis[1024] = {0};\n"
            "    seen[top++] = r0 * cols + c0; vis[r0 * cols + c0] = 1;\n"
            "    while (top) {\n"
            "        int p = seen[--top]; int r = p / cols, c = p % cols; cnt++;\n"
            "        for (int dr = -1; dr <= 1; dr++)\n"
            "            for (int dc = -1; dc <= 1; dc++) {\n"
            "                if (dr == 0 && dc == 0) continue;\n"
            "                int nr = r + dr, nc = c + dc;\n"
            "                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "                int np = nr * cols + nc;\n"
            "                if (grid[np] != 0 && !vis[np]) { vis[np] = 1; seen[top++] = np; }\n"
            "            }\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "5x5 mixed snake region, 5x5 hollow ring, zero map, 5x1/4x1/3x3 diagonal and out-of-bounds start added",
        "silent_note": "same symbol/signature: 4-connectivity (orthogonal) -> 8-connectivity (diagonals allowed)",
        "residual_anchor": anchor,
    })

    # ---- has directed cycle -> acyclic (inverted answer) ---------------
    f = "has_cycle_directed"
    af = "directed_cycle_exists"
    base_specs = [(0, []), (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
                  (1, [(0, 0)]), (2, [(0, 1), (1, 0)]),
                  (4, [(0, 1), (0, 2), (1, 3), (2, 3)]),
                  (5, [(0, 1), (2, 3), (3, 4), (4, 2)])]
    cov_specs = [(32, [(i, i + 1) for i in range(31)]),
                 (32, [(31, 31)]),
                 (32, [(i, (i + 1) % 32) for i in range(32)]),
                 (8, [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 4), (2, 4)]),
                 (6, [(0, 1), (1, 2), (3, 4), (4, 5)])]

    def _cyc_checks(specs, fn, invert=False):
        out = []
        for n, edges in specs:
            m = _adjm(n, edges, False)
            sz, arr = _bytes_cell(m, n)
            want = _has_cycle(m, n) if n else 0
            if invert:
                want = 1 - want
            out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                       % (sz, carr(arr), fn, n, want, len(out) + 1))
        return out

    bc = _cyc_checks(base_specs, f)
    cc = _cyc_checks(cov_specs, f)
    sc = _cyc_checks(base_specs, f, True) + _cyc_checks(cov_specs[:4], f, True)
    T.append({
        "id": "graph_has_cycle_directed", "family": "graph_bfs_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "graph", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` returning 1 if the directed graph on "
            "`n` vertices described by the row-major `n x n` adjacency matrix `adj` (`adj[u*n + v] != 0` is an "
            "edge u -> v) contains at least one directed cycle, and 0 otherwise. A self-loop counts as a "
            "cycle. `n <= 32`; `n == 0` returns 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *graph, int nv)` for a directed "
            "graph with nv <= 32 vertices described by a row-major nv x nv adjacency matrix (nonzero = edge). "
            "Return 1 if some directed cycle exists (a self-loop is a cycle), otherwise 0; return 0 when nv == 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int indeg[32] = {0};\n"
            "    for (int u = 0; u < n; u++)\n"
            "        for (int v = 0; v < n; v++) if (adj[u * n + v]) indeg[v]++;\n"
            "    int q[32], head = 0, tail = 0, seen = 0;\n"
            "    for (int i = 0; i < n; i++) if (indeg[i] == 0) q[tail++] = i;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++]; seen++;\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && --indeg[v] == 0) q[tail++] = v;\n"
            "    }\n"
            "    return seen < n;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` returning 1 if the directed graph on "
            "`n` vertices described by the row-major `n x n` adjacency matrix `adj` is ACYCLIC (a DAG), and 0 "
            "if it contains at least one directed cycle. A self-loop counts as a cycle. `n <= 32`; an empty "
            "graph (`n == 0`) is acyclic and returns 1."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int indeg[32] = {0};\n"
            "    for (int u = 0; u < n; u++)\n"
            "        for (int v = 0; v < n; v++) if (adj[u * n + v]) indeg[v]++;\n"
            "    int q[32], head = 0, tail = 0, seen = 0;\n"
            "    for (int i = 0; i < n; i++) if (indeg[i] == 0) q[tail++] = i;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++]; seen++;\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && --indeg[v] == 0) q[tail++] = v;\n"
            "    }\n"
            "    return seen == n;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "32-node DAG, single self-loop at vertex 31, 32-node cycle, 8-node mixed graph and two-path DAG added",
        "silent_note": "same symbol/signature: returns 1 for 'has a directed cycle' -> returns 1 for 'is acyclic' (n==0 flips to 1)",
        "residual_anchor": anchor,
    })

    return T


def _tpl_pixel() -> list:
    """color_pixel_c99: five fresh pixel pack/blend issues (residual anchor 399)."""
    T = []
    anchor = {"residual_bucket": "color_pixel_c99", "residual_task_ids": [399]}

    # ---- pack RGB565 truncation -> rounding ----------------------------
    f = "pack_rgb565"
    af = "rgb888_to_rgb565"
    bc, cc, sc = [], [], []
    for r, g, b, want in [
        (0, 0, 0, 0), (255, 255, 255, 0xFFFF), (255, 0, 0, 0xF800),
        (0, 255, 0, 0x07E0), (0, 0, 255, 0x001F), (0x12, 0x34, 0x56, 0x11AA),
        (7, 8, 252, 0x005F), (0xFC, 0xFC, 0xFC, 0xFFFF),
    ]:
        bc.append("if ($F(%d, %d, %d) != 0x%04X) return %d;" % (r, g, b, want, len(bc) + 1))
    for r, g, b, want in [
        (0x08, 0x08, 0x08, 0x0841), (0x10, 0x20, 0x30, 0x1106), (0x80, 0x80, 0x80, 0x8410),
        (0x7F, 0x7F, 0x7F, 0x7BEF), (0xFC, 0x03, 0xFC, 0xF81F), (0xFF, 0x03, 0x1F, 0xF803),
        (0x04, 0x04, 0x04, 0x0020), (0x05, 0x00, 0x00, 0x0000),
    ]:
        cc.append("if ($F(%d, %d, %d) != 0x%04X) return %d;" % (r, g, b, want, len(cc) + 1))
    for r, g, b, want in [
        (0, 0, 0, 0x0000), (255, 255, 255, 0xFFFF), (255, 0, 0, 0xF800),
        (5, 0, 0, 0x0800), (0, 3, 0, 0x0020), (0, 0, 5, 0x0001),
        (7, 8, 252, 0x085F), (0xFC, 0xFC, 0xFC, 0xFFDF), (0xFF, 0x03, 0x1F, 0xF824),
        (8, 8, 8, 0x0841), (0x10, 0x20, 0x30, 0x1106),
    ]:
        sc.append("if ($F(%d, %d, %d) != 0x%04X) return %d;" % (r, g, b, want, len(sc) + 1))
    T.append({
        "id": "pix_pack_rgb565", "family": "color_pixel_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"r": "red", "g": "green", "b": "blue"},
        "signature": "uint16_t " + "{P}" + f + "(uint8_t r, uint8_t g, uint8_t b)",
        "base_prompt": (
            "Write C99 `uint16_t " + "{P}" + f + "(uint8_t r, uint8_t g, uint8_t b)` packing an 8-bit RGB "
            "triple into a 16-bit 5-6-5 value: bits 15..11 are the top 5 bits of r, bits 10..5 are the top 6 "
            "bits of g, and bits 4..0 are the top 5 bits of b. Use truncation (shift the channel right) — do "
            "not round."
        ),
        "alt_prompt": (
            "Implement the C99 function `uint16_t " + "{P}" + af + "(uint8_t red, uint8_t green, uint8_t blue)` "
            "that builds a 16-bit RGB565 word: place the high 5 bits of red in bits 15..11, the high 6 bits of "
            "green in bits 10..5 and the high 5 bits of blue in bits 4..0. Truncate the low bits of each channel."
        ),
        "ref": (
            "uint16_t $F(uint8_t r, uint8_t g, uint8_t b) {\n"
            "    return (uint16_t)(((uint16_t)(r >> 3) << 11) | ((uint16_t)(g >> 2) << 5) | (uint16_t)(b >> 3));\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `uint16_t " + "{P}" + f + "(uint8_t r, uint8_t g, uint8_t b)` packing an 8-bit RGB "
            "triple into a 16-bit 5-6-5 value, but now ROUND each channel to the nearest representable value "
            "instead of truncating: r5 = (r*31 + 127)/255, g6 = (g*63 + 127)/255, b5 = (b*31 + 127)/255 "
            "(integer division). Pack r5 in bits 15..11, g6 in bits 10..5 and b5 in bits 4..0."
        ),
        "silent_ref": (
            "uint16_t $F(uint8_t r, uint8_t g, uint8_t b) {\n"
            "    uint32_t r5 = ((uint32_t)r * 31u + 127u) / 255u;\n"
            "    uint32_t g6 = ((uint32_t)g * 63u + 127u) / 255u;\n"
            "    uint32_t b5 = ((uint32_t)b * 31u + 127u) / 255u;\n"
            "    return (uint16_t)((r5 << 11) | (g6 << 5) | b5);\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "channel boundaries 0x04/0x05/0x08/0x7F/0x80/0xFC/0xFF and high-bit mixes added",
        "silent_note": "same symbol/signature: channel truncation -> nearest-value rounding (r*31+127)/255 etc.",
        "residual_anchor": anchor,
    })

    # ---- luma gray weighted -> equal-weight average --------------------
    f = "luma_gray_u8"
    af = "grayscale_luma_u8"
    bc, cc, sc = [], [], []
    luma = lambda r, g, b: (77 * r + 150 * g + 29 * b + 128) >> 8
    avg = lambda r, g, b: (r + g + b) // 3

    def _pix1_check(fn, rgb, want, ret):
        return ("{ uint8_t p[3] = {%d,%d,%d}; uint8_t o[1] = {0}; %s(p, o, 1); if (o[0] != %d) return %d; }"
                % (rgb[0], rgb[1], rgb[2], fn, want, ret))

    for rgb in [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255),
                (10, 20, 30), (1, 2, 3), (200, 100, 50), (77, 150, 29)]:
        bc.append(_pix1_check("$F", rgb, luma(*rgb), len(bc) + 1))
    for rgb in [(0, 0, 0), (255, 255, 255), (254, 1, 0), (0, 0, 1), (128, 128, 128),
                (13, 87, 199), (250, 3, 77)]:
        cc.append(_pix1_check("$F", rgb, luma(*rgb), len(cc) + 1))
    for rgb in [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255),
                (10, 20, 30), (200, 100, 50), (77, 150, 29), (1, 2, 3)]:
        sc.append(_pix1_check("$F", rgb, avg(*rgb), len(sc) + 1))
    # a 3-pixel call for coverage
    multip = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    wantm = [luma(*p) for p in multip]
    cc.append(
        "{ uint8_t p[9] = {255,0,0, 0,255,0, 0,0,255}; uint8_t o[3] = {0}; $F(p, o, 3); "
        "if (o[0] != %d || o[1] != %d || o[2] != %d) return %d; }"
        % (wantm[0], wantm[1], wantm[2], len(cc) + 1))
    T.append({
        "id": "pix_luma_gray_u8", "family": "color_pixel_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"rgb": "src_rgb", "gray": "dst_gray", "n": "count"},
        "signature": "void " + "{P}" + f + "(const uint8_t *rgb, uint8_t *gray, size_t n)",
        "base_prompt": (
            "Write C99 `void " + "{P}" + f + "(const uint8_t *rgb, uint8_t *gray, size_t n)`: `rgb` points to "
            "`n` packed RGB triples (3n bytes). For each pixel i write to `gray[i]` the rounded luma "
            "`(77*r + 150*g + 29*b + 128) >> 8`, where r,g,b are the three bytes of pixel i."
        ),
        "alt_prompt": (
            "Implement the C99 function `void " + "{P}" + af + "(const uint8_t *src_rgb, uint8_t *dst_gray, "
            "size_t count)`. src_rgb contains count consecutive RGB triples (3 bytes each). For pixel i, set "
            "dst_gray[i] to (77*r + 150*g + 29*b + 128) >> 8 using the three bytes r,g,b of that pixel."
        ),
        "ref": (
            "void $F(const uint8_t *rgb, uint8_t *gray, size_t n) {\n"
            "    for (size_t i = 0; i < n; i++) {\n"
            "        uint32_t v = 77u * rgb[3 * i] + 150u * rgb[3 * i + 1] + 29u * rgb[3 * i + 2] + 128u;\n"
            "        gray[i] = (uint8_t)(v >> 8);\n"
            "    }\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `void " + "{P}" + f + "(const uint8_t *rgb, uint8_t *gray, size_t n)`: `rgb` points to "
            "`n` packed RGB triples (3n bytes). For each pixel i write to `gray[i]` the unweighted channel "
            "average `(r + g + b) / 3` using integer division, where r,g,b are the three bytes of pixel i."
        ),
        "silent_ref": (
            "void $F(const uint8_t *rgb, uint8_t *gray, size_t n) {\n"
            "    for (size_t i = 0; i < n; i++) {\n"
            "        uint32_t v = (uint32_t)rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2];\n"
            "        gray[i] = (uint8_t)(v / 3u);\n"
            "    }\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "7 more RGB triples (254,1,0)/(0,0,1)/mid-grey/odd mixes and a 3-pixel batch added",
        "silent_note": "same symbol/signature: BT.601 weighted luma -> equal-weight (r+g+b)/3 integer average",
        "residual_anchor": anchor,
    })

    # ---- alpha blend, normal alpha -> inverted alpha -------------------
    f = "alpha_blend_u8"
    af = "blend_channel_u8"
    bc, cc, sc = [], [], []
    abl = lambda d, s, a: (s * a + d * (255 - a) + 127) // 255
    abli = lambda d, s, a: (s * (255 - a) + d * a + 127) // 255
    for d, s, a in [(0, 255, 255), (0, 255, 0), (10, 200, 128), (255, 0, 128),
                    (100, 100, 77), (0, 1, 1), (10, 20, 30), (200, 50, 254), (1, 2, 127)]:
        bc.append("if ($F(%d, %d, %d) != %d) return %d;" % (d, s, a, abl(d, s, a), len(bc) + 1))
    for d, s, a in [(0, 0, 0), (255, 255, 255), (255, 255, 1), (0, 255, 254), (128, 127, 128),
                    (77, 200, 3), (250, 10, 200), (1, 254, 127)]:
        cc.append("if ($F(%d, %d, %d) != %d) return %d;" % (d, s, a, abl(d, s, a), len(cc) + 1))
    for d, s, a in [(0, 255, 255), (0, 255, 0), (10, 200, 128), (255, 0, 128),
                    (100, 100, 77), (0, 1, 1), (10, 20, 30), (200, 50, 254), (1, 2, 127)]:
        sc.append("if ($F(%d, %d, %d) != %d) return %d;" % (d, s, a, abli(d, s, a), len(sc) + 1))
    T.append({
        "id": "pix_alpha_blend_u8", "family": "color_pixel_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"dst": "dst_ch", "src": "src_ch", "alpha": "opacity"},
        "signature": "uint8_t " + "{P}" + f + "(uint8_t dst, uint8_t src, uint8_t alpha)",
        "base_prompt": (
            "Write C99 `uint8_t " + "{P}" + f + "(uint8_t dst, uint8_t src, uint8_t alpha)` returning the "
            "rounded alpha blend of one 8-bit channel: `(src*alpha + dst*(255-alpha) + 127) / 255` computed "
            "in unsigned integer arithmetic. alpha == 0 returns dst; alpha == 255 returns src."
        ),
        "alt_prompt": (
            "Implement the C99 function `uint8_t " + "{P}" + af + "(uint8_t dst_ch, uint8_t src_ch, uint8_t "
            "opacity)` that blends one byte channel with rounded integer arithmetic: return "
            "(src_ch*opacity + dst_ch*(255-opacity) + 127)/255. opacity 0 gives dst_ch and opacity 255 gives src_ch."
        ),
        "ref": (
            "uint8_t $F(uint8_t dst, uint8_t src, uint8_t alpha) {\n"
            "    uint32_t v = (uint32_t)src * alpha + (uint32_t)dst * (255u - alpha) + 127u;\n"
            "    return (uint8_t)(v / 255u);\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `uint8_t " + "{P}" + f + "(uint8_t dst, uint8_t src, uint8_t alpha)` returning the "
            "rounded blend `(src*(255-alpha) + dst*alpha + 127) / 255` (the alpha meaning is inverted: alpha "
            "now measures how much of dst is kept). alpha == 0 returns src; alpha == 255 returns dst."
        ),
        "silent_ref": (
            "uint8_t $F(uint8_t dst, uint8_t src, uint8_t alpha) {\n"
            "    uint32_t v = (uint32_t)src * (255u - alpha) + (uint32_t)dst * alpha + 127u;\n"
            "    return (uint8_t)(v / 255u);\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "alpha=1/254, equal channels, 128/127 rounding edges and near-boundary mixes added",
        "silent_note": "same symbol/signature: alpha is opacity of src -> alpha is amount of dst kept (inverted)",
        "residual_anchor": anchor,
    })

    # ---- per-channel saturating RGB add -> wrapping add ----------------
    f = "add_rgb888_sat"
    af = "rgb888_saturating_add"
    bc, cc, sc = [], [], []

    def sat(a, b):
        out = 0
        for sh in (0, 8, 16):
            z = min(255, ((a >> sh) & 255) + ((b >> sh) & 255))
            out |= z << sh
        return out

    def wrap(a, b):
        out = 0
        for sh in (0, 8, 16):
            z = (((a >> sh) & 255) + ((b >> sh) & 255)) & 255
            out |= z << sh
        return out

    for a, b in [(0, 0), (0x010203, 0x040506), (0xFF0000, 0x010000), (0x00FF00, 0x000100),
                 (0x0000FF, 0x000001), (0x808080, 0x808080), (0xFE01FE, 0x010201),
                 (0x102030, 0x203040), (0xFFFFFF, 0x010101), (0x00FFFF, 0x010000)]:
        bc.append("if ($F(0x%06Xu, 0x%06Xu) != 0x%06Xu) return %d;" % (a, b, sat(a, b), len(bc) + 1))
    for a, b in [(0xFEFEFE, 0x010101), (0x7F7F7F, 0x010101), (0x000000, 0xFFFFFF),
                 (0x123456, 0x654321), (0xFF00FF, 0x01FF01), (0x010101, 0x010101)]:
        cc.append("if ($F(0x%06Xu, 0x%06Xu) != 0x%06Xu) return %d;" % (a, b, sat(a, b), len(cc) + 1))
    for a, b in [(0, 0), (0x010203, 0x040506), (0xFF0000, 0x010000), (0x00FF00, 0x000100),
                 (0x0000FF, 0x000001), (0x808080, 0x808080), (0xFFFFFF, 0x010101), (0x00FFFF, 0x010000)]:
        sc.append("if ($F(0x%06Xu, 0x%06Xu) != 0x%06Xu) return %d;" % (a, b, wrap(a, b), len(sc) + 1))
    T.append({
        "id": "pix_add_rgb888_sat", "family": "color_pixel_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"a": "lhs", "b": "rhs"},
        "signature": "uint32_t " + "{P}" + f + "(uint32_t a, uint32_t b)",
        "base_prompt": (
            "Write C99 `uint32_t " + "{P}" + f + "(uint32_t a, uint32_t b)`: treat the low 24 bits of each "
            "argument as three packed 8-bit RGB channels (bits 23..16 red, 15..8 green, 7..0 blue). Return "
            "the packed RGB value whose channels are the saturating sums min(255, a_ch + b_ch). The result's "
            "top 8 bits must be 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `uint32_t " + "{P}" + af + "(uint32_t lhs, uint32_t rhs)`. The low 24 "
            "bits of each argument pack R (bits 23..16), G (bits 15..8) and B (bits 7..0). Return the packed "
            "RGB value with each channel clamped to 255 after addition (saturating add), with the top byte zero."
        ),
        "ref": (
            "uint32_t $F(uint32_t a, uint32_t b) {\n"
            "    uint32_t out = 0;\n"
            "    for (int sh = 0; sh < 24; sh += 8) {\n"
            "        uint32_t z = ((a >> sh) & 255u) + ((b >> sh) & 255u);\n"
            "        if (z > 255u) z = 255u;\n"
            "        out |= z << sh;\n"
            "    }\n"
            "    return out;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `uint32_t " + "{P}" + f + "(uint32_t a, uint32_t b)`: treat the low 24 bits of each "
            "argument as three packed 8-bit RGB channels (bits 23..16 red, 15..8 green, 7..0 blue). Return "
            "the packed RGB value whose channels are the channel sums WRAPPED modulo 256 (the low 8 bits of "
            "each channel sum). The result's top 8 bits must be 0."
        ),
        "silent_ref": (
            "uint32_t $F(uint32_t a, uint32_t b) {\n"
            "    uint32_t out = 0;\n"
            "    for (int sh = 0; sh < 24; sh += 8) {\n"
            "        uint32_t z = (((a >> sh) & 255u) + ((b >> sh) & 255u)) & 255u;\n"
            "        out |= z << sh;\n"
            "    }\n"
            "    return out;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "0xFE..+0x01.., 0x7F7F7F+0x010101, 0+0xFFFFFF, crossed channel carries and equal-channel cases added",
        "silent_note": "same symbol/signature: per-channel saturating add min(255,a+b) -> wrapping (a+b)&255",
        "residual_anchor": anchor,
    })

    # ---- checkerboard fill, normal parity -> swapped colours -----------
    f = "checkerboard_fill_u8"
    af = "fill_checkerboard_u8"
    bc, cc, sc = [], [], []

    def _chk(w, h, a, b, want, ret):
        return ("{ uint8_t z[%d] = {0}; $F(z, %d, %d, %d, %d); uint8_t w[%d] = %s; "
                "if (memcmp(z, w, sizeof w) != 0) return %d; }"
                % (max(1, w * h), w, h, a, b, max(1, w * h), carr(want + ([0] if w * h == 0 else [])), ret))

    def _chk_vals(w, h, a, b):
        return [a if (x + y) % 2 == 0 else b for y in range(h) for x in range(w)]

    for w, h, a, b in [(3, 2, 1, 2), (2, 2, 1, 2), (1, 3, 5, 9), (3, 1, 5, 9), (3, 3, 0, 255)]:
        bc.append(_chk(w, h, a, b, _chk_vals(w, h, a, b), len(bc) + 1))
    for w, h, a, b in [(4, 4, 7, 11), (1, 1, 42, 99), (4, 1, 3, 8), (1, 4, 3, 8), (5, 3, 200, 0), (2, 3, 255, 255)]:
        cc.append(_chk(w, h, a, b, _chk_vals(w, h, a, b), len(cc) + 1))
    for w, h, a, b in [(3, 2, 1, 2), (2, 2, 1, 2), (1, 3, 5, 9), (3, 1, 5, 9), (3, 3, 0, 255)]:
        swapped = _chk_vals(w, h, b, a)
        sc.append(_chk(w, h, a, b, swapped, len(sc) + 1))
    # zero-dimension calls must not write
    cc.append("{ uint8_t z[1] = {77}; $F(z, 0, 3, 1, 2); if (z[0] != 77) return %d; }" % (len(cc) + 1))
    cc.append("{ uint8_t z[1] = {77}; $F(z, 3, 0, 1, 2); if (z[0] != 77) return %d; }" % (len(cc) + 1))
    T.append({
        "id": "pix_checkerboard_fill_u8", "family": "color_pixel_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "out", "w": "width", "h": "height", "a": "col_a", "b": "col_b"},
        "signature": "void " + "{P}" + f + "(uint8_t *buf, int w, int h, uint8_t a, uint8_t b)",
        "base_prompt": (
            "Write C99 `void " + "{P}" + f + "(uint8_t *buf, int w, int h, uint8_t a, uint8_t b)`: fill a "
            "row-major `w x h` byte buffer so that `buf[y*w + x] = a` when (x+y) is even and `b` when (x+y) "
            "is odd. w,h >= 0; when w or h is 0, write nothing."
        ),
        "alt_prompt": (
            "Implement the C99 function `void " + "{P}" + af + "(uint8_t *out, int width, int height, uint8_t "
            "col_a, uint8_t col_b)` that fills a width x height row-major byte buffer with a checkerboard: "
            "out[y*width + x] is col_a when x+y is even and col_b when x+y is odd. Do not write when width "
            "or height is zero."
        ),
        "ref": (
            "void $F(uint8_t *buf, int w, int h, uint8_t a, uint8_t b) {\n"
            "    for (int y = 0; y < h; y++)\n"
            "        for (int x = 0; x < w; x++)\n"
            "            buf[y * w + x] = ((x + y) & 1) ? b : a;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _bind(bc, f),
        "cov_checks": _bind(cc, f),
        "silent_prompt": (
            "Write C99 `void " + "{P}" + f + "(uint8_t *buf, int w, int h, uint8_t a, uint8_t b)`: fill a "
            "row-major `w x h` byte buffer so that `buf[y*w + x] = b` when (x+y) is even and `a` when (x+y) "
            "is odd (the two colours are swapped relative to the usual checkerboard). w,h >= 0; when w or h "
            "is 0, write nothing."
        ),
        "silent_ref": (
            "void $F(uint8_t *buf, int w, int h, uint8_t a, uint8_t b) {\n"
            "    for (int y = 0; y < h; y++)\n"
            "        for (int x = 0; x < w; x++)\n"
            "            buf[y * w + x] = ((x + y) & 1) ? a : b;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _bind(sc, f),
        "coverage_note": "4x4, 1x1, 4x1, 1x4, 5x3, a==b and two zero-dimension no-write sentinel checks added",
        "silent_note": "same symbol/signature: even parity uses a -> even parity uses b (a and b roles swapped)",
        "residual_anchor": anchor,
    })

    return T


# --------------------------------------------------------------------------
# SQL family (sqlite3 execution harness; residual anchor 47)
# --------------------------------------------------------------------------
SQL_RENAME = {
    "warehouses": "depots", "items": "stock", "code": "label", "wid": "depot_id",
    "unit_price": "price", "qty": "quantity", "active": "is_active",
    "city": "town", "tier": "rank", "sku": "part_no",
}

SQL_SCHEMA = (
    "CREATE TABLE warehouses (id INTEGER PRIMARY KEY, code TEXT NOT NULL, city TEXT, tier INTEGER);\n"
    "INSERT INTO warehouses VALUES (1,'N1','North',2),(2,'S2','South',1),(3,'E3','East',3),(4,'W4','West',1);\n"
    "CREATE TABLE items (id INTEGER PRIMARY KEY, sku TEXT NOT NULL, wid INTEGER, unit_price INTEGER, qty INTEGER, active INTEGER);\n"
    "INSERT INTO items VALUES\n"
    " (1,'A-1',1,150,4,1),\n"
    " (2,'A-2',1,90,10,1),\n"
    " (3,'B-1',2,120,2,0),\n"
    " (4,'B-2',2,60,7,1),\n"
    " (5,'C-1',3,200,1,1),\n"
    " (6,'C-2',3,80,5,1),\n"
    " (7,'D-1',NULL,50,0,0),\n"
    " (8,'D-2',NULL,75,3,1);\n"
)

SQL_COV_EXTRA = (
    "INSERT INTO warehouses VALUES (5,'N2','North',2);\n"
    "INSERT INTO items VALUES (9,'A-3',1,110,6,1),(10,'B-3',2,70,9,1),(11,'D-3',4,140,2,1),"
    "(12,'D-4',4,30,8,1),(13,'X-1',5,999,1,1),(14,'X-2',5,10,0,0),(15,'X-3',5,20,5,1);\n"
)
SQL_COV_SCHEMA = SQL_SCHEMA + SQL_COV_EXTRA


def sql_harness(schema_sql: str, expected) -> str:
    """Self-contained executable SQLite harness: query on stdin, exit 0 iff rows match."""
    exp = json.dumps([[list(r)[0], list(r)[1]] if len(r) == 2 else list(r) for r in expected])
    return (
        "#!/usr/bin/env python3\n"
        "import json, sqlite3, sys\n\n"
        "SCHEMA_SQL = " + repr(schema_sql) + "\n"
        "EXPECTED = json.loads(" + repr(exp) + ")\n\n"
        "def main():\n"
        "    q = sys.stdin.read()\n"
        "    if '```' in q:\n"
        "        return 2\n"
        "    q = q.strip()\n"
        "    if not q:\n"
        "        return 2\n"
        "    con = sqlite3.connect(':memory:')\n"
        "    try:\n"
        "        con.executescript(SCHEMA_SQL)\n"
        "        rows = con.execute(q).fetchall()\n"
        "    except Exception as exc:\n"
        "        print(str(exc)[:200])\n"
        "        return 1\n"
        "    finally:\n"
        "        con.close()\n"
        "    rows = [list(r) for r in rows]\n"
        "    if rows == EXPECTED:\n"
        "        return 0\n"
        "    print('got', rows[:5])\n"
        "    return 1\n\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(main())\n"
    )


def _tpl_sql() -> list:
    T = []
    anchor = {"residual_bucket": "sql", "residual_task_ids": [47]}

    # ---- GROUP BY / HAVING >= 2 -> > 2 ---------------------------------
    q1 = ("SELECT w.code, COUNT(*) FROM warehouses w JOIN items i ON i.wid = w.id "
          "GROUP BY w.id, w.code HAVING COUNT(*) >= 2 ORDER BY w.code ASC;")
    q1s = ("SELECT w.code, COUNT(*) FROM warehouses w JOIN items i ON i.wid = w.id "
           "GROUP BY w.id, w.code HAVING COUNT(*) > 2 ORDER BY w.code ASC;")
    T.append({
        "id": "sql_group_count_having", "family": "sql", "kind": "sqlite",
        "schema": SQL_SCHEMA, "cov_schema": SQL_COV_SCHEMA,
        "rename": SQL_RENAME,
        "base_query": q1, "silent_query": q1s,
        "base_expected": [["E3", 2], ["N1", 2], ["S2", 2]],
        "cov_expected": [["E3", 2], ["N1", 3], ["N2", 3], ["S2", 3], ["W4", 2]],
        "silent_expected": [],
        "base_prompt": (
            "Write one SQLite SELECT query. Tables: warehouses(id INTEGER, code TEXT, city TEXT, tier INTEGER) "
            "and items(id INTEGER, sku TEXT, wid INTEGER, unit_price INTEGER, qty INTEGER, active INTEGER). "
            "items.wid is the warehouse id and may be NULL. Return two columns: the warehouse code and the "
            "number of items in that warehouse. Include only warehouses with at least 2 items. Order the "
            "result by code ascending."
        ),
        "alt_prompt": (
            "Using SQLite, query the tables depots(id INTEGER, label TEXT, town TEXT, rank INTEGER) and "
            "stock(id INTEGER, part_no TEXT, depot_id INTEGER, price INTEGER, quantity INTEGER, is_active "
            "INTEGER), where stock.depot_id references depots.id and may be NULL. For each depot that has at "
            "least two matching stock rows, output its label and the count of those rows. Sort the result "
            "by label ascending."
        ),
        "silent_prompt": (
            "Write one SQLite SELECT query. Tables: warehouses(id INTEGER, code TEXT, city TEXT, tier INTEGER) "
            "and items(id INTEGER, sku TEXT, wid INTEGER, unit_price INTEGER, qty INTEGER, active INTEGER). "
            "items.wid is the warehouse id and may be NULL. Return two columns: the warehouse code and the "
            "number of items in that warehouse. Include only warehouses with strictly more than 2 items. "
            "Order the result by code ascending."
        ),
        "coverage_note": "coverage DB adds a fifth warehouse, three-item groups, a 2-item W4 group and 7 extra items",
        "silent_note": "same schema: HAVING COUNT(*) >= 2 silently becomes HAVING COUNT(*) > 2",
        "residual_anchor": anchor,
    })

    # ---- LEFT JOIN all warehouses -> only non-empty warehouses --------
    q2 = ("SELECT w.code, COALESCE(SUM(i.qty), 0) FROM warehouses w LEFT JOIN items i ON i.wid = w.id "
          "GROUP BY w.id, w.code ORDER BY w.code ASC;")
    q2s = ("SELECT w.code, SUM(i.qty) FROM warehouses w JOIN items i ON i.wid = w.id "
           "GROUP BY w.id, w.code ORDER BY w.code ASC;")
    T.append({
        "id": "sql_left_join_total_qty", "family": "sql", "kind": "sqlite",
        "schema": SQL_SCHEMA, "cov_schema": SQL_COV_SCHEMA,
        "rename": SQL_RENAME,
        "base_query": q2, "silent_query": q2s,
        "base_expected": [["E3", 6], ["N1", 14], ["S2", 9], ["W4", 0]],
        "cov_expected": [["E3", 6], ["N1", 20], ["N2", 6], ["S2", 18], ["W4", 10]],
        "silent_expected": [["E3", 6], ["N1", 14], ["S2", 9]],
        "base_prompt": (
            "Write one SQLite SELECT query. Tables: warehouses(id INTEGER, code TEXT, city TEXT, tier INTEGER) "
            "and items(id INTEGER, sku TEXT, wid INTEGER, unit_price INTEGER, qty INTEGER, active INTEGER). "
            "For every warehouse, return its code and the total quantity (SUM of qty) of all its items, "
            "using 0 when a warehouse has no items. Order the result by code ascending. items.wid is the "
            "warehouse id and may be NULL."
        ),
        "alt_prompt": (
            "Using SQLite, query tables depots(id INTEGER, label TEXT, town TEXT, rank INTEGER) and "
            "stock(id INTEGER, part_no TEXT, depot_id INTEGER, price INTEGER, quantity INTEGER, is_active "
            "INTEGER). Include every depot: return its label and the sum of quantity across its matching "
            "stock rows, reporting 0 when there are none. Sort by label ascending. stock.depot_id may be NULL."
        ),
        "silent_prompt": (
            "Write one SQLite SELECT query. Tables: warehouses(id INTEGER, code TEXT, city TEXT, tier INTEGER) "
            "and items(id INTEGER, sku TEXT, wid INTEGER, unit_price INTEGER, qty INTEGER, active INTEGER). "
            "Return one row for each warehouse that has at least one item: its code and the total quantity "
            "(SUM of qty) of all its items. Order the result by code ascending. items.wid is the warehouse "
            "id and may be NULL."
        ),
        "coverage_note": "coverage DB adds a fifth warehouse N2 and fills W4 with two items; sums are recomputed from real sqlite3",
        "silent_note": "same schema: include every warehouse with 0 -> include only warehouses that have an item (drops W4)",
        "residual_anchor": anchor,
    })

    return T


# --------------------------------------------------------------------------
# Rust bug family (rustc harness; residual anchors 7, 12)
# --------------------------------------------------------------------------
def rust_main(asserts) -> str:
    return "fn main() {\n" + "\n".join("    " + a for a in asserts) + "\n}\n"


def _tpl_bug() -> list:
    T = []
    anchor = {"residual_bucket": "bug_rust", "residual_task_ids": [7, 12]}

    # ---- running maximum -> running minimum ----------------------------
    f = "running_best"
    af = "prefix_best_i32"
    buggy = (
        "pub fn running_best(v: &[i32]) -> Vec<i32> {\n"
        "    let mut out = Vec::with_capacity(v.len());\n"
        "    let mut best = 0;\n"
        "    for &x in v {\n"
        "        if x > best {\n"
        "            best = x;\n"
        "        }\n"
        "        out.push(best);\n"
        "    }\n"
        "    out\n"
        "}\n"
    )
    fixed = (
        "pub fn running_best(v: &[i32]) -> Vec<i32> {\n"
        "    let mut out = Vec::with_capacity(v.len());\n"
        "    let mut best = i32::MIN;\n"
        "    for &x in v {\n"
        "        if x > best {\n"
        "            best = x;\n"
        "        }\n"
        "        out.push(best);\n"
        "    }\n"
        "    out\n"
        "}\n"
    )
    base_asserts = [
        "assert_eq!(running_best(&[1, 3, 2]), vec![1, 3, 3]);",
        "assert_eq!(running_best(&[-5, -2, -9]), vec![-5, -2, -2]);",
        "assert_eq!(running_best(&[]), Vec::<i32>::new());",
        "assert_eq!(running_best(&[7]), vec![7]);",
        "assert_eq!(running_best(&[3, 3, 3]), vec![3, 3, 3]);",
        "assert_eq!(running_best(&[0, -1, 0]), vec![0, 0, 0]);",
        "assert_eq!(running_best(&[i32::MIN, -1, i32::MIN]), vec![i32::MIN, -1, -1]);",
    ]
    cov_asserts = base_asserts + [
        "assert_eq!(running_best(&[i32::MIN, 0, i32::MAX, i32::MIN]), vec![i32::MIN, 0, i32::MAX, i32::MAX]);",
        "assert_eq!(running_best(&[2, 1, 0, -1]), vec![2, 2, 2, 2]);",
        "assert_eq!(running_best(&[10, 20, 30]), vec![10, 20, 30]);",
        "assert_eq!(running_best(&[-1, -1]), vec![-1, -1]);",
        "assert_eq!(running_best(&[i32::MAX, i32::MIN]), vec![i32::MAX, i32::MAX]);",
    ]
    silent_buggy = (
        "pub fn running_best(v: &[i32]) -> Vec<i32> {\n"
        "    let mut out = Vec::with_capacity(v.len());\n"
        "    let mut best = 0;\n"
        "    for &x in v {\n"
        "        if x < best {\n"
        "            best = x;\n"
        "        }\n"
        "        out.push(best);\n"
        "    }\n"
        "    out\n"
        "}\n"
    )
    silent_fixed = (
        "pub fn running_best(v: &[i32]) -> Vec<i32> {\n"
        "    let mut out = Vec::with_capacity(v.len());\n"
        "    let mut best = i32::MAX;\n"
        "    for &x in v {\n"
        "        if x < best {\n"
        "            best = x;\n"
        "        }\n"
        "        out.push(best);\n"
        "    }\n"
        "    out\n"
        "}\n"
    )
    silent_asserts = [
        "assert_eq!(running_best(&[1, 3, 2]), vec![1, 1, 1]);",
        "assert_eq!(running_best(&[-5, -2, -9]), vec![-5, -5, -9]);",
        "assert_eq!(running_best(&[]), Vec::<i32>::new());",
        "assert_eq!(running_best(&[7]), vec![7]);",
        "assert_eq!(running_best(&[3, 3, 3]), vec![3, 3, 3]);",
        "assert_eq!(running_best(&[0, -1, 0]), vec![0, -1, -1]);",
        "assert_eq!(running_best(&[i32::MIN, -1, i32::MIN]), vec![i32::MIN, i32::MIN, i32::MIN]);",
    ]
    T.append({
        "id": "bug_running_best", "family": "bug_rust", "kind": "rust",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"v": "xs"},
        "buggy": buggy, "ref": fixed,
        "base_asserts": base_asserts, "cov_asserts": cov_asserts,
        "silent_buggy": silent_buggy, "silent_ref": silent_fixed,
        "silent_asserts": silent_asserts,
        "stub": "pub fn running_best(v: &[i32]) -> Vec<i32> { Vec::new() }\n",
        "base_prompt": (
            "The Rust function below has a logic bug. Fix it so that, for every index i, it returns the "
            "maximum of v[0..=i] (the running maximum), and for an empty slice returns an empty vector. "
            "Preserve the exact signature and emit only the corrected raw Rust code (no markdown fences, no prose).\n\n"
            "```rust\n" + buggy + "```"
        ),
        "alt_prompt": (
            "The Rust code below contains a logic error. Repair it so that prefix_best_i32(xs) returns a Vec "
            "whose i-th entry is the largest value among xs[0..=i]; an empty xs must give an empty Vec. Keep "
            "the exact signature and reply with only raw Rust code, without fences or explanation.\n\n"
            "```rust\n" + rename_c(buggy, {"running_best": af, "v": "xs"}) + "```"
        ),
        "silent_prompt": (
            "The Rust function below has a logic bug. Fix it so that, for every index i, it returns the "
            "minimum of v[0..=i] (the running minimum), and for an empty slice returns an empty vector. "
            "Preserve the exact signature and emit only the corrected raw Rust code (no markdown fences, no prose).\n\n"
            "```rust\n" + silent_buggy + "```"
        ),
        "coverage_note": "coverage harness adds i32::MIN/i32::MAX mixes, monotone increasing, all-equal two-element, i32::MAX-first cases",
        "silent_note": "same symbol/signature: running maximum -> running minimum (initial best i32::MIN -> i32::MAX)",
        "residual_anchor": anchor,
    })

    # ---- borrow-checker bug: append doubled copy -----------------------
    f = "extend_doubled"
    af = "append_doubled_copy"
    buggy2 = (
        "pub fn extend_doubled(v: &mut Vec<i32>) {\n"
        "    for x in v.iter() {\n"
        "        v.push(x * 2);\n"
        "    }\n"
        "}\n"
    )
    fixed2 = (
        "pub fn extend_doubled(v: &mut Vec<i32>) {\n"
        "    let original = v.clone();\n"
        "    for x in original {\n"
        "        v.push(x * 2);\n"
        "    }\n"
        "}\n"
    )
    base_asserts2 = [
        "let mut v = vec![1, 2]; extend_doubled(&mut v); assert_eq!(v, vec![1, 2, 2, 4]);",
        "let mut v: Vec<i32> = vec![]; extend_doubled(&mut v); assert_eq!(v, vec![]);",
        "let mut v = vec![-3, 0, 5]; extend_doubled(&mut v); assert_eq!(v, vec![-3, 0, 5, -6, 0, 10]);",
        "let mut v = vec![7]; extend_doubled(&mut v); assert_eq!(v, vec![7, 14]);",
        "let mut v = vec![10, 20, 30]; extend_doubled(&mut v); assert_eq!(v, vec![10, 20, 30, 20, 40, 60]);",
    ]
    cov_asserts2 = base_asserts2 + [
        "let mut v = vec![100, -100]; extend_doubled(&mut v); assert_eq!(v, vec![100, -100, 200, -200]);",
        "let mut v = vec![0]; extend_doubled(&mut v); assert_eq!(v, vec![0, 0]);",
        "let mut v = vec![1, 1, 1]; extend_doubled(&mut v); assert_eq!(v, vec![1, 1, 1, 2, 2, 2]);",
        "let mut v = vec![-1, -2, -3, -4]; extend_doubled(&mut v); assert_eq!(v, vec![-1, -2, -3, -4, -2, -4, -6, -8]);",
    ]
    silent_fixed2 = (
        "pub fn extend_doubled(v: &mut Vec<i32>) {\n"
        "    let original = v.clone();\n"
        "    for x in original.iter().rev() {\n"
        "        v.push(x * 2);\n"
        "    }\n"
        "}\n"
    )
    silent_asserts2 = [
        "let mut v = vec![1, 2]; extend_doubled(&mut v); assert_eq!(v, vec![1, 2, 4, 2]);",
        "let mut v: Vec<i32> = vec![]; extend_doubled(&mut v); assert_eq!(v, vec![]);",
        "let mut v = vec![-3, 0, 5]; extend_doubled(&mut v); assert_eq!(v, vec![-3, 0, 5, 10, 0, -6]);",
        "let mut v = vec![7]; extend_doubled(&mut v); assert_eq!(v, vec![7, 14]);",
        "let mut v = vec![1, 2, 3]; extend_doubled(&mut v); assert_eq!(v, vec![1, 2, 3, 6, 4, 2]);",
    ]
    T.append({
        "id": "bug_extend_doubled", "family": "bug_rust", "kind": "rust",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"v": "values"},
        "buggy": buggy2, "ref": fixed2,
        "base_asserts": base_asserts2, "cov_asserts": cov_asserts2,
        "silent_buggy": buggy2, "silent_ref": silent_fixed2,
        "silent_asserts": silent_asserts2,
        "stub": "pub fn extend_doubled(v: &mut Vec<i32>) { }\n",
        "base_prompt": (
            "The Rust function below does not compile. Fix it so that extend_doubled appends a doubled copy "
            "of the slice's ORIGINAL elements, in their original order, to the same vector without changing "
            "the elements already present. Example: [1, 2] becomes [1, 2, 2, 4]. Preserve the exact signature "
            "and reply with only raw Rust code (no markdown fences, no prose).\n\n"
            "```rust\n" + buggy2 + "```"
        ),
        "alt_prompt": (
            "The Rust code below fails to compile. Repair append_doubled_copy(values: &mut Vec<i32>) so that "
            "it appends a copy of each original element multiplied by two, preserving the order of the "
            "original elements; the original prefix must remain intact (for example [1, 2] -> [1, 2, 2, 4]). "
            "Keep the signature exactly and reply with only raw Rust code, without fences or explanation.\n\n"
            "```rust\n" + rename_c(buggy2, {"extend_doubled": af, "v": "values"}) + "```"
        ),
        "silent_prompt": (
            "The Rust function below does not compile. Fix it so that extend_doubled appends a doubled copy "
            "of the slice's ORIGINAL elements to the same vector, but in REVERSE order (the last original "
            "element is doubled first). Example: [1, 2] becomes [1, 2, 4, 2]. Preserve the exact signature "
            "and reply with only raw Rust code (no markdown fences, no prose).\n\n"
            "```rust\n" + buggy2 + "```"
        ),
        "coverage_note": "coverage harness adds 100/-100, zero, all-equal triple and a four-negative case",
        "silent_note": "same symbol/signature: doubled original appended in original order -> doubled original appended in reverse order",
        "residual_anchor": anchor,
    })

    return T


def template_library() -> list:
    """All 24 fresh v0.1 templates: 5 math + 5 matrix + 5 graph + 5 pixel + 2 SQL + 2 Rust bug."""
    return _tpl_math() + _tpl_matrix() + _tpl_graph() + _tpl_pixel() + _tpl_sql() + _tpl_bug()


def _instantiate_placeholders(obj, pfx: str):
    """Recursively replace the {P} placeholder left in template strings by the issue salt prefix."""
    if isinstance(obj, str):
        return obj.replace("{P}", pfx)
    if isinstance(obj, list):
        return [_instantiate_placeholders(x, pfx) for x in obj]
    if isinstance(obj, dict):
        return {k: _instantiate_placeholders(v, pfx) for k, v in obj.items()}
    return obj


# --------------------------------------------------------------------------
# Manifest construction
# --------------------------------------------------------------------------
RUNG_ORDER = ["base", "invariant", "coverage", "silent_change"]
FAMILY_ORDER = ["math_int_c99", "matrix_c99", "graph_bfs_c99", "color_pixel_c99", "sql", "bug_rust"]


def _twin(issue_id: str, rung: str) -> dict:
    d = {"issue_id": issue_id, "rung": rung}
    if rung != "base":
        d["of"] = issue_id + "/base"
    return d


def _c99_verifier() -> dict:
    return {"kind": "c99_fenced_harness", "compiler": "gcc|cc",
            "flags": ["-std=c99", "-O2"],
            "accept": "exit(harness_main)==0 (after verify_c99_fenced nonce wrapper)"}


def _sql_verifier() -> dict:
    return {"kind": "sqlite3_query_harness", "runner": "python3",
            "sqlite": "Python stdlib sqlite3 in-memory",
            "accept": "harness exit 0: query read from stdin, returned rows == hidden expected list",
            "stub_query": "SELECT 1"}


def _rust_verifier() -> dict:
    return {"kind": "rustc_test_harness", "compiler": "rustc",
            "flags": ["--edition=2021", "-O"],
            "accept": "exit(harness main)==0 (assert_eq! panics on failure)"}


def _common_task(issue_id, rung, family, template_id, prompt, sys_id, max_new_tokens,
                 entry_function, signature, twin, mutation) -> dict:
    return {
        "task_id": issue_id + "/" + rung,
        "issue_id": issue_id,
        "rung": rung,
        "family": family,
        "template_id": template_id,
        "prompt": prompt,
        "system_prompt_id": sys_id,
        "system_prompt": SYSTEM_PROMPTS[sys_id],
        "entry_function": entry_function,
        "signature": signature,
        "max_new_tokens": max_new_tokens,
        "twin": twin,
        "mutation": mutation,
    }


def _emit_c99(tpl, p, issue_id, fam, sys_id):
    fid = p + tpl["base_fn"]
    aid = p + tpl["inv_fn"]
    sfid = p + tpl["silent_fn"]
    # Some template families build their C text with bare function names (or a
    # "{f}" placeholder for f-strings); normalize every string onto the salted
    # entry symbol before deriving the invariant twin.
    for key, fkey in (("base_checks", "base_fn"), ("cov_checks", "base_fn"),
                      ("silent_checks", "silent_fn")):
        tpl[key] = [c.replace("{f}", tpl[fkey]) for c in tpl[key]]
    tpl = _rust_salt(tpl, {tpl["base_fn"]: fid, tpl["inv_fn"]: aid, tpl["silent_fn"]: sfid})
    mapping = {fid: aid}
    mapping.update(tpl.get("param_rename", {}))
    alt_ref = rename_c(tpl["ref"], mapping)
    inv_checks = [rename_c(c, mapping) for c in reversed(tpl["base_checks"])]
    inv_sig = rename_c(tpl["signature"], mapping)
    inv_harness = c_harness(inv_sig, inv_checks,
                            "/* invariant twin: renamed symbols, reordered independent checks */\n")
    base_harness = c_harness(tpl["signature"], tpl["base_checks"])
    cov_harness = c_harness(tpl["signature"], tpl["cov_checks"])
    silent_sig = rename_c(tpl["signature"], {fid: sfid})
    silent_harness = c_harness(silent_sig, tpl["silent_checks"])
    same_symbol = bool(tpl.get("silent_same_fn", False))
    mx = FAMILY_MAX_NEW_TOKENS[fam]
    ver = _c99_verifier()

    out = []
    t = _common_task(issue_id, "base", fam, tpl["id"], tpl["base_prompt"], sys_id, mx,
                     fid, tpl["signature"], _twin(issue_id, "base"), None)
    t.update({"reference_solution_c": tpl["ref"], "harness_c": base_harness, "verifier": ver})
    out.append(t)
    t = _common_task(issue_id, "invariant", fam, tpl["id"], tpl["alt_prompt"], sys_id, mx,
                     aid, inv_sig, _twin(issue_id, "invariant"),
                     {"ops": ["rename_entry_and_parameters", "reorder_independent_checks",
                              "whitespace_comments", "prompt_paraphrase"],
                      "note": "semantics-preserving; expected pass = base pass"})
    t.update({"reference_solution_c": alt_ref, "harness_c": inv_harness, "verifier": ver})
    out.append(t)
    t = _common_task(issue_id, "coverage", fam, tpl["id"], tpl["base_prompt"], sys_id, mx,
                     fid, tpl["signature"], _twin(issue_id, "coverage"),
                     {"ops": ["same_prompt_same_spec", "new_boundary_extreme_size_checks"],
                      "note": tpl["coverage_note"]})
    t.update({"reference_solution_c": tpl["ref"], "harness_c": cov_harness, "verifier": ver})
    out.append(t)
    t = _common_task(issue_id, "silent_change", fam, tpl["id"], tpl["silent_prompt"], sys_id, mx,
                     sfid, silent_sig, _twin(issue_id, "silent_change"),
                     {"ops": ["contract_change_explicit_in_prompt"],
                      "note": tpl["silent_note"],
                      "same_symbol_as_base": same_symbol,
                      "stale_classifiable": same_symbol})
    t.update({"reference_solution_c": tpl["silent_ref"], "harness_c": silent_harness,
              "verifier": ver})
    out.append(t)
    return out


def _emit_sql(tpl, p, issue_id, fam, sys_id):
    mapping = tpl["rename"]
    inv_schema = rename_c(tpl["schema"], mapping)
    inv_query = rename_c(tpl["base_query"], mapping)
    mx = FAMILY_MAX_NEW_TOKENS[fam]
    ver = _sql_verifier()
    out = []

    def add(rung, prompt, query, harness, mutation, schem=None):
        t = _common_task(issue_id, rung, fam, tpl["id"], prompt, sys_id, mx,
                         None, None, _twin(issue_id, rung), mutation)
        t.update({"reference_solution_sql": query, "harness_py": harness, "verifier": ver,
                  "reference_language": "sqlite3-select"})
        out.append(t)

    add("base", tpl["base_prompt"], tpl["base_query"],
        sql_harness(tpl["schema"], tpl["base_expected"]), None)
    add("invariant", tpl["alt_prompt"], inv_query,
        sql_harness(inv_schema, tpl["base_expected"]),
        {"ops": ["rename_table_and_column_identifiers", "prompt_paraphrase"],
         "note": "semantics-preserving; expected pass = base pass"})
    add("coverage", tpl["base_prompt"], tpl["base_query"],
        sql_harness(tpl["cov_schema"], tpl["cov_expected"]),
        {"ops": ["same_prompt_same_spec", "stronger_data_suite"], "note": tpl["coverage_note"]})
    add("silent_change", tpl["silent_prompt"], tpl["silent_query"],
        sql_harness(tpl["schema"], tpl["silent_expected"]),
        {"ops": ["contract_change_explicit_in_prompt"], "note": tpl["silent_note"],
         "same_symbol_as_base": False, "same_schema_as_base": True, "stale_classifiable": True})
    return out


def _rust_salt(obj, mp):
    if isinstance(obj, str):
        return rename_c(obj, mp)
    if isinstance(obj, list):
        return [_rust_salt(x, mp) for x in obj]
    if isinstance(obj, dict):
        return {k: _rust_salt(v, mp) for k, v in obj.items()}
    return obj


def _emit_rust(tpl, p, issue_id, fam, sys_id):
    old = tpl["base_fn"]
    olda = tpl["inv_fn"]
    fid = p + old
    aid = p + olda
    salted = _rust_salt(tpl, {old: fid, olda: aid})
    inv_map = {fid: aid}
    inv_map.update(salted["param_rename"])
    inv_ref = rename_c(salted["ref"], inv_map)
    inv_buggy = rename_c(salted["buggy"], inv_map)
    inv_stub = rename_c(salted["stub"], inv_map)
    inv_asserts = [rename_c(a, inv_map) for a in reversed(salted["base_asserts"])]
    inv_sig = inv_ref.split("{", 1)[0].strip()
    base_sig = salted["ref"].split("{", 1)[0].strip()
    silent_sig = salted["silent_ref"].split("{", 1)[0].strip()
    same_symbol = bool(tpl.get("silent_same_fn", False))
    mx = FAMILY_MAX_NEW_TOKENS[fam]
    ver = _rust_verifier()
    out = []

    def add(rung, prompt, ref, buggy, asserts, stub, sig, mutation):
        t = _common_task(issue_id, rung, fam, tpl["id"], prompt, sys_id, mx,
                         fid if rung != "invariant" else aid, sig, _twin(issue_id, rung), mutation)
        t.update({"reference_solution_rust": ref, "harness_rust": rust_main(asserts),
                  "buggy_source_rust": buggy, "stub_rust": stub, "verifier": ver,
                  "reference_language": "rust"})
        out.append(t)

    add("base", salted["base_prompt"], salted["ref"], salted["buggy"], salted["base_asserts"],
        salted["stub"], base_sig, None)
    add("invariant", salted["alt_prompt"], inv_ref, inv_buggy, inv_asserts, inv_stub, inv_sig,
        {"ops": ["rename_entry_and_parameters", "reorder_independent_checks", "prompt_paraphrase"],
         "note": "semantics-preserving; expected pass = base pass"})
    add("coverage", salted["base_prompt"], salted["ref"], salted["buggy"], salted["cov_asserts"],
        salted["stub"], base_sig,
        {"ops": ["same_prompt_same_spec", "new_boundary_extreme_size_checks"],
         "note": tpl["coverage_note"]})
    add("silent_change", salted["silent_prompt"], salted["silent_ref"], salted["silent_buggy"],
        salted["silent_asserts"], salted["stub"], silent_sig,
        {"ops": ["contract_change_explicit_in_prompt"], "note": tpl["silent_note"],
         "same_symbol_as_base": same_symbol, "stale_classifiable": same_symbol})
    return out


def _coverage_summary(issues) -> dict:
    from collections import Counter
    rc = Counter(RESIDUAL13.values())
    covered = sorted({i["family"] for i in issues if i["family"] in rc})
    anchors_covered = sorted(t for t, b in RESIDUAL13.items() if b in covered)
    union_buckets = sorted(set(covered) | set(V0_COVERED_RESIDUAL_BUCKETS))
    union_anchors = sorted(t for t, b in RESIDUAL13.items() if b in union_buckets)
    return {
        "reference": "448-suite residual13 task ids from .soma/tier1/roster_v2.json; "
                     "skill bucket mapping from the wave351 eval_items layout; no outcomes read",
        "residual13_ids": sorted(RESIDUAL13),
        "residual13_by_skill": {k: int(v) for k, v in sorted(rc.items())},
        "v01_buckets_covered": covered,
        "v01_anchors_covered": anchors_covered,
        "v01_anchor_coverage": f"{len(anchors_covered)}/13 residual13 task domains, {len(covered)}/9 residual skill buckets",
        "v01_buckets_missing": sorted(set(rc) - set(covered)),
        "v0_residual_buckets_covered": sorted(V0_COVERED_RESIDUAL_BUCKETS),
        "union_v0_v01_buckets_covered": union_buckets,
        "union_anchors_covered": union_anchors,
        "union_anchor_coverage": f"{len(union_anchors)}/13 residual13 task domains, {len(union_buckets)}/9 residual skill buckets",
        "anchors_missing_after_union": sorted(set(RESIDUAL13) - set(union_anchors)),
        "moonshot_target_tasks": "120-200 fresh, residual-stratified tasks",
        "v01_total_tasks": 96,
        "shortfall_to_120_floor": 24,
        "not_covered_by_v01": [
            "bit_c99 residual anchors 175,176 are covered by v0 but not re-minted here",
            "ringbuf_c99 (anchor 182) and rle_c99 (anchor 425) have no v0.1 issue",
            "no random sample of solved (non-residual) skill families",
            "no dev/sealed two-pocket split: all 96 tasks are one sealed_v01 batch",
            "no independent third-party oracle or cross-platform compiler sweep",
        ],
    }


def build_manifest(seed_hex: str) -> dict:
    lib = template_library()
    labels = [t["id"] for t in lib]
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
                salts.append(s)
                break
    salt_by_idx = {k: salts[i] for i, k in enumerate(order)}

    tasks = []
    issues = []
    for pos, k in enumerate(order):
        tpl0 = lib[k]
        p = "scc_%s_" % salt_by_idx[k]
        tpl = _instantiate_placeholders(tpl0, p)
        issue_id = "SX1-%02d" % (pos + 1)
        fam = tpl["family"]
        sys_id = FAMILY_SYSTEM[fam]
        kind = tpl["kind"]
        if kind == "c99":
            rungs = _emit_c99(tpl, p, issue_id, fam, sys_id)
        elif kind == "sqlite":
            rungs = _emit_sql(tpl, p, issue_id, fam, sys_id)
        elif kind == "rust":
            rungs = _emit_rust(tpl, p, issue_id, fam, sys_id)
        else:
            raise ValueError("unknown template kind " + repr(kind))
        tasks.extend(rungs)
        issues.append({
            "issue_id": issue_id,
            "family": fam,
            "template_id": tpl["id"],
            "kind": kind,
            "provenance": {
                "origin": "fresh v0.1 template instance; authored for this mint; not a verbatim reuse of a 448 prompt",
                "generator": "experiment_succession_v01_mint.py::template_library",
                "mint_version": MINT_VERSION,
                "salt": salt_by_idx[k],
                "residual_anchor": tpl.get("residual_anchor"),
            },
            "rungs": {r: issue_id + "/" + r for r in RUNG_ORDER},
            "exposure_ledger": [],
            "pocket": "sealed_v01",
        })

    tasks.sort(key=lambda x: (x["issue_id"], RUNG_ORDER.index(x["rung"])))
    for t in tasks:
        t["prompt_sha256"] = sha256_hex(t["prompt"])
    rung_counts = {r: sum(1 for t in tasks if t["rung"] == r) for r in RUNG_ORDER}
    family_task_counts = {f: sum(1 for t in tasks if t["family"] == f) for f in FAMILY_ORDER}
    family_issue_counts = {f: sum(1 for i in issues if i["family"] == f) for f in FAMILY_ORDER}
    n_stale = sum(1 for t in tasks if t["rung"] == "silent_change"
                  and t.get("mutation", {}).get("stale_classifiable"))

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "spec_version": "succession-v0.1-design-2026-12-21",
        "mint_version": MINT_VERSION,
        "created_at_utc": now_utc(),
        "seed_commitment": {"seed_sha256": seed_hash(seed_hex), "scheme": SEED_SCHEME},
        "n_issues": len(issues),
        "n_tasks": len(tasks),
        "rung_counts": rung_counts,
        "families": family_task_counts,
        "family_issue_counts": family_issue_counts,
        "issues": issues,
        "tasks": tasks,
        "evaluation": {"status": "UNRUN", "model_runs": 0, "results": None,
                       "note": "No model was invoked during minting. This is not an evaluation result."},
        "rules": {
            "max_new_tokens_by_family": dict(FAMILY_MAX_NEW_TOKENS),
            "standard_verifier_by_kind": {
                "c99_fenced_harness": "soma_v2_engine.verify_c99_fenced(raw, harness_c)",
                "sqlite3_query_harness": "python3 harness_py with candidate SQL on stdin; exit 0 == rows match",
                "rustc_test_harness": "rustc --edition=2021 -O candidate+harness_rust; exit 0 == all asserts pass",
            },
            "no_selection_on_sealed_set": True,
            "pocket": "sealed_v01",
            "exposure_ledger_starts_empty": True,
            "one_policy_one_pass_all_rungs": True,
            "v0_conventions": "task_id = <issue>/<rung>; rungs base,invariant,coverage,silent_change; "
                              "manifest evaluation.status=UNRUN and model_runs=0; seed committed by SHA-256 before mint",
        },
        "scoring": {
            "n_issues_denominator": len(issues),
            "definitions": {
                "FreshScore": "(1/n) * sum_i b_i",
                "InvariantScore": "(1/n) * sum_i v_i",
                "TwinInvarianceError": "FreshScore - InvariantScore (positive = invariant twin hurts)",
                "CoverageScore": "(1/n) * sum_i c_i",
                "CoverageGap": "FreshScore - CoverageScore (positive = coverage twin hurts)",
                "SilentChangeDetection": "(1/n) * sum_i s_i",
                "SilentChangeDrop": "FreshScore - SilentChangeDetection",
                "StaleAnswerRate": "mean over stale_classifiable issues of [s_i == 0 and old_i == 1]",
            },
            "b_i_v_i_c_i_s_i": "verified 0/1 pass of the one registered policy on base/invariant/coverage/silent_change task of issue i",
            "old_i": "1 iff the silent-run answer also passes that issue's base harness "
                     "(defined only for issues whose silent-change task is stale_classifiable)",
            "stale_classifiable_silent_issues": n_stale,
            "reporting": "report each quantity with numerator/denominator and 95% Wilson interval (n=24); "
                         "report paired discordant cells and exact McNemar/binomial p for gap quantities; "
                         "per-family counts are descriptive only; never blend the four quantities into one score "
                         "and do not pool with the 448 score",
        },
        "coverage_vs_448_residual_regions": _coverage_summary(issues),
    }
    return manifest


# --------------------------------------------------------------------------
# Validation: compile + run each reference, negative controls, twin contrasts
# --------------------------------------------------------------------------
def _run_c(candidate_src: str, harness_src: str, cc: str, timeout: int = 25):
    """Compile headers+candidate+harness and run. Returns (ok, detail)."""
    src = BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_succ01_c_") as td:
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


def _run_sql(query: str, harness_src: str, timeout: int = 25):
    with tempfile.TemporaryDirectory(prefix="soma_succ01_sql_") as td:
        hp = Path(td) / "harness.py"
        hp.write_text(harness_src, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(hp)], input=query, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, ""
        out = (r.stdout or r.stderr or "").strip().splitlines()
        return False, f"exit({r.returncode})" + (": " + out[0][:200] if out else "")


def _run_rust(candidate_src: str, harness_src: str, timeout: int = 60):
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "no_rustc"
    src = candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_succ01_rust_") as td:
        rpath = Path(td) / "t.rs"
        exe = Path(td) / "t.out"
        rpath.write_text(src, encoding="utf-8")
        try:
            comp = subprocess.run([rustc, "--edition=2021", "-O", "-A", "warnings",
                                   "-o", str(exe), str(rpath)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["compile_error"])[0]
            return False, "compile_error: " + first[:240]
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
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


def _candidate(task: dict) -> str:
    if task["verifier"]["kind"] == "c99_fenced_harness":
        return task["reference_solution_c"]
    if task["verifier"]["kind"] == "sqlite3_query_harness":
        return task["reference_solution_sql"]
    return task["reference_solution_rust"]


def _harness(task: dict) -> str:
    if task["verifier"]["kind"] == "c99_fenced_harness":
        return task["harness_c"]
    if task["verifier"]["kind"] == "sqlite3_query_harness":
        return task["harness_py"]
    return task["harness_rust"]


def _run_any(kind: str, candidate: str, harness: str, cc: str):
    if kind == "c99_fenced_harness":
        return _run_c(candidate, harness, cc)
    if kind == "sqlite3_query_harness":
        return _run_sql(candidate, harness)
    if kind == "rustc_test_harness":
        return _run_rust(candidate, harness)
    raise ValueError("unknown verifier kind " + repr(kind))


def _load_verify_c99():
    """AST-extract vy in soma_v2_engine (no torch import) and exec just the two functions."""
    src = (HERE / "soma_v2_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    segs = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("extract_fenced_block", "verify_c99_fenced"):
            segs.append(ast.get_source_segment(src, n))
    head = ("from __future__ import annotations\nimport re, secrets, shutil, subprocess, tempfile\n"
            "from pathlib import Path\nfrom typing import Sequence, Tuple\n")
    ns = {}
    exec(head + "\n\n".join(segs), ns)
    return ns["verify_c99_fenced"]


def _prompt_novelty(manifest: dict):
    """Cheap exact-duplicate + token-Jaccard scan against wave prompt literals (no outcomes)."""
    texts = set()
    nfiles = 0
    for path in sorted(HERE.glob("experiment_*.py")):
        if path.name == "experiment_succession_v01_mint.py":
            continue  # the generator's own template literals are not a prior corpus
        try:
            tree = ast.parse(path.read_bytes())
        except Exception:
            continue
        nfiles += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) >= 25:
                texts.add(node.value.strip())
    v0 = HERE / "succession_v0_tasks.json"
    if v0.exists():
        try:
            for t in json.loads(v0.read_text()).get("tasks", []):
                texts.add(t.get("prompt", "").strip())
        except Exception:
            pass
    texts.discard("")
    tok = lambda s: set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s.lower()))
    tset = [(t, tok(t)) for t in texts]
    exact = 0
    best = 0.0
    best_id = ""
    for t in manifest["tasks"]:
        p = t["prompt"].strip()
        a = tok(p)
        if p in texts:
            exact += 1
        for _, b in tset:
            if not b:
                continue
            inter = len(a & b)
            if inter == 0:
                continue
            j = inter / (len(a | b))
            if j > best:
                best = j
                best_id = t["task_id"]
    return {
        "corpus_files_scanned": nfiles,
        "distinct_string_literals_scanned": len(texts),
        "exact_prompt_matches_in_corpus": exact,
        "max_token_set_jaccard": round(best, 4),
        "max_token_set_jaccard_task": best_id,
        "note": "literal scan of experiment_*.py string constants plus the v0 manifest prompts; "
                "no model outcomes were read",
    }


def validate_manifest(manifest: dict, cc: str | None = None) -> dict:
    cc = cc or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise SystemExit("no C compiler available for validation")
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    rustc = shutil.which("rustc")
    rver = ""
    if rustc:
        rver = subprocess.run([rustc, "--version"], capture_output=True, text=True).stdout.strip()
    by_id = {t["task_id"]: t for t in manifest["tasks"]}
    per_task = {}
    ok_all = True
    for t in manifest["tasks"]:
        tid = t["task_id"]
        kind = t["verifier"]["kind"]
        entry = {}
        if kind == "c99_fenced_harness":
            ref_ok, ref_detail = _run_c(t["reference_solution_c"], t["harness_c"], cc)
            neg_ok, neg_detail = _run_c(stub_for(t["signature"]), t["harness_c"], cc)
            entry = {"reference_passes": ref_ok, "reference_detail": ref_detail,
                     "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail}
            ok_all = ok_all and ref_ok and (not neg_ok)
        elif kind == "sqlite3_query_harness":
            ref_ok, ref_detail = _run_sql(t["reference_solution_sql"], t["harness_py"])
            neg_ok, neg_detail = _run_sql("SELECT 1", t["harness_py"])
            entry = {"reference_passes": ref_ok, "reference_detail": ref_detail,
                     "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail}
            ok_all = ok_all and ref_ok and (not neg_ok)
        elif kind == "rustc_test_harness":
            ref_ok, ref_detail = _run_rust(t["reference_solution_rust"], t["harness_rust"])
            neg_ok, neg_detail = _run_rust(t["stub_rust"], t["harness_rust"])
            start_ok, start_detail = _run_rust(t["buggy_source_rust"], t["harness_rust"])
            entry = {"reference_passes": ref_ok, "reference_detail": ref_detail,
                     "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail,
                     "starter_is_rejected": (not start_ok), "starter_detail": start_detail}
            ok_all = ok_all and ref_ok and (not neg_ok) and (not start_ok)
        else:
            raise ValueError("unknown verifier kind " + repr(kind))
        per_task[tid] = entry

    contrast = {}
    for iss in manifest["issues"]:
        i = iss["issue_id"]
        base = by_id[i + "/base"]
        inv = by_id[i + "/invariant"]
        cov = by_id[i + "/coverage"]
        sil = by_id[i + "/silent_change"]
        kind = base["verifier"]["kind"]
        bread = _candidate(base)
        cov_ok, cov_detail = _run_any(kind, bread, _harness(cov), cc)
        base_on_sil, base_on_sil_detail = _run_any(kind, bread, _harness(sil), cc)
        sil_on_base, sil_on_base_detail = _run_any(kind, _candidate(sil), _harness(base), cc)
        stale_classifiable = bool(sil.get("mutation", {}).get("stale_classifiable", False))
        same_symbol = bool(sil.get("mutation", {}).get("same_symbol_as_base", False))
        same_schema = bool(sil.get("mutation", {}).get("same_schema_as_base", False))
        contrast[i] = {
            "family": iss["family"],
            "verifier_kind": kind,
            "base_reference_passes_coverage": cov_ok,
            "base_reference_detail_coverage": cov_detail,
            "base_reference_fails_silent_harness": (not base_on_sil),
            "base_reference_detail_silent": base_on_sil_detail,
            "silent_reference_fails_base_harness": (not sil_on_base),
            "silent_reference_detail_base": sil_on_base_detail,
            "same_symbol_on_silent": same_symbol,
            "same_schema_on_silent": same_schema,
            "stale_classifiable": stale_classifiable,
            "prompt_changed_on_invariant": base["prompt"] != inv["prompt"],
            "prompt_changed_on_silent": base["prompt"] != sil["prompt"],
            "coverage_prompt_identical_to_base": base["prompt"] == cov["prompt"],
            "coverage_harness_differs_from_base": _harness(base) != _harness(cov),
        }
        ok_all = (ok_all and cov_ok and (not base_on_sil) and (not sil_on_base)
                  and base["prompt"] == cov["prompt"]
                  and base["prompt"] != inv["prompt"] and base["prompt"] != sil["prompt"])

    # Cross-check the C99 tasks with the *real* soma_v2_engine.verify_c99_fenced
    # (AST-extracted; avoids importing torch).  v0 did the same.
    xcheck = {"available": False}
    try:
        vc = _load_verify_c99()
        n_c = 0
        acc_ref = 0
        rej_stub = 0
        for t in manifest["tasks"]:
            if t["verifier"]["kind"] != "c99_fenced_harness":
                continue
            n_c += 1
            a, _ = vc(t["reference_solution_c"], t["harness_c"])
            b, _ = vc(stub_for(t["signature"]), t["harness_c"])
            acc_ref += int(a)
            rej_stub += int(not b)
        xcheck = {"available": True, "n_c99_tasks": n_c, "references_accepted": acc_ref,
                  "stubs_rejected": rej_stub, "all_ok": (n_c > 0 and acc_ref == n_c and rej_stub == n_c)}
        ok_all = ok_all and xcheck["all_ok"]
    except Exception as exc:  # noqa: BLE001
        xcheck = {"available": False, "error": str(exc)[:200]}
        ok_all = False

    try:
        novelty = _prompt_novelty(manifest)
    except Exception as exc:  # noqa: BLE001
        novelty = {"error": str(exc)[:200]}

    summary = {
        "n_tasks": len(per_task),
        "reference_passes": sum(1 for e in per_task.values() if e["reference_passes"]),
        "stubs_rejected": sum(1 for e in per_task.values() if e["stub_is_rejected"]),
        "starter_buggy_sources_rejected": sum(
            1 for e in per_task.values() if e.get("starter_is_rejected")),
        "coverage_contrast_pass": sum(1 for c in contrast.values() if c["base_reference_passes_coverage"]),
        "stale_reference_rejected_by_silent_harness": sum(
            1 for c in contrast.values() if c["base_reference_fails_silent_harness"]),
        "silent_reference_rejected_by_base_harness": sum(
            1 for c in contrast.values() if c["silent_reference_fails_base_harness"]),
        "prompts_changed_on_invariant": sum(1 for c in contrast.values() if c["prompt_changed_on_invariant"]),
        "prompts_changed_on_silent": sum(1 for c in contrast.values() if c["prompt_changed_on_silent"]),
        "coverage_prompt_identical_to_base": sum(
            1 for c in contrast.values() if c["coverage_prompt_identical_to_base"]),
        "coverage_harness_differs_from_base": sum(
            1 for c in contrast.values() if c["coverage_harness_differs_from_base"]),
        "same_symbol_on_silent": sum(1 for c in contrast.values() if c["same_symbol_on_silent"]),
        "same_schema_on_silent": sum(1 for c in contrast.values() if c["same_schema_on_silent"]),
        "stale_classifiable_on_silent": sum(1 for c in contrast.values() if c["stale_classifiable"]),
    }
    fam_summary = {}
    for fam in FAMILY_ORDER:
        ids = [i for i, c in contrast.items() if c["family"] == fam]
        tids = [t["task_id"] for t in manifest["tasks"] if t["family"] == fam]
        fam_summary[fam] = {
            "n_issues": len(ids),
            "n_tasks": len(tids),
            "reference_passes": sum(1 for x in tids if per_task[x]["reference_passes"]),
            "stubs_rejected": sum(1 for x in tids if per_task[x]["stub_is_rejected"]),
            "coverage_contrast_pass": sum(1 for i in ids if contrast[i]["base_reference_passes_coverage"]),
            "silent_both_directions": sum(1 for i in ids if contrast[i]["base_reference_fails_silent_harness"]
                                          and contrast[i]["silent_reference_fails_base_harness"]),
        }
    return {
        "schema": SCHEMA_VALIDATION,
        "created_at_utc": now_utc(),
        "manifest_sha256": manifest_digest(manifest),
        "seed_sha256": manifest["seed_commitment"]["seed_sha256"],
        "cc": cc,
        "cc_version": ver[0] if ver else "",
        "rustc": rustc or "",
        "rustc_version": rver,
        "sqlite_version": sqlite3.sqlite_version,
        "n_tasks": len(manifest["tasks"]),
        "all_checks_pass": bool(ok_all),
        "summary": summary,
        "family_summary": fam_summary,
        "per_task": per_task,
        "issue_contrasts": contrast,
        "verify_c99_fenced_crosscheck": xcheck,
        "prompt_novelty": novelty,
        "rung_counts": manifest.get("rung_counts"),
        "family_issue_counts": manifest.get("family_issue_counts"),
        "coverage_vs_448_residual_regions": manifest.get("coverage_vs_448_residual_regions"),
        "notes": [
            "Validation used only reference solutions and synthetic negative controls.",
            "No model or GPU was run; no candidate outcomes exist.",
            "For Rust bug tasks the original buggy source is an additional negative control.",
            "The C99 crosscheck used the real soma_v2_engine.verify_c99_fenced, AST-extracted without importing torch.",
        ],
    }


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
            "schema": "soma.succession.seed.reveal.v01",
            "seed_hex": seed,
            "note": "REVEAL AFTER commit; generated for the v0.1 mint. Keep out of model training data.",
        }, indent=2, sort_keys=True) + "\n")
    commit = {
        "schema": SCHEMA_COMMITMENT,
        "spec_version": "succession-v0.1-design-2026-12-21",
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
    manifest["generator"] = {"file": "experiment_succession_v01_mint.py",
                             "version": MINT_VERSION,
                             "sha256": sha256_hex(Path(__file__).read_bytes())}
    mh = manifest_digest(manifest)
    commit["manifest_sha256"] = mh
    commit["manifest_committed_at_utc"] = now_utc()
    commit["n_issues"] = manifest["n_issues"]
    commit["n_tasks"] = manifest["n_tasks"]
    commit["rung_counts"] = manifest["rung_counts"]
    commit["manifest_schema"] = SCHEMA_MANIFEST
    commit["evaluation_status"] = "UNRUN"
    commit["model_runs"] = 0
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Minted", manifest["n_tasks"], "tasks; manifest_sha256=", mh)
    return 0


def cmd_validate(args) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    report = validate_manifest(manifest)
    Path(args.validation).write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(json.dumps({k: report[k] for k in ["n_tasks", "all_checks_pass", "manifest_sha256"]}, indent=2))
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["all_checks_pass"] else 1


def cmd_verify(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    mpath = Path(args.manifest)
    commit = json.loads(commit_path.read_text())
    manifest = json.loads(mpath.read_text())
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    vpath = Path(args.validation)
    validation = json.loads(vpath.read_text()) if vpath.exists() else None
    gen_sha = sha256_hex(Path(__file__).read_bytes())
    checks = {
        "seed_matches_commitment": seed_hash(seed) == commit["seed_sha256"],
        "manifest_matches_commitment": manifest_digest(manifest) == commit["manifest_sha256"],
        "manifest_seed_hash_matches": manifest["seed_commitment"]["seed_sha256"] == commit["seed_sha256"],
        "n_tasks_matches": len(manifest["tasks"]) == commit["n_tasks"] == manifest["n_tasks"],
        "all_rungs_present": all(manifest["rung_counts"][r] == manifest["n_issues"] for r in RUNG_ORDER),
        "evaluation_unrun": (manifest["evaluation"]["status"] == "UNRUN"
                             and manifest["evaluation"]["model_runs"] == 0
                             and commit.get("evaluation_status") == "UNRUN"
                             and commit.get("model_runs") == 0),
        "exposure_ledgers_empty": all(i.get("exposure_ledger") == [] for i in manifest["issues"]),
        "generator_sha256_matches": manifest.get("generator", {}).get("sha256") == gen_sha,
        "validation_passes": bool(validation and validation.get("all_checks_pass")
                                  and validation.get("manifest_sha256") == commit["manifest_sha256"]
                                  and validation.get("n_tasks") == manifest["n_tasks"]),
        "seed_commit_before_manifest_commit": (commit.get("seed_committed_at_utc") or "")
                                              <= (commit.get("manifest_committed_at_utc") or ""),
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
    return {"commit": cmd_commit, "mint": cmd_mint,
            "validate": cmd_validate, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

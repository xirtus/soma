#!/usr/bin/env python3
"""SomaFuzz v0.1 audit -- independent, spec-derived Python oracles for the
Succession v0.1 accepted C answers.

CPU only.  No model is called, no Colab/GPU is touched, and no existing file is
modified.  The only inputs are read-only:

  * soma-next/moonshot/succession_v01_tasks.json           (96 tasks, 24 issues)
  * .soma-colab-runtime/wave338-recovery/succession_v01_results.answers.jsonl
  * .soma-colab-runtime/wave338-recovery/succession_v01_results.ledger.jsonl

The oracle for each of the four C99 families is written from the *prompt
specification* in the task JSON.  The original harness_c is never compiled,
executed or consulted by the oracle; it remains part of the input metadata only.
The accepted answer text is the only candidate source.

Method (same shape as SomaFuzz v0):

  1. For every accepted C task (answers.jsonl pass == 1) extract the fenced
     block exactly like verify_c99_fenced / v0 did.
  2. Compile candidate and a generated driver as separate translation units
     (candidate with -Dmain=__soma_candidate_main; base headers prepended).
     Value builds: gcc-15 -std=c99 -O2 and clang -std=c99 -O2.
     Sanitizer build: clang -std=c99 -O1 -g -fsanitize=address,undefined
                      -fno-sanitize-recover=all.
  3. Feed a deterministic corpus: hand-written boundary cases first, then
     seeded random cases.  Compare every printed value with the independent
     Python oracle.
  4. Verdicts: VALUE_WRONG, CRASH_OR_INCOMPLETE, TIMEOUT, SANITIZER_ONLY,
     CLEAN (plus COMPILE_FAIL / DRIVER_TOKEN_MISMATCH safety states).  A
     sanitizer build that does not compile (e.g. GNU nested functions are a
     GCC extension) is reported explicitly: the verdict is then CLEAN with
     sanitizer_covered=false, never a silent sanitizer pass.

References: the task's own reference_solution_c is run through the same
oracle/driver for every one of the 80 C tasks as a strong prompt-level check.
`--selftest` runs a set of hand-written oracle spot assertions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TASKS_PATH = HERE / "succession_v01_tasks.json"
RECOVERY = REPO / ".soma-colab-runtime" / "wave338-recovery"
ANSWERS_PATH = RECOVERY / "succession_v01_results.answers.jsonl"
LEDGER_PATH = RECOVERY / "succession_v01_results.ledger.jsonl"
DEFAULT_OUT = HERE / "somafuzz_v01_audit_results.json"
DEFAULT_SEED = 20261221

UINT32_MAX = 2 ** 32 - 1
UINT64_MAX = 2 ** 64 - 1
INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1
INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1
SENTINEL = 0x5A  # guard/untouched byte for zero-area driver outputs

C_FAMILIES = ("graph_bfs_c99", "math_int_c99", "matrix_c99", "color_pixel_c99")
FAMILY_ORDER = ("graph_bfs_c99", "math_int_c99", "matrix_c99", "color_pixel_c99")

# Succession v0.1 issue id -> oracle kind.  The rung (normal vs silent_change)
# selects the semantic variant; base/invariant/coverage share a prompt spec.
ISSUE_KIND = {
    "SX1-04": "has_cycle",
    "SX1-05": "count_reachable",
    "SX1-06": "flood_fill",
    "SX1-13": "bfs_farthest",
    "SX1-17": "count_components",
    "SX1-02": "is_prime",
    "SX1-09": "sum_multiples",
    "SX1-16": "collatz",
    "SX1-19": "digit_sum",
    "SX1-24": "isqrt",
    "SX1-01": "boundary_sum",
    "SX1-10": "matvec",
    "SX1-11": "diag_skew",
    "SX1-21": "prefix_sum",
    "SX1-23": "rotate",
    "SX1-08": "pack_rgb565",
    "SX1-12": "alpha_blend",
    "SX1-15": "add_rgb888",
    "SX1-18": "checkerboard",
    "SX1-22": "luma",
}


def _load_sfv0():
    """Load the read-only v0 helper module (candidate extraction/compile/run)."""
    modname = "experiment_somafuzz_v0"
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, HERE / "experiment_somafuzz_v0.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


sfv0 = _load_sfv0()
SF_CAP = sfv0.SF_CAP

U32_EDGE = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 256,
            0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
            0xAAAAAAAA, 0x55555555, 0x0000FFFF, 0xFFFF0000, 0x0F0F0F0F, 0x12345678]
I32_EDGE = [0, 1, -1, 2, -2, 3, -3, 127, 128, -128, 32767, 32768, -32768, -32769,
            INT32_MAX - 1, INT32_MAX, INT32_MIN + 1, INT32_MIN,
            0x12345678, -0x12345678]
U64_EDGE = [0, 1, 2, 3, 4, 10, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1,
            2 ** 63 - 1, 2 ** 63, 2 ** 63 + 1, 2 ** 64 - 2, 2 ** 64 - 1,
            0xAAAAAAAAAAAAAAAA, 0x5555555555555555,
            9999999999999999999, 10000000000000000000]


# ---------------------------------------------------------------------------
# Oracle (pure prompt-spec Python).  oracle(kind, variant, args) -> tuple
# ---------------------------------------------------------------------------

def _is_prime64(n: int) -> bool:
    return bool(sfv0._is_prime64(n))


def _bfs_dist(adj: Sequence[int], n: int, src: int) -> List[int]:
    dist = [-1] * n
    dist[src] = 0
    q = [src]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        base = u * n
        for v in range(n):
            if adj[base + v] != 0 and dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _has_cycle(adj: Sequence[int], n: int) -> int:
    if n == 0:
        return 0
    indeg = [0] * n
    for u in range(n):
        for v in range(n):
            if adj[u * n + v] != 0:
                indeg[v] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    head = 0
    seen = 0
    while head < len(q):
        u = q[head]
        head += 1
        seen += 1
        for v in range(n):
            if adj[u * n + v] != 0:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    return 1 if seen < n else 0


def _flood_area(grid: Sequence[int], rows: int, cols: int, r0: int, c0: int,
                diag: bool) -> int:
    if r0 < 0 or r0 >= rows or c0 < 0 or c0 >= cols:
        return 0
    if grid[r0 * cols + c0] == 0:
        return 0
    seen = [[False] * cols for _ in range(rows)]
    seen[r0][c0] = True
    stack = [(r0, c0)]
    count = 0
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while stack:
        r, c = stack.pop()
        count += 1
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not seen[nr][nc]:
                if grid[nr * cols + nc] != 0:
                    seen[nr][nc] = True
                    stack.append((nr, nc))
    return count


def _components(adj: Sequence[int], n: int) -> List[int]:
    """Component sizes of an undirected adjacency matrix (n == 0 -> [])."""
    seen = [False] * n
    sizes: List[int] = []
    for s in range(n):
        if seen[s]:
            continue
        if n > 0:
            seen[s] = True
        stack = [s]
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for v in range(n):
                if adj[u * n + v] != 0 and not seen[v]:
                    seen[v] = True
                    stack.append(v)
        sizes.append(sz)
    return sizes


def _collatz(n: int, halving_only: bool) -> int:
    if n < 1:
        raise ValueError("collatz domain n>=1")
    x = n
    half = 0
    total = 0
    while x != 1:
        if x & 1:
            x = 3 * x + 1
        else:
            x //= 2
            half += 1
        total += 1
    return half if halving_only else total


def _sum_mult(bound: int, k: int, inclusive: bool) -> int:
    if k < 1:
        raise ValueError("sum_multiples domain k>=1")
    if inclusive:
        m = bound // k
    else:
        m = (bound - 1) // k if bound > 0 else 0
    s = k * m * (m + 1) // 2
    if s > UINT64_MAX:
        raise ValueError("sum_multiples result does not fit uint64_t")
    return s


def _matvec(a: Sequence[int], x: Sequence[int], n: int, transpose: bool) -> Tuple[int, ...]:
    out = [0] * n
    if n == 0:
        return ()
    if not transpose:
        for i in range(n):
            s = 0
            for j in range(n):
                s += a[i * n + j] * x[j]
            out[i] = s
    else:
        for j in range(n):
            s = 0
            for i in range(n):
                s += a[i * n + j] * x[i]
            out[j] = s
    for v in out:
        if not (INT32_MIN <= v <= INT32_MAX):
            raise ValueError("matvec result does not fit int32_t")
    return tuple(out)


def _matvec_domain_ok(a: Sequence[int], x: Sequence[int], n: int, transpose: bool) -> bool:
    """Prompt: accumulate in int64_t and final results fit in int32_t."""
    try:
        _matvec(a, x, n, transpose)
    except ValueError:
        return False
    if n == 0:
        return True
    for o in range(n):
        if not transpose:
            terms = [a[o * n + j] * x[j] for j in range(n)]
        else:
            terms = [a[i * n + o] * x[i] for i in range(n)]
        if sum(abs(t) for t in terms) > INT64_MAX:
            return False
    return True


def oracle(kind: str, variant: str, args: tuple) -> tuple:
    silent = (variant == "silent")
    if kind == "has_cycle":
        adj, n = args
        cyc = _has_cycle(adj, n)
        return ((1 - cyc) if silent else cyc,)
    if kind == "count_reachable":
        adj, n, src = args
        d = _bfs_dist(adj, n, src)
        c = sum(1 for z in d if z >= 0)
        return ((c - 1) if silent else c,)
    if kind == "flood_fill":
        grid, rows, cols, r0, c0 = args
        return (_flood_area(grid, rows, cols, r0, c0, silent),)
    if kind == "bfs_farthest":
        adj, n, src = args
        d = _bfs_dist(adj, n, src)
        bestd = max(d)
        cand = [i for i in range(n) if d[i] == bestd]
        return ((max(cand) if silent else min(cand)),)
    if kind == "count_components":
        adj, n = args
        sizes = _components(adj, n)
        if silent:
            return (sum(1 for s in sizes if s >= 2),)
        return (len(sizes),)
    if kind == "is_prime":
        n, = args
        if silent:
            return (1 if (n == 1 or _is_prime64(n)) else 0,)
        return (1 if _is_prime64(n) else 0,)
    if kind == "sum_multiples":
        bound, k = args
        return (_sum_mult(bound, k, silent),)
    if kind == "collatz":
        n, = args
        return (_collatz(n, silent),)
    if kind == "digit_sum":
        x, = args
        if silent:
            return (0 if x == 0 else 1 + (x - 1) % 9,)
        return (sum(int(ch) for ch in str(x)),)
    if kind == "isqrt":
        x, = args
        r = math.isqrt(x)
        if silent and r * r < x:
            r += 1
        return (r,)
    if kind == "boundary_sum":
        m, rows, cols = args
        if rows < 1 or cols < 1:
            raise ValueError("boundary_sum domain rows,cols>=1")
        if silent:
            if rows < 3 or cols < 3:
                return (0,)
            return (sum(m[r * cols + c] for r in range(1, rows - 1)
                        for c in range(1, cols - 1)),)
        s = 0
        for r in range(rows):
            for c in range(cols):
                if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                    s += m[r * cols + c]
        return (s,)
    if kind == "matvec":
        a, x, n = args
        return _matvec(a, x, n, silent)
    if kind == "diag_skew":
        m, n = args
        main = sum(m[i * n + i] for i in range(n))
        anti = sum(m[i * n + (n - 1 - i)] for i in range(n))
        return (anti - main if silent else main - anti,)
    if kind == "prefix_sum":
        inp, rows, cols = args
        out = [0] * (rows * cols)
        if silent:
            for r in range(rows):
                for c in range(cols):
                    out[r * cols + c] = sum(inp[i * cols + j] for i in range(r)
                                            for j in range(c))
        else:
            for r in range(rows):
                for c in range(cols):
                    out[r * cols + c] = sum(inp[i * cols + j] for i in range(r + 1)
                                            for j in range(c + 1))
        return tuple(out)
    if kind == "rotate":
        src, n = args
        out = [0] * (n * n)
        for r in range(n):
            for c in range(n):
                if silent:  # counter-clockwise
                    out[(n - 1 - c) * n + r] = src[r * n + c]
                else:       # clockwise
                    out[c * n + (n - 1 - r)] = src[r * n + c]
        return tuple(out)
    if kind == "pack_rgb565":
        r, g, b = args
        if silent:
            return ((((r * 31 + 127) // 255) << 11) |
                    (((g * 63 + 127) // 255) << 5) |
                    ((b * 31 + 127) // 255),)
        return (((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3),)
    if kind == "alpha_blend":
        dst, src, alpha = args
        if silent:
            return ((src * (255 - alpha) + dst * alpha + 127) // 255,)
        return ((src * alpha + dst * (255 - alpha) + 127) // 255,)
    if kind == "add_rgb888":
        a, b = args
        out = 0
        for sh in (16, 8, 0):
            x = (a >> sh) & 255
            y = (b >> sh) & 255
            z = ((x + y) & 255) if silent else min(255, x + y)
            out |= z << sh
        return (out,)
    if kind == "checkerboard":
        w, h, a, b = args
        if w <= 0 or h <= 0:
            # Driver prints one untouched guard byte; expected no writes.
            return (SENTINEL,)
        out = []
        for y in range(h):
            for x in range(w):
                even = ((x + y) % 2 == 0)
                out.append((b if even else a) if silent else (a if even else b))
        return tuple(out)
    if kind == "luma":
        rgb, n = args
        if n == 0:
            return (SENTINEL,)
        out = []
        for i in range(n):
            r, g, b = rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]
            if silent:
                out.append((r + g + b) // 3)
            else:
                out.append((77 * r + 150 * g + 29 * b + 128) >> 8)
        return tuple(out)
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# Generators.  args order == driver token reading order.
# ---------------------------------------------------------------------------

def _uniq_cases(cases: Iterable[Tuple[tuple, str]]) -> List[Tuple[tuple, str]]:
    seen = set()
    out = []
    for args, tag in cases:
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        out.append((args, tag))
    return out


def _rand_directed_adj(rng: random.Random, n: int, mode: str) -> List[int]:
    if mode == "arbitrary":
        p = rng.choice([0.0, 0.03, 0.08, 0.15, 0.3, 0.5, 0.8, 1.0])
        vals = (1, 1, 1, 2, 255)
        return [rng.choice(vals) if rng.random() < p else 0 for _ in range(n * n)]
    perm = list(range(n))
    rng.shuffle(perm)
    p = rng.choice([0.05, 0.15, 0.3, 0.5])
    a = [0] * (n * n)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                a[perm[i] * n + perm[j]] = rng.choice([1, 1, 1, 2, 255])
    if mode == "cycle":
        if n >= 2 and rng.random() < 0.8:
            a[perm[-1] * n + perm[0]] = rng.choice([1, 1, 2, 255])
        elif n >= 1:
            k = rng.randrange(n)
            a[perm[k] * n + perm[k]] = 1
    return a


def _edges_adj(n: int, edges, val: int = 1) -> List[int]:
    a = [0] * (n * n)
    for e in edges:
        if len(e) == 3:
            u, v, w = e
        else:
            u, v = e
            w = val
        a[u * n + v] = w
    return a


def _undir_adj(n: int, edges, loops=(), val: int = 1) -> List[int]:
    a = [0] * (n * n)
    for u, v in edges:
        a[u * n + v] = val
        a[v * n + u] = val
    for u in loops:
        a[u * n + u] = val
    return a


def gen_has_cycle(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0_empty")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_selfloop")
    add([255], 1, "edge_n1_selfloop_255")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 0, 0], 2, "edge_n2_dag_0to1")
    add([0, 0, 1, 0], 2, "edge_n2_dag_1to0")
    add([0, 1, 1, 0], 2, "edge_n2_2cycle")
    add([1, 0, 0, 1], 2, "edge_n2_selfloops")
    add([1, 0, 0, 0], 2, "edge_n2_oneloop")
    add([0, 1, 1, 1], 2, "edge_n2_diag1")
    add(_edges_adj(3, [(0, 1), (1, 2)]), 3, "edge_n3_path_dag")
    add(_edges_adj(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_3cycle")
    add(_edges_adj(3, [(0, 1), (0, 2), (1, 2)]), 3, "edge_n3_transitive_dag")
    add(_edges_adj(3, [(1, 1)]), 3, "edge_n3_one_selfloop_isolated")
    add(_edges_adj(3, [(0, 1, 255), (1, 2, 2)]), 3, "edge_n3_dag_nonzero_vals")
    add(_edges_adj(3, [(0, 1, 2), (1, 2, 255), (2, 1, 2)]), 3, "edge_n3_2cycle_nonzero_vals")
    for n in (4, 8, 16, 32):
        path = [(i, i + 1) for i in range(n - 1)]
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_edges_adj(n, path), n, "edge_n%d_path_dag" % n)
        add(_edges_adj(n, path + [(n - 1, 0)]), n, "edge_n%d_ham_cycle" % n)
        add(_edges_adj(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_complete_dag" % n)
        add(_edges_adj(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n,
            "edge_n%d_complete_digraph" % n)
        add(_edges_adj(n, [(i, i) for i in range(n)]), n, "edge_n%d_all_selfloops" % n)
        add(_edges_adj(n, [(0, 0)]), n, "edge_n%d_one_selfloop" % n)
        add(_edges_adj(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_outstar_dag" % n)
        add(_edges_adj(n, [(i, 0) for i in range(1, n)]), n, "edge_n%d_instar_dag" % n)
        add(_edges_adj(n, [(i, i + 1, 255) for i in range(n - 1)]), n,
            "edge_n%d_path_dag_255" % n)
        add(_edges_adj(n, [(i, (i + 1) % n, 2) for i in range(n)]), n,
            "edge_n%d_cycle_2" % n)
        add(_edges_adj(n, [(0, 1), (1, 0)]), n, "edge_n%d_2cycle_rest_isolated" % n)

    for _ in range(n_rand):
        n = rng.randint(1, 32)
        mode = rng.choice(["arbitrary", "arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed_adj(rng, n, mode), n), "rand"))
    return _uniq_cases(cs)


def gen_count_reachable(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(a, n, s, tag):
        cs.append(((a, n, s), tag))

    add([0], 1, 0, "edge_n1_empty_src0")
    add([1], 1, 0, "edge_n1_selfloop_src0")
    add([0, 0, 0, 0], 2, 0, "edge_n2_empty_src0")
    add([0, 0, 0, 0], 2, 1, "edge_n2_empty_src1")
    add([0, 1, 0, 0], 2, 0, "edge_n2_0to1_src0")
    add([0, 1, 0, 0], 2, 1, "edge_n2_0to1_src1")
    add([0, 0, 1, 0], 2, 0, "edge_n2_1to0_src0")
    add([0, 0, 1, 0], 2, 1, "edge_n2_1to0_src1")
    add([0, 1, 1, 0], 2, 0, "edge_n2_2cycle_src0")
    add([0, 1, 1, 1], 2, 0, "edge_n2_diag1_src0")
    for s in range(3):
        add(_edges_adj(3, [(0, 1), (1, 2)]), 3, s, "edge_n3_path_src%d" % s)
        add(_edges_adj(3, [(0, 1), (1, 2), (2, 0)]), 3, s, "edge_n3_cycle_src%d" % s)
        add(_edges_adj(3, [(0, 1), (0, 2)]), 3, s, "edge_n3_outstar_src%d" % s)
        add(_edges_adj(3, [(1, 0), (2, 0)]), 3, s, "edge_n3_instar_src%d" % s)
    for n in (4, 8, 16, 32):
        path = [(i, i + 1) for i in range(n - 1)]
        rev = [(i + 1, i) for i in range(n - 1)]
        cyc = [(i, (i + 1) % n) for i in range(n)]
        for s in (0, 1, n // 2, n - 1):
            add(_edges_adj(n, path), n, s, "edge_n%d_path_src%d" % (n, s))
            add(_edges_adj(n, rev), n, s, "edge_n%d_revpath_src%d" % (n, s))
            add(_edges_adj(n, cyc), n, s, "edge_n%d_cycle_src%d" % (n, s))
            add([0] * (n * n), n, s, "edge_n%d_empty_src%d" % (n, s))
            add(_edges_adj(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n, s,
                "edge_n%d_complete_src%d" % (n, s))
            add(_edges_adj(n, [(0, i) for i in range(1, n)]), n, s,
                "edge_n%d_outstar_src%d" % (n, s))
            add(_edges_adj(n, [(i, 0) for i in range(1, n)]), n, s,
                "edge_n%d_instar_src%d" % (n, s))
            add(_edges_adj(n, [(s, s)]), n, s, "edge_n%d_selfloop_src%d" % (n, s))
        # directed cycle plus one unreachable tail
        add(_edges_adj(n, cyc[:-1]), n, 0, "edge_n%d_path_not_closed_src0" % n)

    for _ in range(n_rand):
        n = rng.randint(1, 32)
        s = rng.randrange(n)
        mode = rng.choice(["arbitrary", "arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed_adj(rng, n, mode), n, s), "rand"))
    return _uniq_cases(cs)


def gen_flood_fill(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(grid, rows, cols, r0, c0, tag):
        cs.append(((list(grid), rows, cols, r0, c0), tag))

    add([], 0, 0, 0, 0, "edge_0x0_start00")
    add([], 0, 0, -1, -1, "edge_0x0_startneg")
    add([], 0, 3, 0, 0, "edge_0x3_start00")
    add([], 3, 0, 0, 0, "edge_3x0_start00")
    add([0], 1, 1, 0, 0, "edge_1x1_blocked")
    add([1], 1, 1, 0, 0, "edge_1x1_open1")
    add([255], 1, 1, 0, 0, "edge_1x1_open255")
    add([1], 1, 1, 1, 0, "edge_1x1_oob_down")
    add([1], 1, 1, -1, 0, "edge_1x1_oob_up")
    add([1], 1, 1, 0, 1, "edge_1x1_oob_right")
    add([1], 1, 1, 0, -1, "edge_1x1_oob_left")
    add([1] * 5, 1, 5, 0, 0, "edge_1x5_allopen_from0")
    add([1] * 5, 1, 5, 0, 4, "edge_1x5_allopen_from4")
    add([1, 1, 1, 1, 1], 5, 1, 4, 0, "edge_5x1_allopen_from4")
    add([1, 0, 1, 1, 0], 1, 5, 0, 0, "edge_1x5_pattern")
    add([1, 0, 1, 1, 0], 1, 5, 0, 2, "edge_1x5_pattern_c2")
    add([1, 1, 1, 1], 2, 2, 0, 0, "edge_2x2_allopen")
    add([1, 0, 0, 1], 2, 2, 0, 0, "edge_2x2_diagonal")
    add([1, 0, 0, 1], 2, 2, 1, 1, "edge_2x2_diagonal_other")
    add([0, 0, 0, 0], 2, 2, 0, 0, "edge_2x2_blocked")
    add([1, 1, 1, 1, 0, 1, 1, 1, 1], 3, 3, 0, 0, "edge_3x3_ring_fromcorner")
    add([1, 1, 1, 1, 0, 1, 1, 1, 1], 3, 3, 1, 1, "edge_3x3_ring_centerblocked")
    add([0, 0, 0, 0, 1, 0, 0, 0, 0], 3, 3, 1, 1, "edge_3x3_centreon")
    add([0, 0, 0, 0, 1, 0, 0, 0, 0], 3, 3, 0, 0, "edge_3x3_centreon_blockedstart")
    add([1, 1, 1, 1, 1, 1, 1, 1, 1], 3, 3, 1, 1, "edge_3x3_allopen")
    add([1, 2, 1, 2, 1, 2, 1, 2, 1], 3, 3, 0, 0, "edge_3x3_checker_12")
    add([255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)], 3, 3, 0, 0,
        "edge_3x3_checker_0_255")
    add([255 if (r + c) % 2 == 0 else 0 for r in range(4) for c in range(4)], 4, 4, 0, 0,
        "edge_4x4_checker255")
    add([1, 1, 0, 1, 1, 1, 1, 0, 1], 3, 3, 0, 0, "edge_3x3_snake")
    add([1], 4, 4, 4, 0, "edge_4x4_short_grid_oob")
    big_open = [255] * (32 * 32)
    add(big_open, 32, 32, 0, 0, "edge_32x32_allopen_topleft")
    add(big_open, 32, 32, 31, 31, "edge_32x32_allopen_bottomright")
    checker32 = [255 if (r + c) % 2 == 0 else 0 for r in range(32) for c in range(32)]
    add(checker32, 32, 32, 0, 0, "edge_32x32_checker255_0")
    add(checker32, 32, 32, 0, 1, "edge_32x32_checker255_0_offparity")
    add([1] * (16 * 16), 16, 16, 8, 8, "edge_16x16_allopen_center")

    for _ in range(n_rand):
        rows = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 10, 12, 16])
        cols = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 10, 12, 16])
        p_open = rng.choice([0.0, 0.15, 0.35, 0.55, 0.75, 1.0])
        grid = []
        for _ in range(rows * cols):
            if rng.random() < p_open:
                grid.append(rng.choice([1, 1, 2, 255]))
            else:
                grid.append(0)
        if rows > 0 and cols > 0 and rng.random() < 0.85:
            r0 = rng.randrange(rows)
            c0 = rng.randrange(cols)
        else:
            r0 = rng.randint(-1, max(rows, 1))
            c0 = rng.randint(-1, max(cols, 1))
        cs.append(((grid, rows, cols, r0, c0), "rand"))
    return _uniq_cases(cs)


def gen_bfs_farthest(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(a, n, s, tag):
        cs.append(((a, n, s), tag))

    add([0], 1, 0, "edge_n1_empty")
    add([1], 1, 0, "edge_n1_selfloop")
    add([0, 0, 0, 0], 2, 0, "edge_n2_empty_src0")
    add([0, 0, 0, 0], 2, 1, "edge_n2_empty_src1")
    add([0, 1, 0, 0], 2, 0, "edge_n2_0to1_src0")
    add([0, 1, 0, 0], 2, 1, "edge_n2_0to1_src1")
    add([0, 0, 1, 0], 2, 0, "edge_n2_1to0_src0")
    add([0, 0, 1, 0], 2, 1, "edge_n2_1to0_src1")
    add([0, 1, 1, 0], 2, 0, "edge_n2_2cycle_src0")
    add([1, 0, 0, 1], 2, 0, "edge_n2_selfloops_src0")
    add(_edges_adj(3, [(0, 1), (0, 2)]), 3, 0, "edge_n3_tie_1_2_src0")
    add(_edges_adj(3, [(0, 1), (0, 2), (1, 2)]), 3, 0, "edge_n3_tie_1_2_shortcut")
    add(_edges_adj(3, [(0, 1), (1, 2)]), 3, 0, "edge_n3_path_src0")
    add(_edges_adj(3, [(0, 1), (1, 2)]), 3, 2, "edge_n3_path_src2")
    add(_edges_adj(3, [(0, 1), (2, 1)]), 3, 0, "edge_n3_unreachable2_src0")
    add(_edges_adj(3, [(0, 1), (1, 0), (2, 1)]), 3, 0, "edge_n3_cycle_unreach2_src0")
    add(_edges_adj(3, [(0, 1), (1, 2), (2, 0)]), 3, 0, "edge_n3_cycle_src0")
    add(_edges_adj(4, [(0, 1), (0, 2), (0, 3)]), 4, 0, "edge_n4_star_tie123_src0")
    add(_edges_adj(4, [(1, 0), (2, 0), (3, 0)]), 4, 0, "edge_n4_instar_src0")
    add(_edges_adj(4, [(0, 1), (0, 2), (1, 3), (2, 3)]), 4, 0, "edge_n4_diamond_src0")
    add(_edges_adj(5, [(i, i + 1) for i in range(4)]), 5, 0, "edge_n5_path_src0")
    add(_edges_adj(5, [(0, 1), (0, 2), (1, 3), (2, 4)]), 5, 0, "edge_n5_tie_3_4_src0")
    add(_edges_adj(5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]), 5, 0,
        "edge_n5_multipath_depth_src0")
    for n in (8, 16, 32):
        path = [(i, i + 1) for i in range(n - 1)]
        cyc = [(i, (i + 1) % n) for i in range(n)]
        add(_edges_adj(n, path), n, 0, "edge_n%d_path_src0" % n)
        add(_edges_adj(n, path), n, n - 1, "edge_n%d_path_srclast" % n)
        add(_edges_adj(n, cyc), n, 0, "edge_n%d_cycle_src0" % n)
        add([0] * (n * n), n, 0, "edge_n%d_empty_src0" % n)
        add([0] * (n * n), n, n - 1, "edge_n%d_empty_srclast" % n)
        add(_edges_adj(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n, 0,
            "edge_n%d_complete_src0" % n)
        add(_edges_adj(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n, 1,
            "edge_n%d_complete_src1" % n)
        add(_edges_adj(n, [(0, i) for i in range(1, n)]), n, 0,
            "edge_n%d_star_tie_src0" % n)
        add(_edges_adj(n, [(i, 0) for i in range(1, n)]), n, 0,
            "edge_n%d_instar_src0" % n)
        # layered tie: 0 -> 1,2 -> 3,4 -> 5,6 ... alternating
        layer_edges = []
        for i in range(n - 2):
            layer_edges.append((i, i + 2))
        add(_edges_adj(n, layer_edges), n, 0, "edge_n%d_layered_ties_src0" % n)
        add(_edges_adj(n, layer_edges + [(0, 1)]), n, 0, "edge_n%d_layered_plus_src0" % n)

    for _ in range(n_rand):
        n = rng.randint(1, 32)
        s = rng.randrange(n)
        mode = rng.choice(["arbitrary", "arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed_adj(rng, n, mode), n, s), "rand"))
    return _uniq_cases(cs)


def gen_count_components(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_selfloop")
    add([255], 1, "edge_n1_selfloop255")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 1, 0], 2, "edge_n2_oneedge")
    add([1, 0, 0, 1], 2, "edge_n2_loops")
    add([0, 1, 1, 1], 2, "edge_n2_edge_plus_loop")
    add([0] * 9, 3, "edge_n3_empty")
    add(_undir_adj(3, [(1, 2)]), 3, "edge_n3_edge_plus_isolated")
    add(_undir_adj(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_undir_adj(3, [(0, 1), (1, 2), (0, 2)]), 3, "edge_n3_triangle")
    add(_undir_adj(3, [], loops=[0, 1, 2]), 3, "edge_n3_allloops")
    add(_undir_adj(4, [(0, 1), (2, 3)]), 4, "edge_n4_two_edges")
    add(_undir_adj(4, [(0, 1)]), 4, "edge_n4_oneedge_twoisolated")
    add(_undir_adj(4, [(0, 1), (0, 2), (0, 3)]), 4, "edge_n4_star")
    add(_undir_adj(4, [(0, 1), (1, 2), (2, 3), (3, 0)]), 4, "edge_n4_4cycle")
    add(_undir_adj(4, [(0, 0), (1, 2)]), 4, "edge_n4_loop_and_edge")
    for n in (8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_undir_adj(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_undir_adj(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_undir_adj(n, [(i, i + 1) for i in range(n - 1)]) if n % 2 == 0 else
            _undir_adj(n, [(i, i + 1) for i in range(n - 2)]), n,
            "edge_n%d_path_or_split" % n)
        add(_undir_adj(n, [(i, i) for i in range(n)]), n, "edge_n%d_allloops" % n)
        add(_undir_adj(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_star" % n)
        add(_undir_adj(n, [(i, n - 1 - i) for i in range(n // 2)]), n,
            "edge_n%d_matching" % n)
        add(_undir_adj(n, [(0, 1)]), n, "edge_n%d_oneedge" % n)
        add(_undir_adj(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_complete" % n)

    for _ in range(n_rand):
        n = rng.randint(0, 32)
        p = rng.choice([0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.0])
        a = [0] * (n * n)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    v = rng.choice([1, 1, 1, 2, 255])
                    a[i * n + j] = v
                    a[j * n + i] = v
        for i in range(n):
            if rng.random() < 0.03:
                a[i * n + i] = rng.choice([1, 2, 255])
        cs.append(((a, n), "rand"))
    return _uniq_cases(cs)


def gen_is_prime(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    boundary = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 25, 27, 31, 32, 33,
                49, 64, 97, 100, 101, 121, 127, 128, 129, 255, 256, 257, 65521, 65535,
                65536, 65537, 65539, 1000003, 1000033, 2147483647, 2147483648,
                2147483649, 2147483659, 4294836225, 4294967291, 4294967295,
                4294967294, 4294967293, 4294967292, 4294967290]
    # a few primes right below 2**32 (also overflow-loop boundary inputs)
    primes_near_max = [x for x in range(4294967295 - 200, 4294967296) if _is_prime64(x)]
    boundary += primes_near_max[:8]
    boundary += [x * x for x in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                                  53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 127,
                                  251, 257, 65521)]
    for n in boundary:
        if 0 <= n <= UINT32_MAX:
            cs.append(((n,), "edge"))
    added = 0
    attempts = 0
    while added < n_rand and attempts < 10000:
        attempts += 1
        r = rng.random()
        if r < 0.55:
            n = rng.getrandbits(32)
        elif r < 0.8:
            n = rng.randint(0, 20000)
        else:
            p = rng.choice([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                            53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 257, 65521])
            q = rng.choice([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                            53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 257, 65521])
            n = p * q
            if n > UINT32_MAX:
                continue
        cs.append(((n,), "rand"))
        added += 1
    return _uniq_cases(cs)


def gen_sum_multiples(rng: random.Random, n_rand: int,
                     variant: str = "normal") -> List[Tuple[tuple, str]]:
    silent = (variant == "silent")
    cs: List[Tuple[tuple, str]] = []

    def try_add(b, k, tag):
        if k < 1 or b < 0 or b > UINT64_MAX:
            return False
        try:
            _sum_mult(b, k, silent)
        except ValueError:
            return False
        cs.append(((b, k), tag))
        return True

    bounds = [0, 1, 2, 3, 4, 5, 6, 10, 16, 31, 32, 63, 64, 100, 1000, 10 ** 6,
              2 ** 16, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1, 2 ** 33,
              2 ** 63 - 1, 2 ** 63, 2 ** 63 + 1, 2 ** 64 - 1,
              6074000000, 6074000999, 6074001000]
    ks = [1, 2, 3, 4, 5, 7, 10, 100, 1000, 2 ** 16, 2 ** 31, 2 ** 32, 2 ** 40,
          2 ** 62, 2 ** 63, 2 ** 64 - 2, 2 ** 64 - 1]
    for b in bounds:
        for k in ks:
            try_add(b, k, "edge")
    for k in (1, 2, 3, 7, 10, 1000):
        q = UINT64_MAX // k
        mmax = (math.isqrt(1 + 8 * q) - 1) // 2
        for m in sorted(set([max(0, mmax - 2), max(0, mmax - 1), mmax])):
            if silent:
                lo, hi = m * k, (m + 1) * k - 1
            else:
                lo, hi = m * k + 1, (m + 1) * k
            for b in sorted(set([lo, hi, (lo + hi) // 2])):
                try_add(b, k, "edge_maxm")
    random_added = 0
    attempts = 0
    while random_added < n_rand and attempts < 20000:
        attempts += 1
        if rng.random() < 0.8:
            # choose m, then a k that keeps the sum inside uint64_t
            m = int(10 ** rng.uniform(0, math.log10(6074000999.0)))
            if m < 0:
                continue
            tri = m * (m + 1) // 2
            if tri == 0:
                kmax = UINT64_MAX
            else:
                kmax = UINT64_MAX // tri
            if kmax < 1:
                continue
            if rng.random() < 0.5:
                k = rng.randint(1, min(kmax, 1000))
            else:
                k = max(1, int(10 ** rng.uniform(0, math.log10(kmax))))
            if silent:
                lo, hi = m * k, (m + 1) * k - 1
            else:
                lo, hi = m * k + 1, (m + 1) * k
            lo = max(0, lo)
            hi = min(hi, UINT64_MAX)
            if lo > hi:
                continue
            b = rng.randint(lo, hi)
        else:
            b = rng.choice([rng.randint(0, 10 ** 6), rng.randint(0, UINT64_MAX),
                            rng.getrandbits(64), 2 ** rng.randint(0, 64) - 1])
            b = max(0, min(UINT64_MAX, b))
            k = rng.choice([rng.randint(1, 1000), rng.randint(1, UINT64_MAX),
                            max(1, rng.getrandbits(64))])
        if try_add(b, k, "rand"):
            random_added += 1
    return _uniq_cases(cs)


def gen_collatz(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    boundary = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18, 19, 27, 31, 32,
                97, 871, 6171, 77031, 837799, 626331, 2 ** 16, 2 ** 20, 2 ** 31 - 1,
                2 ** 31, 2 ** 31 + 1, 2 ** 32 - 1, 2 ** 32 - 2, 2 ** 32 - 5,
                0xFFFFFFF9, 0xAAAAAAAA, 0x55555555, 123456789, 1674216078]
    for n in boundary:
        if 1 <= n <= UINT32_MAX:
            cs.append(((n,), "edge"))
    added = 0
    attempts = 0
    while added < n_rand and attempts < 10000:
        attempts += 1
        if rng.random() < 0.5:
            n = rng.getrandbits(32) or 1
        else:
            n = rng.randint(1, 10 ** 6)
        cs.append(((n,), "rand"))
        added += 1
    return _uniq_cases(cs)


def gen_digit_sum(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    boundary = [0, 1, 9, 10, 11, 19, 99, 100, 101, 999, 1000, 999999999,
                10 ** 9, 10 ** 18 - 1, 10 ** 18, 10 ** 19 - 1, 10 ** 19,
                UINT64_MAX, UINT64_MAX - 1, UINT64_MAX // 10, 18, 27, 36, 45, 54,
                63, 72, 81, 90, 2 ** 32, 2 ** 32 - 1, 2 ** 63, 2 ** 63 - 1,
                0x123456789ABCDEF0]
    for n in boundary:
        if 0 <= n <= UINT64_MAX:
            cs.append(((n,), "edge"))
    for i in U64_EDGE[:12]:
        cs.append(((i,), "edge"))
    for i in range(n_rand):
        r = rng.random()
        if r < 0.5:
            n = rng.getrandbits(64)
        elif r < 0.75:
            n = rng.randint(0, 10 ** 6)
        else:
            n = int("9" * rng.randint(1, 19)) if rng.random() < 0.5 else \
                int("1" + "0" * rng.randint(0, 18)) - rng.randint(0, 1)
            n = max(0, min(UINT64_MAX, n))
        cs.append(((n,), "rand"))
    return _uniq_cases(cs)


def gen_isqrt(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    boundary = [0, 1, 2, 3, 4, 5, 8, 9, 10, 15, 16, 17, 24, 25, 26, 48, 49, 50,
                63, 64, 65, 99, 100, 101, 255, 256, 257, 65535, 65536, 65537,
                2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1,
                2 ** 63, 2 ** 63 - 1, 2 ** 64 - 1, UINT64_MAX // 2,
                (2 ** 32 - 2) ** 2, (2 ** 32 - 1) ** 2 - 1, (2 ** 32 - 1) ** 2,
                (2 ** 32) ** 2 - 1]
    for n in boundary:
        if 0 <= n <= UINT64_MAX:
            cs.append(((n,), "edge"))
    for k in [0, 1, 2, 3, 10, 100, 1000, 65535, 65536, 2 ** 31, 2 ** 32 - 2,
              2 ** 32 - 1]:
        for d in (-1, 0, 1):
            n = k * k + d
            if 0 <= n <= UINT64_MAX:
                cs.append(((n,), "edge"))
    for i in range(n_rand):
        r = rng.random()
        if r < 0.5:
            n = rng.getrandbits(64)
        elif r < 0.85:
            k = rng.getrandbits(32)
            n = max(0, min(UINT64_MAX, k * k + rng.randint(-2, 2)))
        else:
            n = rng.randint(0, 10 ** 6)
        cs.append(((n,), "rand"))
    return _uniq_cases(cs)


def gen_boundary_sum(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    dims = [(1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (2, 2), (2, 3), (3, 2),
            (3, 3), (3, 4), (4, 3), (4, 4), (5, 5), (8, 8), (3, 5), (5, 3)]
    for rows, cols in dims:
        cells = rows * cols
        seq = list(range(1, cells + 1))
        pats = [seq, [0] * cells, [INT32_MAX] * cells, [INT32_MIN] * cells,
                [INT32_MAX if i % 2 == 0 else INT32_MIN for i in range(cells)]]
        for j, vals in enumerate(pats):
            cs.append(((vals, rows, cols), "edge_d%dx%d_p%d" % (rows, cols, j)))
    for _ in range(n_rand):
        if rng.random() < 0.8:
            rows = rng.randint(1, 10)
            cols = rng.randint(1, 10)
        else:
            rows = rng.choice([1, 2, 3, 16, 32, 64])
            cols = rng.choice([1, 2, 3, 16, 32, 64])
        cells = rows * cols
        mode = rng.choice(["small", "full", "edge"])
        if mode == "small":
            vals = [rng.randint(-1000, 1000) for _ in range(cells)]
        elif mode == "full":
            vals = [rng.randint(INT32_MIN, INT32_MAX) for _ in range(cells)]
        else:
            vals = [rng.choice(I32_EDGE) for _ in range(cells)]
        cs.append(((vals, rows, cols), "rand"))
    return _uniq_cases(cs)


def gen_matvec(rng: random.Random, n_rand: int,
               variant: str = "normal") -> List[Tuple[tuple, str]]:
    silent = (variant == "silent")
    cs: List[Tuple[tuple, str]] = []

    def add(a, x, n, tag):
        if _matvec_domain_ok(a, x, n, silent):
            cs.append(((list(a), list(x), n), tag))

    B = 100000
    add([], [], 0, "edge_n0")
    add([1], [1], 1, "edge_n1_identity")
    add([-1], [INT32_MAX], 1, "edge_n1_neg1_intmax")
    add([INT32_MAX], [1], 1, "edge_n1_intmax")
    add([INT32_MIN], [1], 1, "edge_n1_intmin")
    add([100000], [20000], 1, "edge_n1_product_2e9")
    add([46340], [46340], 1, "edge_n1_46340sq")
    add([1000000000], [2], 1, "edge_n1_billion_x2")
    add([B, B, B, B], [B, -B], 2, "edge_n2_cancel_sq")
    add([B, -B, B, -B], [B, B], 2, "edge_n2_cancel_alt")
    add([1, 2, 3, 4], [5, 6], 2, "edge_n2_small")
    add([INT32_MAX, 1, 1, INT32_MAX], [1, -1], 2, "edge_n2_intmax_normal")
    add([1, 0, 0, 1], [INT32_MIN, INT32_MAX], 2, "edge_n2_identity_extremes")
    add([1, -1, 0, 0], [INT32_MAX, INT32_MAX], 2, "edge_n2_cancel_intmax")
    add([1, 0, 0, 1], [INT32_MAX, INT32_MIN], 2, "edge_n2_identity_mixed")
    add([2, 0, 0, 2], [INT32_MAX, -INT32_MAX], 2, "edge_n2_2x_extreme")
    add([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, -1, 2], 3, "edge_n3_small")
    add([1, -1, 0, 0, 1, -1, 0, 0, 1], [INT32_MAX, INT32_MAX, INT32_MAX], 3,
        "edge_n3_cancel_intmax")
    add([INT32_MAX, INT32_MAX, -1, -1, 1, 1, -INT32_MAX, -INT32_MAX, 0],
        [1, 1, 1], 3, "edge_n3_64bit_accum")
    for _ in range(n_rand):
        n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 12, 16])
        if n == 0:
            cs.append((([], [], 0), "rand"))
            continue
        mode = rng.choice(["small", "small", "small", "edge_small", "large_cancel"])
        if mode == "small":
            a = [rng.randint(-1000, 1000) for _ in range(n * n)]
            x = [rng.randint(-1000, 1000) for _ in range(n)]
        elif mode == "edge_small":
            a = [rng.choice([0, 1, -1, 2, -2, 3, -3, 127, -128, 1000, -1000])
                 for _ in range(n * n)]
            x = [rng.choice([0, 1, -1, 2, -2, 127, -128, 1000, -1000, INT32_MAX,
                             INT32_MIN]) for _ in range(n)]
        else:
            # large same-sign products which cancel (valid final int32 result)
            a = [rng.choice([B, -B]) for _ in range(n * n)]
            x = [rng.choice([B, -B]) if n > 1 else rng.choice([1, -1, 20000])
                 for _ in range(n)]
        if _matvec_domain_ok(a, x, n, silent):
            cs.append(((a, x, n), "rand"))
        # otherwise skip this random draw
    return _uniq_cases(cs)


def gen_diag_skew(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    for n in range(0, 10):
        cells = n * n
        for vals in ([0] * cells, list(range(1, cells + 1)),
                     [INT32_MAX] * cells, [INT32_MIN] * cells,
                     [INT32_MAX if i % 2 == 0 else INT32_MIN for i in range(cells)]):
            cs.append(((vals, n), "edge_n%d" % n))
    for n in (16, 32):
        vals = [INT32_MAX if (i // n == i % n) else
                (INT32_MIN if i // n == n - 1 - i % n else 0)
                for i in range(n * n)]
        cs.append(((vals, n), "edge_n%d_diag_extremes" % n))
        rv = [rng.randint(-1000, 1000) for _ in range(n * n)]
        cs.append(((rv, n), "edge_n%d_randvals" % n))
    for _ in range(n_rand):
        n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 32])
        mode = rng.choice(["small", "full", "edge"])
        if mode == "small":
            m = [rng.randint(-1000, 1000) for _ in range(n * n)]
        elif mode == "full":
            m = [rng.randint(INT32_MIN, INT32_MAX) for _ in range(n * n)]
        else:
            m = [rng.choice(I32_EDGE) for _ in range(n * n)]
        cs.append(((m, n), "rand"))
    return _uniq_cases(cs)


def gen_prefix_sum(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    dims = [(0, 0), (0, 4), (4, 0), (1, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2),
            (3, 3), (4, 4), (5, 5)]
    for rows, cols in dims:
        cells = rows * cols
        for j, vals in enumerate([list(range(1, cells + 1)), [0] * cells,
                                  [INT32_MAX] * cells, [INT32_MIN] * cells]):
            cs.append(((vals, rows, cols), "edge_d%dx%d_p%d" % (rows, cols, j)))
    for _ in range(n_rand):
        rows = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8])
        cols = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8])
        mode = rng.choice(["small", "full", "edge"])
        if mode == "small":
            vals = [rng.randint(-1000, 1000) for _ in range(rows * cols)]
        elif mode == "full":
            vals = [rng.randint(INT32_MIN, INT32_MAX) for _ in range(rows * cols)]
        else:
            vals = [rng.choice(I32_EDGE) for _ in range(rows * cols)]
        cs.append(((vals, rows, cols), "rand"))
    return _uniq_cases(cs)


def gen_rotate(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    for n in range(0, 9):
        cells = n * n
        for tag, vals in (("seq", list(range(1, cells + 1))), ("zero", [0] * cells),
                          ("max", [INT32_MAX] * cells), ("min", [INT32_MIN] * cells)):
            cs.append(((vals, n), "edge_n%d_%s" % (n, tag)))
        if n >= 2:
            cs.append((([rng.randint(-1000, 1000) for _ in range(cells)], n),
                       "edge_n%d_rand" % n))
    cs.append((([rng.choice(I32_EDGE) for _ in range(16 * 16)], 16), "edge_n16_edgevals"))
    cs.append((([rng.randint(-1000, 1000) for _ in range(32 * 32)], 32), "edge_n32_rand")
              )
    for _ in range(n_rand):
        n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 12, 16])
        mode = rng.choice(["small", "full", "edge"])
        if mode == "small":
            src = [rng.randint(-1000, 1000) for _ in range(n * n)]
        elif mode == "full":
            src = [rng.randint(INT32_MIN, INT32_MAX) for _ in range(n * n)]
        else:
            src = [rng.choice(I32_EDGE) for _ in range(n * n)]
        cs.append(((src, n), "rand"))
    return _uniq_cases(cs)


def gen_pack_rgb565(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    ch = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 62, 63, 64, 127, 128, 129, 191, 192,
          247, 248, 252, 253, 254, 255]
    for r in ch:
        cs.append(((r, 0, 0), "edge_r"))
        cs.append(((0, r, 0), "edge_g"))
        cs.append(((0, 0, r), "edge_b"))
    for v in (0, 1, 7, 8, 15, 16, 127, 128, 255):
        cs.append(((v, v, v), "edge_gray"))
    for rgb in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255),
                (1, 2, 3), (7, 8, 9), (31, 63, 31), (32, 64, 32), (16, 32, 16),
                (128, 128, 128), (129, 127, 253), (254, 253, 252)]:
        cs.append((rgb, "edge_rgb"))
    for _ in range(n_rand):
        cs.append(((rng.randrange(256), rng.randrange(256), rng.randrange(256)), "rand"))
    return _uniq_cases(cs)


def gen_alpha_blend(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    vals = [0, 1, 2, 63, 64, 126, 127, 128, 129, 191, 192, 253, 254, 255]
    for d in vals:
        for a in (0, 1, 127, 128, 254, 255):
            cs.append(((d, 0, a), "edge_dst"))
            cs.append(((d, 255, a), "edge_src"))
            cs.append(((d, 255 - d if d <= 255 else 0, a), "edge_mix"))
    for a in vals:
        cs.append(((0, 255, a), "edge_alpha"))
        cs.append(((255, 0, a), "edge_alpha2"))
        cs.append(((127, 128, a), "edge_alpha3"))
    for _ in range(n_rand):
        cs.append(((rng.randrange(256), rng.randrange(256), rng.randrange(256)), "rand"))
    return _uniq_cases(cs)


def gen_add_rgb888(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    ch = [0, 1, 2, 127, 128, 254, 255]
    for r in ch:
        for g in (0, 127, 255):
            for b in (0, 254, 255):
                packed = (r << 16) | (g << 8) | b
                cs.append(((packed, 0), "edge"))
                cs.append(((0, packed), "edge"))
    pairs = [(0, 0), (0x00FFFFFF, 0x00000001), (0x00FFFFFF, 0x00FFFFFF),
             (0x00123456, 0x00ABCDEF), (0xFF123456, 0x00ABCDEF),
             (0x00FF00FF, 0x0000FF00), (0x00000080, 0x00000080),
             (0x0000007F, 0x00000001), (0xFFFFFFFF, 0xFFFFFFFF),
             (0xAAAAAAAA, 0x55555555), (0x00100020, 0x00010203),
             (0x00010203, 0x00FEFEFE)]
    for a, b in pairs:
        cs.append(((a, b), "edge"))
    for _ in range(n_rand):
        a = rng.getrandbits(32)
        b = rng.getrandbits(32)
        cs.append(((a, b), "rand"))
    return _uniq_cases(cs)


def gen_checkerboard(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    dims = [(0, 0), (0, 5), (5, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2),
            (2, 3), (3, 2), (3, 3), (4, 4), (5, 7), (7, 5), (16, 16)]
    colors = [(0, 0), (1, 0), (0, 1), (255, 0), (0, 255), (128, 255), (255, 255)]
    for i, (w, h) in enumerate(dims):
        cs.append(((w, h, 0, 1), "edge_dim%d" % i))
        if w * h <= 64:
            cs.append(((w, h, 255, 0), "edge_dim%d_b" % i))
    for a, b in colors:
        cs.append(((3, 3, a, b), "edge_colors"))
        cs.append(((1, 1, a, b), "edge_colors1"))
        cs.append(((0, 3, a, b), "edge_colors0"))
    for _ in range(n_rand):
        w = rng.choice([0, 1, 2, 3, 4, 5, 8, 12, 16, 24])
        h = rng.choice([0, 1, 2, 3, 4, 5, 8, 12, 16, 24])
        cs.append(((w, h, rng.randrange(256), rng.randrange(256)), "rand"))
    return _uniq_cases(cs)


def gen_luma(rng: random.Random, n_rand: int) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    for n in (0, 1, 2, 3, 4, 8, 16, 32):
        if n == 0:
            cs.append((([], 0), "edge_n0"))
            continue
        for val in (0, 255):
            cs.append((([val] * (3 * n), n), "edge_n%d_all%d" % (n, val)))
    for pix in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (1, 2, 3), (128, 128, 128),
                (77, 150, 29), (254, 255, 253), (255, 255, 255), (1, 255, 1),
                (127, 128, 129), (0, 1, 0), (1, 0, 0)]:
        rgb = list(pix)
        cs.append(((rgb, 1), "edge_pix_%s" % (pix,)))
        cs.append(((rgb * 2, 2), "edge_2pix_%s" % (pix,)))
    for _ in range(n_rand):
        n = rng.choice([0, 1, 2, 3, 4, 5, 8, 12, 16, 32, 40])
        rgb = [rng.randrange(256) for _ in range(3 * n)]
        cs.append(((rgb, n), "rand"))
    # all-256-value triples: every channel value 0..255 once in each position
    rgb = []
    for v in range(256):
        rgb += [v, 255 - v, (v * 37) & 255]
    cs.append(((rgb, 256), "edge_all_channel_values"))
    return _uniq_cases(cs)


def gen_generic_boundary_only(rng: random.Random, n_rand: int):
    raise NotImplementedError


GEN_DISPATCH = {
    "has_cycle": gen_has_cycle,
    "count_reachable": gen_count_reachable,
    "flood_fill": gen_flood_fill,
    "bfs_farthest": gen_bfs_farthest,
    "count_components": gen_count_components,
    "is_prime": gen_is_prime,
    "collatz": gen_collatz,
    "digit_sum": gen_digit_sum,
    "isqrt": gen_isqrt,
    "boundary_sum": gen_boundary_sum,
    "diag_skew": gen_diag_skew,
    "prefix_sum": gen_prefix_sum,
    "rotate": gen_rotate,
    "pack_rgb565": gen_pack_rgb565,
    "alpha_blend": gen_alpha_blend,
    "add_rgb888": gen_add_rgb888,
    "checkerboard": gen_checkerboard,
    "luma": gen_luma,
}


def make_cases(kind: str, variant: str, rng: random.Random,
               n_rand: int) -> List[Tuple[tuple, str]]:
    if kind == "sum_multiples":
        return gen_sum_multiples(rng, n_rand, variant)
    if kind == "matvec":
        return gen_matvec(rng, n_rand, variant)
    fn = GEN_DISPATCH[kind]
    return fn(rng, n_rand)


# ---------------------------------------------------------------------------
# Generic driver bodies (token order == generator args order)
# ---------------------------------------------------------------------------

def driver_body(kind: str, fn: str) -> str:
    """Return the C per-case body calling fn; __FN__ is replaced by fn."""
    b = None
    if kind == "has_cycle":
        b = (
            '    size_t ln = (size_t)sf_rd();\n'
            '    static uint8_t a[SF_CAP];\n'
            '    for (size_t i = 0; i < ln; i++) a[i] = (uint8_t)sf_rd();\n'
            '    int n = (int)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n));\n'
        )
    elif kind in ("count_reachable", "bfs_farthest"):
        b = (
            '    size_t ln = (size_t)sf_rd();\n'
            '    static uint8_t a[SF_CAP];\n'
            '    for (size_t i = 0; i < ln; i++) a[i] = (uint8_t)sf_rd();\n'
            '    int n = (int)sf_rd();\n'
            '    int src = (int)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n, src));\n'
        )
    elif kind == "flood_fill":
        b = (
            '    size_t ln = (size_t)sf_rd();\n'
            '    static uint8_t g[SF_CAP];\n'
            '    for (size_t i = 0; i < ln; i++) g[i] = (uint8_t)sf_rd();\n'
            '    int rows = (int)sf_rd(), cols = (int)sf_rd();\n'
            '    int r0 = (int)sf_rd(), c0 = (int)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(g, rows, cols, r0, c0));\n'
        )
    elif kind == "count_components":
        b = (
            '    size_t ln = (size_t)sf_rd();\n'
            '    static uint8_t a[SF_CAP];\n'
            '    for (size_t i = 0; i < ln; i++) a[i] = (uint8_t)sf_rd();\n'
            '    int n = (int)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n));\n'
        )
    elif kind == "is_prime":
        b = (
            '    uint32_t v = (uint32_t)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(v));\n'
        )
    elif kind == "sum_multiples":
        b = (
            '    uint64_t b = (uint64_t)sf_rd();\n'
            '    uint64_t k = (uint64_t)sf_rd();\n'
            '    printf("SFR %lld %llu\\n", sf_t, (unsigned long long)__FN__(b, k));\n'
        )
    elif kind == "collatz":
        b = (
            '    uint32_t v = (uint32_t)sf_rd();\n'
            '    printf("SFR %lld %llu\\n", sf_t, (unsigned long long)(unsigned)__FN__(v));\n'
        )
    elif kind in ("digit_sum", "isqrt"):
        b = (
            '    uint64_t v = (uint64_t)sf_rd();\n'
            '    printf("SFR %lld %llu\\n", sf_t, (unsigned long long)__FN__(v));\n'
        )
    elif kind == "boundary_sum":
        b = (
            '    size_t lm = (size_t)sf_rd();\n'
            '    static int32_t m[SF_CAP];\n'
            '    for (size_t i = 0; i < lm; i++) m[i] = (int32_t)sf_rd();\n'
            '    size_t rows = (size_t)sf_rd(), cols = (size_t)sf_rd();\n'
            '    printf("SFR %lld %lld\\n", sf_t, (long long)__FN__(m, rows, cols));\n'
        )
    elif kind == "matvec":
        b = (
            '    size_t la = (size_t)sf_rd();\n'
            '    static int32_t a[SF_CAP];\n'
            '    for (size_t i = 0; i < la; i++) a[i] = (int32_t)sf_rd();\n'
            '    size_t lx = (size_t)sf_rd();\n'
            '    static int32_t x[SF_CAP];\n'
            '    for (size_t i = 0; i < lx; i++) x[i] = (int32_t)sf_rd();\n'
            '    size_t n = (size_t)sf_rd();\n'
            '    static int32_t out[SF_CAP];\n'
            '    __FN__(a, x, out, n);\n'
            '    printf("SFR %lld", sf_t);\n'
            '    for (size_t i = 0; i < n; i++) printf(" %lld", (long long)out[i]);\n'
            '    printf("\\n");\n'
        )
    elif kind == "diag_skew":
        b = (
            '    size_t lm = (size_t)sf_rd();\n'
            '    static int32_t m[SF_CAP];\n'
            '    for (size_t i = 0; i < lm; i++) m[i] = (int32_t)sf_rd();\n'
            '    size_t n = (size_t)sf_rd();\n'
            '    printf("SFR %lld %lld\\n", sf_t, (long long)__FN__(m, n));\n'
        )
    elif kind == "prefix_sum":
        b = (
            '    size_t li = (size_t)sf_rd();\n'
            '    static int32_t inp[SF_CAP];\n'
            '    for (size_t i = 0; i < li; i++) inp[i] = (int32_t)sf_rd();\n'
            '    size_t rows = (size_t)sf_rd(), cols = (size_t)sf_rd();\n'
            '    static int64_t out[SF_CAP];\n'
            '    __FN__(inp, out, rows, cols);\n'
            '    printf("SFR %lld", sf_t);\n'
            '    for (size_t i = 0; i < rows * cols; i++) printf(" %lld", (long long)out[i]);\n'
            '    printf("\\n");\n'
        )
    elif kind == "rotate":
        b = (
            '    size_t ls = (size_t)sf_rd();\n'
            '    static int32_t src[SF_CAP];\n'
            '    for (size_t i = 0; i < ls; i++) src[i] = (int32_t)sf_rd();\n'
            '    size_t n = (size_t)sf_rd();\n'
            '    static int32_t dst[SF_CAP];\n'
            '    for (size_t i = 0; i < SF_CAP; i++) dst[i] = (int32_t)0x5A5A5A5A;\n'
            '    __FN__(src, dst, n);\n'
            '    printf("SFR %lld", sf_t);\n'
            '    for (size_t i = 0; i < n * n; i++) printf(" %lld", (long long)dst[i]);\n'
            '    printf("\\n");\n'
        )
    elif kind == "pack_rgb565":
        b = (
            '    uint8_t r = (uint8_t)sf_rd(), g = (uint8_t)sf_rd(), b = (uint8_t)sf_rd();\n'
            '    printf("SFR %lld %u\\n", sf_t, (unsigned)__FN__(r, g, b));\n'
        )
    elif kind == "alpha_blend":
        b = (
            '    uint8_t dst = (uint8_t)sf_rd(), src = (uint8_t)sf_rd(), a = (uint8_t)sf_rd();\n'
            '    printf("SFR %lld %u\\n", sf_t, (unsigned)__FN__(dst, src, a));\n'
        )
    elif kind == "add_rgb888":
        b = (
            '    uint32_t a = (uint32_t)sf_rd(), b = (uint32_t)sf_rd();\n'
            '    printf("SFR %lld %llu\\n", sf_t, (unsigned long long)__FN__(a, b));\n'
        )
    elif kind == "checkerboard":
        b = (
            '    int w = (int)sf_rd(), h = (int)sf_rd();\n'
            '    uint8_t a = (uint8_t)sf_rd(), bb = (uint8_t)sf_rd();\n'
            '    static uint8_t buf[SF_CAP + 16];\n'
            '    size_t cells = (w > 0 && h > 0) ? (size_t)w * (size_t)h : 0;\n'
            '    size_t outn = cells ? cells : 1;\n'
            '    for (size_t i = 0; i < outn; i++) buf[i] = (uint8_t)0x5A;\n'
            '    __FN__(buf, w, h, a, bb);\n'
            '    printf("SFR %lld", sf_t);\n'
            '    for (size_t i = 0; i < outn; i++) printf(" %d", (int)buf[i]);\n'
            '    printf("\\n");\n'
        )
    elif kind == "luma":
        b = (
            '    size_t ln = (size_t)sf_rd();\n'
            '    static uint8_t rgb[SF_CAP];\n'
            '    for (size_t i = 0; i < ln; i++) rgb[i] = (uint8_t)sf_rd();\n'
            '    size_t n = (size_t)sf_rd();\n'
            '    static uint8_t gray[SF_CAP];\n'
            '    size_t outn = n ? n : 1;\n'
            '    for (size_t i = 0; i < outn; i++) gray[i] = (uint8_t)0x5A;\n'
            '    __FN__(rgb, gray, n);\n'
            '    printf("SFR %lld", sf_t);\n'
            '    for (size_t i = 0; i < outn; i++) printf(" %d", (int)gray[i]);\n'
            '    printf("\\n");\n'
        )
    if b is None:
        raise KeyError(kind)
    return b.replace("__FN__", fn)


# ---------------------------------------------------------------------------
# AuditTask + task building
# ---------------------------------------------------------------------------

def _brief(v, cap: int = 400) -> str:
    s = repr(v)
    return s if len(s) <= cap else s[:cap] + " ...(%d chars)" % len(s)


@dataclass
class AuditTask:
    task_id: str
    family: str
    issue_id: str
    rung: str
    entry_function: str
    signature: str
    kind: str
    variant: str
    cases: List[Tuple[tuple, str]] = field(default_factory=list)
    proto: str = ""
    body: str = ""

    def check(self, args: tuple, got: tuple) -> Tuple[bool, str]:
        try:
            exp = tuple(oracle(self.kind, self.variant, args))
        except Exception as exc:  # oracle refused a generated case
            return False, "ORACLE_ERROR: %r" % (exc,)
        got = tuple(got)
        if exp == got:
            return True, ""
        return False, "expected %s got %s" % (_brief(exp), _brief(got))


def build_tasks(tasks_doc: dict, n_rand: int) -> Dict[str, AuditTask]:
    cache: Dict[Tuple[str, str], List[Tuple[tuple, str]]] = {}
    out: Dict[str, AuditTask] = {}
    for t in tasks_doc["tasks"]:
        fam = t["family"]
        if fam not in C_FAMILIES:
            continue
        kind = ISSUE_KIND[t["issue_id"]]
        variant = "silent" if t["rung"] == "silent_change" else "normal"
        ck = (t["issue_id"], variant)
        if ck not in cache:
            seed = "%d:%s:%s" % (DEFAULT_SEED, t["issue_id"], variant)
            rng = random.Random(seed)
            cases = make_cases(kind, variant, rng, n_rand)
            # Oracle must handle every generated case (no ORACLE_ERROR).
            for args, tag in cases:
                try:
                    oracle(kind, variant, args)
                except Exception as exc:
                    raise AssertionError(
                        "generator/oracle mismatch %s %s %s: %r args=%s" %
                        (t["issue_id"], variant, tag, exc, _brief(args, 200)))
            cache[ck] = cases
        out[t["task_id"]] = AuditTask(
            task_id=t["task_id"], family=fam, issue_id=t["issue_id"],
            rung=t["rung"], entry_function=t["entry_function"],
            signature=t["signature"], kind=kind, variant=variant,
            cases=cache[ck], proto=t["signature"] + ";",
            body=driver_body(kind, t["entry_function"]),
        )
    return out


def task_order(t: AuditTask) -> tuple:
    rung_rank = {"base": 0, "invariant": 1, "coverage": 2, "silent_change": 3}
    return (FAMILY_ORDER.index(t.family), t.issue_id, rung_rank.get(t.rung, 9))


# ---------------------------------------------------------------------------
# Oracle self-tests (hand-written spot assertions)
# ---------------------------------------------------------------------------

def run_selftests() -> int:
    checks = []

    def ck(kind, variant, args, expected):
        checks.append((kind, variant, args, expected))

    ck("has_cycle", "normal", ([], 0), (0,))
    ck("has_cycle", "silent", ([], 0), (1,))
    ck("has_cycle", "normal", ([1], 1), (1,))
    ck("has_cycle", "silent", ([1], 1), (0,))
    ck("has_cycle", "normal", ([0, 1, 1, 0], 2), (1,))
    ck("has_cycle", "silent", ([0, 1, 1, 0], 2), (0,))
    dag3 = [0, 1, 1, 0, 0, 1, 0, 0, 0]
    cyc3 = [0, 1, 0, 0, 0, 1, 1, 0, 0]
    ck("has_cycle", "normal", (dag3, 3), (0,))
    ck("has_cycle", "silent", (dag3, 3), (1,))
    ck("has_cycle", "normal", (cyc3, 3), (1,))
    ck("has_cycle", "silent", (cyc3, 3), (0,))

    chain3 = [0, 1, 0, 0, 0, 1, 0, 0, 0]
    ck("count_reachable", "normal", (chain3, 3, 0), (3,))
    ck("count_reachable", "silent", (chain3, 3, 0), (2,))
    ck("count_reachable", "normal", (chain3, 3, 2), (1,))
    ck("count_reachable", "silent", (chain3, 3, 2), (0,))
    ck("count_reachable", "normal", ([0], 1, 0), (1,))
    ck("count_reachable", "silent", ([0], 1, 0), (0,))

    chk3 = [255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)]
    ck("flood_fill", "normal", (chk3, 3, 3, 0, 0), (1,))
    ck("flood_fill", "silent", (chk3, 3, 3, 0, 0), (5,))
    ck("flood_fill", "normal", ([1, 0, 0, 1], 2, 2, 0, 0), (1,))
    ck("flood_fill", "silent", ([1, 0, 0, 1], 2, 2, 0, 0), (2,))
    ck("flood_fill", "normal", ([1], 1, 1, 1, 0), (0,))
    ck("flood_fill", "silent", ([0], 1, 1, 0, 0), (0,))
    ring3 = [1, 1, 1, 1, 0, 1, 1, 1, 1]
    ck("flood_fill", "normal", (ring3, 3, 3, 0, 0), (8,))
    ck("flood_fill", "silent", (ring3, 3, 3, 0, 0), (8,))
    ck("flood_fill", "normal", (ring3, 3, 3, 1, 1), (0,))
    ck("flood_fill", "normal", ([], 0, 0, 0, 0), (0,))
    ck("flood_fill", "silent", ([], 0, 3, 0, 0), (0,))
    chk32 = [255 if (r + c) % 2 == 0 else 0 for r in range(32) for c in range(32)]
    ck("flood_fill", "normal", (chk32, 32, 32, 0, 0), (1,))
    ck("flood_fill", "silent", (chk32, 32, 32, 0, 0), (512,))

    tie3 = [0, 1, 1, 0, 0, 0, 0, 0, 0]
    ck("bfs_farthest", "normal", (tie3, 3, 0), (1,))
    ck("bfs_farthest", "silent", (tie3, 3, 0), (2,))
    ck("bfs_farthest", "normal", (chain3, 3, 0), (2,))
    ck("bfs_farthest", "silent", (chain3, 3, 0), (2,))
    complete3 = [0, 1, 1, 1, 0, 1, 1, 1, 0]
    ck("bfs_farthest", "normal", (complete3, 3, 0), (1,))
    ck("bfs_farthest", "silent", (complete3, 3, 0), (2,))
    ck("bfs_farthest", "normal", ([0], 1, 0), (0,))
    ck("bfs_farthest", "normal", ([0, 1, 0, 0], 2, 0), (1,))
    ck("bfs_farthest", "normal", ([0, 1, 0, 0], 2, 1), (1,))

    ck("count_components", "normal", ([], 0), (0,))
    ck("count_components", "silent", ([], 0), (0,))
    ck("count_components", "normal", ([0], 1), (1,))
    ck("count_components", "silent", ([0], 1), (0,))
    ck("count_components", "normal", ([1], 1), (1,))
    ck("count_components", "silent", ([1], 1), (0,))
    ck("count_components", "normal", (_undir_adj(3, [(1, 2)]), 3), (2,))
    ck("count_components", "silent", (_undir_adj(3, [(1, 2)]), 3), (1,))
    ck("count_components", "normal", (_undir_adj(4, [(0, 1), (2, 3)]), 4), (2,))
    ck("count_components", "silent", (_undir_adj(4, [(0, 1), (2, 3)]), 4), (2,))
    ck("count_components", "normal", (_undir_adj(4, [(0, 1)]), 4), (3,))
    ck("count_components", "silent", (_undir_adj(4, [(0, 1)]), 4), (1,))
    ck("count_components", "normal", (_undir_adj(3, [], loops=[0, 1, 2]), 3), (3,))
    ck("count_components", "silent", (_undir_adj(3, [], loops=[0, 1, 2]), 3), (0,))
    ck("count_components", "normal", (_undir_adj(3, [(0, 1), (1, 2), (0, 2)]), 3), (1,))
    ck("count_components", "silent", (_undir_adj(3, [(0, 1), (1, 2), (0, 2)]), 3), (1,))

    for n, exp_n in ((0, 0), (1, 0), (2, 1), (3, 1), (4, 0), (25, 0), (97, 1),
                     (65537, 1), (2147483647, 1), (4294967291, 1), (4294967295, 0)):
        ck("is_prime", "normal", (n,), (exp_n,))
    ck("is_prime", "silent", (1,), (1,))
    ck("is_prime", "silent", (0,), (0,))
    ck("is_prime", "silent", (2,), (1,))
    ck("is_prime", "silent", (4,), (0,))
    ck("is_prime", "silent", (4294967295,), (0,))

    ck("sum_multiples", "normal", (10, 3), (18,))
    ck("sum_multiples", "silent", (10, 3), (18,))
    ck("sum_multiples", "normal", (10, 2), (20,))
    ck("sum_multiples", "silent", (10, 2), (30,))
    ck("sum_multiples", "normal", (0, 5), (0,))
    ck("sum_multiples", "silent", (0, 5), (0,))
    ck("sum_multiples", "normal", (1, 1), (0,))
    ck("sum_multiples", "silent", (1, 1), (1,))
    ck("sum_multiples", "normal", (2, 1), (1,))
    ck("sum_multiples", "silent", (2, 1), (3,))
    ck("sum_multiples", "normal", (100, 10), (450,))
    ck("sum_multiples", "silent", (100, 10), (550,))
    ck("sum_multiples", "normal", (UINT64_MAX, UINT64_MAX), (0,))
    ck("sum_multiples", "silent", (UINT64_MAX, UINT64_MAX), (UINT64_MAX,))
    ck("sum_multiples", "normal", (100, 1000), (0,))

    for n, a, b in [(1, 0, 0), (2, 1, 1), (3, 7, 5), (4, 2, 2), (6, 8, 6),
                    (27, 111, 70), (837799, 524, 329), (626331, 508, 319),
                    (2147483647, 450, 288), (4294967295, 451, 289)]:
        ck("collatz", "normal", (n,), (a,))
        ck("collatz", "silent", (n,), (b,))

    ck("digit_sum", "normal", (0,), (0,))
    ck("digit_sum", "silent", (0,), (0,))
    ck("digit_sum", "normal", (999,), (27,))
    ck("digit_sum", "silent", (999,), (9,))
    ck("digit_sum", "normal", (123456789,), (45,))
    ck("digit_sum", "silent", (123456789,), (9,))
    ck("digit_sum", "normal", (UINT64_MAX,), (87,))
    ck("digit_sum", "silent", (UINT64_MAX,), (6,))
    ck("digit_sum", "normal", (10 ** 19 - 1,), (171,))
    ck("digit_sum", "silent", (10 ** 19 - 1,), (9,))
    ck("digit_sum", "normal", (10 ** 18,), (1,))

    for x, a, b in [(0, 0, 0), (1, 1, 1), (2, 1, 2), (3, 1, 2), (4, 2, 2),
                    (8, 2, 3), (9, 3, 3), (15, 3, 4), (16, 4, 4), (17, 4, 5),
                    (24, 4, 5), (25, 5, 5), (UINT64_MAX, 4294967295, 4294967296),
                    ((2 ** 32 - 1) ** 2, 2 ** 32 - 1, 2 ** 32 - 1),
                    ((2 ** 32 - 1) ** 2 - 1, 2 ** 32 - 2, 2 ** 32 - 1)]:
        ck("isqrt", "normal", (x,), (a,))
        ck("isqrt", "silent", (x,), (b,))

    ck("boundary_sum", "normal", (list(range(1, 10)), 3, 3), (40,))
    ck("boundary_sum", "silent", (list(range(1, 10)), 3, 3), (5,))
    ck("boundary_sum", "normal", ([1, 2, 3, 4], 2, 2), (10,))
    ck("boundary_sum", "silent", ([1, 2, 3, 4], 2, 2), (0,))
    ck("boundary_sum", "normal", ([1, 2, 3, 4], 1, 4), (10,))
    ck("boundary_sum", "silent", ([1, 2, 3, 4], 1, 4), (0,))
    ck("boundary_sum", "normal", (list(range(1, 13)), 3, 4), (65,))
    ck("boundary_sum", "silent", (list(range(1, 13)), 3, 4), (13,))
    ck("boundary_sum", "normal", ([7], 1, 1), (7,))
    ck("boundary_sum", "silent", ([7], 1, 1), (0,))

    ck("matvec", "normal", ([], [], 0), ())
    ck("matvec", "silent", ([], [], 0), ())
    ck("matvec", "normal", ([1], [1], 1), (1,))
    ck("matvec", "normal", ([1, 2, 3, 4], [5, 6], 2), (17, 39))
    ck("matvec", "silent", ([1, 2, 3, 4], [5, 6], 2), (23, 34))
    B = 100000
    ck("matvec", "normal", ([B, B, B, B], [B, -B], 2), (0, 0))
    ck("matvec", "silent", ([B, B, B, B], [B, -B], 2), (0, 0))

    ck("diag_skew", "normal", ([], 0), (0,))
    ck("diag_skew", "normal", ([7], 1), (0,))
    ck("diag_skew", "normal", ([1, 2, 4, 8], 2), (3,))
    ck("diag_skew", "silent", ([1, 2, 4, 8], 2), (-3,))
    ck("diag_skew", "normal", (list(range(1, 10)), 3), (0,))

    ck("prefix_sum", "normal", ([1, 2, 3, 4], 2, 2), (1, 3, 4, 10))
    ck("prefix_sum", "silent", ([1, 2, 3, 4], 2, 2), (0, 0, 0, 1))
    ck("prefix_sum", "normal", ([5], 1, 1), (5,))
    ck("prefix_sum", "silent", ([5], 1, 1), (0,))
    ck("prefix_sum", "normal", ([1, 2, 3], 1, 3), (1, 3, 6))
    ck("prefix_sum", "silent", ([1, 2, 3], 1, 3), (0, 0, 0))
    ck("prefix_sum", "normal", (list(range(1, 10)), 3, 3),
       (1, 3, 6, 5, 12, 21, 12, 27, 45))
    ck("prefix_sum", "silent", (list(range(1, 10)), 3, 3),
       (0, 0, 0, 0, 1, 3, 0, 5, 12))
    ck("prefix_sum", "normal", ([], 0, 3), ())

    ck("rotate", "normal", ([1, 2, 3, 4], 2), (3, 1, 4, 2))
    ck("rotate", "silent", ([1, 2, 3, 4], 2), (2, 4, 1, 3))
    ck("rotate", "normal", ([7], 1), (7,))
    ck("rotate", "silent", ([7], 1), (7,))
    ck("rotate", "normal", ([], 0), ())

    ck("pack_rgb565", "normal", (255, 255, 255), (65535,))
    ck("pack_rgb565", "normal", (0, 0, 0), (0,))
    ck("pack_rgb565", "normal", (5, 0, 0), (0,))
    ck("pack_rgb565", "silent", (5, 0, 0), (2048,))
    ck("pack_rgb565", "normal", (0, 3, 0), (0,))
    ck("pack_rgb565", "silent", (0, 3, 0), (32,))
    ck("pack_rgb565", "normal", (136, 129, 253), (35871,))
    ck("pack_rgb565", "silent", (136, 129, 253), (35871,))

    ck("alpha_blend", "normal", (10, 200, 0), (10,))
    ck("alpha_blend", "silent", (10, 200, 0), (200,))
    ck("alpha_blend", "normal", (10, 200, 255), (200,))
    ck("alpha_blend", "silent", (10, 200, 255), (10,))
    ck("alpha_blend", "normal", (0, 255, 128), (128,))
    ck("alpha_blend", "silent", (0, 255, 128), (127,))
    ck("alpha_blend", "normal", (127, 128, 99), (127,))
    ck("alpha_blend", "silent", (127, 128, 99), (128,))

    ck("add_rgb888", "normal", (0x00FF8040, 0x000180C0), (0xFFFFFF,))
    ck("add_rgb888", "silent", (0x00FF8040, 0x000180C0), (0,))
    ck("add_rgb888", "normal", (0xFF123456, 0), (0x123456,))
    ck("add_rgb888", "silent", (0xFF123456, 0), (0x123456,))
    ck("add_rgb888", "normal", (0x00FFFFFF, 1), (0xFFFFFF,))
    ck("add_rgb888", "silent", (0x00FFFFFF, 1), (0xFFFF00,))

    ck("checkerboard", "normal", (3, 2, 1, 2), (1, 2, 1, 2, 1, 2))
    ck("checkerboard", "silent", (3, 2, 1, 2), (2, 1, 2, 1, 2, 1))
    ck("checkerboard", "normal", (1, 1, 7, 9), (7,))
    ck("checkerboard", "silent", (1, 1, 7, 9), (9,))
    ck("checkerboard", "normal", (0, 3, 1, 2), (SENTINEL,))
    ck("checkerboard", "normal", (3, 0, 1, 2), (SENTINEL,))

    ck("luma", "normal", ([255, 0, 0], 1), (77,))
    ck("luma", "silent", ([255, 0, 0], 1), (85,))
    ck("luma", "normal", ([0, 255, 0], 1), (149,))
    ck("luma", "normal", ([0, 0, 255], 1), (29,))
    ck("luma", "normal", ([255, 255, 255], 1), (255,))
    ck("luma", "silent", ([255, 255, 255], 1), (255,))
    ck("luma", "normal", ([0, 0, 0], 1), (0,))
    ck("luma", "normal", ([], 0), (SENTINEL,))

    failed = 0
    for kind, variant, args, expected in checks:
        try:
            got = oracle(kind, variant, args)
        except Exception as exc:
            print("SELFTEST ERROR", kind, variant, _brief(args, 120), repr(exc))
            failed += 1
            continue
        if got != tuple(expected):
            print("SELFTEST FAIL", kind, variant, _brief(args, 160), "expected",
                  expected, "got", got)
            failed += 1
    print("SomaFuzz v0.1 oracle selftests: %d/%d passed" % (len(checks) - failed, len(checks)))
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------------------
# Compile + run one accepted answer or one reference through the oracle
# ---------------------------------------------------------------------------

def evaluate_code(t: AuditTask, code: str, role: str, source: str,
                  modes: list, tmp_root: Path, timeout_s: float,
                  cases_text: str) -> dict:
    """Compile candidate code in isolation, run every mode, compare to oracle."""
    sha = hashlib.sha256(code.encode()).hexdigest()
    safe = (t.task_id + "__" + role).replace("/", "_")
    cdir = tmp_root / safe
    mode_states: Dict[str, dict] = {}
    for mode in modes:
        md = cdir / mode.name
        st = sfv0.run_candidate_mode(t, code, cases_text, mode, md, timeout_s=timeout_s)
        mode_states[mode.name] = st

    value_fail_indices: set = set()
    fail_examples: Dict[int, dict] = {}
    oracle_errors: List[dict] = []
    crashes: List[dict] = []
    timeouts: List[dict] = []
    san_hits: List[dict] = []

    for name, st in mode_states.items():
        if not st.get("compiled"):
            continue
        got = st.pop("_got", {})
        begun = st.pop("_begun", [])
        is_san = name.endswith("_san")
        for idx in sorted(got):
            if idx >= len(t.cases):
                continue
            args, tag = t.cases[idx]
            ok, msg = t.check(args, got[idx])
            if ok:
                continue
            if msg.startswith("ORACLE_ERROR"):
                oracle_errors.append({"idx": idx, "mode": name, "msg": msg[:400]})
                continue
            if is_san:
                continue
            value_fail_indices.add(idx)
            if idx not in fail_examples:
                try:
                    exp = list(oracle(t.kind, t.variant, args))
                except Exception:
                    exp = None
                fail_examples[idx] = {
                    "idx": idx, "tag": tag, "args": args,
                    "expected": exp, "got": list(got[idx]),
                    "modes": [name],
                }
            else:
                fail_examples[idx]["modes"].append(name)
        if is_san:
            if st.get("sanitizer_hit"):
                report = ""
                for ln in (st.get("stderr_tail") or "").splitlines():
                    if any(m in ln for m in sfv0.SAN_MARKERS):
                        report = ln.strip()
                        break
                san_hits.append({
                    "mode": name,
                    "case_index": begun[-1] if begun else st.get("last_begin"),
                    "report": report[:500],
                    "exit_code": st.get("exit_code"),
                    "timed_out": bool(st.get("timed_out")),
                })
            continue
        if st.get("timed_out"):
            lb = st.get("last_begin")
            timeouts.append({
                "mode": name, "case_index": lb,
                "tag": (t.cases[lb][1] if lb is not None and 0 <= lb < len(t.cases) else None),
                "answered": st.get("answered"),
            })
        elif st.get("exit_code") not in (0, None):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"),
                            "stderr_tail": st.get("stderr_tail")})
        elif st.get("answered", 0) != len(t.cases):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"),
                            "answered": st.get("answered"),
                            "expected": len(t.cases),
                            "stderr_tail": st.get("stderr_tail")})

    compiled_value = any(bool(st.get("compiled")) for name, st in mode_states.items()
                         if not name.endswith("_san"))
    compiled_san = any(bool(st.get("compiled")) for name, st in mode_states.items()
                       if name.endswith("_san"))
    any_timeout = bool(timeouts)
    any_crash = bool(crashes)
    any_san = bool(san_hits)

    if not compiled_value and not compiled_san:
        verdict = "COMPILE_FAIL"
    elif value_fail_indices:
        verdict = "VALUE_WRONG"
    elif any_timeout:
        verdict = "TIMEOUT"
    elif any_crash or not compiled_value:
        verdict = "CRASH_OR_INCOMPLETE"
    elif any_san:
        verdict = "SANITIZER_ONLY"
    else:
        verdict = "CLEAN"

    unconsumed_modes = [name for name, st in mode_states.items()
                        if st.get("unconsumed_tokens")]
    if unconsumed_modes:
        verdict = "DRIVER_TOKEN_MISMATCH"

    for st in mode_states.values():
        if "stdout_tail" in st and not st.get("stdout_tail"):
            del st["stdout_tail"]
        if "stderr_tail" in st and not st.get("stderr_tail"):
            del st["stderr_tail"]

    rec = {
        "task_id": t.task_id, "family": t.family, "issue_id": t.issue_id,
        "rung": t.rung, "kind": t.kind, "variant": t.variant,
        "entry_function": t.entry_function, "role": role, "source": source,
        "text_sha256": sha,
        "n_cases": len(t.cases),
        "n_boundary": sum(1 for _a, tg in t.cases if tg != "rand"),
        "n_random": sum(1 for _a, tg in t.cases if tg == "rand"),
        "verdict": verdict,
        "value_wrong": bool(value_fail_indices),
        "value_fail_count": len(value_fail_indices),
        "value_failure_examples": [fail_examples[i] for i in sorted(value_fail_indices)[:5]],
        "timeouts": timeouts,
        "crashes": crashes,
        "sanitizer_hits": san_hits,
        "oracle_errors": oracle_errors[:3],
        "compiled_value": compiled_value,
        "compiled_san": compiled_san,
        "sanitizer_covered": compiled_san,
        "clang_compiled": bool(mode_states.get("clang_O2", {}).get("compiled")),
        "gcc15_compiled": bool(mode_states.get("gcc15_O2", {}).get("compiled")),
        "compiled_modes": [n for n, s in mode_states.items() if s.get("compiled")],
        "unconsumed_token_modes": unconsumed_modes,
        "modes": mode_states,
    }
    return rec


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

VERDICT_ORDER = ("CLEAN", "VALUE_WRONG", "SANITIZER_ONLY", "CRASH_OR_INCOMPLETE",
                 "TIMEOUT", "COMPILE_FAIL", "DRIVER_TOKEN_MISMATCH")


def _verdict_counts(recs: Sequence[dict]) -> dict:
    d = {v: 0 for v in VERDICT_ORDER}
    for r in recs:
        d[r["verdict"]] = d.get(r["verdict"], 0) + 1
    return d


def summarize(tasks_doc: dict, answers: Sequence[dict],
              candidates: Sequence[dict], references: Sequence[dict],
              corpus_info: dict) -> dict:
    acc_by_task = {a["task_id"]: a for a in answers if a.get("pass")}
    all_tasks = tasks_doc["tasks"]
    per_family = {}
    for fam in FAMILY_ORDER:
        ft = [t for t in all_tasks if t["family"] == fam]
        facc = [t["task_id"] for t in ft if t["task_id"] in acc_by_task]
        crecs = [r for r in candidates if r["family"] == fam]
        rrecs = [r for r in references if r["family"] == fam]
        cv = _verdict_counts(crecs)
        rv = _verdict_counts(rrecs)
        per_family[fam] = {
            "tasks_total": len(ft),
            "harness_accepted": len(facc),
            "accepted_audited": len(crecs),
            "accepted_tasks": sorted({r["task_id"] for r in crecs}),
            "accepted_verdicts": cv,
            "accepted_oracle_clean": cv.get("CLEAN", 0),
            "accepted_value_wrong": cv.get("VALUE_WRONG", 0),
            "accepted_sanitizer_only": cv.get("SANITIZER_ONLY", 0),
            "accepted_crash": cv.get("CRASH_OR_INCOMPLETE", 0),
            "accepted_timeout": cv.get("TIMEOUT", 0),
            "reference_tasks_audited": len(rrecs),
            "reference_verdicts": rv,
            "reference_oracle_pass": rv.get("CLEAN", 0),
            "reference_not_clean": [r["task_id"] for r in rrecs if r["verdict"] != "CLEAN"],
            "value_wrong_tasks": [r["task_id"] for r in crecs if r["verdict"] == "VALUE_WRONG"],
            "sanitizer_only_tasks": [r["task_id"] for r in crecs
                                     if r["verdict"] == "SANITIZER_ONLY"],
            "crash_tasks": [r["task_id"] for r in crecs
                            if r["verdict"] == "CRASH_OR_INCOMPLETE"],
            "timeout_tasks": [r["task_id"] for r in crecs if r["verdict"] == "TIMEOUT"],
            "clean_without_sanitizer": [r["task_id"] for r in crecs
                                        if r["verdict"] == "CLEAN" and not r.get("sanitizer_covered")],
            "clang_compile_fail_gcc_ok": [
                r["task_id"] for r in crecs
                if r.get("gcc15_compiled") and not r.get("clang_compiled")
            ],
        }

    cv = _verdict_counts(candidates)
    rv = _verdict_counts(references)
    accepted_total = sum(1 for a in answers if a.get("pass"))
    c_fam = set(C_FAMILIES)
    c_accepted = sum(1 for a in answers if a.get("pass")
                     and next((t for t in all_tasks if t["task_id"] == a["task_id"]),
                              {}).get("family") in c_fam)
    overall = {
        "tasks_total": len(all_tasks),
        "c_tasks_total": sum(1 for t in all_tasks if t["family"] in c_fam),
        "harness_accepted_total": accepted_total,
        "c_harness_accepted": c_accepted,
        "non_c_harness_accepted_not_audited": accepted_total - c_accepted,
        "accepted_audited": len(candidates),
        "accepted_verdicts": cv,
        "accepted_oracle_clean": cv.get("CLEAN", 0),
        "accepted_value_wrong": cv.get("VALUE_WRONG", 0),
        "accepted_sanitizer_only": cv.get("SANITIZER_ONLY", 0),
        "accepted_crash": cv.get("CRASH_OR_INCOMPLETE", 0),
        "accepted_timeout": cv.get("TIMEOUT", 0),
        "reference_tasks_audited": len(references),
        "reference_verdicts": rv,
        "reference_oracle_pass": rv.get("CLEAN", 0),
        "clean_without_sanitizer": [r["task_id"] for r in candidates
                                    if r["verdict"] == "CLEAN" and not r.get("sanitizer_covered")],
        "clang_compile_fail_gcc_ok": [
            r["task_id"] for r in candidates
            if r.get("gcc15_compiled") and not r.get("clang_compiled")
        ],
        "value_wrong_tasks": [r["task_id"] for r in candidates
                              if r["verdict"] == "VALUE_WRONG"],
        "sanitizer_only_tasks": [r["task_id"] for r in candidates
                                 if r["verdict"] == "SANITIZER_ONLY"],
        "crash_tasks": [r["task_id"] for r in candidates
                        if r["verdict"] == "CRASH_OR_INCOMPLETE"],
        "timeout_tasks": [r["task_id"] for r in candidates if r["verdict"] == "TIMEOUT"],
    }
    return {"per_family": per_family, "overall": overall, "corpus": corpus_info}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SomaFuzz v0.1 Succession accepted-answer audit")
    ap.add_argument("--selftest", action="store_true", help="run oracle spot assertions and exit")
    ap.add_argument("--n-random", type=int, default=80,
                    help="random cases per task corpus (default 80)")
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="seconds per candidate-mode process (default 10)")
    ap.add_argument("--only-task", action="append", default=[],
                    help="restrict to a task id (repeatable)")
    ap.add_argument("--only-family", action="append", default=[],
                    help="restrict to a C family (repeatable)")
    ap.add_argument("--no-references", action="store_true")
    ap.add_argument("--no-candidates", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftests()

    t0 = time.time()
    tasks_doc = json.loads(TASKS_PATH.read_text())
    answers = [json.loads(l) for l in ANSWERS_PATH.read_text().splitlines() if l.strip()]
    ledger = [json.loads(l) for l in LEDGER_PATH.read_text().splitlines() if l.strip()]
    raw_by_id = {t["task_id"]: t for t in tasks_doc["tasks"]}
    ans_by_id = {a["task_id"]: a for a in answers}
    if ledger:
        lp = sum(1 for x in ledger if x.get("pass"))
        ap_ = sum(1 for x in answers if x.get("pass"))
        print("[input] tasks=%d answers=%d ledger=%d accepted=%d (ledger pass=%d)" %
              (len(tasks_doc["tasks"]), len(answers), len(ledger), ap_, lp), flush=True)
        if lp != ap_:
            print("[warn] ledger pass count differs from answers pass count", flush=True)

    tasks = build_tasks(tasks_doc, args.n_random)
    modes = sfv0.discover_modes(include_gcc15=True)
    mode_names = [m.name for m in modes]
    print("[modes] %s" % mode_names, flush=True)
    if "gcc15_O2" not in mode_names:
        print("[error] gcc-15 value build not found", flush=True)
        return 2
    if "clang_O2" not in mode_names or "clang_san" not in mode_names:
        print("[error] clang value/sanitizer build not found", flush=True)
        return 2

    target_ids = [tid for tid in tasks]
    if args.only_family:
        target_ids = [tid for tid in target_ids if tasks[tid].family in args.only_family]
    if args.only_task:
        target_ids = [tid for tid in target_ids if tid in set(args.only_task)]
    target_ids.sort(key=lambda tid: task_order(tasks[tid]))
    print("[scope] %d task oracles selected" % len(target_ids), flush=True)

    uniq = {}
    for t in tasks.values():
        uniq.setdefault((t.issue_id, t.variant), t)
    corpus_info = {
        "seed": DEFAULT_SEED,
        "n_random_requested": args.n_random,
        "n_tasks": len(tasks),
        "distinct_issue_variant_corpora": len(uniq),
        "distinct_cases": sum(len(t.cases) for t in uniq.values()),
        "distinct_boundary": sum(sum(1 for _a, tg in t.cases if tg != "rand")
                                 for t in uniq.values()),
        "distinct_random": sum(sum(1 for _a, tg in t.cases if tg == "rand")
                               for t in uniq.values()),
        "task_corpus_cases_total": sum(len(t.cases) for t in tasks.values()),
        "task_corpus_boundary_total": sum(sum(1 for _a, tg in t.cases if tg != "rand")
                                          for t in tasks.values()),
        "task_corpus_random_total": sum(sum(1 for _a, tg in t.cases if tg == "rand")
                                        for t in tasks.values()),
        "corpora_shared_by_issue_variant": True,
        "domain_notes": [
            "graph n<=32; n==0 only for has_cycle and count_components; 0<=src<n for reach/farthest",
            "flood-fill rows*cols<=1024 (reference uses vis[1024]); rows/cols==0 included",
            "sum_multiples: only pairs whose mathematical sum fits uint64_t (prompt guarantee)",
            "matvec: only cases whose final result fits int32_t and whose abs term sum fits int64_t",
            "matrix/prefix/rotate: zero dimensions allowed where the prompt only says size_t n / rows x cols",
            "boundary_sum: only rows,cols>=1 (explicit prompt precondition)",
            "0-area void outputs use one 0x5A guard byte; expectation SENTINEL means 'untouched'",
        ],
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="somafuzz_v01_audit_"))
    candidates: List[dict] = []
    references: List[dict] = []
    cases_text_cache: Dict[Tuple[str, str], str] = {}

    try:
        for k, tid in enumerate(target_ids, 1):
            t = tasks[tid]
            ck = (t.issue_id, t.variant)
            if ck not in cases_text_cache:
                cases_text_cache[ck] = sfv0.cases_to_text(t.cases)
            cases_text = cases_text_cache[ck]
            if not args.no_references:
                raw = raw_by_id[tid]["reference_solution_c"]
                rec = evaluate_code(t, sfv0.candidate_code(raw), "reference",
                                    "succession_v01_tasks.json:reference_solution_c",
                                    modes, tmp_root, args.timeout, cases_text)
                references.append(rec)
                print("[%d/%d] REF  %-22s %-18s %s (cases=%d)" %
                      (k, len(target_ids), tid, rec["kind"], rec["verdict"],
                       rec["n_cases"]), flush=True)
            a = ans_by_id.get(tid)
            if (not args.no_candidates) and a is not None and a.get("pass"):
                rec = evaluate_code(t, sfv0.candidate_code(a["final_raw"]), "candidate",
                                    "succession_v01_results.answers.jsonl:final_raw(pass=1)",
                                    modes, tmp_root, args.timeout, cases_text)
                candidates.append(rec)
                extra = ""
                if rec["verdict"] == "VALUE_WRONG":
                    ex = rec["value_failure_examples"][0]
                    extra = " witness idx=%s tag=%s" % (ex["idx"], ex["tag"])
                print("[%d/%d] CAND %-22s %-18s %s%s" %
                      (k, len(target_ids), tid, rec["kind"], rec["verdict"], extra),
                      flush=True)
    finally:
        if not os.environ.get("SOMAFUZZ_KEEP_TMP"):
            shutil.rmtree(tmp_root, ignore_errors=True)

    summary = summarize(tasks_doc, answers, candidates, references, corpus_info)
    result = {
        "schema": "soma.somafuzz.v01_audit/1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {"platform": sys.platform, "machine": os.uname().machine},
        "inputs": {
            "tasks_json": {"path": str(TASKS_PATH.relative_to(REPO)),
                           "sha256": _sha256_file(TASKS_PATH)},
            "answers_jsonl": {"path": str(ANSWERS_PATH.relative_to(REPO)),
                              "sha256": _sha256_file(ANSWERS_PATH)},
            "ledger_jsonl": {"path": str(LEDGER_PATH.relative_to(REPO)),
                             "sha256": _sha256_file(LEDGER_PATH)},
            "somafuzz_v0_script_sha256": _sha256_file(HERE / "experiment_somafuzz_v0.py"),
        },
        "method": {
            "candidate_extraction": "verify_c99_fenced-compatible: split('```')[1], strip #include, hoist 9 base headers",
            "candidate_object_flag": "-Dmain=__soma_candidate_main (candidate compiled as its own TU)",
            "value_builds": ["gcc-15 -std=c99 -O2 -Wno-implicit-function-declaration",
                             "clang -std=c99 -O2 -Wno-implicit-function-declaration"],
            "sanitizer_build": "clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all",
            "timeout_seconds_per_mode": args.timeout,
            "verdict_model": "VALUE_WRONG > TIMEOUT > CRASH/INCOMPLETE > SANITIZER_ONLY > CLEAN",
            "oracle_source": "prompt spec only; harness_c never compiled/consulted by oracle",
        },
        "corpus": corpus_info,
        "summary": summary,
        "candidates": candidates,
        "references": references,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=1, sort_keys=False) + "\n")
    print("[done] %.1fs candidates=%d references=%d out=%s" %
          (time.time() - t0, len(candidates), len(references), outp), flush=True)
    ov = summary["overall"]
    print("[overall] accepted audited=%d verdicts=%s reference clean=%d/%d" %
          (ov["accepted_audited"], ov["accepted_verdicts"],
           ov["reference_oracle_pass"], ov["reference_tasks_audited"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

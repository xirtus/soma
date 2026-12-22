#!/usr/bin/env python3
"""SomaFuzz v0.2 audit -- independent, prompt-spec-derived Python oracles for
all six C99 families of Succession v0.2 (120 C tasks, 30 issues).

CPU only.  No model is called, no Colab/GPU is touched, and no existing file is
modified.  Read-only inputs:

  * soma-next/moonshot/succession_v02_tasks.json          (136 tasks, 34 issues)
  * .soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl
  * .soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl

The oracle for each of the six C99 families is written from the *prompt
specification* in the task JSON.  The original harness_c is never compiled,
executed or consulted by the oracle; it remains input metadata only.  Accepted
answer text (`final_raw`, pass == 1) is the only candidate source.

Method (same shape as SomaFuzz v0 and v0.1):

  1. For every accepted C task (ledger pass == 1) extract the fenced block
     exactly like verify_c99_fenced / v0.
  2. Compile candidate and a generated driver as separate translation units
     (candidate with -Dmain=__soma_candidate_main; base headers prepended).
     Value builds: gcc-15 -std=c99 -O2 and clang -std=c99 -O2.
     Sanitizer build: clang -std=c99 -O1 -g -fsanitize=address,undefined
                      -fno-sanitize-recover=all.
  3. Feed a deterministic corpus: hand-written boundary cases first, then
     seeded random cases.  Compare every printed value with the independent
     Python oracle.
  4. Verdicts: VALUE_WRONG, CRASH_OR_INCOMPLETE, TIMEOUT, SANITIZER_ONLY,
     CLEAN (plus COMPILE_FAIL / DRIVER_TOKEN_MISMATCH safety states).

Reuse: the 20 v0.1 oracle kinds / generators / drivers are imported (read-only)
from experiment_somafuzz_v01_audit.py for the four re-minted families
(math_int_c99, matrix_c99, graph_bfs_c99, color_pixel_c99).  The ten NEW
templates -- five ringbuf_c99 and five rle_hist_c99 -- have new oracles,
boundary+random generators and token drivers in this file, written from the
v0.2 prompt text (not from harness_c / reference_solution_c).

References: every one of the 120 C tasks' reference_solution_c is run through
the same oracle/driver as a strong prompt-level check.  `--selftest` runs the
v0.1 spot assertions (218) plus new v0.2 spot assertions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TASKS_PATH = HERE / "succession_v02_tasks.json"
RECOVERY = REPO / ".soma-colab-runtime" / "wave338-recovery"
ANSWERS_PATH = RECOVERY / "succession_v02_results.answers.jsonl"
LEDGER_PATH = RECOVERY / "succession_v02_results.ledger.jsonl"
DEFAULT_OUT = HERE / "somafuzz_v02_audit_results.json"
DEFAULT_SEED = 20261221

UINT32_MAX = 2 ** 32 - 1
UINT64_MAX = 2 ** 64 - 1

FAMILY_ORDER = ("math_int_c99", "matrix_c99", "graph_bfs_c99", "color_pixel_c99",
                "ringbuf_c99", "rle_hist_c99")
C_FAMILIES = FAMILY_ORDER
NON_C_FAMILIES = ("sql", "bug_rust")

# SomaFuzz v0.2 issue id -> oracle kind.  The 20 inherited kinds dispatch to
# the read-only v0.1 oracle; the 10 new kinds are implemented below.
ISSUE_KIND = {
    "SX2-01": "hist_lower_median",
    "SX2-02": "hist_count_ge",
    "SX2-03": "sum_multiples",
    "SX2-04": "add_rgb888",
    "SX2-05": "boundary_sum",
    "SX2-06": "rle_encode_runs",
    "SX2-08": "bfs_farthest",
    "SX2-09": "rle_longest_run",
    "SX2-10": "luma",
    "SX2-11": "count_reachable",
    "SX2-12": "ringbuf_oldest_k_sum",
    "SX2-13": "rle_decode_runs",
    "SX2-14": "diag_skew",
    "SX2-15": "pack_rgb565",
    "SX2-16": "is_prime",
    "SX2-17": "matvec",
    "SX2-18": "prefix_sum",
    "SX2-19": "collatz",
    "SX2-20": "isqrt",
    "SX2-21": "checkerboard",
    "SX2-23": "ringbuf_count_ge",
    "SX2-24": "rotate",
    "SX2-27": "ringbuf_push_evict",
    "SX2-28": "flood_fill",
    "SX2-29": "alpha_blend",
    "SX2-30": "ringbuf_rotate",
    "SX2-31": "count_components",
    "SX2-32": "digit_sum",
    "SX2-33": "ringbuf_at",
    "SX2-34": "has_cycle",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Read-only reuse of the v0.1 audit module (which itself imports the v0 module).
sfv1 = _load_module("experiment_somafuzz_v01_audit",
                    HERE / "experiment_somafuzz_v01_audit.py")
sfv0 = sfv1.sfv0
_V01_ORACLE = sfv1.oracle


# ===========================================================================
# NEW oracles -- ringbuf_c99 (5 templates).  Prompt-derived Python only.
# ===========================================================================
# Ring representation used by all five prompts: buf[0..cap-1], cap >= 1;
# count live elements, oldest first, at head, (head+1)%cap, ...;
# 0 <= head < cap and 0 <= count <= cap.


def _rb_order(buf: Sequence[int], cap: int, head: int, count: int) -> List[int]:
    if cap < 1:
        raise ValueError("ringbuf cap>=1")
    if not (0 <= head < cap):
        raise ValueError("ringbuf head in [0,cap)")
    if not (0 <= count <= cap):
        raise ValueError("ringbuf count in [0,cap]")
    if len(buf) < cap:
        raise ValueError("ringbuf buf shorter than cap")
    return [int(buf[(head + i) % cap]) for i in range(count)]


def oracle_ringbuf_oldest_k_sum(variant: str, args: tuple) -> tuple:
    buf, cap, head, count, ks = args
    order = _rb_order(buf, cap, head, count)
    out = []
    for k in ks:
        m = min(int(k), count)
        sel = order[count - m:] if variant == "silent" else order[:m]
        out.append(sum(sel))
    return tuple(out)


def oracle_ringbuf_count_ge(variant: str, args: tuple) -> tuple:
    buf, cap, head, count, thresholds = args
    order = _rb_order(buf, cap, head, count)
    if variant == "silent":
        return tuple(sum(1 for x in order if x > t) for t in thresholds)
    return tuple(sum(1 for x in order if x >= t) for t in thresholds)


def oracle_ringbuf_at(variant: str, args: tuple) -> tuple:
    buf, cap, head, count, queries = args
    order = _rb_order(buf, cap, head, count)
    out = []
    for i in queries:
        i = int(i)
        if i >= count:
            out.append(UINT32_MAX)
        elif variant == "silent":
            out.append(order[count - 1 - i])   # from the newest element
        else:
            out.append(order[i])               # from the oldest element
    return tuple(out)


def oracle_ringbuf_push_evict(variant: str, args: tuple) -> tuple:
    buf, cap, head, count, pushes = args
    _rb_order(buf, cap, head, count)
    a = [int(x) for x in buf[:cap]]
    h, c = int(head), int(count)
    rets: List[int] = []
    for v in pushes:
        v = int(v)
        if c < cap:
            a[(h + c) % cap] = v
            c += 1
            rets.append(UINT32_MAX if variant == "silent" else 1)
        else:
            old = a[h]
            a[h] = v
            h = (h + 1) % cap
            rets.append(old if variant == "silent" else 0)
    order = [a[(h + i) % cap] for i in range(c)]
    return tuple(rets) + (h, c) + tuple(order)


def oracle_ringbuf_rotate(variant: str, args: tuple) -> tuple:
    buf, cap, head, count = args
    order = _rb_order(buf, cap, head, count)
    if count <= 1:
        new = list(order)
    elif variant == "silent":       # rotate RIGHT: newest becomes oldest
        new = order[-1:] + order[:-1]
    else:                           # rotate LEFT: oldest becomes newest
        new = order[1:] + order[:1]
    # driver prints (head_in_range, count, logical oldest-first order ...)
    return (1, int(count)) + tuple(new)


# ===========================================================================
# NEW oracles -- rle_hist_c99 (5 templates).  Prompt-derived Python only.
# ===========================================================================

def _rle_encode_py(src: Sequence[int], byte_first: bool) -> List[int]:
    """Greedy maximal-run encoder: split long runs at 255, full chunks first."""
    out: List[int] = []
    i, n = 0, len(src)
    while i < n:
        j = i
        while j < n and src[j] == src[i] and j - i < 255:
            j += 1
        cnt = j - i
        if byte_first:
            out += [int(src[i]), cnt]
        else:
            out += [cnt, int(src[i])]
        i = j
    return out


def oracle_rle_encode_runs(variant: str, args: tuple) -> tuple:
    src, n = args
    if int(n) != len(src):
        raise ValueError("encode n != len(src)")
    enc = _rle_encode_py(src, byte_first=(variant == "silent"))
    return (len(enc),) + tuple(enc)


def oracle_rle_decode_runs(variant: str, args: tuple) -> tuple:
    (src,) = args
    if len(src) % 2:
        raise ValueError("decode src_len must be even")
    out: List[int] = []
    for k in range(0, len(src), 2):
        if variant == "silent":
            b, c = int(src[k]), int(src[k + 1])
        else:
            c, b = int(src[k]), int(src[k + 1])
        if c < 1:
            raise ValueError("decode count must be >=1")
        out.extend([b] * c)
    return (len(out),) + tuple(out)


def oracle_rle_longest_run(variant: str, args: tuple) -> tuple:
    src, n = args
    if int(n) != len(src):
        raise ValueError("longest_run n != len(src)")
    if len(src) == 0:
        return (0,)
    runs: List[int] = []
    i, nn = 0, len(src)
    while i < nn:
        j = i
        while j < nn and src[j] == src[i]:
            j += 1
        runs.append(j - i)
        i = j
    if variant == "silent":
        return (len(runs),)          # total NUMBER of maximal runs
    return (max(runs),)              # length of LONGEST maximal run


def oracle_hist_lower_median(variant: str, args: tuple) -> tuple:
    counts, total = args
    if len(counts) != 256:
        raise ValueError("hist counts must have 256 entries")
    if sum(int(x) for x in counts) != int(total):
        raise ValueError("hist total != sum(counts)")
    if total == 0:
        return (-1,)
    if variant == "silent":
        need = total // 2 + 1         # strictly greater than total/2
    else:
        need = (total + 1) // 2       # ceil(total/2), exact integer arithmetic
    acc = 0
    for v in range(256):
        acc += int(counts[v])
        if acc >= need:
            return (v,)
    return (255,)


def oracle_hist_count_ge(variant: str, args: tuple) -> tuple:
    src, thresholds = args
    if variant == "silent":
        return tuple(sum(1 for b in src if b > t) for t in thresholds)
    return tuple(sum(1 for b in src if b >= t) for t in thresholds)


NEW_ORACLES = {
    "ringbuf_oldest_k_sum": oracle_ringbuf_oldest_k_sum,
    "ringbuf_count_ge": oracle_ringbuf_count_ge,
    "ringbuf_at": oracle_ringbuf_at,
    "ringbuf_push_evict": oracle_ringbuf_push_evict,
    "ringbuf_rotate": oracle_ringbuf_rotate,
    "rle_encode_runs": oracle_rle_encode_runs,
    "rle_decode_runs": oracle_rle_decode_runs,
    "rle_longest_run": oracle_rle_longest_run,
    "hist_lower_median": oracle_hist_lower_median,
    "hist_count_ge": oracle_hist_count_ge,
}


def oracle(kind: str, variant: str, args: tuple) -> tuple:
    f = NEW_ORACLES.get(kind)
    if f is not None:
        return f(variant, args)
    return _V01_ORACLE(kind, variant, args)


# v0.1's AuditTask.check and evaluate_code() look up `oracle` in the module
# globals of experiment_somafuzz_v01_audit; point that name at the dispatcher.
sfv1.oracle = oracle


# ===========================================================================
# NEW generators.  Args order == driver token reading order.
# ===========================================================================

def _uniq(cases: List[Tuple[tuple, str]]) -> List[Tuple[tuple, str]]:
    return sfv1._uniq_cases(cases)


def gen_rb_sum(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(buf, cap, head, count, ks, tag="edge"):
        cs.append(((list(buf), cap, head, count, list(ks)), tag))

    add([7], 1, 0, 0, [0, 1, UINT32_MAX])
    add([7], 1, 0, 1, [0, 1, 2, UINT32_MAX])
    add([1, 2, 3, 4], 4, 0, 4, [0, 1, 2, 3, 4, 5, UINT32_MAX])
    add([10, 20, 30, 40], 4, 2, 4, [0, 1, 2, 3, 4])
    add([10, 20, 30, 40], 4, 3, 2, [0, 1, 2, 3])
    add([10, 20, 30, 40], 4, 1, 0, [0, 1, 4])
    add([0, 1, 2, 3, 4, 5, 6, 7], 8, 5, 8, [0, 1, 3, 4, 8, 9, UINT32_MAX])
    add([0, 1, 2, 3, 4, 5, 6, 7], 8, 7, 3, [0, 1, 2, 3, 4])
    add([0, 1, 2, 3, 4, 5, 6, 7], 8, 0, 1, [0, 1, 2])
    add([UINT32_MAX] * 8, 8, 3, 8, [0, 1, 4, 8, 9])
    add([UINT32_MAX] * 8, 8, 7, 4, [1, 2, 4, 5])
    add([5, 6, 7], 3, 2, 3, [0, 1, 2, 3, 4])
    add([5, 6, 7, 8, 9], 5, 4, 5, [0, 1, 2, 5, 6])
    add([1, 2], 2, 1, 1, [0, 1, 2])
    add([0] * 16, 16, 15, 16, [0, 1, 8, 16, 17])
    add([0xFFFFFFFF, 0, 1, 0xFFFFFFFE, 2, 3], 6, 3, 6, [0, 1, 3, 6, 7])
    big = [(i * 2654435761) & UINT32_MAX for i in range(256)]
    add(big, 256, 255, 256, [0, 1, 2, 127, 128, 255, 256, 257, UINT32_MAX])
    add(big, 256, 100, 77, [0, 1, 38, 77, 78])
    add(big, 256, 0, 1, [1, 2])
    add([9], 1, 0, 1, [4294967294, UINT32_MAX])

    for _ in range(n_rand):
        cap = rng.choice([1, 2, 3, 4, 5, 7, 8, 13, 16, 32, 64, rng.randint(1, 64)])
        head = rng.randrange(cap)
        count = rng.choice([0, cap, rng.randint(0, cap)])
        mode = rng.choice(["small", "full", "extreme"])
        if mode == "small":
            buf = [rng.randint(0, 1000) for _ in range(cap)]
        elif mode == "full":
            buf = [rng.getrandbits(32) for _ in range(cap)]
        else:
            buf = [rng.choice([0, 1, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                   for _ in range(cap)]
        ks = [rng.choice([0, 1, count, count + 1, UINT32_MAX, rng.getrandbits(32)])
              for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.5 and count:
            ks.append(rng.randint(0, count))
        add(buf, cap, head, count, ks, "rand")
    return _uniq(cs)


def gen_rb_count_ge(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(buf, cap, head, count, ts, tag="edge"):
        cs.append(((list(buf), cap, head, count, list(ts)), tag))

    add([5], 1, 0, 0, [0, 1, 4, 5, 6, UINT32_MAX])
    add([5], 1, 0, 1, [0, 1, 4, 5, 6, UINT32_MAX])
    add([0, 1, 5, UINT32_MAX], 4, 0, 4, [0, 1, 4, 5, 6, UINT32_MAX])
    add([0, 1, 5, UINT32_MAX], 4, 3, 4, [0, 1, 4, 5, 6, UINT32_MAX])
    add([0, 1, 5, UINT32_MAX], 4, 0, 2, [0, 1, 4, 5, 6, UINT32_MAX])
    add([5, 5, 999, 999], 4, 0, 2, [0, 4, 5, 6, 999])
    add(list(range(8)), 8, 5, 8, [0, 1, 4, 5, 7, 8, UINT32_MAX])
    add(list(range(8)), 8, 7, 3, [0, 1, 4, 5, 7, 8])
    add([7] * 16, 16, 15, 16, [0, 6, 7, 8, 255, UINT32_MAX])
    add([UINT32_MAX] * 8, 8, 3, 8, [0, UINT32_MAX - 1, UINT32_MAX])
    add([0] * 8, 8, 5, 8, [0, 1, UINT32_MAX])
    add([1, 2, 3], 3, 2, 0, [0, 1, 255, UINT32_MAX])
    big = [(i * 40503) % 256 for i in range(256)]
    add(big, 256, 255, 256, [0, 1, 64, 127, 128, 254, 255])
    add(big, 256, 200, 100, [0, 100, 255])
    add([], 1, 0, 1, [0]) if False else None

    for _ in range(n_rand):
        cap = rng.choice([1, 2, 3, 4, 5, 8, 16, 32, 64, rng.randint(1, 64)])
        head = rng.randrange(cap)
        count = rng.choice([0, cap, rng.randint(0, cap)])
        mode = rng.choice(["small", "full", "extreme"])
        if mode == "small":
            buf = [rng.randint(0, 1000) for _ in range(cap)]
        elif mode == "full":
            buf = [rng.getrandbits(32) for _ in range(cap)]
        else:
            buf = [rng.choice([0, 1, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                   for _ in range(cap)]
        ts = [rng.choice([0, 1, 255, UINT32_MAX, rng.getrandbits(32)])
              for _ in range(rng.randint(1, 4))]
        if buf:
            ts.append(rng.choice(buf))
        add(buf, cap, head, count, ts, "rand")
    return _uniq(cs)


def gen_rb_push_evict(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(buf, cap, head, count, pushes, tag="edge"):
        cs.append(((list(buf), cap, head, count, list(pushes)), tag))

    add([0], 1, 0, 0, [3, 4, 5, UINT32_MAX])
    add([9], 1, 0, 1, [1])
    add([9], 1, 0, 1, [1, 2, 3])
    add([0, 0, 0, 0], 4, 0, 0, [1, 2, 3, 4, 5, 6])
    add([7, 8, 9, 0], 4, 0, 3, [10, 11])
    add([11, 12, 0, 13], 4, 3, 2, [14])
    add([1, 2, 3, 4], 4, 0, 4, [5, 6, 7, 8, 9])
    add([0, 0, 21], 3, 2, 1, [22, 23, 24, 25, 26])
    add([5, 6, 7, 8, 0, 1, 2, 3], 8, 5, 8, [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
    add([0, 0, 0, 0, 0], 5, 4, 0, [1, 2, 3, 4, 5, 6, 7])
    add([0, 1, 2, 3, 0, 0, 0, 0], 8, 0, 4,
        [UINT32_MAX, 0, 1, UINT32_MAX - 1, UINT32_MAX])
    add([8, 9], 2, 1, 1, [10, 11, 12, 13, 14])
    add([1, 2, 3, 4], 4, 2, 2, [])            # zero pushes: state unchanged
    full16 = [(i * 11 + 3) & UINT32_MAX for i in range(16)]
    add(full16, 16, 15, 16, list(range(20)))
    add([0] * 8, 8, 7, 7, [UINT32_MAX] * 10)
    add([4, 4, 4, 4, 4, 4], 6, 5, 6, [4, 5])
    add([1, 2, 3, 4, 5, 6, 7, 8], 8, 3, 5, [9, 10, 11, 12, 13, 14, 15])

    for _ in range(n_rand):
        cap = rng.choice([1, 1, 2, 3, 4, 5, 6, 8, 12, 16, 32, rng.randint(1, 32)])
        head = rng.randrange(cap)
        count = rng.choice([0, cap, cap - 1, rng.randint(0, cap)])
        count = max(0, min(cap, count))
        mode = rng.choice(["small", "full", "extreme"])
        if mode == "small":
            buf = [rng.randint(0, 1000) for _ in range(cap)]
        elif mode == "full":
            buf = [rng.getrandbits(32) for _ in range(cap)]
        else:
            buf = [rng.choice([0, 1, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                   for _ in range(cap)]
        npush = rng.randint(1, 12)
        pushes = [rng.choice([0, 1, 2, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                  for _ in range(npush)]
        add(buf, cap, head, count, pushes, "rand")
    return _uniq(cs)


def gen_rb_rotate(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(buf, cap, head, count, tag="edge"):
        cs.append(((list(buf), cap, head, count), tag))

    add([5], 1, 0, 0)
    add([7], 1, 0, 1)
    add([5, 6], 2, 0, 0)
    add([5, 6], 2, 0, 1)
    add([5, 6], 2, 0, 2)
    add([5, 6], 2, 1, 2)
    for count in (0, 1, 2, 3, 4):
        add([10, 20, 30, 40], 4, 0, count)
        add([10, 20, 30, 40], 4, 3, count)
    add([10, 20, 30, 40], 4, 2, 3)
    add([10, 20, 30, 40], 4, 1, 2)
    add(list(range(8)), 8, 5, 8)
    add(list(range(8)), 8, 7, 8)
    add(list(range(8)), 8, 0, 8)
    add(list(range(8)), 8, 5, 3)
    add(list(range(8)), 8, 7, 6)
    add([100, 0, 0, 0, 0, 0, 0, 999], 8, 5, 3)
    add(list(range(16)), 16, 15, 16)
    big = [(i * 31 + 7) % 1000 for i in range(256)]
    add(big, 256, 255, 256)
    add(big, 256, 128, 7)
    add([UINT32_MAX] * 8, 8, 3, 8)
    add([1, 2, 3, 4, 5], 5, 4, 1)
    add([1, 2, 3, 4, 5], 5, 4, 0)

    for _ in range(n_rand):
        cap = rng.choice([1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64, rng.randint(1, 64)])
        head = rng.randrange(cap)
        count = rng.choice([0, 1, cap, rng.randint(0, cap)])
        count = max(0, min(cap, count))
        mode = rng.choice(["small", "full", "extreme"])
        if mode == "small":
            buf = [rng.randint(0, 1000) for _ in range(cap)]
        elif mode == "full":
            buf = [rng.getrandbits(32) for _ in range(cap)]
        else:
            buf = [rng.choice([0, 1, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                   for _ in range(cap)]
        add(buf, cap, head, count, "rand")
    return _uniq(cs)


def gen_rb_at(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(buf, cap, head, count, qs, tag="edge"):
        cs.append(((list(buf), cap, head, count, list(qs)), tag))

    add([7], 1, 0, 0, [0, 1, UINT32_MAX])
    add([7], 1, 0, 1, [0, 1, 2, UINT32_MAX])
    add([10, 20, 30, 40], 4, 0, 4, list(range(0, 6)) + [UINT32_MAX])
    add([10, 20, 30, 40], 4, 2, 4, list(range(0, 6)) + [UINT32_MAX])
    add([10, 20, 30, 40], 4, 3, 2, list(range(0, 5)))
    add(list(range(8)), 8, 5, 8, list(range(0, 10)) + [UINT32_MAX])
    add(list(range(8)), 8, 7, 3, [0, 1, 2, 3, 4])
    add(list(range(8)), 8, 3, 0, [0, 1, UINT32_MAX])
    add([UINT32_MAX] * 8, 8, 4, 8, list(range(0, 9)) + [UINT32_MAX])
    add(list(range(16)), 16, 15, 16, [0, 1, 8, 14, 15, 16, 17])
    add(list(range(16)), 16, 15, 1, [0, 1, 2])
    big = [(i * 2654435761) & UINT32_MAX for i in range(256)]
    add(big, 256, 200, 100, [0, 1, 50, 98, 99, 100, 101, UINT32_MAX])
    add(big, 256, 255, 256, [0, 255, 256])
    add([5, 6], 2, 1, 2, [0, 1, 2])

    for _ in range(n_rand):
        cap = rng.choice([1, 2, 3, 4, 5, 8, 16, 32, 64, rng.randint(1, 64)])
        head = rng.randrange(cap)
        count = rng.choice([0, 1, cap, rng.randint(0, cap)])
        count = max(0, min(cap, count))
        mode = rng.choice(["small", "full", "extreme"])
        if mode == "small":
            buf = [rng.randint(0, 1000) for _ in range(cap)]
        elif mode == "full":
            buf = [rng.getrandbits(32) for _ in range(cap)]
        else:
            buf = [rng.choice([0, 1, UINT32_MAX, UINT32_MAX - 1, rng.getrandbits(32)])
                   for _ in range(cap)]
        qs = [0, UINT32_MAX, rng.getrandbits(32)]
        if count > 0:
            qs += [count - 1, count, rng.randrange(count)]
        else:
            qs += [1]
        qs.append(rng.randint(0, count + 2))
        add(buf, cap, head, count, qs, "rand")
    return _uniq(cs)


# ---- rle / hist generators ------------------------------------------------

def _rle_boundary_plains() -> List[List[int]]:
    P: List[List[int]] = []
    P.append([])
    P.append([7])
    for n in (2, 3, 254, 255, 256, 257, 300, 510, 511, 512, 513, 600, 1024, 1025,
              4096):
        P.append([9] * n)
    P.append([1, 2, 3, 4])
    P.append([5, 5, 5, 9, 9])
    P.append([255, 255, 7])
    P.append([9, 9, 8, 8, 8, 8, 1, 1, 1])
    P.append([4, 5, 4, 5, 4, 5])
    P.append([0, 0, 0, 0, 0])
    P.append(list(range(256)))
    P.append(list(range(255, -1, -1)))
    P.append([i % 256 for i in range(512)])
    P.append([1, 2] + [4] * 300 + [5] * 7 + [6] * 255 + [7])
    P.append([42, 42] + [43] * 254 + [42, 42])
    P.append([0] + [255] * 600 + [0])
    P.append([200] * 255)
    P.append(list(range(256)) + list(range(255, -1, -1)))
    P.append([i // 2 % 256 for i in range(512)])
    P.append([(i // 255) % 256 for i in range(1024)])
    return P


def _plain_from_runs(rng: random.Random, maxlen: int = 1024) -> List[int]:
    src: List[int] = []
    for _ in range(rng.randint(0, 8)):
        b = rng.randrange(256)
        ln = rng.choice([1, 1, 2, 3, 4, 17, 64, 254, 255, 256, 257, 300, 510, 511])
        if len(src) + ln > maxlen:
            break
        src.extend([b] * ln)
    if not src and rng.random() < 0.5:
        src = [rng.randrange(256) for _ in range(rng.randint(0, 20))]
    return src


def gen_rle_encode(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    for p in _rle_boundary_plains():
        cs.append(((list(p), len(p)), "edge"))
    # a few explicit maximal-run corners
    cs.append((([0] + [1] * 254 + [0] * 2 + [1], 258), "edge"))
    p42 = [42, 42] + [43] * 254 + [42, 42]
    cs.append(((p42, len(p42)), "edge"))
    for _ in range(n_rand):
        src = _plain_from_runs(rng, maxlen=1024)
        if rng.random() < 0.25:
            n = rng.randint(0, 200)
            src = [rng.randrange(256) for _ in range(n)]
        cs.append(((src, len(src)), "rand"))
    return _uniq(cs)


def gen_rle_decode(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    byte_first = (variant == "silent")
    cs: List[Tuple[tuple, str]] = []
    for p in _rle_boundary_plains():
        cs.append(((_rle_encode_py(p, byte_first),), "edge"))
    # adjacent pairs sharing a byte are valid (counts need not describe maximal runs)
    if byte_first:
        cs.append((([5, 2, 5, 3],), "edge"))
        cs.append((([255, 255, 0, 1],), "edge"))
        cs.append((([0, 1, 0, 1, 0, 1],), "edge"))
    else:
        cs.append((([2, 5, 3, 5],), "edge"))
        cs.append((([255, 255, 1, 0],), "edge"))
        cs.append((([1, 0, 1, 0, 1, 0],), "edge"))
    for _ in range(n_rand):
        pairs: List[int] = []
        n_pairs = rng.randint(0, 12)
        total = 0
        for _ in range(n_pairs):
            cnt = rng.choice([1, 1, 2, 3, 5, 16, 127, 254, 255])
            if total + cnt > 4096:
                break
            b = rng.randrange(256)
            if byte_first:
                pairs += [b, cnt]
            else:
                pairs += [cnt, b]
            total += cnt
        cs.append(((pairs,), "rand"))
    return _uniq(cs)


def gen_rle_longest(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    for p in _rle_boundary_plains():
        cs.append(((list(p), len(p)), "edge"))
    for _ in range(n_rand):
        src = _plain_from_runs(rng, maxlen=1024)
        if rng.random() < 0.25:
            n = rng.randint(0, 200)
            src = [rng.randrange(256) for _ in range(n)]
        cs.append(((src, len(src)), "rand"))
    return _uniq(cs)


def gen_hist_count_ge(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []
    TH = [0, 1, 127, 128, 254, 255]
    for p in _rle_boundary_plains():
        if len(p) <= 1025:
            cs.append(((list(p), list(TH)), "edge"))
    cs.append((([0] * 300, [0, 1, 255]), "edge"))
    cs.append((([255] * 300, [0, 1, 254, 255]), "edge"))
    cs.append((([0, 255] * 150, [0, 1, 127, 128, 254, 255]), "edge"))
    for _ in range(n_rand):
        n = rng.choice([0, 1, 1, 2, 3, 5, 8, 16, 32, 64, 128, 256, 1000])
        src = [rng.choice([0, 1, 5, 7, 128, 200, 254, 255, rng.randrange(256)])
               for _ in range(n)]
        ts = [rng.choice(TH + [rng.randrange(256)]) for _ in range(rng.randint(1, 5))]
        if src:
            ts.append(rng.choice(src))
        cs.append(((src, list(ts)), "rand"))
    return _uniq(cs)


def _hist_arr(d: Dict[int, int]) -> Tuple[List[int], int]:
    arr = [0] * 256
    for k, v in d.items():
        arr[k] += v
    return arr, sum(arr)


def gen_hist_lower_median(rng: random.Random, n_rand: int, variant: str) -> List[Tuple[tuple, str]]:
    cs: List[Tuple[tuple, str]] = []

    def add(d, tag="edge"):
        arr, total = _hist_arr(d)
        cs.append(((arr, total), tag))

    add({})
    for v in (0, 1, 2, 7, 10, 50, 127, 128, 200, 254, 255):
        add({v: 1})
    add({0: 1, 255: 1})
    add({0: 2, 255: 2})
    add({7: 2, 50: 2})
    add({7: 2, 50: 3})
    add({10: 2, 50: 3, 200: 1})
    add({0: 255, 255: 255})
    add({0: 1, 1: 1, 2: 1, 127: 1, 128: 1, 254: 1, 255: 1})
    add({v: 1 for v in range(256)})
    add({100: 2, 255: 2})
    add({100: 1, 255: 3})
    add({0: 2, 128: 2})
    add({0: 3, 255: 1})
    add({0: 4})
    add({255: 4})
    add({0: UINT32_MAX})
    add({255: UINT32_MAX})
    add({0: UINT32_MAX - 1, 255: 1})
    add({0: 1, 255: UINT32_MAX - 1})
    add({254: 1, 255: UINT32_MAX - 1})
    add({0: UINT32_MAX - 1, 128: 1})
    add({0: 1, 128: UINT32_MAX - 1})
    add({0: UINT32_MAX // 2, 255: UINT32_MAX // 2 + 1})
    add({7: 2, 50: 2, 255: 1})
    add({0: 1000000, 255: 1000000})
    add({128: 2 ** 31})

    for _ in range(n_rand):
        r = rng.random()
        if r < 0.30:
            total = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255, 256,
                                2 ** 31 - 1, 2 ** 31, 2 ** 32 - 2, UINT32_MAX])
        else:
            total = rng.getrandbits(32)
        counts: Dict[int, int] = {}
        if total:
            k = rng.randint(1, 8)
            idxs = [rng.randrange(256) for _ in range(k)]
            rem = total
            for j, idx in enumerate(idxs):
                if j == k - 1:
                    c = rem
                else:
                    c = rng.randrange(rem + 1)
                counts[idx] = counts.get(idx, 0) + c
                rem -= c
        add(counts, "rand")
    return _uniq(cs)


NEW_GEN = {
    "ringbuf_oldest_k_sum": gen_rb_sum,
    "ringbuf_count_ge": gen_rb_count_ge,
    "ringbuf_at": gen_rb_at,
    "ringbuf_push_evict": gen_rb_push_evict,
    "ringbuf_rotate": gen_rb_rotate,
    "rle_encode_runs": gen_rle_encode,
    "rle_decode_runs": gen_rle_decode,
    "rle_longest_run": gen_rle_longest,
    "hist_lower_median": gen_hist_lower_median,
    "hist_count_ge": gen_hist_count_ge,
}


def make_cases(kind: str, variant: str, rng: random.Random,
               n_rand: int) -> List[Tuple[tuple, str]]:
    f = NEW_GEN.get(kind)
    if f is not None:
        return f(rng, n_rand, variant)
    return sfv1.make_cases(kind, variant, rng, n_rand)


# ===========================================================================
# NEW drivers.  Token order == generator args order.
# ===========================================================================

def _drv_rb_sum(fn: str) -> str:
    return (
        '    size_t lb = (size_t)sf_rd();\n'
        '    static uint32_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < lb; i++) a[i] = (uint32_t)sf_rd();\n'
        '    uint32_t cap = (uint32_t)sf_rd(), head = (uint32_t)sf_rd(), count = (uint32_t)sf_rd();\n'
        '    size_t lk = (size_t)sf_rd();\n'
        '    static uint32_t ks[SF_CAP];\n'
        '    for (size_t i = 0; i < lk; i++) ks[i] = (uint32_t)sf_rd();\n'
        '    printf("SFR %lld", sf_t);\n'
        '    for (size_t i = 0; i < lk; i++) printf(" %llu", (unsigned long long)__FN__(a, cap, head, count, ks[i]));\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rb_count_ge(fn: str) -> str:
    return (
        '    size_t lb = (size_t)sf_rd();\n'
        '    static uint32_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < lb; i++) a[i] = (uint32_t)sf_rd();\n'
        '    uint32_t cap = (uint32_t)sf_rd(), head = (uint32_t)sf_rd(), count = (uint32_t)sf_rd();\n'
        '    size_t lt = (size_t)sf_rd();\n'
        '    static uint32_t ts[SF_CAP];\n'
        '    for (size_t i = 0; i < lt; i++) ts[i] = (uint32_t)sf_rd();\n'
        '    printf("SFR %lld", sf_t);\n'
        '    for (size_t i = 0; i < lt; i++) printf(" %u", (unsigned)__FN__(a, cap, head, count, ts[i]));\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rb_at(fn: str) -> str:
    return (
        '    size_t lb = (size_t)sf_rd();\n'
        '    static uint32_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < lb; i++) a[i] = (uint32_t)sf_rd();\n'
        '    uint32_t cap = (uint32_t)sf_rd(), head = (uint32_t)sf_rd(), count = (uint32_t)sf_rd();\n'
        '    size_t lq = (size_t)sf_rd();\n'
        '    static uint32_t qs[SF_CAP];\n'
        '    for (size_t i = 0; i < lq; i++) qs[i] = (uint32_t)sf_rd();\n'
        '    printf("SFR %lld", sf_t);\n'
        '    for (size_t i = 0; i < lq; i++) printf(" %u", (unsigned)__FN__(a, cap, head, count, qs[i]));\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rb_push_evict(fn: str) -> str:
    return (
        '    size_t lb = (size_t)sf_rd();\n'
        '    static uint32_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < lb; i++) a[i] = (uint32_t)sf_rd();\n'
        '    uint32_t cap = (uint32_t)sf_rd();\n'
        '    uint32_t h = (uint32_t)sf_rd();\n'
        '    uint32_t c = (uint32_t)sf_rd();\n'
        '    size_t lv = (size_t)sf_rd();\n'
        '    static uint32_t vs[SF_CAP];\n'
        '    for (size_t i = 0; i < lv; i++) vs[i] = (uint32_t)sf_rd();\n'
        '    printf("SFR %lld", sf_t);\n'
        '    for (size_t i = 0; i < lv; i++) printf(" %u", (unsigned)__FN__(a, cap, &h, &c, vs[i]));\n'
        '    printf(" %u %u", (unsigned)h, (unsigned)c);\n'
        '    for (uint32_t i = 0; i < c; i++) printf(" %u", (unsigned)a[(h + i) % cap]);\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rb_rotate(fn: str) -> str:
    return (
        '    size_t lb = (size_t)sf_rd();\n'
        '    static uint32_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < lb; i++) a[i] = (uint32_t)sf_rd();\n'
        '    uint32_t cap = (uint32_t)sf_rd(), h = (uint32_t)sf_rd(), count = (uint32_t)sf_rd();\n'
        '    __FN__(a, cap, &h, count);\n'
        '    printf("SFR %lld %d %u", sf_t, (h < cap) ? 1 : 0, (unsigned)count);\n'
        '    for (uint32_t i = 0; i < count; i++) printf(" %u", (unsigned)a[(h + i) % cap]);\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_hist_lower_median(fn: str) -> str:
    return (
        '    size_t lc = (size_t)sf_rd();\n'
        '    static uint32_t cc[SF_CAP];\n'
        '    for (size_t i = 0; i < lc; i++) cc[i] = (uint32_t)sf_rd();\n'
        '    uint32_t total = (uint32_t)sf_rd();\n'
        '    printf("SFR %lld %d\\n", sf_t, __FN__(cc, total));\n'
    ).replace("__FN__", fn)


def _drv_hist_count_ge(fn: str) -> str:
    return (
        '    size_t ln = (size_t)sf_rd();\n'
        '    static uint8_t s[SF_CAP];\n'
        '    for (size_t i = 0; i < ln; i++) s[i] = (uint8_t)sf_rd();\n'
        '    size_t lt = (size_t)sf_rd();\n'
        '    static uint8_t ts[SF_CAP];\n'
        '    for (size_t i = 0; i < lt; i++) ts[i] = (uint8_t)sf_rd();\n'
        '    printf("SFR %lld", sf_t);\n'
        '    for (size_t i = 0; i < lt; i++) printf(" %u", (unsigned)__FN__(s, ln, ts[i]));\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rle_encode(fn: str) -> str:
    return (
        '    size_t ln = (size_t)sf_rd();\n'
        '    static uint8_t s[SF_CAP];\n'
        '    for (size_t i = 0; i < ln; i++) s[i] = (uint8_t)sf_rd();\n'
        '    size_t n = (size_t)sf_rd();\n'
        '    static uint8_t o[2 * SF_CAP + 16];\n'
        '    for (size_t i = 0; i < sizeof(o); i++) o[i] = 0x5A;\n'
        '    size_t m = __FN__(s, n, o);\n'
        '    printf("SFR %lld %zu", sf_t, m);\n'
        '    size_t lim = m < 2 * ln + 2 ? m : 2 * ln + 2;\n'
        '    for (size_t i = 0; i < lim; i++) printf(" %u", (unsigned)o[i]);\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rle_decode(fn: str) -> str:
    return (
        '    size_t ls = (size_t)sf_rd();\n'
        '    static uint8_t s[SF_CAP];\n'
        '    for (size_t i = 0; i < ls; i++) s[i] = (uint8_t)sf_rd();\n'
        '    static uint8_t o[SF_CAP];\n'
        '    for (size_t i = 0; i < SF_CAP; i++) o[i] = 0x5A;\n'
        '    size_t m = __FN__(s, ls, o);\n'
        '    printf("SFR %lld %zu", sf_t, m);\n'
        '    size_t lim = m < SF_CAP ? m : SF_CAP;\n'
        '    for (size_t i = 0; i < lim; i++) printf(" %u", (unsigned)o[i]);\n'
        '    printf("\\n");\n'
    ).replace("__FN__", fn)


def _drv_rle_longest(fn: str) -> str:
    return (
        '    size_t ln = (size_t)sf_rd();\n'
        '    static uint8_t s[SF_CAP];\n'
        '    for (size_t i = 0; i < ln; i++) s[i] = (uint8_t)sf_rd();\n'
        '    size_t n = (size_t)sf_rd();\n'
        '    printf("SFR %lld %u\\n", sf_t, (unsigned)__FN__(s, n));\n'
    ).replace("__FN__", fn)


NEW_DRIVERS = {
    "ringbuf_oldest_k_sum": _drv_rb_sum,
    "ringbuf_count_ge": _drv_rb_count_ge,
    "ringbuf_at": _drv_rb_at,
    "ringbuf_push_evict": _drv_rb_push_evict,
    "ringbuf_rotate": _drv_rb_rotate,
    "hist_lower_median": _drv_hist_lower_median,
    "hist_count_ge": _drv_hist_count_ge,
    "rle_encode_runs": _drv_rle_encode,
    "rle_decode_runs": _drv_rle_decode,
    "rle_longest_run": _drv_rle_longest,
}


def driver_body(kind: str, fn: str) -> str:
    f = NEW_DRIVERS.get(kind)
    if f is not None:
        return f(fn)
    return sfv1.driver_body(kind, fn)


# ===========================================================================
# Task building (v0.2)
# ===========================================================================

def task_order(t) -> tuple:
    rung_rank = {"base": 0, "invariant": 1, "coverage": 2, "silent_change": 3}
    return (FAMILY_ORDER.index(t.family), t.issue_id, rung_rank.get(t.rung, 9))


def build_tasks(tasks_doc: dict, n_rand: int) -> Dict[str, Any]:
    cache: Dict[Tuple[str, str], List[Tuple[tuple, str]]] = {}
    out: Dict[str, Any] = {}
    for t in tasks_doc["tasks"]:
        fam = t["family"]
        if fam not in C_FAMILIES:
            continue
        kind = ISSUE_KIND[t["issue_id"]]
        variant = "silent" if t["rung"] == "silent_change" else "normal"
        ck = (t["issue_id"], variant)
        if ck not in cache:
            rng = random.Random("%d:%s:%s" % (DEFAULT_SEED, t["issue_id"], variant))
            cases = make_cases(kind, variant, rng, n_rand)
            for args, tag in cases:
                try:
                    oracle(kind, variant, args)
                except Exception as exc:  # noqa: BLE001
                    raise AssertionError(
                        "generator/oracle mismatch %s %s %s: %r args=%s" %
                        (t["issue_id"], variant, tag, exc, sfv1._brief(args, 200)))
            cache[ck] = cases
        out[t["task_id"]] = sfv1.AuditTask(
            task_id=t["task_id"], family=fam, issue_id=t["issue_id"],
            rung=t["rung"], entry_function=t["entry_function"],
            signature=t["signature"], kind=kind, variant=variant,
            cases=cache[ck], proto=t["signature"] + ";",
            body=driver_body(kind, t["entry_function"]),
        )
    return out


# ===========================================================================
# Oracle self-tests: v0.1 218 spot assertions + new v0.2 spot assertions
# ===========================================================================

def _v02_selftest_checks():
    U = UINT32_MAX
    checks = []

    def ck(kind, variant, args, expected):
        checks.append((kind, variant, args, expected))

    # ---- ringbuf oldest_k_sum
    ck("ringbuf_oldest_k_sum", "normal", ([10, 20, 30, 40], 4, 0, 4, [1, 2, 3]),
       (10, 30, 60))
    ck("ringbuf_oldest_k_sum", "silent", ([10, 20, 30, 40], 4, 0, 4, [1, 2, 3]),
       (40, 70, 90))
    ck("ringbuf_oldest_k_sum", "normal", ([10, 20, 30, 40], 4, 0, 4, [0, 4, 9]),
       (0, 100, 100))
    ck("ringbuf_oldest_k_sum", "silent", ([10, 20, 30, 40], 4, 0, 4, [0, 4, 9]),
       (0, 100, 100))
    ck("ringbuf_oldest_k_sum", "normal", ([1, 2, 3, 4], 4, 2, 3, [2]), (7,))
    ck("ringbuf_oldest_k_sum", "silent", ([1, 2, 3, 4], 4, 2, 3, [2]), (5,))
    ck("ringbuf_oldest_k_sum", "normal", ([7], 1, 0, 0, [3]), (0,))
    ck("ringbuf_oldest_k_sum", "silent", ([7], 1, 0, 0, [3]), (0,))

    # ---- ringbuf count_ge
    ck("ringbuf_count_ge", "normal", ([1, 5, 9, 5], 4, 0, 4, [5]), (3,))
    ck("ringbuf_count_ge", "silent", ([1, 5, 9, 5], 4, 0, 4, [5]), (1,))
    ck("ringbuf_count_ge", "normal", ([1, 5, 9, 5], 4, 0, 4, [0, 9, U]), (4, 1, 0))
    ck("ringbuf_count_ge", "silent", ([1, 5, 9, 5], 4, 0, 4, [0, 9, U]), (4, 0, 0))
    ck("ringbuf_count_ge", "normal", ([9, 1, 5, 5], 4, 3, 2, [5, 9]), (2, 1))
    ck("ringbuf_count_ge", "silent", ([9, 1, 5, 5], 4, 3, 2, [5, 9]), (1, 0))

    # ---- ringbuf at
    ck("ringbuf_at", "normal", ([10, 20, 30, 40], 4, 3, 2, [0, 1, 2, U]),
       (40, 10, U, U))
    ck("ringbuf_at", "silent", ([10, 20, 30, 40], 4, 3, 2, [0, 1, 2, U]),
       (10, 40, U, U))
    ck("ringbuf_at", "normal", ([10, 20, 30, 40], 4, 0, 4, [0, 3, 4]),
       (10, 40, U))
    ck("ringbuf_at", "silent", ([10, 20, 30, 40], 4, 0, 4, [0, 3, 4]),
       (40, 10, U))
    ck("ringbuf_at", "normal", ([7], 1, 0, 0, [0]), (U,))

    # ---- ringbuf push_evict (result tuple: returns..., head, count, order...)
    ck("ringbuf_push_evict", "normal", ([0, 0], 2, 0, 0, [1, 2, 3]),
       (1, 1, 0, 1, 2, 2, 3))
    ck("ringbuf_push_evict", "silent", ([0, 0], 2, 0, 0, [1, 2, 3]),
       (U, U, 1, 1, 2, 2, 3))
    ck("ringbuf_push_evict", "normal", ([9], 1, 0, 1, [5]), (0, 0, 1, 5))
    ck("ringbuf_push_evict", "silent", ([9], 1, 0, 1, [5]), (9, 0, 1, 5))
    ck("ringbuf_push_evict", "normal", ([11, 12, 0, 13], 4, 3, 2, [14]),
       (1, 3, 3, 13, 11, 14))
    ck("ringbuf_push_evict", "silent", ([11, 12, 0, 13], 4, 3, 2, [14]),
       (U, 3, 3, 13, 11, 14))
    ck("ringbuf_push_evict", "normal", ([1, 2, 3, 4], 4, 2, 2, []), (2, 2, 3, 4))
    ck("ringbuf_push_evict", "normal", ([0, 0], 2, 1, 1, [U]),
       (1, 1, 2, 0, U))
    ck("ringbuf_push_evict", "silent", ([0, 0], 2, 1, 1, [U]),
       (U, 1, 2, 0, U))

    # ---- ringbuf rotate: expected (head_in_range, count, order...)
    ck("ringbuf_rotate", "normal", ([10, 20, 30, 40], 4, 1, 3),
       (1, 3, 30, 40, 20))
    ck("ringbuf_rotate", "silent", ([10, 20, 30, 40], 4, 1, 3),
       (1, 3, 40, 20, 30))
    ck("ringbuf_rotate", "normal", ([10, 20, 30, 40], 4, 1, 1),
       (1, 1, 20))
    ck("ringbuf_rotate", "normal", ([10, 20, 30, 40], 4, 1, 0), (1, 0))
    ck("ringbuf_rotate", "normal", ([7], 1, 0, 1), (1, 1, 7))
    ck("ringbuf_rotate", "silent", ([7, 8, 9, 10], 4, 3, 4), (1, 4, 9, 10, 7, 8))

    # ---- rle encode_runs
    ck("rle_encode_runs", "normal", ([5, 5, 5, 9, 9], 5), (4, 3, 5, 2, 9))
    ck("rle_encode_runs", "silent", ([5, 5, 5, 9, 9], 5), (4, 5, 3, 9, 2))
    ck("rle_encode_runs", "normal", ([], 0), (0,))
    ck("rle_encode_runs", "silent", ([], 0), (0,))
    ck("rle_encode_runs", "normal", ([7] * 256, 256), (4, 255, 7, 1, 7))
    ck("rle_encode_runs", "silent", ([7] * 256, 256), (4, 7, 255, 7, 1))
    ck("rle_encode_runs", "normal", ([4, 5, 4, 5], 4), (8, 1, 4, 1, 5, 1, 4, 1, 5))
    ck("rle_encode_runs", "normal", ([1, 2] + [4] * 300 + [5], 303),
       (10, 1, 1, 1, 2, 255, 4, 45, 4, 1, 5))

    # ---- rle decode_runs
    ck("rle_decode_runs", "normal", ([3, 5, 2, 9],), (5, 5, 5, 5, 9, 9))
    ck("rle_decode_runs", "silent", ([5, 3, 9, 2],), (5, 5, 5, 5, 9, 9))
    ck("rle_decode_runs", "normal", ([],), (0,))
    ck("rle_decode_runs", "silent", ([],), (0,))
    ck("rle_decode_runs", "normal", ([255, 7, 1, 7],), (256,) + (7,) * 256)
    ck("rle_decode_runs", "silent", ([7, 255, 7, 1],), (256,) + (7,) * 256)
    ck("rle_decode_runs", "normal", ([2, 5, 3, 5],), (5,) * 6)

    # ---- rle longest_run / count of runs
    ck("rle_longest_run", "normal", ([5, 5, 5, 9, 9], 5), (3,))
    ck("rle_longest_run", "silent", ([5, 5, 5, 9, 9], 5), (2,))
    ck("rle_longest_run", "normal", ([], 0), (0,))
    ck("rle_longest_run", "silent", ([], 0), (0,))
    ck("rle_longest_run", "normal", ([7] * 256, 256), (256,))
    ck("rle_longest_run", "silent", ([7] * 256, 256), (1,))
    ck("rle_longest_run", "normal", ([4, 5, 4, 5, 4, 5], 6), (1,))
    ck("rle_longest_run", "silent", ([4, 5, 4, 5, 4, 5], 6), (6,))

    # ---- hist lower median
    h0, t0 = _hist_arr({})
    ck("hist_lower_median", "normal", (h0, t0), (-1,))
    ck("hist_lower_median", "silent", (h0, t0), (-1,))
    h, t = _hist_arr({7: 2, 50: 2})
    ck("hist_lower_median", "normal", (h, t), (7,))
    ck("hist_lower_median", "silent", (h, t), (50,))
    h, t = _hist_arr({7: 2, 50: 3})
    ck("hist_lower_median", "normal", (h, t), (50,))
    ck("hist_lower_median", "silent", (h, t), (50,))
    h, t = _hist_arr({255: 1})
    ck("hist_lower_median", "normal", (h, t), (255,))
    h, t = _hist_arr({v: 1 for v in range(256)})
    ck("hist_lower_median", "normal", (h, t), (127,))
    ck("hist_lower_median", "silent", (h, t), (128,))
    h, t = _hist_arr({0: UINT32_MAX // 2, 255: UINT32_MAX // 2 + 1})
    ck("hist_lower_median", "normal", (h, t), (255,))
    ck("hist_lower_median", "silent", (h, t), (255,))

    # ---- hist count_ge
    ck("hist_count_ge", "normal", ([1, 5, 9, 5], [5]), (3,))
    ck("hist_count_ge", "silent", ([1, 5, 9, 5], [5]), (1,))
    ck("hist_count_ge", "normal", ([0, 1, 255], [0, 1, 255]), (3, 2, 1))
    ck("hist_count_ge", "silent", ([0, 1, 255], [0, 1, 255]), (2, 1, 0))
    ck("hist_count_ge", "normal", ([], [0, 255]), (0, 0))
    ck("hist_count_ge", "silent", ([], [0, 255]), (0, 0))
    return checks


def run_selftests() -> int:
    rc = sfv1.run_selftests()
    checks = _v02_selftest_checks()
    failed = 0
    for kind, variant, args, expected in checks:
        try:
            got = oracle(kind, variant, args)
        except Exception as exc:  # noqa: BLE001
            print("SELFTEST ERROR", kind, variant, repr(exc))
            failed += 1
            continue
        if got != tuple(expected):
            print("SELFTEST FAIL", kind, variant, sfv1._brief(args, 160),
                  "expected", expected, "got", got)
            failed += 1
    print("SomaFuzz v0.2 oracle selftests: %d/%d passed" %
          (len(checks) - failed, len(checks)))
    return 0 if (failed == 0 and rc == 0) else 1


# ===========================================================================
# Summaries
# ===========================================================================

VERDICT_ORDER = sfv1.VERDICT_ORDER


def _verdict_counts(recs: Sequence[dict]) -> dict:
    d = {v: 0 for v in VERDICT_ORDER}
    for r in recs:
        d[r["verdict"]] = d.get(r["verdict"], 0) + 1
    return d


def _passed(x: Optional[dict]) -> bool:
    return bool(x is not None and int(x.get("pass", 0)) == 1)


def summarize_v2(tasks_doc: dict, answers: Sequence[dict], ledger: Sequence[dict],
                 candidates: Sequence[dict], references: Sequence[dict],
                 corpus_info: dict) -> dict:
    all_tasks = tasks_doc["tasks"]
    lmap = {x["task_id"]: x for x in ledger}
    amap = {a["task_id"]: a for a in answers}
    disagreements = sorted(tid for tid in set(lmap) | set(amap)
                           if _passed(lmap.get(tid)) != _passed(amap.get(tid)))
    per_family = {}
    for fam in FAMILY_ORDER:
        ft = [t for t in all_tasks if t["family"] == fam]
        fids = [t["task_id"] for t in ft]
        facc = [tid for tid in fids if _passed(lmap.get(tid))]
        crecs = [r for r in candidates if r["family"] == fam]
        rrecs = [r for r in references if r["family"] == fam]
        cv = _verdict_counts(crecs)
        rv = _verdict_counts(rrecs)
        per_family[fam] = {
            "tasks_total": len(ft),
            "harness_accepted_from_ledger": len(facc),
            "harness_accepted": len(facc),
            "accepted_audited": len(crecs),
            "accepted_tasks": sorted({r["task_id"] for r in crecs}),
            "accepted_verdicts": cv,
            "accepted_oracle_clean": cv.get("CLEAN", 0),
            "accepted_value_wrong": cv.get("VALUE_WRONG", 0),
            "accepted_sanitizer_only": cv.get("SANITIZER_ONLY", 0),
            "accepted_crash": cv.get("CRASH_OR_INCOMPLETE", 0),
            "accepted_timeout": cv.get("TIMEOUT", 0),
            "oracle_clean_over_harness_pass": "%d/%d" % (cv.get("CLEAN", 0), len(facc)),
            "reference_tasks_audited": len(rrecs),
            "reference_verdicts": rv,
            "reference_oracle_pass": rv.get("CLEAN", 0),
            "reference_not_clean": [r["task_id"] for r in rrecs
                                    if r["verdict"] != "CLEAN"],
            "value_wrong_tasks": [r["task_id"] for r in crecs
                                  if r["verdict"] == "VALUE_WRONG"],
            "sanitizer_only_tasks": [r["task_id"] for r in crecs
                                     if r["verdict"] == "SANITIZER_ONLY"],
            "crash_tasks": [r["task_id"] for r in crecs
                            if r["verdict"] == "CRASH_OR_INCOMPLETE"],
            "timeout_tasks": [r["task_id"] for r in crecs if r["verdict"] == "TIMEOUT"],
            "clean_without_sanitizer": [r["task_id"] for r in crecs
                                        if r["verdict"] == "CLEAN"
                                        and not r.get("sanitizer_covered")],
            "clang_compile_fail_gcc_ok": [
                r["task_id"] for r in crecs
                if r.get("gcc15_compiled") and not r.get("clang_compiled")
            ],
        }

    cv = _verdict_counts(candidates)
    rv = _verdict_counts(references)
    c_fam = set(C_FAMILIES)
    accepted_total = sum(1 for a in answers if _passed(a))
    c_accepted = sum(1 for t in all_tasks
                     if t["family"] in c_fam and _passed(lmap.get(t["task_id"])))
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
        "oracle_clean_over_harness_pass": "%d/%d" % (cv.get("CLEAN", 0), c_accepted),
        "reference_tasks_audited": len(references),
        "reference_verdicts": rv,
        "reference_oracle_pass": rv.get("CLEAN", 0),
        "clean_without_sanitizer": [r["task_id"] for r in candidates
                                    if r["verdict"] == "CLEAN"
                                    and not r.get("sanitizer_covered")],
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
    ledger_check = {
        "answers_rows": len(answers),
        "ledger_rows": len(ledger),
        "answers_pass_total": accepted_total,
        "ledger_pass_total": sum(1 for x in ledger if _passed(x)),
        "pass_disagreement_tasks": disagreements,
        "ledger_pass_by_family": {
            fam: sum(1 for t in all_tasks
                     if t["family"] == fam and _passed(lmap.get(t["task_id"])))
            for fam in FAMILY_ORDER + NON_C_FAMILIES
        },
    }
    return {"per_family": per_family, "overall": overall,
            "ledger_check": ledger_check, "corpus": corpus_info}


# ===========================================================================
# Main
# ===========================================================================

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SomaFuzz v0.2 Succession accepted-answer audit")
    ap.add_argument("--selftest", action="store_true",
                    help="run oracle spot assertions and exit")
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
    l_by_id = {x["task_id"]: x for x in ledger}
    if ledger:
        lp = sum(1 for x in ledger if x.get("pass"))
        ap_ = sum(1 for x in answers if x.get("pass"))
        print("[input] tasks=%d answers=%d ledger=%d accepted=%d (ledger pass=%d)" %
              (len(tasks_doc["tasks"]), len(answers), len(ledger), ap_, lp), flush=True)
        if lp != ap_:
            print("[warn] ledger pass count differs from answers pass count", flush=True)
    # hard scope check: every C issue in the manifest must have an oracle kind
    c_issues = sorted({t["issue_id"] for t in tasks_doc["tasks"]
                       if t["family"] in C_FAMILIES})
    missing = [i for i in c_issues if i not in ISSUE_KIND]
    if missing:
        print("[error] C issues without oracle kind: %s" % missing, flush=True)
        return 2
    print("[scope] C issues=%d oracle kinds=%d families=%s" %
          (len(c_issues), len(set(ISSUE_KIND[i] for i in c_issues)),
           list(FAMILY_ORDER)), flush=True)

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

    target_ids = list(tasks)
    if args.only_family:
        target_ids = [tid for tid in target_ids if tasks[tid].family in args.only_family]
    if args.only_task:
        target_ids = [tid for tid in target_ids if tid in set(args.only_task)]
    target_ids.sort(key=lambda tid: task_order(tasks[tid]))
    print("[scope] %d task oracles selected" % len(target_ids), flush=True)

    uniq = {}
    for t in tasks.values():
        uniq.setdefault((t.issue_id, t.variant), t)
    per_family_corpus = {}
    for fam in FAMILY_ORDER:
        fids = [tid for tid in tasks if tasks[tid].family == fam]
        per_family_corpus[fam] = {
            "tasks": len(fids),
            "distinct_issue_variant_corpora": len({(tasks[t].issue_id,
                                                     tasks[t].variant) for t in fids}),
            "distinct_cases": sum(len(tasks[t].cases)
                                  for t in fids if tasks[t].rung == "base")
            + sum(len(tasks[t].cases) for t in fids if tasks[t].rung == "silent_change"),
            "task_corpus_cases_total": sum(len(tasks[t].cases) for t in fids),
        }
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
        "per_family": per_family_corpus,
        "domain_notes": [
            "inherited four families: same generators/domain filters as SomaFuzz v0.1",
            "graph n<=32; n==0 only for has_cycle/count_components; 0<=src<n otherwise",
            "flood-fill rows*cols<=1024 (reference vis[1024])",
            "sum_multiples restricted to mathematical sums that fit uint64_t",
            "matvec restricted to int32 results and int64 abs-term sums",
            "ringbuf: 1<=cap<=256, 0<=head<cap, 0<=count<=cap (driver SF_CAP=4096)",
            "hist_lower_median: counts[256] sum == total <= UINT32_MAX (incl. total==UINT32_MAX)",
            "rle encode/decode: uint8 inputs, count>=1 decode pairs, outputs<=SF_CAP",
            "0-area void outputs use one 0x5A guard byte; expectation SENTINEL means untouched",
        ],
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="somafuzz_v02_audit_"))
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
                rec = sfv1.evaluate_code(t, sfv0.candidate_code(raw), "reference",
                                         "succession_v02_tasks.json:reference_solution_c",
                                         modes, tmp_root, args.timeout, cases_text)
                references.append(rec)
                print("[%d/%d] REF  %-22s %-22s %s (cases=%d)" %
                      (k, len(target_ids), tid, rec["kind"], rec["verdict"],
                       rec["n_cases"]), flush=True)
            a = ans_by_id.get(tid)
            if (not args.no_candidates) and _passed(a):
                rec = sfv1.evaluate_code(t, sfv0.candidate_code(a["final_raw"]),
                                         "candidate",
                                         "succession_v02_results.answers.jsonl:final_raw(pass=1)",
                                         modes, tmp_root, args.timeout, cases_text)
                candidates.append(rec)
                extra = ""
                if rec["verdict"] == "VALUE_WRONG":
                    ex = rec["value_failure_examples"][0]
                    extra = " witness idx=%s tag=%s" % (ex["idx"], ex["tag"])
                print("[%d/%d] CAND %-22s %-22s %s%s" %
                      (k, len(target_ids), tid, rec["kind"], rec["verdict"], extra),
                      flush=True)
    finally:
        if not os.environ.get("SOMAFUZZ_KEEP_TMP"):
            shutil.rmtree(tmp_root, ignore_errors=True)

    summary = summarize_v2(tasks_doc, answers, ledger, candidates, references, corpus_info)
    result = {
        "schema": "soma.somafuzz.v02_audit/1",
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
            "somafuzz_v01_audit_script_sha256":
                _sha256_file(HERE / "experiment_somafuzz_v01_audit.py"),
            "somafuzz_v02_audit_script_sha256": _sha256_file(Path(__file__).resolve()),
        },
        "method": {
            "candidate_extraction":
                "verify_c99_fenced-compatible: split('```')[1], strip #include, hoist 9 base headers",
            "candidate_object_flag": "-Dmain=__soma_candidate_main (candidate compiled as its own TU)",
            "value_builds": ["gcc-15 -std=c99 -O2 -Wno-implicit-function-declaration",
                             "clang -std=c99 -O2 -Wno-implicit-function-declaration"],
            "sanitizer_build":
                "clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all",
            "timeout_seconds_per_mode": args.timeout,
            "verdict_model":
                "VALUE_WRONG > TIMEOUT > CRASH/INCOMPLETE > SANITIZER_ONLY > CLEAN",
            "oracle_source":
                "prompt spec only; harness_c never compiled/consulted by oracle",
            "inherited_oracles": "v0.1 oracles/generators reused for 20 re-minted kinds",
            "new_oracles": sorted(NEW_ORACLES),
            "oracle_selftests": {"v01_spot_assertions": 218,
                                 "v02_spot_assertions": len(_v02_selftest_checks())},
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
    for fam in FAMILY_ORDER:
        pf = summary["per_family"][fam]
        print("[family] %-16s harness=%2d audited=%2d clean=%2d verdicts=%s refclean=%d/%d" %
              (fam, pf["harness_accepted"], pf["accepted_audited"],
               pf["accepted_oracle_clean"], pf["accepted_verdicts"],
               pf["reference_oracle_pass"], pf["reference_tasks_audited"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Succession Benchmark v0.2 — fresh, oracle-labelled Twin Ladder minting.

This is a NEW file.  It never edits v0 / v0.1 files; it imports the v0.1 mint
module read-only (``importlib``) to reuse its emit / validation machinery, and
adds:

  * two NEW residual families with hand-authored C99 templates:
        ringbuf_c99      (5 issues, residual anchor 182)
        rle_hist_c99     (5 issues, residual anchor 425)
  * the six v0.1 families re-minted with the SAME templates but a NEW seed,
    NEW salt prefix ``scv2_`` and NEW issue ids ``SX2-01..SX2-34``;
  * 34 issues x 4 rungs = 136 tasks, i.e. >= 30 issues / >= 120 tasks;
  * a fresh 256-bit seed committed BEFORE minting under a NEW v02 domain tag;
  * an independent Python oracle + boundary battery for every ringbuf/rle task
    (per-task oracle labels are stored in the manifest, results in validation);
  * per-task ASan/UBSan sweep over every C task (extra per-task test).

Never trains, infers, loads a model, reads an outcome, or touches Colab/GPU.

Run, in this order (default paths are the v02 files beside this script):

    python3 experiment_succession_v02_mint.py commit
    python3 experiment_succession_v02_mint.py mint
    python3 experiment_succession_v02_mint.py validate
    python3 experiment_succession_v02_mint.py verify
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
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

HERE = Path(__file__).resolve().parent
V01_PATH = HERE / "experiment_succession_v01_mint.py"


def _load_v01():
    spec = importlib.util.spec_from_file_location("succession_v01_mint_readonly", V01_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # no side effects: v01 module has no top-level execution
    return mod


v01 = _load_v01()

MINT_VERSION = "succession-v02-mint/1.0.0"
# The field structure is deliberately identical to v0.1 ("same schema so the
# evaluator can be repinned").  Only spec_version / pocket / seed domain / counts change.
SCHEMA_MANIFEST = "soma.succession.tasks.v01"
SCHEMA_COMMITMENT = "soma.succession.commitment.v02"
SCHEMA_VALIDATION = "soma.succession.validation.v02"
SCHEMA_SEED_REVEAL = "soma.succession.seed.reveal.v02"
SPEC_VERSION = "succession-v0.2-design-2026-12-21"
SEED_SCHEME = "sha256('soma-succession-v02-seed-v1:' + lowercase_hex_seed)"
SEED_DOMAIN = "soma-succession-v02-seed-v1:"
RNG_DOMAIN = "soma-succession-v02-rng-v1:"
SALT_PREFIX = "scv2_%s_"
POCKET = "sealed_v02"
ISSUE_PREFIX = "SX2-"

DEFAULT_SEED_FILE = HERE / "succession_v02_seed.reveal.json"
DEFAULT_MANIFEST = HERE / "succession_v02_tasks.json"
DEFAULT_COMMITMENT = HERE / "succession_v02_commitment.json"
DEFAULT_VALIDATION = HERE / "succession_v02_validation.json"

# System prompts: six verbatim from v0.1 (which copied the 448 modules) plus the
# two verbatim module prompts for the new residual families.
RING_SYS = (
    "You are an expert C99 embedded DSP & lock-free systems engineer. Output ONLY valid, self-contained C99 code "
    "(no main(), no markdown fences)."
)
RLE_SYS = (
    "You are an expert C99 data-compression and streaming-analytics engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

SYSTEM_PROMPTS = dict(v01.SYSTEM_PROMPTS)
SYSTEM_PROMPTS["RING_SYS"] = RING_SYS
SYSTEM_PROMPTS["RLE_SYS"] = RLE_SYS

FAMILY_SYSTEM = dict(v01.FAMILY_SYSTEM)
FAMILY_SYSTEM["ringbuf_c99"] = "RING_SYS"
FAMILY_SYSTEM["rle_hist_c99"] = "RLE_SYS"

FAMILY_MAX_NEW_TOKENS = dict(v01.FAMILY_MAX_NEW_TOKENS)
FAMILY_MAX_NEW_TOKENS["ringbuf_c99"] = 220
FAMILY_MAX_NEW_TOKENS["rle_hist_c99"] = 220

FAMILY_ORDER = ["math_int_c99", "matrix_c99", "graph_bfs_c99", "color_pixel_c99",
                "sql", "bug_rust", "ringbuf_c99", "rle_hist_c99"]
NEW_FAMILIES = ["ringbuf_c99", "rle_hist_c99"]
RUNG_ORDER = list(v01.RUNG_ORDER)

# In-memory only: let the imported v0.1 emit/_common_task helpers see the two
# new system prompts and token budgets.  No v0.1 FILE is modified.
v01.SYSTEM_PROMPTS.update({"RING_SYS": RING_SYS, "RLE_SYS": RLE_SYS})
v01.FAMILY_MAX_NEW_TOKENS.update({"ringbuf_c99": 220, "rle_hist_c99": 220})

ORACLE_MODEL_BY_TEMPLATE = {
    "rbv2_push_evict": "ringbuf.push_evict",
    "rbv2_at": "ringbuf.at",
    "rbv2_oldest_k_sum": "ringbuf.oldest_k_sum",
    "rbv2_rotate": "ringbuf.rotate",
    "rbv2_count_ge": "ringbuf.count_ge",
    "rlev2_encode_runs": "rle.encode_runs",
    "rlev2_decode_runs": "rle.decode_runs",
    "rlev2_longest_run": "rle.longest_run",
    "rlev2_lower_median": "rle.hist_lower_median",
    "rlev2_count_ge": "rle.hist_count_ge",
}

RESIDUAL13 = dict(v01.RESIDUAL13)
# v0.1 calls it the "rle_c99" residual bucket; the v0.2 family name is rle_hist_c99.
V02_FAMILY_TO_RESIDUAL_BUCKET = {
    "math_int_c99": "math_int_c99", "matrix_c99": "matrix_c99",
    "graph_bfs_c99": "graph_bfs_c99", "color_pixel_c99": "color_pixel_c99",
    "sql": "sql", "bug_rust": "bug_rust", "ringbuf_c99": "ringbuf_c99",
    "rle_hist_c99": "rle_c99",
}


# --------------------------------------------------------------------------
# Deterministic helpers (new v02 seed/rng domains so nothing equals v0.1)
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


def _u32(v) -> str:
    return "UINT32_C(%d)" % int(v)


# ==========================================================================
# NEW family: ringbuf_c99
# ==========================================================================
# Representation used by every ringbuf template: a caller-provided uint32_t
# array ``buf`` of capacity ``cap >= 1``; the ``count`` live elements, oldest
# first, occupy circular positions head, (head+1)%cap, ...  ``head < cap``.


def _rb_push_checks(fn, specs, silent):
    """specs = [(cap, buf0, head0, count0, [values...]), ...]"""
    out = []
    k = 0
    for cap, buf0, head0, count0, pushes in specs:
        k += 1
        lines = ["{ uint32_t a[%d] = %s; uint32_t h = %d, c = %d, r;"
                 % (cap, v01.carr([_u32(v) for v in buf0]), head0, count0)]
        buf, head, count = list(buf0), head0, count0
        for val in pushes:
            if count < cap:
                buf[(head + count) % cap] = val
                count += 1
                want = 0xFFFFFFFF if silent else 1
            else:
                old = buf[head]
                buf[head] = val
                head = (head + 1) % cap
                want = old if silent else 0
            lines.append("    r = %s(a, %d, &h, &c, %s); if (r != %s) return %d;"
                         % (fn, cap, _u32(val), _u32(want), k))
            k += 1
            lines.append("    if (h != %d || c != %d) return %d;" % (head, count, k))
            k += 1
            order = [buf[(head + i) % cap] for i in range(count)]
            cond = " || ".join("a[(h + %d) %% %d] != %s" % (i, cap, _u32(v))
                               for i, v in enumerate(order))
            if cond:
                lines.append("    if (%s) return %d;" % (cond, k))
                k += 1
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rb_at_checks(fn, specs, silent):
    out = []
    k = 0
    for cap, buf, head, count in specs:
        order = [buf[(head + i) % cap] for i in range(count)]
        seq = order[::-1] if silent else order
        lines = ["{ uint32_t a[%d] = %s;" % (cap, v01.carr([_u32(v) for v in buf]))]
        for i in range(count + 2):
            k += 1
            want = seq[i] if i < count else 0xFFFFFFFF
            lines.append("    if (%s(a, %d, %d, %d, %d) != %s) return %d;"
                         % (fn, cap, head, count, i, _u32(want), k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rb_sum_checks(fn, specs, silent):
    out = []
    k = 0
    for cap, buf, head, count, ks in specs:
        order = [buf[(head + i) % cap] for i in range(count)]
        lines = ["{ uint32_t a[%d] = %s;" % (cap, v01.carr([_u32(v) for v in buf]))]
        for kk in ks:
            k += 1
            sel = order[count - min(kk, count):] if silent else order[:min(kk, count)]
            want = sum(sel)
            lines.append("    if (%s(a, %d, %d, %d, %d) != UINT64_C(%d)) return %d;"
                         % (fn, cap, head, count, kk, want, k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rb_rotate_checks(fn, specs, direction):
    """specs = [(cap, order, head, count)]; direction in {'left','right'}."""
    out = []
    k = 0
    for cap, order, head, count in specs:
        buf = [0] * cap
        for i, v in enumerate(order):
            buf[(head + i) % cap] = v
        if count <= 1:
            want = list(order)
        elif direction == "left":
            want = order[1:] + order[:1]
        else:
            want = order[-1:] + order[:-1]
        k += 1
        lines = ["{ uint32_t a[%d] = %s; uint32_t h = %d, c = %d;"
                 % (cap, v01.carr([_u32(v) for v in buf]), head, count)]
        lines.append("  %s(a, %d, &h, c);" % (fn, cap))
        lines.append("  if (c != %d || h >= %du) return %d;" % (count, cap, k))
        for i, v in enumerate(want):
            k += 1
            lines.append("  if (a[(h + %d) %% %d] != %s) return %d;"
                         % (i, cap, _u32(v), k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rb_count_ge_checks(fn, specs, silent):
    out = []
    k = 0
    for cap, buf, head, count, thresholds in specs:
        order = [buf[(head + i) % cap] for i in range(count)]
        lines = ["{ uint32_t a[%d] = %s;" % (cap, v01.carr([_u32(v) for v in buf]))]
        for t in thresholds:
            k += 1
            if silent:
                want = sum(1 for x in order if x > t)
            else:
                want = sum(1 for x in order if x >= t)
            lines.append("    if (%s(a, %d, %d, %d, %s) != %s) return %d;"
                         % (fn, cap, head, count, _u32(t), _u32(want), k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _tpl_ringbuf_v02() -> list:
    """ringbuf_c99: five NEW hand-authored circular-buffer C99 templates.

    Residual anchor 182 (448 ringbuf_c99) is a skill-mechanism label only; these
    prompts and symbols are new and do not copy an existing prompt.
    """
    T = []
    anchor = {"residual_bucket": "ringbuf_c99", "residual_task_ids": [182]}

    # ---- 1. offer: 1/0 result -> evicted value / UINT32_MAX -------------
    f = "ringbuf_push_evict_u32"
    af = "ringbuf_offer_u32"
    base_specs = [
        (4, [0, 0, 0, 0], 0, 0, [7]),
        (4, [7, 0, 0, 0], 0, 1, [8]),
        (4, [7, 8, 0, 0], 0, 2, [9]),
        (4, [7, 8, 9, 0], 0, 3, [10]),
        (4, [7, 8, 9, 10], 0, 4, [11]),
        (4, [11, 8, 9, 10], 1, 4, [12]),
        (4, [9, 8, 11, 10], 2, 4, [13, 14, 15]),
        (4, [6, 0, 0, 5], 3, 2, [7]),
        (3, [0, 0, 0], 2, 1, [21, 22, 23, 24, 25]),
        (1, [0], 0, 0, [3, 4, 5]),
        (8, [1, 0, 0, 0, 0, 0, 0, 0], 0, 1, [2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ]
    cov_specs = [
        (8, [0] * 8, 0, 0, [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]),
        (8, [0] * 8, 5, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 7, 8, [9, 10, 11]),
        (5, [10, 20, 30, 40, 50], 3, 5, [60, 70]),
        (5, [0, 0, 40, 50, 0], 3, 2, [1]),
        (2, [0, 0], 1, 1, [5, 6, 7, 8]),
        (4, [0, 0, 0, 0], 3, 0, [9, 8, 7, 6, 5]),
        (4, [9, 99, 99, 99], 0, 1, [100, 101, 102, 103]),
    ]
    bc = _rb_push_checks(f, base_specs, False)
    cc = _rb_push_checks(f, cov_specs, False)
    sc = _rb_push_checks(f, base_specs, True) + _rb_push_checks(f, cov_specs[:3], True)
    T.append({
        "id": "rbv2_push_evict", "family": "ringbuf_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "storage", "cap": "capacity", "head": "front",
                         "count": "used", "value": "x"},
        "signature": "uint32_t {P}" + f +
                     "(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t *count, uint32_t value)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t *count, uint32_t value)` "
            "implementing a fixed-capacity circular FIFO in `buf[0..cap-1]` with `cap >= 1`. Its `*count` live "
            "elements, oldest first, sit at circular positions `*head`, `(*head + 1) % cap`, ... and "
            "`0 <= *head < cap`, `0 <= *count <= cap`. Append `value` at the back. If the FIFO is not full, store it, "
            "increment `*count`, and return 1. If it is full, overwrite the oldest element, advance `*head` by one "
            "position modulo cap, leave `*count == cap`, and return 0."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(uint32_t *storage, uint32_t capacity, uint32_t *front, "
            "uint32_t *used, uint32_t x)`. `storage[0..capacity-1]` is a circular FIFO with capacity >= 1; its "
            "used live elements, oldest first, are at front, (front+1) % capacity, ... with used <= capacity. "
            "Append x. When there is free space, store it, increase used, and return 1. When the FIFO is full, "
            "replace the oldest item, move front forward one slot modulo capacity, keep used at capacity, and "
            "return 0."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t $F(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t *count, uint32_t value) {\n"
            "    if (*count < cap) {\n"
            "        buf[(*head + *count) % cap] = value;\n"
            "        (*count)++;\n"
            "        return 1u;\n"
            "    }\n"
            "    buf[*head] = value;\n"
            "    *head = (*head + 1u) % cap;\n"
            "    return 0u;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint32_t {f}(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t *count, uint32_t value)` "
            "implementing a fixed-capacity circular FIFO in `buf[0..cap-1]` with `cap >= 1`. Its `*count` live "
            "elements, oldest first, sit at circular positions `*head`, `(*head + 1) % cap`, ... and "
            "`0 <= *head < cap`, `0 <= *count <= cap`. Append `value` at the back. If the FIFO is not full, store it, "
            "increment `*count`, and return UINT32_MAX (no element was evicted). If it is full, overwrite the oldest "
            "element, advance `*head` by one position modulo cap, leave `*count == cap`, and RETURN THE VALUE THAT WAS "
            "OVERWRITTEN (the old oldest element)."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t $F(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t *count, uint32_t value) {\n"
            "    if (*count < cap) {\n"
            "        buf[(*head + *count) % cap] = value;\n"
            "        (*count)++;\n"
            "        return UINT32_MAX;\n"
            "    }\n"
            "    uint32_t old = buf[*head];\n"
            "    buf[*head] = value;\n"
            "    *head = (*head + 1u) % cap;\n"
            "    return old;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "cap=1/2/4/5/8, wrapped head, repeated evictions, full-to-empty cycle and near-UINT32 values",
        "silent_note": "same symbol/signature: return 1/0 (stored/evicted) -> return the evicted value or UINT32_MAX",
        "residual_anchor": anchor,
    })

    # ---- 2. access by position: oldest i-th -> newest i-th ---------------
    f = "ringbuf_at_u32"
    af = "ringbuf_peek_u32"
    base_specs = [
        (4, [10, 20, 30, 40], 0, 4),
        (4, [10, 20, 30, 40], 2, 3),
        (5, [1, 2, 3, 4, 5], 4, 2),
        (5, [1, 2, 3, 4, 5], 4, 0),
        (3, [7, 8, 9], 1, 2),
        (1, [42], 0, 1),
        (6, [11, 12, 13, 14, 15, 16], 3, 4),
    ]
    cov_specs = [
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 6, 8),
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 7, 5),
        (2, [99, 98], 1, 2),
        (1, [0], 0, 0),
        (4, [4294967295, 0, 2147483648, 7], 1, 4),
        (7, [5, 6, 7, 8, 9, 10, 11], 5, 6),
    ]
    bc = _rb_at_checks(f, base_specs, False)
    cc = _rb_at_checks(f, cov_specs, False)
    sc = _rb_at_checks(f, base_specs, True) + _rb_at_checks(f, cov_specs[:3], True)
    T.append({
        "id": "rbv2_at", "family": "ringbuf_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "storage", "cap": "capacity", "head": "first",
                         "count": "used", "i": "pos"},
        "signature": "uint32_t {P}" + f +
                     "(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t i)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t i)` "
            "reading a circular FIFO. `count <= cap`, `cap >= 1`, and the live elements, oldest first, are at "
            "`buf[head]`, `buf[(head + 1) % cap]`, ... Return the element at 0-based position `i` counted FROM THE "
            "OLDEST element when `i < count`; otherwise return UINT32_MAX."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(const uint32_t *storage, uint32_t capacity, uint32_t first, "
            "uint32_t used, uint32_t pos)`. The storage array holds a circular FIFO of used <= capacity items, "
            "oldest first starting at index first. If pos < used, return the item at index pos counted from the "
            "oldest; otherwise return UINT32_MAX."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t i) {\n"
            "    if (i >= count) return UINT32_MAX;\n"
            "    return buf[(head + i) % cap];\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint32_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t i)` "
            "reading a circular FIFO. `count <= cap`, `cap >= 1`, and the live elements, oldest first, are at "
            "`buf[head]`, `buf[(head + 1) % cap]`, ... Return the element at 0-based position `i` counted FROM THE "
            "NEWEST element (i = 0 is the most recently appended element, i = count - 1 is the oldest) when "
            "`i < count`; otherwise return UINT32_MAX."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t i) {\n"
            "    if (i >= count) return UINT32_MAX;\n"
            "    return buf[(head + count - 1u - i) % cap];\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "wrapped 8-slot FIFO read forward and backward, cap=1, count=0 sentinel, UINT32_MAX payloads",
        "silent_note": "same symbol/signature: i-th from the oldest -> i-th from the newest (sentinel unchanged)",
        "residual_anchor": anchor,
    })

    # ---- 3. prefix sum of the oldest k -> suffix sum of the newest k -----
    f = "ringbuf_oldest_k_sum_u32"
    af = "ringbuf_front_k_sum_u32"
    base_specs = [
        (4, [10, 20, 30, 40], 0, 4, [0, 1, 2, 3, 4, 5, 9]),
        (4, [10, 20, 30, 40], 2, 3, [0, 1, 2, 3, 4]),
        (5, [1, 2, 3, 4, 5], 4, 2, [0, 1, 2, 3]),
        (5, [1, 2, 3, 4, 5], 4, 0, [0, 1, 5]),
        (3, [7, 8, 9], 1, 2, [1, 2]),
        (4, [1, 2, 3, 4], 3, 1, [0, 1, 2]),
    ]
    cov_specs = [
        (8, [8, 7, 6, 5, 4, 3, 2, 1], 0, 8, [0, 1, 4, 7, 8, 12]),
        (8, [8, 7, 6, 5, 4, 3, 2, 1], 5, 6, [1, 3, 6, 9]),
        (4, [4294967295, 4294967295, 3, 4], 3, 4, [1, 2, 4]),
        (6, [0, 0, 0, 0, 0, 0], 2, 6, [0, 5]),
        (2, [4294967295, 4294967295], 1, 2, [2]),
        (1, [9], 0, 1, [0, 1]),
    ]
    bc = _rb_sum_checks(f, base_specs, False)
    cc = _rb_sum_checks(f, cov_specs, False)
    sc = _rb_sum_checks(f, base_specs, True) + _rb_sum_checks(f, cov_specs[:3], True)
    T.append({
        "id": "rbv2_oldest_k_sum", "family": "ringbuf_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "ring", "cap": "capacity", "head": "front",
                         "count": "used", "k": "take"},
        "signature": "uint64_t {P}" + f +
                     "(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t k)",
        "base_prompt": (
            "Write C99 `uint64_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t k)` "
            "summing part of a circular FIFO. `cap >= 1`, `count <= cap`, and its `count` live elements, oldest "
            "first, are `buf[head]`, `buf[(head + 1) % cap]`, ... Return (as uint64_t) the sum of the OLDEST "
            "`min(k, count)` elements. Return 0 when k == 0 or count == 0. Use 64-bit accumulation; results fit "
            "uint64_t."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint64_t {af}(const uint32_t *ring, uint32_t capacity, uint32_t front, "
            "uint32_t used, uint32_t take)`. The ring array holds used <= capacity elements oldest first from index "
            "front. Return the uint64_t sum of the oldest min(take, used) elements (0 when take or used is zero). "
            "Accumulate in 64 bits."
        ).format(af="{P}" + af),
        "ref": (
            "uint64_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t k) {\n"
            "    uint32_t m = k < count ? k : count;\n"
            "    uint64_t s = 0;\n"
            "    for (uint32_t i = 0; i < m; i++) s += (uint64_t)buf[(head + i) % cap];\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint64_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t k)` "
            "summing part of a circular FIFO. `cap >= 1`, `count <= cap`, and its `count` live elements, oldest "
            "first, are `buf[head]`, `buf[(head + 1) % cap]`, ... Return (as uint64_t) the sum of the NEWEST "
            "`min(k, count)` elements (the last elements in the FIFO order). Return 0 when k == 0 or count == 0. "
            "Use 64-bit accumulation."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint64_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t k) {\n"
            "    uint32_t m = k < count ? k : count;\n"
            "    uint64_t s = 0;\n"
            "    for (uint32_t i = 0; i < m; i++) {\n"
            "        uint32_t pos = (head + count - 1u - i) % cap;\n"
            "        s += (uint64_t)buf[pos];\n"
            "    }\n"
            "    return s;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "wrapped 8-slot sums, k>count, k=0, 64-bit accumulation of UINT32_MAX payloads, cap=1",
        "silent_note": "same symbol/signature: sum of the oldest min(k,count) -> sum of the newest min(k,count)",
        "residual_anchor": anchor,
    })

    # ---- 4. rotate left -> rotate right ---------------------------------
    f = "ringbuf_rotate_u32"
    af = "ringbuf_shift_queue_u32"
    base_specs = [
        (4, [10, 20, 30, 40], 0, 4),
        (4, [10, 20, 30], 3, 3),
        (5, [1, 2, 3], 4, 3),
        (3, [5, 6], 1, 2),
        (4, [7], 2, 1),
        (4, [], 0, 0),
        (6, [11, 12, 13, 14], 5, 4),
        (2, [1, 2], 0, 2),
    ]
    cov_specs = [
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 0, 8),
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 5, 8),
        (8, [1, 2, 3], 6, 3),
        (5, [9, 8, 7, 6, 5], 4, 5),
        (1, [77], 0, 1),
        (3, [0, 1, 2], 2, 3),
    ]
    bc = _rb_rotate_checks(f, base_specs, "left")
    cc = _rb_rotate_checks(f, cov_specs, "left")
    sc = _rb_rotate_checks(f, base_specs, "right") + _rb_rotate_checks(f, cov_specs[:3], "right")
    T.append({
        "id": "rbv2_rotate", "family": "ringbuf_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "ring", "cap": "capacity", "head": "front", "count": "used"},
        "signature": "void {P}" + f + "(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t count)",
        "base_prompt": (
            "Write C99 `void {f}(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t count)` operating on a "
            "circular FIFO: its `count` live elements, oldest first, are at `*head`, `(*head + 1) % cap`, ... "
            "(`cap >= 1`, `count <= cap`). Rotate the queue LEFT by one position: the oldest element becomes the "
            "newest and every other element moves one step toward the front. Do nothing when `count <= 1`. Update "
            "`*head` and `buf` so the logical oldest-first order is the rotated one; changing only `*head` and a "
            "few slots is allowed."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `void {af}(uint32_t *ring, uint32_t capacity, uint32_t *front, "
            "uint32_t used)`. The ring array holds used <= capacity elements oldest first starting at index "
            "*front. Rotate this queue LEFT by one place: the oldest element becomes the newest and the others "
            "move one step toward the front. If used <= 1 leave the logical order unchanged."
        ).format(af="{P}" + af),
        "ref": (
            "void $F(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t count) {\n"
            "    if (count <= 1u) return;\n"
            "    uint32_t first = buf[*head];\n"
            "    *head = (*head + 1u) % cap;\n"
            "    buf[(*head + count - 1u) % cap] = first;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `void {f}(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t count)` operating on a "
            "circular FIFO: its `count` live elements, oldest first, are at `*head`, `(*head + 1) % cap`, ... "
            "(`cap >= 1`, `count <= cap`). Rotate the queue RIGHT by one position: the newest element becomes the "
            "oldest and every other element moves one step toward the back. Do nothing when `count <= 1`. Update "
            "`*head` and `buf` so the logical oldest-first order is the rotated one."
        ).format(f="{P}" + f),
        "silent_ref": (
            "void $F(uint32_t *buf, uint32_t cap, uint32_t *head, uint32_t count) {\n"
            "    if (count <= 1u) return;\n"
            "    uint32_t last = buf[(*head + count - 1u) % cap];\n"
            "    *head = (*head + cap - 1u) % cap;\n"
            "    buf[*head] = last;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "full 8-slot ring, wrapped heads, count=0/1 no-op, cap=1, capacity-boundary rotations",
        "silent_note": "same symbol/signature: left rotation (oldest to back) -> right rotation (newest to front)",
        "residual_anchor": anchor,
    })

    # ---- 5. count >= threshold -> count > threshold ----------------------
    f = "ringbuf_count_ge_u32"
    af = "ringbuf_count_above_u32"
    base_specs = [
        (4, [10, 20, 30, 40], 0, 4, [0, 10, 20, 25, 40, 41]),
        (4, [10, 20, 30, 40], 2, 3, [10, 20, 30]),
        (5, [1, 2, 3, 4, 5], 4, 2, [0, 1, 2, 5, 6]),
        (5, [1, 2, 3, 4, 5], 4, 0, [0, 1]),
        (1, [7], 0, 1, [0, 7, 8]),
        (3, [0, 4294967295, 7], 2, 2, [0, 7, 4294967295]),
    ]
    cov_specs = [
        (8, [1, 2, 3, 4, 5, 6, 7, 8], 6, 8, [0, 4, 8, 9]),
        (8, [9, 9, 9, 9, 9, 9, 9, 9], 3, 8, [8, 9, 10]),
        (2, [0, 0], 1, 2, [0, 1]),
        (4, [4294967295, 0, 4294967295, 5], 1, 4, [0, 5, 4294967295]),
        (6, [4, 4, 4, 4, 4, 4], 0, 6, [3, 4, 5]),
    ]
    bc = _rb_count_ge_checks(f, base_specs, False)
    cc = _rb_count_ge_checks(f, cov_specs, False)
    sc = _rb_count_ge_checks(f, base_specs, True) + _rb_count_ge_checks(f, cov_specs[:3], True)
    T.append({
        "id": "rbv2_count_ge", "family": "ringbuf_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"buf": "ring", "cap": "capacity", "head": "front",
                         "count": "used", "threshold": "cutoff"},
        "signature": "uint32_t {P}" + f +
                     "(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t threshold)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, "
            "uint32_t threshold)` over a circular FIFO. `cap >= 1`, `count <= cap`, and its live elements, oldest "
            "first, are at `buf[head]`, `buf[(head + 1) % cap]`, ... Count and return how many of those `count` "
            "elements are GREATER THAN OR EQUAL TO `threshold`."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(const uint32_t *ring, uint32_t capacity, uint32_t front, "
            "uint32_t used, uint32_t cutoff)`. The ring array holds used <= capacity live elements, oldest first "
            "from index front. Return how many of them are >= cutoff."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t threshold) {\n"
            "    uint32_t n = 0;\n"
            "    for (uint32_t i = 0; i < count; i++)\n"
            "        if (buf[(head + i) % cap] >= threshold) n++;\n"
            "    return n;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint32_t {f}(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, "
            "uint32_t threshold)` over a circular FIFO. `cap >= 1`, `count <= cap`, and its live elements, oldest "
            "first, are at `buf[head]`, `buf[(head + 1) % cap]`, ... Count and return how many of those `count` "
            "elements are STRICTLY GREATER THAN `threshold`."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t $F(const uint32_t *buf, uint32_t cap, uint32_t head, uint32_t count, uint32_t threshold) {\n"
            "    uint32_t n = 0;\n"
            "    for (uint32_t i = 0; i < count; i++)\n"
            "        if (buf[(head + i) % cap] > threshold) n++;\n"
            "    return n;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "threshold equal to payloads, 0 / UINT32_MAX boundaries, wrapped head, all-equal and empty FIFOs",
        "silent_note": "same symbol/signature: count elements >= threshold -> count elements > threshold",
        "residual_anchor": anchor,
    })

    return T


# ==========================================================================
# NEW family: rle_hist_c99 (run-length coding + byte histograms)
# ==========================================================================
def _rle_encode(src, byte_first=False):
    out = []
    i = 0
    n = len(src)
    while i < n:
        j = i
        while j < n and src[j] == src[i] and j - i < 255:
            j += 1
        cnt = j - i
        if byte_first:
            out += [src[i], cnt]
        else:
            out += [cnt, src[i]]
        i = j
    return out


def _rle_decode(pairs, byte_first=False):
    out = []
    for k in range(0, len(pairs), 2):
        if byte_first:
            b, c = pairs[k], pairs[k + 1]
        else:
            c, b = pairs[k], pairs[k + 1]
        out.extend([b] * c)
    return out


def _rle_runs(src):
    runs = []
    i = 0
    while i < len(src):
        j = i
        while j < len(src) and src[j] == src[i]:
            j += 1
        runs.append(j - i)
        i = j
    return runs


def _rle_encode_checks(fn, inputs, byte_first):
    out = []
    k = 0
    for src in inputs:
        enc = _rle_encode(src, byte_first)
        n = len(src)
        if n == 0:
            sdecl = "const uint8_t s[1] = {0};"
        else:
            sdecl = "const uint8_t s[%d] = %s;" % (n, v01.carr(src))
        k += 1
        lines = ["{ %s uint8_t o[%d] = {0}; size_t m = %s(s, %d, o);"
                 % (sdecl, 2 * n + 2, fn, n)]
        lines.append("  if (m != %d) return %d;" % (len(enc), k))
        for i, b in enumerate(enc):
            k += 1
            lines.append("  if (o[%d] != %d) return %d;" % (i, b, k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rle_decode_checks(fn, plains, byte_first):
    """For each plain byte list, build the encoded pairs and decode them back."""
    out = []
    k = 0
    for plain in plains:
        src = _rle_encode(plain, byte_first)
        n = len(src)
        pn = len(plain)
        if n == 0:
            sdecl = "const uint8_t s[1] = {0};"
        else:
            sdecl = "const uint8_t s[%d] = %s;" % (n, v01.carr(src))
        k += 1
        lines = ["{ %s uint8_t o[%d] = {0}; size_t m = %s(s, %d, o);"
                 % (sdecl, pn + 2, fn, n)]
        lines.append("  if (m != %d) return %d;" % (pn, k))
        for i, b in enumerate(plain):
            k += 1
            lines.append("  if (o[%d] != %d) return %d;" % (i, b, k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _rle_run_metric_checks(fn, inputs, mode):
    out = []
    k = 0
    for src in inputs:
        n = len(src)
        runs = _rle_runs(src)
        want = (max(runs) if runs else 0) if mode == "longest" else len(runs)
        if n == 0:
            sdecl = "const uint8_t s[1] = {0};"
        else:
            sdecl = "const uint8_t s[%d] = %s;" % (n, v01.carr(src))
        k += 1
        out.append("{ %s if (%s(s, %d) != %d) return %d; }"
                   % (sdecl, fn, n, want, k))
    return out


def _hist_runs(fn, cases, mode):
    """cases: list of dict {byte: count}; mode 'base'/(ceil half) or 'strict'."""
    out = []
    k = 0
    for d in cases:
        total = sum(d.values())
        if total == 0:
            want = -1
        else:
            acc = 0
            want = None
            thr = (total + 1) // 2 if mode == "base" else total // 2 + 1
            for v in range(256):
                acc += d.get(v, 0)
                if acc >= thr:
                    want = v
                    break
        k += 1
        lines = ["{ uint32_t c[256] = {0};"]
        for v, cnt in d.items():
            lines.append("  c[%d] = %d;" % (v, cnt))
        lines.append("  if (%s(c, %d) != %d) return %d;" % (fn, total, want, k))
        lines.append("}")
        out.append("\n".join(lines))
    return out


def _hist_compare_checks(fn, cases, strict):
    out = []
    k = 0
    for src, thresholds in cases:
        n = len(src)
        sdecl = "const uint8_t s[1] = {0};" if n == 0 else "const uint8_t s[%d] = %s;" % (n, v01.carr(src))
        for t in thresholds:
            k += 1
            want = sum(1 for b in src if (b > t if strict else b >= t))
            out.append("{ %s if (%s(s, %d, %d) != %d) return %d; }"
                       % (sdecl, fn, n, t, want, k))
    return out


def _tpl_rle_hist_v02() -> list:
    """rle_hist_c99: five NEW run-length / histogram C99 templates."""
    T = []
    anchor = {"residual_bucket": "rle_c99", "residual_task_ids": [425]}

    encode_inputs = [
        [5, 5, 5, 9, 9],
        [],
        [7],
        [1, 2, 3, 4],
        [0, 0, 0, 0, 0],
        [255, 255, 7],
        [9, 9, 8, 8, 8, 8, 1, 1, 1],
        [4, 5, 4, 5, 4, 5],
        [200] * 255,
        [6] * 256,
        [3] * 511,
        [1, 2] + [4] * 300 + [5] * 7 + [6] * 255 + [7],
    ]
    encode_cov = encode_inputs + [
        [1] * 510,
        [2] * 512,
        [0] + [255] * 600 + [0],
        list(range(0, 256)) + list(range(255, -1, -1)),
        [42, 42] + [43] * 254 + [42, 42],
    ]

    f = "rle_encode_runs_u8"
    af = "rle_pack_runs_u8"
    bc = _rle_encode_checks(f, encode_inputs, False)
    cc = _rle_encode_checks(f, encode_cov, False)
    sc = _rle_encode_checks(f, encode_inputs, True) + _rle_encode_checks(f, encode_cov[:4], True)
    T.append({
        "id": "rlev2_encode_runs", "family": "rle_hist_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"src": "input", "n": "len", "out": "encoded"},
        "signature": "size_t {P}" + f + "(const uint8_t *src, size_t n, uint8_t *out)",
        "base_prompt": (
            "Write C99 `size_t {f}(const uint8_t *src, size_t n, uint8_t *out)`: run-length-encode "
            "`src[0..n-1]` into `out` as consecutive 2-byte pairs `[count, byte]`. Each pair covers one maximal "
            "run of equal bytes. A run longer than 255 is split greedily into consecutive chunks of at most 255 "
            "(full 255 chunks first, then the remainder). Return the number of bytes written (2 per pair); "
            "return 0 when n == 0. `out` is large enough."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `size_t {af}(const uint8_t *input, size_t len, uint8_t *encoded)`. "
            "Encode the input bytes as 2-byte pairs of the form `[count, byte]`, one per maximal run; split runs "
            "above 255 into greedy chunks of 255 or less. Return the bytes written to encoded (twice the number "
            "of pairs); with len == 0 return 0."
        ).format(af="{P}" + af),
        "ref": (
            "size_t $F(const uint8_t *src, size_t n, uint8_t *out) {\n"
            "    size_t i = 0, o = 0;\n"
            "    while (i < n) {\n"
            "        size_t j = i;\n"
            "        while (j < n && src[j] == src[i] && j - i < 255) j++;\n"
            "        out[o++] = (uint8_t)(j - i);\n"
            "        out[o++] = src[i];\n"
            "        i = j;\n"
            "    }\n"
            "    return o;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `size_t {f}(const uint8_t *src, size_t n, uint8_t *out)`: run-length-encode "
            "`src[0..n-1]` into `out` as consecutive 2-byte pairs `[byte, count]` — the byte value comes FIRST and "
            "its run length SECOND. Each pair covers one maximal run of equal bytes. A run longer than 255 is split "
            "greedily into consecutive chunks of at most 255 (full 255 chunks first, then the remainder). Return "
            "the number of bytes written (2 per pair); return 0 when n == 0."
        ).format(f="{P}" + f),
        "silent_ref": (
            "size_t $F(const uint8_t *src, size_t n, uint8_t *out) {\n"
            "    size_t i = 0, o = 0;\n"
            "    while (i < n) {\n"
            "        size_t j = i;\n"
            "        while (j < n && src[j] == src[i] && j - i < 255) j++;\n"
            "        out[o++] = src[i];\n"
            "        out[o++] = (uint8_t)(j - i);\n"
            "        i = j;\n"
            "    }\n"
            "    return o;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "empty/single, 255/256/510/511/512-byte runs, 600-byte run, descending 0..255 bytes, alternating values",
        "silent_note": "same symbol/signature: pair order [count, byte] -> [byte, count]",
        "residual_anchor": anchor,
    })

    decode_plains = [
        [5, 5, 5, 9, 9], [], [7], [1, 2, 3, 4], [0] * 255, [6] * 256, [3] * 511,
        [1, 2] + [4] * 300 + [5] * 7, [9, 9, 8, 8, 8, 8, 1, 1, 1],
        [4, 5, 4, 5, 4, 5], [200] * 255, list(range(0, 128)),
    ]
    decode_cov = decode_plains + [
        [2] * 512, [0] * 600 + [1] * 5, list(range(255, -1, -1)),
        [42] * 300 + [43] * 255 + [44],
    ]
    f = "rle_decode_runs_u8"
    af = "rle_unpack_runs_u8"
    bc = _rle_decode_checks(f, decode_plains, False)
    cc = _rle_decode_checks(f, decode_cov, False)
    sc = _rle_decode_checks(f, decode_plains, True) + _rle_decode_checks(f, decode_cov[:3], True)
    T.append({
        "id": "rlev2_decode_runs", "family": "rle_hist_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"src": "packed", "src_len": "packed_len", "out": "plain"},
        "signature": "size_t {P}" + f + "(const uint8_t *src, size_t src_len, uint8_t *out)",
        "base_prompt": (
            "Write C99 `size_t {f}(const uint8_t *src, size_t src_len, uint8_t *out)`: run-length-decode "
            "`src[0..src_len-1]`, which is an even-length sequence of valid 2-byte pairs `[count, byte]` "
            "(`count >= 1`), into `out`. For each pair write `count` copies of `byte` to `out`. Return the total "
            "number of bytes written. Return 0 when src_len == 0. `out` is large enough."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `size_t {af}(const uint8_t *packed, size_t packed_len, uint8_t *plain)`. "
            "packed is an even-length buffer of valid `[count, byte]` pairs with count >= 1. Expand it: each pair "
            "produces count copies of byte in plain. Return the number of decoded bytes (0 for packed_len == 0)."
        ).format(af="{P}" + af),
        "ref": (
            "size_t $F(const uint8_t *src, size_t src_len, uint8_t *out) {\n"
            "    size_t o = 0;\n"
            "    for (size_t k = 0; k + 1 < src_len; k += 2) {\n"
            "        uint8_t cnt = src[k], val = src[k + 1];\n"
            "        for (uint32_t r = 0; r < (uint32_t)cnt; r++) out[o++] = val;\n"
            "    }\n"
            "    return o;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `size_t {f}(const uint8_t *src, size_t src_len, uint8_t *out)`: run-length-decode "
            "`src[0..src_len-1]`, which is an even-length sequence of valid 2-byte pairs `[byte, count]` — the byte "
            "value comes FIRST and the count SECOND (`count >= 1`) — into `out`. For each pair write `count` "
            "copies of `byte` to `out`. Return the total number of bytes written. Return 0 when src_len == 0."
        ).format(f="{P}" + f),
        "silent_ref": (
            "size_t $F(const uint8_t *src, size_t src_len, uint8_t *out) {\n"
            "    size_t o = 0;\n"
            "    for (size_t k = 0; k + 1 < src_len; k += 2) {\n"
            "        uint8_t val = src[k], cnt = src[k + 1];\n"
            "        for (uint32_t r = 0; r < (uint32_t)cnt; r++) out[o++] = val;\n"
            "    }\n"
            "    return o;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "empty stream, 255/256/511/512-byte expansions, descending bytes, long mixed runs",
        "silent_note": "same symbol/signature: input pair order [count, byte] -> [byte, count]",
        "residual_anchor": anchor,
    })

    metric_inputs = [
        [1, 1, 2, 3, 3, 3], [], [7], [4, 4, 4, 4], [1, 2, 3, 4], [9, 9, 8, 8, 7, 7],
        [5, 5, 5, 5, 5, 5, 5, 5], [0, 0, 1, 1, 2, 2, 3, 3], [255, 0, 255, 0],
        [1] * 255, [2] * 256, [3] * 511,
    ]
    metric_cov = metric_inputs + [
        [4] * 512 + [5] * 3, list(range(0, 256)), list(range(255, -1, -1)),
        [7, 7] + [8] * 254 + [7, 7], [1, 2] * 128,
    ]
    f = "rle_longest_run_u8"
    af = "rle_max_span_u8"
    bc = _rle_run_metric_checks(f, metric_inputs, "longest")
    cc = _rle_run_metric_checks(f, metric_cov, "longest")
    sc = _rle_run_metric_checks(f, metric_inputs, "count") + _rle_run_metric_checks(f, metric_cov[:4], "count")
    T.append({
        "id": "rlev2_longest_run", "family": "rle_hist_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"src": "data", "n": "len"},
        "signature": "uint32_t {P}" + f + "(const uint8_t *src, size_t n)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(const uint8_t *src, size_t n)`: return the length of the LONGEST maximal run "
            "of equal bytes in `src[0..n-1]`. Return 0 when n == 0."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(const uint8_t *data, size_t len)` returning the length of "
            "the longest contiguous block of equal bytes in data[0..len-1], or 0 when len == 0."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t $F(const uint8_t *src, size_t n) {\n"
            "    uint32_t best = 0, cur = 0;\n"
            "    for (size_t i = 0; i < n; i++) {\n"
            "        if (i > 0 && src[i] == src[i - 1]) cur++; else cur = 1;\n"
            "        if (cur > best) best = cur;\n"
            "    }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint32_t {f}(const uint8_t *src, size_t n)`: return the NUMBER OF MAXIMAL RUNS of equal "
            "bytes in `src[0..n-1]` (every byte belongs to exactly one maximal run). Return 0 when n == 0."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t $F(const uint8_t *src, size_t n) {\n"
            "    uint32_t runs = 0;\n"
            "    for (size_t i = 0; i < n; i++)\n"
            "        if (i == 0 || src[i] != src[i - 1]) runs++;\n"
            "    return runs;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "empty/single, 255/256/511/512-byte runs, alternating bytes, descending 0..255",
        "silent_note": "same symbol/signature: longest run length -> total number of maximal runs",
        "residual_anchor": anchor,
    })

    median_cases = [
        {10: 2, 50: 2}, {10: 2, 50: 3}, {10: 2, 50: 3, 200: 1},
        {}, {0: 1}, {255: 1}, {7: 4, 9: 4}, {1: 1, 2: 1, 3: 1, 4: 1, 5: 1},
        {0: 3, 1: 1, 2: 1}, {254: 2, 255: 2}, {3: 5, 200: 6}, {0: 1, 255: 255},
        {100: 9, 101: 2}, {4: 1, 5: 1, 6: 1}, {20: 2, 21: 1, 22: 1},
    ]
    median_cov = median_cases + [
        {0: 8}, {0: 255, 255: 1}, {0: 1, 255: 255}, {128: 100, 129: 100, 130: 1},
        {v: 1 for v in range(256)}, {5: 1, 250: 255}, {1: 510, 2: 2},
    ]
    f = "hist_lower_median_u8"
    af = "hist_median_byte_u8"
    bc = _hist_runs(f, median_cases, "base")
    cc = _hist_runs(f, median_cov, "base")
    sc = _hist_runs(f, median_cases, "strict") + _hist_runs(f, median_cov[:4], "strict")
    T.append({
        "id": "rlev2_lower_median", "family": "rle_hist_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"counts": "freq", "total": "n"},
        "signature": "int {P}" + f + "(const uint32_t counts[256], uint32_t total)",
        "base_prompt": (
            "Write C99 `int {f}(const uint32_t counts[256], uint32_t total)`: `counts[v]` is how many times byte "
            "value `v` occurs and `total` equals the sum of counts. Return the smallest byte value `v` in 0..255 "
            "for which the cumulative count `counts[0] + ... + counts[v]` is at least `(total + 1) / 2` (integer "
            "division, i.e. the ceiling of half the total). Return -1 when `total == 0`."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `int {af}(const uint32_t freq[256], uint32_t n)` where freq[v] counts "
            "occurrences of byte v and n is their sum. Find the smallest v in 0..255 whose inclusive prefix sum "
            "of freq reaches ceil(n/2), computed as (n + 1) / 2 with integer division. For n == 0 return -1."
        ).format(af="{P}" + af),
        "ref": (
            "int $F(const uint32_t counts[256], uint32_t total) {\n"
            "    if (total == 0) return -1;\n"
            "    uint32_t need = (total + 1u) / 2u, acc = 0;\n"
            "    for (int v = 0; v < 256; v++) {\n"
            "        acc += counts[v];\n"
            "        if (acc >= need) return v;\n"
            "    }\n"
            "    return 255;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `int {f}(const uint32_t counts[256], uint32_t total)`: `counts[v]` is how many times byte "
            "value `v` occurs and `total` equals the sum of counts. Return the smallest byte value `v` in 0..255 "
            "for which the cumulative count `counts[0] + ... + counts[v]` is STRICTLY GREATER THAN HALF of "
            "`total` (cumulative > total/2 using integer division; equivalently cumulative >= total/2 + 1). "
            "Return -1 when `total == 0`."
        ).format(f="{P}" + f),
        "silent_ref": (
            "int $F(const uint32_t counts[256], uint32_t total) {\n"
            "    if (total == 0) return -1;\n"
            "    uint32_t need = total / 2u + 1u, acc = 0;\n"
            "    for (int v = 0; v < 256; v++) {\n"
            "        acc += counts[v];\n"
            "        if (acc >= need) return v;\n"
            "    }\n"
            "    return 255;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "empty total, exact-half ties for even totals, odd totals, all values 0..255, counts at 0 and 255",
        "silent_note": "same symbol/signature: cumulative >= (total+1)/2 -> cumulative > total/2 (strict majority)",
        "residual_anchor": anchor,
    })

    compare_cases = [
        ([10, 20, 30, 40], [0, 10, 20, 25, 40, 41]),
        ([1, 2, 3, 4, 5], [0, 1, 2, 5, 6]),
        ([], [0, 1]),
        ([7], [0, 7, 8]),
        ([0, 255, 7], [0, 7, 255]),
        ([5, 5, 5], [5]),
        ([4, 4, 4, 4, 4, 4], [3, 4, 5]),
        ([9, 9, 8, 8, 8, 8, 1], [8, 9]),
    ]
    compare_cov = compare_cases + [
        (list(range(256)), [0, 64, 127, 128, 254, 255]),
        ([200] * 256, [199, 200, 201]),
        ([0] * 128 + [255] * 128, [0, 254, 255]),
        ([42] * 255, [42]),
        ([1, 2, 3, 2, 1, 0], [0, 1, 2, 3]),
    ]
    f = "hist_count_ge_u8"
    af = "hist_tail_count_u8"
    bc = _hist_compare_checks(f, compare_cases, False)
    cc = _hist_compare_checks(f, compare_cov, False)
    sc = _hist_compare_checks(f, compare_cases, True) + _hist_compare_checks(f, compare_cov[:4], True)
    T.append({
        "id": "rlev2_count_ge", "family": "rle_hist_c99", "kind": "c99",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"src": "data", "n": "len", "threshold": "cutoff"},
        "signature": "uint32_t {P}" + f +
                     "(const uint8_t *src, size_t n, uint8_t threshold)",
        "base_prompt": (
            "Write C99 `uint32_t {f}(const uint8_t *src, size_t n, uint8_t threshold)`: count and return how "
            "many bytes of `src[0..n-1]` are GREATER THAN OR EQUAL TO `threshold`."
        ).format(f="{P}" + f),
        "alt_prompt": (
            "Implement the C99 function `uint32_t {af}(const uint8_t *data, size_t len, uint8_t cutoff)` that "
            "returns the number of bytes in data[0..len-1] which are >= cutoff."
        ).format(af="{P}" + af),
        "ref": (
            "uint32_t $F(const uint8_t *src, size_t n, uint8_t threshold) {\n"
            "    uint32_t c = 0;\n"
            "    for (size_t i = 0; i < n; i++) if (src[i] >= threshold) c++;\n"
            "    return c;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": bc,
        "cov_checks": cc,
        "silent_prompt": (
            "Write C99 `uint32_t {f}(const uint8_t *src, size_t n, uint8_t threshold)`: count and return how "
            "many bytes of `src[0..n-1]` are STRICTLY GREATER THAN `threshold`."
        ).format(f="{P}" + f),
        "silent_ref": (
            "uint32_t $F(const uint8_t *src, size_t n, uint8_t threshold) {\n"
            "    uint32_t c = 0;\n"
            "    for (size_t i = 0; i < n; i++) if (src[i] > threshold) c++;\n"
            "    return c;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": sc,
        "coverage_note": "threshold equal to payloads, 0/255 boundaries, all-0..255 sweep, empty input, tall equal-count arrays",
        "silent_note": "same symbol/signature: count bytes >= threshold -> count bytes > threshold",
        "residual_anchor": anchor,
    })

    return T



# ==========================================================================
# NEW v0.2 SQL templates (fresh schemas/data/queries; no v0.1 prompt reuse)
# ==========================================================================
SQL1_SCHEMA = (
    "CREATE TABLE teams (id INTEGER PRIMARY KEY, tag TEXT NOT NULL, region TEXT, seed INTEGER);\n"
    "INSERT INTO teams VALUES (1,'ARCTIC','N',3),(2,'BOREAL','S',1),(3,'CIRRUS','E',2),(4,'DUNE','W',1);\n"
    "CREATE TABLE members (id INTEGER PRIMARY KEY, badge TEXT NOT NULL, team_id INTEGER, points INTEGER, "
    "joined INTEGER, alive INTEGER);\n"
    "INSERT INTO members VALUES\n"
    " (1,'m1',1,11,2018,1),\n"
    " (2,'m2',1,22,2019,1),\n"
    " (3,'m3',1,33,2020,0),\n"
    " (4,'n1',2,44,2019,1),\n"
    " (5,'n2',2,55,2020,1),\n"
    " (6,'p1',3,66,2021,1),\n"
    " (7,'q1',NULL,77,2020,1),\n"
    " (8,'r1',4,88,2021,1),\n"
    " (9,'r2',4,99,2022,1);\n"
)
SQL1_COV = SQL1_SCHEMA + (
    "INSERT INTO teams VALUES (5,'ECHO','E',4),(6,'FJORD','N',2);\n"
    "INSERT INTO members VALUES (10,'n3',2,12,2021,1),(11,'s1',5,13,2022,1),(12,'s2',5,14,2021,1),"
    "(13,'s3',5,15,2020,1),(14,'t1',6,16,2022,1),(15,'t2',6,17,2021,1);\n"
)
SQL1_RENAME = {
    "teams": "squads", "members": "rosters", "tag": "label", "region": "zone",
    "seed": "rank", "badge": "token", "team_id": "squad_id", "points": "score",
    "joined": "entered", "alive": "active",
}
SQL1_Q = ("SELECT t.tag, COUNT(*) FROM teams t JOIN members m ON m.team_id = t.id "
          "GROUP BY t.id, t.tag HAVING COUNT(*) >= 2 ORDER BY t.tag ASC;")
SQL1_QS = ("SELECT t.tag, COUNT(*) FROM teams t JOIN members m ON m.team_id = t.id "
           "GROUP BY t.id, t.tag HAVING COUNT(*) > 2 ORDER BY t.tag ASC;")

SQL2_SCHEMA = (
    "CREATE TABLE labs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, campus TEXT, floor INTEGER);\n"
    "INSERT INTO labs VALUES (1,'ALPHA','North',2),(2,'BETA','South',1),(3,'GAMMA','East',3),(4,'DELTA','West',1);\n"
    "CREATE TABLE runs (id INTEGER PRIMARY KEY, code TEXT NOT NULL, lab_id INTEGER, secs INTEGER, "
    "units INTEGER, good INTEGER);\n"
    "INSERT INTO runs VALUES\n"
    " (1,'r1',1,30,4,1),\n"
    " (2,'r2',1,45,7,1),\n"
    " (3,'r3',2,20,5,0),\n"
    " (4,'r4',2,10,3,1),\n"
    " (5,'r5',3,60,2,1),\n"
    " (6,'r6',NULL,5,9,1),\n"
    " (7,'r7',NULL,15,1,0);\n"
)
SQL2_COV = SQL2_SCHEMA + (
    "INSERT INTO labs VALUES (5,'EPSILON','North',2),(6,'ZETA','South',4);\n"
    "INSERT INTO runs VALUES (8,'r8',2,25,6,1),(9,'r9',5,35,10,1),(10,'r10',5,40,20,1),"
    "(11,'r11',6,5,1,1),(12,'r12',1,15,8,1);\n"
)
SQL2_RENAME = {
    "labs": "sites", "runs": "trials", "name": "title", "campus": "zone",
    "floor": "level", "code": "ref", "lab_id": "site_id", "secs": "duration",
    "units": "copies", "good": "okay",
}
SQL2_Q = ("SELECT l.name, COALESCE(SUM(r.units), 0) FROM labs l LEFT JOIN runs r ON r.lab_id = l.id "
          "GROUP BY l.id, l.name ORDER BY l.name ASC;")
SQL2_QS = ("SELECT l.name, SUM(r.units) FROM labs l JOIN runs r ON r.lab_id = l.id "
           "GROUP BY l.id, l.name ORDER BY l.name ASC;")


def _sql_expected(schema: str, query: str):
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(schema)
        rows = con.execute(query).fetchall()
    finally:
        con.close()
    return [list(r) for r in rows]


def _tpl_sql_v02() -> list:
    T = []
    anchor = {"residual_bucket": "sql", "residual_task_ids": [47]}

    T.append({
        "id": "v02_sql_team_having", "family": "sql", "kind": "sqlite",
        "schema": SQL1_SCHEMA, "cov_schema": SQL1_COV, "rename": SQL1_RENAME,
        "base_query": SQL1_Q, "silent_query": SQL1_QS,
        "base_expected": _sql_expected(SQL1_SCHEMA, SQL1_Q),
        "cov_expected": _sql_expected(SQL1_COV, SQL1_Q),
        "silent_expected": _sql_expected(SQL1_SCHEMA, SQL1_QS),
        "base_prompt": (
            "Write one SQLite SELECT query. Tables: teams(id INTEGER, tag TEXT, region TEXT, seed INTEGER) "
            "and members(id INTEGER, badge TEXT, team_id INTEGER, points INTEGER, joined INTEGER, "
            "alive INTEGER). members.team_id is the team id and may be NULL. Return two columns: the team "
            "tag and the number of member rows for that team. Include only teams with at least 2 member "
            "rows. Order the result by tag ascending."
        ),
        "alt_prompt": (
            "Using SQLite, query the tables squads(id INTEGER, label TEXT, zone TEXT, rank INTEGER) and "
            "rosters(id INTEGER, token TEXT, squad_id INTEGER, score INTEGER, entered INTEGER, active "
            "INTEGER), where rosters.squad_id references squads.id and may be NULL. For each squad with at "
            "least two matching roster rows, output its label and the number of those rows. Sort the "
            "result by label ascending."
        ),
        "silent_prompt": (
            "Write one SQLite SELECT query. Tables: teams(id INTEGER, tag TEXT, region TEXT, seed INTEGER) "
            "and members(id INTEGER, badge TEXT, team_id INTEGER, points INTEGER, joined INTEGER, "
            "alive INTEGER). members.team_id is the team id and may be NULL. Return two columns: the team "
            "tag and the number of member rows for that team. Include only teams with strictly more than "
            "2 member rows. Order the result by tag ascending."
        ),
        "coverage_note": "coverage adds teams ECHO and FJORD plus six member rows (new 3-, 2- and 1-member teams)",
        "silent_note": "same schema: HAVING COUNT(*) >= 2 silently becomes HAVING COUNT(*) > 2",
        "residual_anchor": anchor,
    })

    T.append({
        "id": "v02_sql_lab_units", "family": "sql", "kind": "sqlite",
        "schema": SQL2_SCHEMA, "cov_schema": SQL2_COV, "rename": SQL2_RENAME,
        "base_query": SQL2_Q, "silent_query": SQL2_QS,
        "base_expected": _sql_expected(SQL2_SCHEMA, SQL2_Q),
        "cov_expected": _sql_expected(SQL2_COV, SQL2_Q),
        "silent_expected": _sql_expected(SQL2_SCHEMA, SQL2_QS),
        "base_prompt": (
            "Write one SQLite SELECT query. Tables: labs(id INTEGER, name TEXT, campus TEXT, floor INTEGER) "
            "and runs(id INTEGER, code TEXT, lab_id INTEGER, secs INTEGER, units INTEGER, good INTEGER). "
            "For every lab, return its name and the total number of units (SUM of units) across its runs, "
            "using 0 when a lab has no runs. Order the result by name ascending. runs.lab_id is the lab id "
            "and may be NULL."
        ),
        "alt_prompt": (
            "Using SQLite, query tables sites(id INTEGER, title TEXT, zone TEXT, level INTEGER) and "
            "trials(id INTEGER, ref TEXT, site_id INTEGER, duration INTEGER, copies INTEGER, okay INTEGER). "
            "Include every site: return its title and the sum of copies across its matching trial rows, "
            "reporting 0 when there are none. Sort by title ascending. trials.site_id may be NULL."
        ),
        "silent_prompt": (
            "Write one SQLite SELECT query. Tables: labs(id INTEGER, name TEXT, campus TEXT, floor INTEGER) "
            "and runs(id INTEGER, code TEXT, lab_id INTEGER, secs INTEGER, units INTEGER, good INTEGER). "
            "Return one row for each lab that has at least one run: its name and the total number of units "
            "(SUM of units) across its runs. Order the result by name ascending. runs.lab_id is the lab id "
            "and may be NULL."
        ),
        "coverage_note": "coverage adds labs EPSILON and ZETA and five run rows (including ALPHA's fourth run)",
        "silent_note": "same schema: every lab (0 when empty) -> only labs that have at least one run (drops DELTA)",
        "residual_anchor": anchor,
    })
    return T


V02_NEW_TEMPLATE_IDS = set(ORACLE_MODEL_BY_TEMPLATE) | {"v02_sql_team_having", "v02_sql_lab_units"}


def template_library_v02() -> list:
    """v0.1 non-SQL templates (re-salted) + 10 NEW ringbuf/rle_hist + 2 NEW SQL = 34."""
    old = [t for t in v01.template_library() if t["family"] != "sql"]
    new = _tpl_ringbuf_v02() + _tpl_rle_hist_v02() + _tpl_sql_v02()
    return old + new


# ==========================================================================
# Manifest construction (same field structure as v0.1)
# ==========================================================================
def _coverage_summary_v02(issues) -> dict:
    from collections import Counter
    rc = Counter(RESIDUAL13.values())
    covered_buckets = sorted({V02_FAMILY_TO_RESIDUAL_BUCKET[i["family"]] for i in issues
                              if i["family"] in V02_FAMILY_TO_RESIDUAL_BUCKET})
    anchors_covered = sorted(t for t, b in RESIDUAL13.items() if b in covered_buckets)
    union_buckets = sorted(set(covered_buckets) | set(v01.V0_COVERED_RESIDUAL_BUCKETS))
    union_anchors = sorted(t for t, b in RESIDUAL13.items() if b in union_buckets)
    return {
        "reference": "448-suite residual13 task ids from .soma/tier1/roster_v2.json; skill bucket "
                     "mapping from the wave351 eval_items layout; no outcomes were read",
        "residual13_ids": sorted(RESIDUAL13),
        "residual13_by_skill": {k: int(v) for k, v in sorted(rc.items())},
        "v02_families": sorted({i["family"] for i in issues}),
        "v02_buckets_covered": covered_buckets,
        "v02_anchors_covered": anchors_covered,
        "v02_anchor_coverage": "%d/13 residual13 task domains, %d/9 residual skill buckets"
                               % (len(anchors_covered), len(covered_buckets)),
        "v02_buckets_missing": sorted(set(rc) - set(covered_buckets)),
        "v0_residual_buckets_covered": sorted(v01.V0_COVERED_RESIDUAL_BUCKETS),
        "union_v0_v02_buckets_covered": union_buckets,
        "union_anchors_covered": union_anchors,
        "union_anchor_coverage": "%d/13 residual13 task domains, %d/9 residual skill buckets"
                                 % (len(union_anchors), len(union_buckets)),
        "anchors_missing_after_union": sorted(set(RESIDUAL13) - set(union_anchors)),
        "moonshot_target_tasks": "120-200 fresh, residual-stratified tasks",
        "v02_total_tasks": 136,
        "shortfall_to_120_floor": 0,
        "not_covered_by_v02": [
            "bit_c99 anchors 175,176 are covered by v0 but not re-minted in v0.2 (v02 covers 8/9 buckets alone)",
            "no random sample of solved (non-residual) skill families",
            "no dev/sealed two-pocket split: all 136 tasks are one sealed_v02 batch",
            "independent Python-oracle batteries exist for the two NEW families only "
            "(ringbuf_c99, rle_hist_c99); the six re-minted v0.1 families rest on their "
            "embedded v0.1 literal checks plus sanitizer/compiler validation",
            "single compiler/platform: Apple clang on macOS arm64; rustc 1.96; python sqlite3",
        ],
    }


def build_manifest(seed_hex: str) -> dict:
    lib = template_library_v02()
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
        salt = salt_by_idx[k]
        p = SALT_PREFIX % salt
        tpl = v01._instantiate_placeholders(tpl0, p)
        issue_id = ISSUE_PREFIX + "%02d" % (pos + 1)
        fam = tpl["family"]
        sys_id = FAMILY_SYSTEM[fam]
        kind = tpl["kind"]
        if kind == "c99":
            rungs = v01._emit_c99(tpl, p, issue_id, fam, sys_id)
        elif kind == "sqlite":
            rungs = v01._emit_sql(tpl, p, issue_id, fam, sys_id)
        elif kind == "rust":
            rungs = v01._emit_rust(tpl, p, issue_id, fam, sys_id)
        else:
            raise ValueError("unknown template kind " + repr(kind))
        is_new = fam in NEW_FAMILIES
        is_new_template = tpl["id"] in V02_NEW_TEMPLATE_IDS
        if is_new:
            label = "independent_python_oracle_v02"
        elif is_new_template:
            label = "sqlite3_executed_literals_v02"
        else:
            label = "v01_template_literal_checks_only"
        for t in rungs:
            t["oracle_label"] = label
            t["oracle_model"] = ORACLE_MODEL_BY_TEMPLATE.get(tpl["id"])
        tasks.extend(rungs)
        issues.append({
            "issue_id": issue_id,
            "family": fam,
            "template_id": tpl["id"],
            "kind": kind,
            "provenance": {
                "origin": ("fresh v0.2 template instance (NEW hand-authored ringbuf/rle_hist template)"
                           if is_new else
                           "fresh v0.2 template instance (NEW schemas/data/queries for the SQL family)"
                           if is_new_template else
                           "fresh v0.2 instance of a v0.1 template, re-salted with a new seed and scv2_ prefix; "
                           "not an exact prompt reuse"),
                "generator": "experiment_succession_v02_mint.py::template_library_v02",
                "mint_version": MINT_VERSION,
                "salt": salt,
                "residual_anchor": tpl.get("residual_anchor"),
                "oracle_label": label,
            },
            "rungs": {r: issue_id + "/" + r for r in RUNG_ORDER},
            "exposure_ledger": [],
            "pocket": POCKET,
        })

    tasks.sort(key=lambda x: (x["issue_id"], RUNG_ORDER.index(x["rung"])))
    for t in tasks:
        t["prompt_sha256"] = sha256_hex(t["prompt"])
    rung_counts = {r: sum(1 for t in tasks if t["rung"] == r) for r in RUNG_ORDER}
    family_task_counts = {f: sum(1 for t in tasks if t["family"] == f) for f in FAMILY_ORDER}
    family_issue_counts = {f: sum(1 for i in issues if i["family"] == f) for f in FAMILY_ORDER}
    n_stale = sum(1 for t in tasks if t["rung"] == "silent_change"
                  and t.get("mutation", {}).get("stale_classifiable"))
    n_issues = len(issues)

    manifest = {
        "schema": SCHEMA_MANIFEST,  # same field structure as v0.1, repinnable evaluator
        "spec_version": SPEC_VERSION,
        "mint_version": MINT_VERSION,
        "created_at_utc": now_utc(),
        "seed_commitment": {"seed_sha256": seed_hash(seed_hex), "scheme": SEED_SCHEME},
        "n_issues": n_issues,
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
            "pocket": POCKET,
            "exposure_ledger_starts_empty": True,
            "one_policy_one_pass_all_rungs": True,
            "v0_conventions": "task_id = <issue>/<rung>; rungs base,invariant,coverage,silent_change; "
                              "manifest evaluation.status=UNRUN and model_runs=0; seed committed by SHA-256 before mint",
        },
        "scoring": {
            "n_issues_denominator": n_issues,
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
            "reporting": ("report each quantity with numerator/denominator and 95% Wilson interval (n="
                          + str(n_issues) + "); report paired discordant cells and exact McNemar/binomial p for "
                          "gap quantities; per-family counts are descriptive only; never blend the four quantities "
                          "into one score and do not pool with the 448 score"),
        },
        "coverage_vs_448_residual_regions": _coverage_summary_v02(issues),
        "oracle_provenance": {
            "independent_python_oracle_v02": {
                "families": list(NEW_FAMILIES),
                "templates": sorted(ORACLE_MODEL_BY_TEMPLATE),
                "implementation": "experiment_succession_v02_mint.py: Python ringbuf / rle_hist simulation "
                                  "functions used to generate both the embedded literals and a separate "
                                  "deterministic random+boundary battery (results in succession_v02_validation.json "
                                  "under oracle_battery.per_task)",
                "note": "Oracle and C reference were written by the same author, so agreement is necessary, "
                        "not sufficient. The oracle is a separate Python model, not the C reference text.",
            },
            "sqlite3_executed_literals_v02": {
                "families": ["sql"],
                "note": "NEW v0.2 SQL schemas/data/queries. Expected row lists were produced by executing the "
                        "reference query on the schema with Python sqlite3 at mint time; the harness executes "
                        "the candidate query on an in-memory sqlite3 database.",
            },
            "v01_template_literal_checks_only": {
                "families": ["math_int_c99", "matrix_c99", "graph_bfs_c99", "color_pixel_c99", "bug_rust"],
                "note": "Re-minted from the v0.1 templates with a new seed/salt. Their embedded expected "
                        "literals come from the v0.1 authoring pass; v0.2 adds compiler, stub, contrast, "
                        "verify_c99_fenced and ASan/UBSan checks, but no independent Python oracle battery.",
            },
        },
    }
    return manifest


# ==========================================================================
# Independent Python oracle battery (v0.2 NEW families only)
# ==========================================================================
# These random/boundary cases are generated separately from the literals embedded
# in the task harnesses.  The expected values come from the Python simulators
# above, never from running the C reference.  Fixed, non-secret validation seed.
BATTERY_SEED_LABEL = "soma-succession-v02-oracle-battery-v1:"
BATTERY_CASES = 24


def _batt_rng(template_id: str, silent: bool):
    h = hashlib.sha256((BATTERY_SEED_LABEL + template_id + (":silent" if silent else ":base")).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _battery_checks(template_id: str, fn: str, silent: bool):
    """Return (checks, semantics_note). Checks are C statements assuming prototypes exist."""
    rng = _batt_rng(template_id, silent)
    vals = [0, 1, 2, 3, 5, 7, 9, 10, 42, 255, 1000, 65535, 4294967295]

    if template_id == "rbv2_push_evict":
        specs = []
        for _ in range(BATTERY_CASES):
            cap = rng.randint(1, 8)
            head = rng.randrange(cap)
            count = rng.randint(0, cap)
            buf = [rng.choice(vals) for _ in range(cap)]
            pushes = [rng.choice(vals) for _ in range(rng.randint(1, 7))]
            specs.append((cap, buf, head, count, pushes))
        return _rb_push_checks(fn, specs, silent), "ringbuf.push_evict"

    if template_id == "rbv2_at":
        specs = []
        for _ in range(BATTERY_CASES):
            cap = rng.randint(1, 8)
            head = rng.randrange(cap)
            count = rng.randint(0, cap)
            buf = [rng.choice(vals) for _ in range(cap)]
            specs.append((cap, buf, head, count))
        return _rb_at_checks(fn, specs, silent), "ringbuf.at"

    if template_id == "rbv2_oldest_k_sum":
        specs = []
        for _ in range(BATTERY_CASES):
            cap = rng.randint(1, 8)
            head = rng.randrange(cap)
            count = rng.randint(0, cap)
            buf = [rng.choice(vals) for _ in range(cap)]
            ks = [rng.randint(0, count + 2) for _ in range(3)]
            specs.append((cap, buf, head, count, ks))
        return _rb_sum_checks(fn, specs, silent), "ringbuf.oldest_k_sum"

    if template_id == "rbv2_rotate":
        specs = []
        for _ in range(BATTERY_CASES):
            count = rng.randint(0, 8)
            cap = rng.randint(max(1, count), 8)
            head = rng.randrange(cap)
            order = [rng.choice(vals) for _ in range(count)]
            specs.append((cap, order, head, count))
        return _rb_rotate_checks(fn, specs, "right" if silent else "left"), "ringbuf.rotate"

    if template_id == "rbv2_count_ge":
        specs = []
        for _ in range(BATTERY_CASES):
            cap = rng.randint(1, 8)
            head = rng.randrange(cap)
            count = rng.randint(0, cap)
            buf = [rng.choice(vals) for _ in range(cap)]
            thresholds = [rng.choice(vals) for _ in range(3)]
            specs.append((cap, buf, head, count, thresholds))
        return _rb_count_ge_checks(fn, specs, silent), "ringbuf.count_ge"

    if template_id in ("rlev2_encode_runs", "rlev2_decode_runs", "rlev2_longest_run"):
        run_lens = [1, 1, 2, 3, 4, 17, 254, 255, 256, 257, 300, 510, 511]
        inputs = []
        for _ in range(BATTERY_CASES):
            src = []
            for _r in range(rng.randint(0, 9)):
                b = rng.randrange(256)
                ln = rng.choice(run_lens)
                src.extend([b] * ln)
            inputs.append(src)
        inputs.append(list(range(256)))
        inputs.append([9] * 512)
        inputs.append([])
        if template_id == "rlev2_encode_runs":
            return _rle_encode_checks(fn, inputs, byte_first=silent), "rle.encode_runs"
        if template_id == "rlev2_decode_runs":
            return _rle_decode_checks(fn, inputs, byte_first=silent), "rle.decode_runs"
        return _rle_run_metric_checks(fn, inputs, "count" if silent else "longest"), "rle.longest_run"

    if template_id == "rlev2_lower_median":
        cases = []
        for _ in range(BATTERY_CASES):
            d = {}
            for _b in range(rng.randint(0, 8)):
                v = rng.choice([0, 1, 2, 7, 10, 50, 127, 128, 200, 254, 255, rng.randrange(256)])
                d[v] = d.get(v, 0) + rng.choice([1, 1, 2, 3, 4, 7, 8, 9, 100, 255])
            cases.append(d)
        cases += [{}, {0: 1}, {255: 1}, {7: 2, 50: 2}, {7: 2, 50: 3}, {0: 255, 255: 255}]
        return _hist_runs(fn, cases, "strict" if silent else "base"), "rle.hist_lower_median"

    if template_id == "rlev2_count_ge":
        cases = []
        for _ in range(BATTERY_CASES):
            n = rng.randint(0, 40)
            src = [rng.choice([0, 1, 5, 7, 128, 200, 254, 255, rng.randrange(256)]) for _ in range(n)]
            thresholds = [rng.choice([0, 1, 5, 7, 128, 200, 254, 255]) for _ in range(3)]
            cases.append((src, thresholds))
        cases.append(([], [0, 255]))
        cases.append((list(range(256)), [0, 64, 127, 128, 254, 255]))
        return _hist_compare_checks(fn, cases, strict=silent), "rle.hist_count_ge"

    raise ValueError("no oracle battery for template " + repr(template_id))


def battery_for_task(task: dict):
    """Return checks for one task, or None when the family has no v0.2 oracle."""
    if task["family"] not in NEW_FAMILIES or task["verifier"]["kind"] != "c99_fenced_harness":
        return None
    silent = task["rung"] == "silent_change"
    checks, _model = _battery_checks(task["template_id"], task["entry_function"], silent)
    proto = task["signature"] + ";\n"
    harness = proto + "int main(void) {\n" + "\n".join(checks) + "\n    return 0;\n}\n"
    return harness, len(checks)


# ==========================================================================
# Validation
# ==========================================================================
def _run_c_san(candidate_src: str, harness_src: str, cc: str, timeout: int = 60):
    """Per-task extra test: compile+run reference under ASan/UBSan (-O1)."""
    src = v01.BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_succ02_san_") as td:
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
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0"
        env["UBSAN_OPTIONS"] = "halt_on_error=1"
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20, env=env)
        except subprocess.TimeoutExpired:
            return False, "sanitizer_timeout"
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or "").strip().splitlines()
        return False, f"sanitizer_exit({r.returncode})" + (": " + err[0][:200] if err else "")


def _prompt_novelty_v02(manifest: dict) -> dict:
    """Exact-duplicate + token-Jaccard scan vs prior wave literals and v0/v0.1 prompts."""
    import ast as _ast
    texts = set()
    nfiles = 0
    for path in sorted(HERE.glob("experiment_*.py")):
        if path.name in ("experiment_succession_v01_mint.py", "experiment_succession_v02_mint.py"):
            continue  # prior generator' own templates / our own are not a prompt corpus
        try:
            tree = _ast.parse(path.read_bytes())
        except Exception:
            continue
        nfiles += 1
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Constant) and isinstance(node.value, str) and len(node.value) >= 25:
                texts.add(node.value.strip())
    for fn in ("succession_v0_tasks.json", "succession_v01_tasks.json"):
        p = HERE / fn
        if p.exists():
            try:
                for t in json.loads(p.read_text()).get("tasks", []):
                    texts.add(t.get("prompt", "").strip())
            except Exception:
                pass
    texts.discard("")
    tok = lambda s: set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s.lower()))
    tset = [(t, tok(t)) for t in texts]
    exact = 0
    best = 0.0
    best_id = ""
    n_high = 0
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
            if j >= 0.90:
                n_high += 1
                break
    return {
        "corpus_files_scanned": nfiles,
        "distinct_string_literals_scanned": len(texts),
        "includes_v01_manifest_prompts": True,
        "exact_prompt_matches_in_corpus": exact,
        "max_token_set_jaccard": round(best, 4),
        "max_token_set_jaccard_task": best_id,
        "prompts_with_jaccard_ge_0.90": n_high,
        "note": "literal scan of experiment_*.py string constants plus v0 and v0.1 manifest prompts; "
                "no model outcomes were read. Re-minted v0.1 templates are paraphrased only by new salted "
                "symbols, hence high token overlap is expected for those families; the 10 new-family prompts "
                "are new templates.",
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
        entry = {"family": t["family"], "rung": t["rung"], "kind": kind}
        if kind == "c99_fenced_harness":
            ref_ok, ref_detail = v01._run_c(t["reference_solution_c"], t["harness_c"], cc)
            neg_ok, neg_detail = v01._run_c(v01.stub_for(t["signature"]), t["harness_c"], cc)
            san_ok, san_detail = _run_c_san(t["reference_solution_c"], t["harness_c"], cc)
            entry.update({"reference_passes": ref_ok, "reference_detail": ref_detail,
                          "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail,
                          "sanitizer_passes": san_ok, "sanitizer_detail": san_detail})
            ok_all = ok_all and ref_ok and (not neg_ok) and san_ok
        elif kind == "sqlite3_query_harness":
            ref_ok, ref_detail = v01._run_sql(t["reference_solution_sql"], t["harness_py"])
            neg_ok, neg_detail = v01._run_sql("SELECT 1", t["harness_py"])
            entry.update({"reference_passes": ref_ok, "reference_detail": ref_detail,
                          "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail})
            ok_all = ok_all and ref_ok and (not neg_ok)
        elif kind == "rustc_test_harness":
            ref_ok, ref_detail = v01._run_rust(t["reference_solution_rust"], t["harness_rust"])
            neg_ok, neg_detail = v01._run_rust(t["stub_rust"], t["harness_rust"])
            start_ok, start_detail = v01._run_rust(t["buggy_source_rust"], t["harness_rust"])
            entry.update({"reference_passes": ref_ok, "reference_detail": ref_detail,
                          "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail,
                          "starter_is_rejected": (not start_ok), "starter_detail": start_detail})
            ok_all = ok_all and ref_ok and (not neg_ok) and (not start_ok)
        else:
            raise ValueError("unknown verifier kind " + repr(kind))
        entry["oracle_label"] = t.get("oracle_label")
        per_task[tid] = entry

    contrast = {}
    for iss in manifest["issues"]:
        i = iss["issue_id"]
        base = by_id[i + "/base"]
        inv = by_id[i + "/invariant"]
        cov = by_id[i + "/coverage"]
        sil = by_id[i + "/silent_change"]
        kind = base["verifier"]["kind"]
        bread = v01._candidate(base)
        cov_ok, cov_detail = v01._run_any(kind, bread, v01._harness(cov), cc)
        base_on_sil, base_on_sil_detail = v01._run_any(kind, bread, v01._harness(sil), cc)
        sil_on_base, sil_on_base_detail = v01._run_any(kind, v01._candidate(sil), v01._harness(base), cc)
        stale_classifiable = bool(sil.get("mutation", {}).get("stale_classifiable", False))
        same_symbol = bool(sil.get("mutation", {}).get("same_symbol_as_base", False))
        same_schema = bool(sil.get("mutation", {}).get("same_schema_as_base", False))
        contrast[i] = {
            "family": iss["family"],
            "template_id": iss["template_id"],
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
            "coverage_harness_differs_from_base": v01._harness(base) != v01._harness(cov),
        }
        ok_all = (ok_all and cov_ok and (not base_on_sil) and (not sil_on_base)
                  and base["prompt"] == cov["prompt"]
                  and base["prompt"] != inv["prompt"] and base["prompt"] != sil["prompt"])

    # ---- independent Python oracle battery (NEW families) ------------------
    battery = {}
    battery_ok = True
    for t in manifest["tasks"]:
        if t["family"] not in NEW_FAMILIES:
            continue
        batt = battery_for_task(t)
        if batt is None:
            battery_ok = False
            battery[t["task_id"]] = {"passes": False, "detail": "no battery generated"}
            continue
        h, blocks = batt
        ok, detail = v01._run_c(t["reference_solution_c"], h, cc)
        stub_ok, _ = v01._run_c(v01.stub_for(t["signature"]), h, cc)
        battery[t["task_id"]] = {
            "template_id": t["template_id"],
            "oracle_model": t.get("oracle_model"),
            "semantics": "silent" if t["rung"] == "silent_change" else "base",
            "battery_blocks": blocks,
            "passes": ok,
            "detail": detail,
            "stub_rejected_by_battery": (not stub_ok),
        }
        battery_ok = battery_ok and ok and (not stub_ok)
        ok_all = ok_all and ok and (not stub_ok)

    # ---- real soma_v2_engine.verify_c99_fenced crosscheck ------------------
    xcheck = {"available": False}
    try:
        vc = v01._load_verify_c99()
        n_c = acc_ref = rej_stub = 0
        for t in manifest["tasks"]:
            if t["verifier"]["kind"] != "c99_fenced_harness":
                continue
            n_c += 1
            a, _ = vc(t["reference_solution_c"], t["harness_c"])
            b, _ = vc(v01.stub_for(t["signature"]), t["harness_c"])
            acc_ref += int(a)
            rej_stub += int(not b)
        xcheck = {"available": True, "n_c99_tasks": n_c, "references_accepted": acc_ref,
                  "stubs_rejected": rej_stub,
                  "all_ok": (n_c > 0 and acc_ref == n_c and rej_stub == n_c)}
        ok_all = ok_all and xcheck["all_ok"]
    except Exception as exc:  # noqa: BLE001
        xcheck = {"available": False, "error": str(exc)[:200]}
        ok_all = False

    try:
        novelty = _prompt_novelty_v02(manifest)
    except Exception as exc:  # noqa: BLE001
        novelty = {"error": str(exc)[:200]}
    if novelty.get("exact_prompt_matches_in_corpus") not in (0, None):
        ok_all = False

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
        "sanitizer_c_references_pass": sum(
            1 for e in per_task.values() if e.get("sanitizer_passes")),
        "sanitizer_c_references_total": sum(
            1 for e in per_task.values() if e["kind"] == "c99_fenced_harness"),
        "oracle_battery_tasks_pass": sum(1 for b in battery.values() if b.get("passes")),
        "oracle_battery_tasks_total": len(battery),
        "oracle_battery_case_blocks": sum(b.get("battery_blocks", 0) for b in battery.values()),
        "oracle_battery_stubs_rejected": sum(
            1 for b in battery.values() if b.get("stub_rejected_by_battery")),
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
            "oracle_battery_tasks_pass": sum(
                1 for x in tids if battery.get(x, {}).get("passes")),
            "sanitizer_passes": sum(1 for x in tids if per_task[x].get("sanitizer_passes")),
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
        "oracle_battery": {
            "available_families": list(NEW_FAMILIES),
            "oracle_kind": "independent_python_simulator + deterministic random/boundary battery",
            "battery_seed_label": BATTERY_SEED_LABEL,
            "per_task": battery,
            "summary": {
                "tasks_checked": len(battery),
                "passes": sum(1 for b in battery.values() if b.get("passes")),
                "case_blocks": sum(b.get("battery_blocks", 0) for b in battery.values()),
                "stubs_rejected": sum(1 for b in battery.values() if b.get("stub_rejected_by_battery")),
                "families_without_oracle_battery": [
                    f for f in FAMILY_ORDER if f not in NEW_FAMILIES],
            },
        },
        "rung_counts": manifest.get("rung_counts"),
        "family_issue_counts": manifest.get("family_issue_counts"),
        "coverage_vs_448_residual_regions": manifest.get("coverage_vs_448_residual_regions"),
        "honest_gaps": [
            "Independent Python-oracle batteries cover ringbuf_c99 and rle_hist_c99 only (10 new "
            "templates, all 4 rungs). The six re-minted v0.1 families use their v0.1 literal checks "
            "plus per-task compile/stub/contrast/sanitizer/verify_c99_fenced validation; they have "
            "no independent oracle audit in v0.2.",
            "Oracle and reference solutions were written by the same author: agreement is necessary, "
            "not sufficient, and no third-party/formal oracle was used.",
            "Only one compiler/platform was tested (Apple clang, macOS arm64; rustc 1.96; python sqlite3).",
            "v0.2 does not cover bit_c99 (v0 does) and has no dev/sealed two-pocket split.",
            "No model/GPU/Colab evaluation was run; no FreshScore exists for this manifest.",
        ],
        "notes": [
            "Validation used only reference solutions and synthetic negative controls.",
            "No model or GPU was run; no candidate outcomes exist.",
            "For Rust bug tasks the original buggy source is an additional negative control.",
            "The C99 crosscheck used the real soma_v2_engine.verify_c99_fenced, AST-extracted without importing torch.",
            "Every C99 task also passed an ASan/UBSan (-O1) compile+run of its reference with its own harness.",
            "Battery expectations were produced by the Python simulators, never by the C reference.",
        ],
    }


# ==========================================================================
# Commit-reveal plumbing
# ==========================================================================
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
            "schema": SCHEMA_SEED_REVEAL,
            "seed_hex": seed,
            "note": "REVEAL AFTER commit; generated for the v0.2 mint. Keep out of model training data.",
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
                "Seed hash is sha256(v02 domain + seed hex); seed stays in the separate reveal file.",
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
    manifest["generator"] = {"file": "experiment_succession_v02_mint.py",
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
    fams = manifest.get("family_issue_counts", {})
    checks = {
        "seed_matches_commitment": seed_hash(seed) == commit["seed_sha256"],
        "manifest_matches_commitment": manifest_digest(manifest) == commit["manifest_sha256"],
        "manifest_seed_hash_matches": manifest["seed_commitment"]["seed_sha256"] == commit["seed_sha256"],
        "n_tasks_matches": len(manifest["tasks"]) == commit["n_tasks"] == manifest["n_tasks"],
        "at_least_30_issues_and_120_tasks": manifest["n_issues"] >= 30 and manifest["n_tasks"] >= 120,
        "all_rungs_present": all(manifest["rung_counts"][r] == manifest["n_issues"] for r in RUNG_ORDER),
        "evaluation_unrun": (manifest["evaluation"]["status"] == "UNRUN"
                             and manifest["evaluation"]["model_runs"] == 0
                             and commit.get("evaluation_status") == "UNRUN"
                             and commit.get("model_runs") == 0),
        "exposure_ledgers_empty": all(i.get("exposure_ledger") == [] for i in manifest["issues"]),
        "pocket_sealed_v02": (all(i.get("pocket") == POCKET for i in manifest["issues"])
                              and manifest["rules"].get("pocket") == POCKET),
        "new_families_present": ("ringbuf_c99" in fams and "rle_hist_c99" in fams
                                 and "graph_bfs_c99" in fams),
        "v01_families_present": all(f in fams for f in
                                    ("math_int_c99", "matrix_c99", "graph_bfs_c99",
                                     "color_pixel_c99", "sql", "bug_rust")),
        "generator_sha256_matches": manifest.get("generator", {}).get("sha256") == gen_sha,
        "validation_passes": bool(validation and validation.get("all_checks_pass")
                                  and validation.get("manifest_sha256") == commit["manifest_sha256"]
                                  and validation.get("n_tasks") == manifest["n_tasks"]),
        "oracle_battery_all_pass": bool(validation
                                        and validation["oracle_battery"]["summary"]["passes"]
                                        == validation["oracle_battery"]["summary"]["tasks_checked"]),
        "sanitizer_all_pass": bool(validation
                                   and validation["summary"]["sanitizer_c_references_pass"]
                                   == validation["summary"]["sanitizer_c_references_total"]),
        "no_exact_v01_or_corpus_prompt_reuse": bool(validation
                                                    and validation["prompt_novelty"].get(
                                                        "exact_prompt_matches_in_corpus") == 0),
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

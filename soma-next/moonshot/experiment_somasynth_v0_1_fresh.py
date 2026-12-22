#!/usr/bin/env python3
"""SomaSynth v0.1 -- PREREGISTERED fresh-10 contract-first CEGIS expansion (CPU only).

Stage 1 (before the protocol is sealed):  --validate
    * CBMC 6.11.0 (frozen SomaWitness trial scorer) discharges all 10 REFERENCE bodies
      against the fresh contracts;
    * the independent Python spec oracle is compared with the compiled reference on
      named boundary + 64 random vectors per task (clang + UBSan);
    * a trivial known-bad mutant ("return 0;") must be REJECTED by CBMC.
    Writes the reference/oracle validation receipt.

Stage 2 (after the protocol is sealed):  --run
    requires somasynth_v0_1_protocol.json and refuses to run unless the sha256 of the
    tasks file, this script and the validation receipt match the sealed values.
    Runs CEGIS on F01..F10, then scores every synthesised body through the SAME frozen
    SomaWitness CBMC scorer, and runs the spec-oracle boundary harness again.

The 10 fresh tasks (F01..F10) are new functions; no W01-W05 contract is reused.
The sketch families are hand-written; the solver fills the holes only.  No LLM, no GPU.
Writes only the paths given by --validation-out / --out.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
TASKS_PATH = HERE / "somasynth_v0_1_fresh_tasks.json"
PROTOCOL_PATH = HERE / "somasynth_v0_1_protocol.json"
VALIDATION_PATH = HERE / "somasynth_v0_1_reference_validation.json"
OUT_PATH = HERE / "somasynth_v0_1_results.json"
DESIGN = "docs/soma-journal/SOMASYNTH_V0_1_FRESH10_DESIGN_2026-12-21.md"

SEED = 20261222
BUDGET_S = 600.0
CBMC_TIMEOUT = 120
MAX_CHECKS_PER_ROUND = 12
MASK32 = (1 << 32) - 1

try:
    import z3
    Z3_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    z3 = None
    Z3_IMPORT_ERROR = repr(exc)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: List[str], timeout: float = 120.0) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "out": (p.stdout + p.stderr)[-6000:],
                "timed_out": False, "seconds": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or b""
        err = exc.stderr or b""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return {"cmd": cmd, "rc": None, "out": (out + err)[-6000:],
                "timed_out": True, "seconds": round(time.monotonic() - t0, 3)}


_SCORER = None


def get_scorer():
    global _SCORER
    if _SCORER is None:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import experiment_somawitness_v0_trial as mod
        _SCORER = mod
    return _SCORER


def to_int32(v: int) -> int:
    return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)


def to_int16(v: int) -> int:
    return ((v + (1 << 15)) % (1 << 16)) - (1 << 15)


# --------------------------------------------------------------------------- #
# independent spec oracle for F01..F10 (from the prompts, not from a body)
# --------------------------------------------------------------------------- #
def oracle_F01(t):
    x, lo, hi = t
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def oracle_F02(t):
    return max(t)


def oracle_F03(t):
    return sorted(t)[1]


def oracle_F04(t):
    x = t[0]
    return 1 if x > 0 else (-1 if x < 0 else 0)


def oracle_F05(t):
    a, b = t
    s = a + b
    return max(-(1 << 31), min((1 << 31) - 1, s))


def oracle_F06(t):
    # arguments are uint32_t: normalise them to unsigned 32-bit values first
    a, b = t[0] & MASK32, t[1] & MASK32
    return abs(a - b) & MASK32


def oracle_F07(t):
    a, b = t
    return ((a + b) // 2) & MASK32


def oracle_F08(t):
    x = t[0]
    return ((x >> 16) | ((x << 16) & MASK32)) & MASK32


def oracle_F09(t):
    x = t[0]
    return max(-32768, min(32767, x))


def oracle_F10(t):
    x = t[0]
    return x - (x % 8)


ORACLES = {"F01": oracle_F01, "F02": oracle_F02, "F03": oracle_F03, "F04": oracle_F04,
           "F05": oracle_F05, "F06": oracle_F06, "F07": oracle_F07, "F08": oracle_F08,
           "F09": oracle_F09, "F10": oracle_F10}


def pre_ok(tid: str, t) -> bool:
    if tid == "F01":
        return t[1] <= t[2]
    return True


def random_test(tid: str, rng: random.Random):
    i32lo, i32hi = -(1 << 31), (1 << 31) - 1
    u32hi = MASK32
    if tid == "F01":
        x = rng.randint(i32lo, i32hi)
        a, b = rng.randint(i32lo, i32hi), rng.randint(i32lo, i32hi)
        return (x, min(a, b), max(a, b))
    if tid == "F02":
        return tuple(rng.randint(i32lo, i32hi) for _ in range(3))
    if tid == "F03":
        return tuple(rng.randint(i32lo, i32hi) for _ in range(3))
    if tid == "F04":
        return (rng.randint(i32lo, i32hi),)
    if tid == "F05":
        return (rng.randint(i32lo, i32hi), rng.randint(i32lo, i32hi))
    if tid == "F06":
        return (rng.randint(0, u32hi), rng.randint(0, u32hi))
    if tid == "F07":
        return (rng.randint(0, u32hi), rng.randint(0, u32hi))
    if tid == "F08":
        return (rng.randint(0, u32hi),)
    if tid == "F09":
        return (rng.randint(i32lo, i32hi),)
    if tid == "F10":
        return (rng.randint(0, u32hi),)
    raise KeyError(tid)


# --------------------------------------------------------------------------- #
# boundary vectors (named edges + random) with expected values from the oracle
# --------------------------------------------------------------------------- #
I32MIN = -(1 << 31)
I32MAX = (1 << 31) - 1
U32MAX = MASK32

NAMED = {
    "F01": [(0, -1, 1), (5, 0, 3), (-5, 0, 3), (2, 2, 2), (I32MIN, I32MIN, I32MAX),
            (I32MAX, I32MIN, I32MAX), (I32MIN, 0, 1), (I32MAX, -1, 0), (123, 100, 200),
            (0, 0, 0), (1, 1, 2), (0, 0, 1), (0, 1, 1)],
    "F02": [(0, 0, 0), (1, 2, 3), (3, 2, 1), (-1, -2, -3), (I32MIN, 0, I32MAX),
            (I32MIN, I32MIN, I32MIN), (I32MAX, I32MAX, I32MAX), (5, 5, 1), (-7, 0, -7),
            (2147483640, I32MIN, 7)],
    "F03": [(1, 2, 3), (3, 2, 1), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (2, 2, 2),
            (1, 1, 2), (I32MIN, 0, I32MAX), (I32MIN, I32MIN, I32MAX), (-5, -7, 0),
            (5, 5, 5)],
    "F04": [(0,), (1,), (-1,), (2,), (-2,), (I32MAX,), (I32MIN,), (100,), (-100,), (7,), (-7,)],
    "F05": [(0, 0), (1, 2), (I32MAX, 0), (I32MAX, 1), (I32MIN, -1), (I32MIN, -2),
            (I32MAX, I32MAX), (I32MIN, I32MIN), (0, I32MIN), (I32MIN, 0),
            (I32MAX, I32MIN), (123456789, 987654321), (I32MAX, -2)],
    "F06": [(0, 0), (0, 1), (1, 0), (U32MAX, 0), (0, U32MAX), (U32MAX, U32MAX),
            (1 << 31, 0), (0, 1 << 31), (1 << 31, 1 << 31), (U32MAX, 1 << 31), (123, 456),
            (I32MAX, 1 << 31)],
    "F07": [(0, 0), (1, 1), (3, 5), (U32MAX, U32MAX), (U32MAX, 1), (0, U32MAX),
            (U32MAX, 0), (1, 2), (2, 3), (1 << 31, 1 << 31), (1 << 31, I32MAX),
            (U32MAX, 4294967294)],
    "F08": [(0,), (1,), (0x00010000,), (0x00000001,), (0x12345678,), (U32MAX,),
            (0x80000000,), (0xFFFF0000,), (0x0000FFFF,), (0xDEADBEEF,), (0x87654321,)],
    "F09": [(0,), (1,), (-1,), (32767,), (32768,), (-32768,), (-32769,), (I32MAX,),
            (I32MIN,), (100000,), (-100000,), (65535,)],
    "F10": [(0,), (1,), (7,), (8,), (9,), (15,), (16,), (17,), (31,), (32,),
            (0xFFFFFFF8,), (U32MAX,), (0x7FFFFFFF,), (0x80000000,), (0x1234567,), (65535,)],
}


def boundary_vectors(tid: str, n_random: int = 64):
    rng = random.Random(SEED + 101 * (int(tid[1:]) + 1))
    vecs = []
    for t in NAMED[tid]:
        if not pre_ok(tid, t):
            continue
        vecs.append((tuple(t), ORACLES[tid](t)))
    while len(vecs) < len(NAMED[tid]) + n_random:
        t = random_test(tid, rng)
        vecs.append((tuple(t), ORACLES[tid](t)))
    return vecs


# --------------------------------------------------------------------------- #
# Z3 experiments: signed/unsigned BitVector semantics
# --------------------------------------------------------------------------- #
def _z3check(solver, timeout_ms: int):
    solver.set(timeout=timeout_ms)
    t0 = time.monotonic()
    r = solver.check()
    return r, round(time.monotonic() - t0, 4)


def _bv32(v: int):
    return z3.BitVecVal(v % (1 << 32), 32)


def _bv16(v: int):
    return z3.BitVecVal(v % (1 << 16), 16)


def _bv64(v: int):
    return z3.BitVecVal(v % (1 << 64), 64)


# ---------- F01 clamp_i32 ----------
F01_CONDS = [
    ("x < lo", lambda x, lo, hi: x < lo),
    ("x > hi", lambda x, lo, hi: x > hi),
    ("x <= lo", lambda x, lo, hi: x <= lo),
    ("x >= hi", lambda x, lo, hi: x >= hi),
    ("x < hi", lambda x, lo, hi: x < hi),
    ("x > lo", lambda x, lo, hi: x > lo),
    ("x >= lo && x <= hi", lambda x, lo, hi: (x >= lo) & (x <= hi)),
    ("x <= lo || x >= hi", lambda x, lo, hi: (x <= lo) | (x >= hi)),
    ("x >= lo", lambda x, lo, hi: x >= lo),
    ("x <= hi", lambda x, lo, hi: x <= hi),
]
F01_VALS = ["x", "lo", "hi"]


def f01_candidates():
    out = []
    for i1 in range(len(F01_CONDS)):
        for v1 in range(3):
            for i2 in range(len(F01_CONDS)):
                for v2 in range(3):
                    for v3 in range(3):
                        out.append((i1, v1, i2, v2, v3))
    return out


def f01_eval(p, t):
    x, lo, hi = t
    i1, v1, i2, v2, v3 = p
    vals = (x, lo, hi)
    if F01_CONDS[i1][1](x, lo, hi):
        return vals[v1]
    if F01_CONDS[i2][1](x, lo, hi):
        return vals[v2]
    return vals[v3]


def f01_emit(p):
    i1, v1, i2, v2, v3 = p
    return ("  return (%s) ? %s : ((%s) ? %s : %s);\n"
            % (F01_CONDS[i1][0], F01_VALS[v1], F01_CONDS[i2][0], F01_VALS[v2],
               F01_VALS[v3]))


def f01_verify(p, timeout_ms: int = 60000):
    x, lo, hi = [z3.BitVec(n, 32) for n in ("x", "lo", "hi")]
    i1, v1, i2, v2, v3 = p
    vals = [x, lo, hi]
    e = z3.If(F01_CONDS[i1][1](x, lo, hi), vals[v1],
              z3.If(F01_CONDS[i2][1](x, lo, hi), vals[v2], vals[v3]))
    post = z3.And(e >= lo, e <= hi, z3.Implies(x < lo, e == lo),
                  z3.Implies(x > hi, e == hi),
                  z3.Implies(z3.And(x >= lo, x <= hi), e == x))
    s = z3.Solver()
    s.add(lo <= hi)
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        cex = (m.eval(x).as_signed_long(), m.eval(lo).as_signed_long(),
               m.eval(hi).as_signed_long())
        return r, cex, dt
    return r, None, dt


# ---------- F02 max3_i32 ----------
F02_OPS = ["imax3", "imin3"]


def f02_candidates():
    out = []
    for shape in (0, 1):
        for perm in itertools.permutations((0, 1, 2)):
            for o1 in range(2):
                for o2 in range(2):
                    out.append((shape, perm, o1, o2))
    return out


def _f02_pyval(op, p, q):
    return max(p, q) if op == 0 else min(p, q)


def _f02_z3val(op, p, q):
    return z3.If(p >= q, p, q) if op == 0 else z3.If(p <= q, p, q)


def f02_eval(p, t):
    shape, perm, o1, o2 = p
    u, v, w = (t[i] for i in perm)
    if shape == 0:
        return _f02_pyval(o2, _f02_pyval(o1, u, v), w)
    return _f02_pyval(o2, u, _f02_pyval(o1, v, w))


def f02_emit(p):
    shape, perm, o1, o2 = p
    names = ["a", "b", "c"]
    u, v, w = (names[i] for i in perm)
    O1, O2 = F02_OPS[o1], F02_OPS[o2]
    if shape == 0:
        return "  return %s(%s(%s, %s), %s);\n" % (O2, O1, u, v, w)
    return "  return %s(%s, %s(%s, %s));\n" % (O2, u, O1, v, w)


def f02_verify(p, timeout_ms: int = 60000):
    a, b, c = [z3.BitVec(n, 32) for n in ("a", "b", "c")]
    shape, perm, o1, o2 = p
    vals = (a, b, c)
    u, v, w = (vals[i] for i in perm)
    if shape == 0:
        e = _f02_z3val(o2, _f02_z3val(o1, u, v), w)
    else:
        e = _f02_z3val(o2, u, _f02_z3val(o1, v, w))
    post = z3.And(e >= a, e >= b, e >= c, z3.Or(e == a, e == b, e == c))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        cex = (m.eval(a).as_signed_long(), m.eval(b).as_signed_long(),
               m.eval(c).as_signed_long())
        return r, cex, dt
    return r, None, dt


# ---------- F03 median3_i32 ----------
F03_PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]


def f03_candidates():
    out = []
    for seq in itertools.product(range(len(F03_PAIRS)), repeat=3):
        for k in range(3):
            out.append((seq, k))
    return out


def f03_eval(p, t):
    seq, k = p
    v = list(t)
    for pi in seq:
        i, j = F03_PAIRS[pi]
        if v[i] > v[j]:
            v[i], v[j] = v[j], v[i]
    return v[k]


def f03_emit(p):
    seq, k = p
    lines = ["  int32_t v0 = a;", "  int32_t v1 = b;", "  int32_t v2 = c;"]
    for pi in seq:
        i, j = F03_PAIRS[pi]
        lines.append("  if (v%d > v%d) { int32_t tt = v%d; v%d = v%d; v%d = tt; }"
                     % (i, j, i, i, j, j))
    lines.append("  return v%d;" % k)
    return "\n".join(lines) + "\n"


def f03_verify(p, timeout_ms: int = 60000):
    seq, k = p
    v = [z3.BitVec(n, 32) for n in ("a", "b", "c")]
    for pi in seq:
        i, j = F03_PAIRS[pi]
        cond = v[i] > v[j]
        hi = z3.If(cond, v[i], v[j])
        lo = z3.If(cond, v[j], v[i])
        v[i], v[j] = lo, hi
    e = v[k]
    a, b, c = [z3.BitVec(n, 32) for n in ("a", "b", "c")]
    # median: an input, at least two inputs <= it, and at least two inputs >= it
    post = z3.And(
        z3.Or(e == a, e == b, e == c),
        z3.Or(z3.And(a <= e, b <= e), z3.And(a <= e, c <= e), z3.And(b <= e, c <= e)),
        z3.Or(z3.And(a >= e, b >= e), z3.And(a >= e, c >= e), z3.And(b >= e, c >= e)))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        cex = (m.eval(a).as_signed_long(), m.eval(b).as_signed_long(),
               m.eval(c).as_signed_long())
        return r, cex, dt
    return r, None, dt


# ---------- F04 signum_i32 ----------
F04_CONDS = [
    ("x > 0", lambda x: x > 0), ("x < 0", lambda x: x < 0),
    ("x == 0", lambda x: x == 0), ("x >= 0", lambda x: x >= 0),
    ("x <= 0", lambda x: x <= 0), ("x != 0", lambda x: x != 0),
]
F04_VALS = ["-1", "0", "1"]


def f04_candidates():
    out = []
    for i1 in range(len(F04_CONDS)):
        for v1 in range(3):
            for i2 in range(len(F04_CONDS)):
                for v2 in range(3):
                    for v3 in range(3):
                        out.append((i1, v1, i2, v2, v3))
    return out


def f04_eval(p, t):
    x = t[0]
    i1, v1, i2, v2, v3 = p
    vals = (-1, 0, 1)
    if F04_CONDS[i1][1](x):
        return vals[v1]
    if F04_CONDS[i2][1](x):
        return vals[v2]
    return vals[v3]


def f04_emit(p):
    i1, v1, i2, v2, v3 = p
    return ("  return (%s) ? %s : ((%s) ? %s : %s);\n"
            % (F04_CONDS[i1][0], F04_VALS[v1], F04_CONDS[i2][0], F04_VALS[v2],
               F04_VALS[v3]))


def f04_verify(p, timeout_ms: int = 60000):
    x = z3.BitVec("x", 32)
    i1, v1, i2, v2, v3 = p
    vals = [_bv32(-1), _bv32(0), _bv32(1)]
    e = z3.If(F04_CONDS[i1][1](x), vals[v1],
              z3.If(F04_CONDS[i2][1](x), vals[v2], vals[v3]))
    post = z3.And(z3.Implies(x > 0, e == 1), z3.Implies(x < 0, e == -1),
                  z3.Implies(x == 0, e == 0))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_signed_long(),), dt
    return r, None, dt


# ---------- F05 sat_add_i32 ----------
F05_US = [2147483646, 2147483647, 2147483648]
F05_LS = [-2147483649, -2147483648, -2147483647]
F05_UCMP = [">", ">="]
F05_LCMP = ["<", "<="]


def f05_candidates():
    out = []
    for U in F05_US:
        for cu in range(2):
            for L in F05_LS:
                for cl in range(2):
                    out.append((U, cu, L, cl))
    return out


def _f05_ucmp(s, U, cu):
    return s > U if cu == 0 else s >= U


def _f05_lcmp(s, L, cl):
    return s < L if cl == 0 else s <= L


def f05_eval(p, t):
    a, b = t
    U, cu, L, cl = p
    s = a + b
    if _f05_ucmp(s, U, cu):
        return to_int32(U)
    if _f05_lcmp(s, L, cl):
        return to_int32(L)
    return to_int32(s)


def f05_emit(p):
    U, cu, L, cl = p
    return ("  int64_t s = (int64_t)a + (int64_t)b;\n"
            "  if (s %s %dLL) return %d;\n"
            "  if (s %s %dLL) return %d;\n"
            "  return (int32_t)s;\n"
            % (F05_UCMP[cu], U, U, F05_LCMP[cl], L, L))


def f05_verify(p, timeout_ms: int = 60000):
    a, b = z3.BitVecs("a b", 32)
    U, cu, L, cl = p
    s64 = z3.SignExt(32, a) + z3.SignExt(32, b)
    ucmp = (s64 > _bv64(U)) if cu == 0 else (s64 >= _bv64(U))
    lcmp = (s64 < _bv64(L)) if cl == 0 else (s64 <= _bv64(L))
    e = z3.If(ucmp, _bv32(U), z3.If(lcmp, _bv32(L), z3.Extract(31, 0, s64)))
    post = z3.If(s64 > _bv64(2147483647), _bv32(2147483647),
                 z3.If(s64 < _bv64(-2147483648), _bv32(-2147483648),
                       z3.Extract(31, 0, s64)))
    s = z3.Solver()
    s.add(e != post)
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_signed_long(), m.eval(b).as_signed_long()), dt
    return r, None, dt


# ---------- F06 abs_diff_u32 ----------
F06_CONDS = [
    ("a >= b", lambda a, b: a >= b), ("a > b", lambda a, b: a > b),
    ("a <= b", lambda a, b: a <= b), ("a < b", lambda a, b: a < b),
]
F06_EXPR = ["a - b", "b - a"]
# C compares uint32_t values UNSIGNED; z3py's <,>= on BitVec are signed, so use U* ops
F06_Z3_CONDS = [lambda a, b: z3.UGE(a, b), lambda a, b: z3.UGT(a, b),
                lambda a, b: z3.ULE(a, b), lambda a, b: z3.ULT(a, b)]


def f06_candidates():
    return [(ci, xi, yi) for ci in range(4) for xi in range(2) for yi in range(2)]


def f06_eval(p, t):
    a, b = t[0] & MASK32, t[1] & MASK32
    ci, xi, yi = p
    vals = ((a - b) & MASK32, (b - a) & MASK32)
    return vals[xi] if F06_CONDS[ci][1](a, b) else vals[yi]


def f06_emit(p):
    ci, xi, yi = p
    return "  return %s ? %s : %s;\n" % (F06_CONDS[ci][0], F06_EXPR[xi], F06_EXPR[yi])


def f06_verify(p, timeout_ms: int = 60000):
    a, b = z3.BitVecs("a b", 32)
    ci, xi, yi = p
    vals = (a - b, b - a)
    e = z3.If(F06_Z3_CONDS[ci](a, b), vals[xi], vals[yi])
    post = z3.If(z3.UGE(a, b), a - b, b - a)
    s = z3.Solver()
    s.add(e != post)
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_long(), m.eval(b).as_long()), dt
    return r, None, dt


# ---------- F07 avg_floor_u32 ----------
def f07_candidates():
    out = []
    for tpl in (0, 1, 3):
        for K in range(0, 32):
            out.append((tpl, K))
    for tpl in (2, 4):
        for K in range(1, 32):
            out.append((tpl, K))
    return out


def _f07_py(tpl, K, a, b):
    M = (1 << K) - 1 if K > 0 else 0
    if tpl == 0:
        return (a & b) + ((a ^ b) >> K)
    if tpl == 1:
        return (a | b) - ((a ^ b) >> K)
    if tpl == 2:
        return (a >> K) + (b >> K) + (a & b & 1)
    if tpl == 3:
        return ((a + b) & MASK32) >> K
    if tpl == 4:
        return (a >> K) + (b >> K) + ((((a & M) + (b & M))) >> K)
    raise KeyError(tpl)


def f07_eval(p, t):
    tpl, K = p
    return _f07_py(tpl, K, t[0], t[1]) & MASK32


def f07_emit(p):
    tpl, K = p
    M = (1 << K) - 1
    if tpl == 0:
        return "  return (a & b) + ((a ^ b) >> %d);\n" % K
    if tpl == 1:
        return "  return (a | b) - ((a ^ b) >> %d);\n" % K
    if tpl == 2:
        return "  return (a >> %d) + (b >> %d) + (a & b & 1u);\n" % (K, K)
    if tpl == 3:
        return "  return (a + b) >> %d;\n" % K
    if tpl == 4:
        return ("  return (a >> %d) + (b >> %d) + (((a & %du) + (b & %du)) >> %d);\n"
                % (K, K, M, M, K))
    raise KeyError(tpl)


def _f07_z3(tpl, K, a, b):
    if tpl == 0:
        return (a & b) + z3.LShR(a ^ b, K)
    if tpl == 1:
        return (a | b) - z3.LShR(a ^ b, K)
    if tpl == 2:
        return z3.LShR(a, K) + z3.LShR(b, K) + (a & b & _bv32(1))
    if tpl == 3:
        return z3.LShR(a + b, K)
    if tpl == 4:
        M = (1 << K) - 1
        return (z3.LShR(a, K) + z3.LShR(b, K)
                + z3.LShR((a & _bv32(M)) + (b & _bv32(M)), K))
    raise KeyError(tpl)


def f07_verify(p, timeout_ms: int = 60000):
    a, b = z3.BitVecs("a b", 32)
    tpl, K = p
    e = _f07_z3(tpl, K, a, b)
    post = z3.Extract(31, 0, z3.LShR(z3.ZeroExt(32, a) + z3.ZeroExt(32, b), 1))
    s = z3.Solver()
    s.add(e != post)
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_long(), m.eval(b).as_long()), dt
    return r, None, dt


# ---------- F08 swap16_u32 ----------
F08_OPS = ["|", "^", "+"]


def f08_candidates():
    return [(oi, K, L) for oi in range(3) for K in range(32) for L in range(32)]


def f08_eval(p, t):
    oi, K, L = p
    x = t[0]
    if oi == 0:
        return (((x >> K) | ((x << L) & MASK32))) & MASK32
    if oi == 1:
        return (((x >> K) ^ ((x << L) & MASK32))) & MASK32
    return (((x >> K) + (x << L))) & MASK32


def f08_emit(p):
    oi, K, L = p
    return "  return (x >> %d) %s (x << %d);\n" % (K, F08_OPS[oi], L)


def f08_verify(p, timeout_ms: int = 60000):
    x = z3.BitVec("x", 32)
    oi, K, L = p
    if oi == 0:
        e = z3.LShR(x, K) | (x << L)
    elif oi == 1:
        e = z3.LShR(x, K) ^ (x << L)
    else:
        e = z3.LShR(x, K) + (x << L)
    post = z3.LShR(x, 16) | (x << 16)
    s = z3.Solver()
    s.add(e != post)
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_long(),), dt
    return r, None, dt


# ---------- F09 clamp_i32_to_i16 ----------
F09_US = [32766, 32767, 32768]
F09_LS = [-32769, -32768, -32767]
F09_UCMP = [">", ">="]
F09_LCMP = ["<", "<="]


def f09_candidates():
    out = []
    for U in F09_US:
        for cu in range(2):
            for L in F09_LS:
                for cl in range(2):
                    out.append((U, cu, L, cl))
    return out


def f09_eval(p, t):
    x = t[0]
    U, cu, L, cl = p
    if (x > U) if cu == 0 else (x >= U):
        return to_int16(U)
    if (x < L) if cl == 0 else (x <= L):
        return to_int16(L)
    return to_int16(x)


def f09_emit(p):
    U, cu, L, cl = p
    return ("  if (x %s %d) return %d;\n"
            "  if (x %s %d) return %d;\n"
            "  return (int16_t)x;\n"
            % (F09_UCMP[cu], U, U, F09_LCMP[cl], L, L))


def f09_verify(p, timeout_ms: int = 60000):
    x = z3.BitVec("x", 32)
    U, cu, L, cl = p
    ucmp = (x > U) if cu == 0 else (x >= U)
    lcmp = (x < L) if cl == 0 else (x <= L)
    e = z3.If(ucmp, _bv16(U), z3.If(lcmp, _bv16(L), z3.Extract(15, 0, x)))
    post = z3.If(x > 32767, _bv16(32767),
                 z3.If(x < -32768, _bv16(-32768), z3.Extract(15, 0, x)))
    s = z3.Solver()
    s.add(e != post)
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_signed_long(),), dt
    return r, None, dt


# ---------- F10 align_down_8_u32 ----------
F10_POW2 = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 65536]


def f10_candidates():
    out = []
    for K in range(1, 32):
        out.append(("andmask", K))
    for K in range(1, 32):
        out.append(("shift", K))
    for K in F10_POW2:
        out.append(("rem", K))
    for K in F10_POW2:
        out.append(("submask", K))
    return out


def f10_eval(p, t):
    kind, K = p
    x = t[0]
    if kind == "andmask":
        return x & ((MASK32 << K) & MASK32)
    if kind == "shift":
        return ((x >> K) << K) & MASK32
    if kind == "rem":
        return (x - (x % K)) & MASK32
    if kind == "submask":
        return (x - (x & (K - 1))) & MASK32
    raise KeyError(kind)


def f10_emit(p):
    kind, K = p
    if kind == "andmask":
        return "  return x & 0x%08Xu;\n" % ((MASK32 << K) & MASK32)
    if kind == "shift":
        return "  return (x >> %d) << %d;\n" % (K, K)
    if kind == "rem":
        return "  return x - (x %% %du);\n" % K
    if kind == "submask":
        return "  return x - (x & %du);\n" % (K - 1)
    raise KeyError(kind)


def f10_verify(p, timeout_ms: int = 60000):
    x = z3.BitVec("x", 32)
    kind, K = p
    if kind == "andmask":
        e = x & _bv32((MASK32 << K) & MASK32)
    elif kind == "shift":
        e = z3.LShR(x, K) << K
    elif kind == "rem":
        e = x - z3.URem(x, _bv32(K))
    elif kind == "submask":
        e = x - (x & _bv32(K - 1))
    else:
        raise KeyError(kind)
    post = z3.And(e == x - z3.URem(x, _bv32(8)),
                  z3.URem(e, _bv32(8)) == 0,
                  z3.ULE(e, x),
                  z3.ULT(x - e, _bv32(8)))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_long(),), dt
    return r, None, dt


# --------------------------------------------------------------------------- #
# per-task spec table
# --------------------------------------------------------------------------- #
def build_specs() -> Dict[str, dict]:
    return {
        "F01": {"candidates": f01_candidates(), "eval": f01_eval, "emit": f01_emit,
                "verify": f01_verify, "initial": (5, 0, 3),
                "family": "nested ternary over 10 comparison predicates x 3 values "
                          "(x,lo,hi): 10*3*10*3*3 = 2700"},
        "F02": {"candidates": f02_candidates(), "eval": f02_eval, "emit": f02_emit,
                "verify": f02_verify, "initial": (1, 2, 3),
                "family": "imax3/imin3 expression trees over a permutation of a,b,c: "
                          "2 shapes * 6 perms * 2 * 2 = 48"},
        "F03": {"candidates": f03_candidates(), "eval": f03_eval, "emit": f03_emit,
                "verify": f03_verify, "initial": (1, 2, 3),
                "family": "3 compare-exchanges on 3 registers (6 ordered pairs each) and "
                          "a final register index: 6^3*3 = 648"},
        "F04": {"candidates": f04_candidates(), "eval": f04_eval, "emit": f04_emit,
                "verify": f04_verify, "initial": (5,),
                "family": "nested ternary over 6 sign predicates x values {-1,0,1}: "
                          "6*3*6*3*3 = 972"},
        "F05": {"candidates": f05_candidates(), "eval": f05_eval, "emit": f05_emit,
                "verify": f05_verify, "initial": (1, 2),
                "family": "int64 sum then two-bound clamp: upper U in {2^31-2,2^31-1,2^31} "
                          "x cmp {>,>=} x lower L in {-2^31-1,-2^31,-2^31+1} x cmp {<,<=}: 36"},
        "F06": {"candidates": f06_candidates(), "eval": f06_eval, "emit": f06_emit,
                "verify": f06_verify, "initial": (5, 3),
                "family": "compare (4 predicates) then choose a-b or b-a: 16"},
        "F07": {"candidates": f07_candidates(), "eval": f07_eval, "emit": f07_emit,
                "verify": f07_verify, "initial": (3, 5),
                "family": "bitwise average identities: AND/XOR, OR/XOR, shift+c 1bit, "
                          "(a+b)>>K, shifted-remainder form; K over 0..31: 158"},
        "F08": {"candidates": f08_candidates(), "eval": f08_eval, "emit": f08_emit,
                "verify": f08_verify, "initial": (0x12345678,),
                "family": "return (x >> K) OP (x << L), OP in {|,^,+}, K,L in 0..31: 3072"},
        "F09": {"candidates": f09_candidates(), "eval": f09_eval, "emit": f09_emit,
                "verify": f09_verify, "initial": (100000,),
                "family": "i16 clamp thresholds U in {32766,32767,32768} cmp {>,>=} x "
                          "L in {-32769,-32768,-32767} cmp {<,<=}: 36"},
        "F10": {"candidates": f10_candidates(), "eval": f10_eval, "emit": f10_emit,
                "verify": f10_verify, "initial": (9,),
                "family": "mask x & ~lowK, shift (x>>K)<<K (K 1..31); x-x%K and "
                          "x-(x&(K-1)) for K in 13 powers of two: 88"},
    }


# --------------------------------------------------------------------------- #
# CBMC scoring / boundary harness
# --------------------------------------------------------------------------- #
MACRO_SHIM = "\n".join([
    "#define __CPROVER_requires(x)",
    "#define __CPROVER_ensures(x)",
    "#define __CPROVER_assigns(x)",
    "#define __CPROVER_loop_invariant(x)",
    "#define __CPROVER_decreases(x)",
    "#define __CPROVER_is_fresh(x) (1)",
    "#define __CPROVER_old(x) (x)",
    "",
])

CALL_INFO = {
    "F01": {"args": "d", "fmt": "int32_t", "printf": "%ld", "cast": "(long)"},
    "F02": {"args": "d", "fmt": "int32_t", "printf": "%ld", "cast": "(long)"},
    "F03": {"args": "d", "fmt": "int32_t", "printf": "%ld", "cast": "(long)"},
    "F04": {"args": "d", "fmt": "int32_t", "printf": "%ld", "cast": "(long)"},
    "F05": {"args": "d", "fmt": "int32_t", "printf": "%ld", "cast": "(long)"},
    "F06": {"args": "u", "fmt": "uint32_t", "printf": "%llu", "cast": "(unsigned long long)"},
    "F07": {"args": "u", "fmt": "uint32_t", "printf": "%llu", "cast": "(unsigned long long)"},
    "F08": {"args": "u", "fmt": "uint32_t", "printf": "%llu", "cast": "(unsigned long long)"},
    "F09": {"args": "d", "fmt": "int16_t", "printf": "%ld", "cast": "(long)"},
    "F10": {"args": "u", "fmt": "uint32_t", "printf": "%llu", "cast": "(unsigned long long)"},
}

FN_OF = {"F01": "clamp_i32", "F02": "max3_i32", "F03": "median3_i32",
         "F04": "signum_i32", "F05": "sat_add_i32", "F06": "abs_diff_u32",
         "F07": "avg_floor_u32", "F08": "swap16_u32", "F09": "clamp_i32_to_i16",
         "F10": "align_down_8_u32"}


def build_boundary_harness(tid: str, source: str, vectors) -> str:
    info = CALL_INFO[tid]
    fn = FN_OF[tid]
    lines = [MACRO_SHIM, source, "#include <stdio.h>", "int main(void) {"]
    lines.append("    { %s r;" % info["fmt"])
    for i, (v, e) in enumerate(vectors):
        if info["args"] == "u":
            args = ", ".join("%du" % a if a < (1 << 31) else "%dULL" % a for a in v)
            exp = "(%dULL)" % e
            rhs = exp
        else:
            args = ", ".join("%d" % a for a in v)
            exp = "(%d)" % e
            if info["fmt"] == "int16_t":
                exp = "(int16_t)(%d)" % e
            rhs = "(%s)%s" % (info["fmt"], exp)
        lines.append("      r = %s(%s);" % (fn, args))
        lines.append(
            "      if (r != %s) { printf(\"FAIL %s vec %d: got %s want %s\\n\", "
            "%sr, %s%s); return %d; }"
            % (rhs, tid, i, info["printf"], info["printf"], info["cast"], info["cast"],
               exp, i + 1))
    lines.append("    }")
    lines.append("    printf(\"PASS %d vectors\\n\");" % len(vectors))
    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def run_boundary(tid: str, source: str, scratch: Path, timeout: int = 120) -> dict:
    vectors = boundary_vectors(tid)
    harness = build_boundary_harness(tid, source, vectors)
    work = scratch / ("boundary_" + tid)
    work.mkdir(parents=True, exist_ok=True)
    cfile = work / (tid + "_boundary.c")
    exe = work / (tid + "_boundary")
    cfile.write_text(harness, encoding="utf-8")
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    rec: Dict[str, Any] = {"vectors": len(vectors), "compiler": cc, "status": "ERROR"}
    comp = _run([cc, "-std=c99", "-O1", "-Wall", "-Wextra",
                 "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 str(cfile), "-o", str(exe)], timeout=timeout) if cc else {
        "rc": None, "timed_out": False, "seconds": 0, "out": "no C compiler"}
    rec["compile_rc"] = comp["rc"]
    rec["compile_seconds"] = comp["seconds"]
    rec["compile_tail"] = comp["out"][-2000:]
    if comp["rc"] != 0:
        rec["status"] = "COMPILE_ERROR"
        return rec
    run = _run([str(exe)], timeout=timeout)
    rec["run_rc"] = run["rc"]
    rec["run_seconds"] = run["seconds"]
    rec["run_out"] = run["out"][-2000:]
    rec["status"] = "PASS" if (run["rc"] == 0 and "PASS" in run["out"]) else "FAIL"
    return rec


# --------------------------------------------------------------------------- #
# tool versions
# --------------------------------------------------------------------------- #
def tool_versions() -> dict:
    v: Dict[str, Any] = {"python": sys.version.split()[0], "platform": sys.platform,
                         "z3_python": z3.get_version_string() if z3 is not None else None,
                         "z3_import_error": Z3_IMPORT_ERROR}
    for tool in ("cbmc", "goto-cc", "goto-instrument", "clang"):
        path = shutil.which(tool)
        if path:
            r = _run([tool, "--version"], timeout=20)
            v[tool] = {"path": path,
                       "version": (r["out"].strip().splitlines() or [""])[0]}
        else:
            v[tool] = None
    return v


# --------------------------------------------------------------------------- #
# validation (before preregistration)
# --------------------------------------------------------------------------- #
def run_validation(args) -> int:
    tasks_doc = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = tasks_doc["tasks"]
    tmp = tempfile.TemporaryDirectory(prefix="somasynth_fresh_validate_")
    scratch = Path(tmp.name)
    records = []
    try:
        for t in tasks:
            tid = t["task_id"]
            raw_ref = t["prefix"] + "\n" + t["reference_body"] + "\n" + t["suffix"]
            ref = get_scorer().score_one(t, raw_ref, scratch, timeout=CBMC_TIMEOUT)
            br = run_boundary(tid, raw_ref, scratch)
            # known-bad mutant: return 0;
            mutant_body = "  return 0;\n"
            mut_src = t["prefix"] + "\n" + mutant_body + "\n" + t["suffix"]
            mut = get_scorer().score_one(t, mut_src, scratch, timeout=CBMC_TIMEOUT)
            mut_br = run_boundary(tid, mut_src, scratch)
            rec = {
                "task_id": tid, "name": t["name"], "fn": t["fn"],
                "prefix_sha256_ok": sha256_text(t["prefix"]) == t["prefix_sha256"],
                "reference_cbmc_verdict": ref.get("verdict"),
                "reference_cbmc_properties_total": ref.get("properties_total"),
                "reference_cbmc_properties_failed": ref.get("properties_failed"),
                "reference_cbmc_wall_seconds": ref.get("cbmc_wall_seconds"),
                "reference_boundary": {k: br.get(k) for k in
                                       ("status", "vectors", "compile_rc", "run_rc",
                                        "run_out")},
                "known_bad_return0_cbmc_verdict": mut.get("verdict"),
                "known_bad_return0_boundary": {k: mut_br.get(k) for k in
                                               ("status", "vectors", "run_rc", "run_out")},
                "oracle_satisfiable_witness_count": len(boundary_vectors(tid)),
                "precondition_ok_on_all_vectors": all(pre_ok(tid, v) for v, _ in boundary_vectors(tid)),
            }
            records.append(rec)
            print("[validate]", tid, t["name"], rec["reference_cbmc_verdict"],
                  rec["reference_boundary"]["status"], "mutant:",
                  rec["known_bad_return0_cbmc_verdict"],
                  rec["known_bad_return0_boundary"]["status"], flush=True)
    finally:
        tmp.cleanup()

    refs_ok = all(r["reference_cbmc_verdict"] == "ACCEPTED" for r in records)
    bound_ok = all(r["reference_boundary"]["status"] == "PASS" for r in records)
    mut_ok = all(r["known_bad_return0_cbmc_verdict"] == "REJECTED" for r in records)
    out = {
        "schema": "soma.somasynth.v0_1.reference_validation/1",
        "created_utc": utcnow(),
        "tasks_path": str(TASKS_PATH),
        "tasks_sha256": sha256_file(TASKS_PATH),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "tool_versions": tool_versions(),
        "records": records,
        "summary": {
            "n_tasks": len(records),
            "references_accepted": sum(r["reference_cbmc_verdict"] == "ACCEPTED"
                                       for r in records),
            "oracle_boundary_pass": sum(r["reference_boundary"]["status"] == "PASS"
                                        for r in records),
            "known_bad_rejected": sum(r["known_bad_return0_cbmc_verdict"] == "REJECTED"
                                      for r in records),
            "all_reference_cbmc_ok": refs_ok,
            "all_oracle_boundary_ok": bound_ok,
            "all_known_bad_rejected": mut_ok,
            "validation_ok": refs_ok and bound_ok and mut_ok,
        },
        "note": ("Reference bodies are used only for this oracle/spec validation; the "
                 "synthesis run does not read reference_body."),
    }
    Path(args.validation_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.validation_out, json.dumps(out["summary"]))
    return 0 if out["summary"]["validation_ok"] else 1


# --------------------------------------------------------------------------- #
# CEGIS (fresh-10)
# --------------------------------------------------------------------------- #
def cegis(tid: str, spec: dict, budget_s: float, deadline: float) -> dict:
    t_start = time.monotonic()
    oracle = ORACLES[tid]
    rng = random.Random(SEED + 1000 + int(tid[1:]))
    tests = [spec["initial"]]
    stats: Dict[str, Any] = {
        "family": spec["family"],
        "family_size": len(spec["candidates"]),
        "initial_tests": len(tests),
        "cegis_rounds": 0, "counterexamples_added": 0,
        "z3_calls": 0, "z3_sat": 0, "z3_unsat": 0, "z3_unknown": 0,
        "z3_check_seconds": 0.0, "test_filter_seconds": 0.0,
    }
    candidates = spec["candidates"]
    while time.monotonic() < deadline:
        stats["cegis_rounds"] += 1
        t0 = time.monotonic()
        survivors = [p for p in candidates
                     if all(spec["eval"](p, t) == oracle(t) for t in tests)]
        stats["test_filter_seconds"] = round(stats["test_filter_seconds"]
                                             + (time.monotonic() - t0), 4)
        stats["survivors_last_round"] = len(survivors)
        if not survivors:
            stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
            return {"found": False, "reason": "no family candidate survives the tests",
                    "stats": stats}
        new_cex: List[tuple] = []
        for p in survivors[:MAX_CHECKS_PER_ROUND]:
            if time.monotonic() >= deadline:
                break
            remaining_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            r, cex, dt = spec["verify"](p, timeout_ms=min(60000, remaining_ms))
            stats["z3_calls"] += 1
            stats["z3_check_seconds"] = round(stats["z3_check_seconds"] + dt, 4)
            if r == z3.unsat:
                stats["z3_unsat"] += 1
                stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
                stats["params"] = list(p)
                stats["candidate_body"] = spec["emit"](p)
                return {"found": True, "params": p, "body": spec["emit"](p),
                        "stats": stats}
            if r == z3.sat:
                stats["z3_sat"] += 1
                if cex is not None and cex not in tests:
                    new_cex.append(cex)
            else:
                stats["z3_unknown"] += 1
        if not new_cex:
            stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
            return {"found": False, "reason": "round produced no new counterexample",
                    "stats": stats}
        tests.extend(new_cex)
        stats["counterexamples_added"] += len(new_cex)
    stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
    return {"found": False, "reason": "per-task budget exhausted", "stats": stats}


# --------------------------------------------------------------------------- #
# run (after preregistration)
# --------------------------------------------------------------------------- #
def run_synthesis(args) -> int:
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    if protocol.get("schema") != "soma.somasynth.v0_1.protocol/1":
        print("bad protocol schema", file=sys.stderr)
        return 3
    if not args.smoke:
        checks = {
            "tasks_sha256": sha256_file(TASKS_PATH) == protocol["files"]["tasks"]["sha256"],
            "script_sha256": sha256_file(Path(__file__).resolve()) == protocol["files"]["script"]["sha256"],
            "validation_sha256": sha256_file(VALIDATION_PATH) == protocol["files"]["validation"]["sha256"],
        }
        if not all(checks.values()):
            print("PROTOCOL HASH MISMATCH", checks, file=sys.stderr)
            return 3
    else:
        checks = {"smoke": True}
    seed = int(protocol.get("seed", SEED))
    budget_s = float(args.budget_s if args.budget_s is not None
                     else protocol.get("budget_s_per_task", BUDGET_S))
    cbmc_timeout = int(args.cbmc_timeout if args.cbmc_timeout is not None
                       else protocol.get("cbmc_timeout_s", CBMC_TIMEOUT))

    tasks_doc = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    by = {t["task_id"]: t for t in tasks_doc["tasks"]}
    only = ([x.strip() for x in args.only.split(",") if x.strip()]
            if args.only else list(by))

    specs = build_specs()
    records: List[dict] = []
    t_run = time.monotonic()
    tmp = tempfile.TemporaryDirectory(prefix="somasynth_fresh_run_")
    scratch = Path(tmp.name)
    try:
        for tid in only:
            t = by[tid]
            rec: Dict[str, Any] = {"task_id": tid, "name": t["name"], "fn": t["fn"],
                                   "backend": t.get("backend")}
            if tid in only:
                pass
            print("[%s] synthesizing ..." % tid, flush=True)
            deadline = time.monotonic() + budget_s
            syn = cegis(tid, specs[tid], budget_s, deadline)
            rec["synthesis"] = syn["stats"]
            if not syn.get("found"):
                rec["status"] = "UNSYNTHESIZED_BUDGET"
                rec["reason"] = syn.get("reason", "")
                records.append(rec)
                print("[%s] UNSYNTHESIZED: %s" % (tid, rec["reason"]), flush=True)
                continue
            body = syn["body"]
            rec["candidate_body"] = body
            rec["candidate_body_sha256"] = sha256_text(body)
            rec["manual_per_input_patches"] = 0
            full = t["prefix"] + "\n" + body + "\n" + t["suffix"]
            rec["candidate_source_sha256"] = sha256_text(full)
            rec["contract_source_check"] = "prefix_verbatim" if t["prefix"] in full else "MISMATCH"
            rn = re.sub(r"\s+", " ", t.get("reference_body", "")).strip()
            bn = re.sub(r"\s+", " ", body).strip()
            rec["body_equals_reference_body_after_ws_norm"] = (rn == bn)

            print("[%s] synthesized in %s s; CBMC ..."
                  % (tid, rec["synthesis"].get("wall_seconds")), flush=True)
            sc = get_scorer().score_one(t, full, scratch, timeout=cbmc_timeout)
            rec["cbmc"] = sc
            br = run_boundary(tid, full, scratch)
            rec["oracle_boundary"] = br
            if sc.get("verdict") == "ACCEPTED" and br.get("status") == "PASS":
                rec["status"] = "SYNTHESIZED_CBMC_VERIFIED"
            elif sc.get("verdict") == "ACCEPTED":
                rec["status"] = "CBMC_ACCEPTED_BOUNDARY_" + str(br.get("status"))
            else:
                rec["status"] = "CBMC_" + str(sc.get("verdict"))
            records.append(rec)
            print("[%s] %s | CBMC %s | boundary %s" % (tid, rec["status"],
                  sc.get("verdict"), br.get("status")), flush=True)
    finally:
        tmp.cleanup()

    verified = [r["task_id"] for r in records
                if r.get("status") == "SYNTHESIZED_CBMC_VERIFIED"]
    threshold = int(protocol.get("gate", {}).get("go_threshold", 4))
    # a partial run can never claim the gate
    complete = len(records) == 10 and set(only) == set(by)
    gate_met = complete and len(verified) >= threshold
    summary = {
        "n_tasks": len(records),
        "complete_fresh10": complete,
        "verified_count": len(verified),
        "verified_ids": verified,
        "gate": {
            "rule": protocol.get("gate", {}).get("rule"),
            "go_threshold": threshold,
            "gate_met": gate_met,
            "decision": ("GO_FRESH10" if gate_met else "KILL_OR_INCOMPLETE"),
        },
        "run_seconds": round(time.monotonic() - t_run, 2),
        "seed": seed,
        "budget_s_per_task": budget_s,
        "cbmc_timeout_s": cbmc_timeout,
        "created_utc": utcnow(),
        "note": ("Fresh-10 preregistered probe. Hand-written sketch families; "
                 "contract-guided completion, not open-ended synthesis or a capability "
                 "score. W01/W03 loop attempts are a separate exploratory artifact."),
        "manual_per_input_patches_total": 0,
    }
    result = {
        "schema": "soma.somasynth.v0_1.results/1",
        "created_utc": utcnow(),
        "design": DESIGN,
        "protocol": {"path": str(args.protocol),
                     "sha256": sha256_file(Path(args.protocol)),
                     "sealed_utc": protocol.get("sealed_utc")},
        "protocol_hash_checks": checks,
        "smoke": bool(args.smoke),
        "inputs": {"tasks_path": str(TASKS_PATH), "tasks_sha256": sha256_file(TASKS_PATH),
                   "validation_sha256": sha256_file(VALIDATION_PATH)},
        "tool_versions": tool_versions(),
        "seed": seed,
        "budget_s_per_task": budget_s,
        "records": records,
        "summary": summary,
        "limits": [
            "Sketch families are hand-written per task; the solver fills holes only.",
            "Fresh tasks F01-F10 were authored for this probe (10 new functions); no "
            "W01-W05 contract is reused for the claim.",
            "Single deterministic seed; no repeat-variance study.",
            "Z3 QF_BV equivalence and CBMC acceptance are trusted-oracle claims over the "
            "analyst-authored contracts; prompt fidelity is inherited from the contracts.",
        ],
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.out)
    print("SUMMARY", json.dumps(summary))
    return 0 if gate_met else 1


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SomaSynth v0.1 fresh-10 preregistered CEGIS")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--validation-out", default=str(VALIDATION_PATH))
    ap.add_argument("--protocol", default=str(PROTOCOL_PATH))
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--cbmc-timeout", type=int, default=None)
    args = ap.parse_args(argv)
    if z3 is None:
        print("z3 unavailable: %r" % (Z3_IMPORT_ERROR,), file=sys.stderr)
        return 2
    if args.validate:
        return run_validation(args)
    if args.run:
        return run_synthesis(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

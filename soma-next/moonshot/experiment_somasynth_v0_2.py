#!/usr/bin/env python3
"""SomaSynth v0.2 REPAIR -- non-answer-revealing contracts + transcription control.

Fresh 6-task set V01-V06.  Every contract is a relational / quantified CHARACTERISATION
of the answer (ordering, divisibility/minimality, byte-for-byte relation, permutation,
existence of k with x == 2^k), not a `return_value == <answer expression>` equality.

Stages (the protocol is written & sealed BEFORE any stage here is run):

  --validate  CBMC-discharge the 6 reference bodies with the frozen SomaWitness scorer,
              run the independent Python oracle boundary+random C harness against the
              compiled references, and require a trivial mutant to be REJECTED.
  --control   the mandatory ANTI-TRIVIALITY control: a syntactic
              postcondition-transcription probe harvests candidate bodies from the frozen
              ensures text (direct `__CPROVER_return_value == EXPR` disjuncts, and
              `COND ==> __CPROVER_return_value == EXPR` guard-return chains), compiles
              them into the frozen prefix+suffix and sends them to the same CBMC scorer.
              The control PASSES only if zero of those candidates is ACCEPTED.
  --run       requires the sealed protocol (sha256 of tasks + script), runs CEGIS on
              V01-V06 (hand-written sketch families, Z3 QF_BV full-input equivalence,
              counterexample feedback), then frozen CBMC + oracle boundary harness; also
              recomputes the transcription control and puts both into the receipt/gate.

No LLM, no GPU.  Writes only the explicit --out / --validation-out / --control-out paths.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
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
TASKS_PATH = HERE / "somasynth_v0_2_tasks.json"
PROTOCOL_PATH = HERE / "somasynth_v0_2_protocol.json"
VALIDATION_PATH = HERE / "somasynth_v0_2_reference_validation.json"
CONTROL_PATH = HERE / "somasynth_v0_2_transcription_control.json"
OUT_PATH = HERE / "somasynth_v0_2_results.json"
DESIGN = "docs/soma-journal/SOMASYNTH_V0_2_REPAIR_DESIGN_2026-12-21.md"

SEED = 20261223
BUDGET_S = 600.0
CBMC_TIMEOUT = 120
MAX_CHECKS_PER_ROUND = 12

M32 = (1 << 32) - 1
I32MIN = -(1 << 31)
I32MAX = (1 << 31) - 1

try:
    import z3
    Z3_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    z3 = None
    Z3_IMPORT_ERROR = repr(exc)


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


def _run(cmd, timeout=120.0):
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


# --------------------------------------------------------------------------- #
# independent Python spec oracle (written from the NL specs, not from bodies)
# --------------------------------------------------------------------------- #
def oracle_V01(t):
    x = t[0]
    return x + ((8 - (x % 8)) % 8)


def oracle_V02(t):
    a, b = t
    return (a + b + 1) // 2


def oracle_V03(t):
    x = t[0]
    return 1 if (x != 0 and (x & (x - 1)) == 0) else 0


def oracle_V04(t):
    return tuple(sorted(t))


def oracle_V05(t):
    x = t[0]
    return int.from_bytes(x.to_bytes(4, "big")[::-1], "big")


def oracle_V06(t):
    return max(t)


ORACLES = {"V01": oracle_V01, "V02": oracle_V02, "V03": oracle_V03,
           "V04": oracle_V04, "V05": oracle_V05, "V06": oracle_V06}


def pre_ok(tid, t):
    if tid == "V01":
        return 0 <= t[0] <= 4294967288
    return True


def random_test(tid, rng):
    if tid == "V01":
        return (rng.randint(0, 4294967288),)
    if tid == "V02":
        return (rng.randint(0, M32), rng.randint(0, M32))
    if tid == "V03":
        return (rng.randint(0, M32),)
    if tid == "V04":
        return tuple(rng.randint(I32MIN, I32MAX) for _ in range(3))
    if tid == "V05":
        return (rng.randint(0, M32),)
    if tid == "V06":
        return tuple(rng.randint(0, M32) for _ in range(3))
    raise KeyError(tid)


NAMED = {
    "V01": [(0,), (1,), (7,), (8,), (9,), (15,), (16,), (17,), (24,), (25,), (31,),
            (32,), (0xFFFFFFF1,), (0xFFFFFFF7,), (0xFFFFFFF8,), (0xFFFFFFF0,),
            (12345,), (12344,)],
    "V02": [(0, 0), (1, 1), (1, 2), (2, 3), (2, 2), (0, 1), (1, 0), (M32, M32),
            (M32, 0), (0, M32), (M32, 1), (1, M32), (M32, M32 - 1),
            (0x80000000, 0x80000000), (123456789, 987654321),
            (0x7FFFFFFF, 0x80000000)],
    "V03": [(0,), (1,), (2,), (3,), (4,), (7,), (8,), (9,), (15,), (16,), (31,),
            (32,), (0x80000000,), (M32,), (0x7FFFFFFF,), (1 << 30,)],
    "V04": [(0, 0, 0), (1, 2, 3), (3, 2, 1), (3, 1, 2), (2, 3, 1), (2, 1, 3), (1, 3, 2),
            (-1, -2, -3), (I32MIN, 0, I32MAX), (I32MIN, I32MIN, I32MAX),
            (I32MAX, I32MAX, 0), (5, 5, 1), (-7, 0, -7), (2147483640, I32MIN, 7)],
    "V05": [(0,), (1,), (0xFF,), (0x100,), (0x12345678,), (M32,), (0x80000000,),
            (0xDEADBEEF,), (0x01020304,), (0xFF0000FF,), (0x00FF00FF,)],
    "V06": [(0, 0, 0), (1, 2, 3), (3, 2, 1), (M32, 0, 1), (M32, M32, M32),
            (0, M32, 1), (1, 0, M32), (7, 7, 7), (123, 456, 789),
            (0x7FFFFFFF, 0x80000000, 0)],
}


def boundary_vectors(tid, n_random=64):
    rng = __import__("random").Random(SEED + 313 * (int(tid[1:]) + 1))
    vecs = []
    for t in NAMED[tid]:
        if pre_ok(tid, t):
            vecs.append((tuple(t), ORACLES[tid](t)))
    while len(vecs) < len(NAMED[tid]) + n_random:
        t = random_test(tid, rng)
        vecs.append((tuple(t), ORACLES[tid](t)))
    return vecs


# --------------------------------------------------------------------------- #
# Z3 QF_BV helpers and full-input equivalence checks
# --------------------------------------------------------------------------- #
def _bv32(v):
    return z3.BitVecVal(v % (1 << 32), 32)


def _bv64(v):
    return z3.BitVecVal(v % (1 << 64), 64)


def _z3check(solver, timeout_ms):
    solver.set(timeout=timeout_ms)
    t0 = time.monotonic()
    r = solver.check()
    return r, round(time.monotonic() - t0, 4)


# ---------------- V01 align_up_8_u32 ----------------
def v01_candidates():
    out = []
    for C in range(0, 16):
        for K in range(1, 6):
            out.append(("andmask", C, K))
            out.append(("shift", C, K))
    for C in range(0, 16):
        for D in (2, 4, 8, 16, 32):
            out.append(("divmul", C, D))
    for D in (2, 4, 8, 16, 32):
        out.append(("remneg", 0, D))
        out.append(("remcomp", 0, D))
    return out


def v01_eval(p, t):
    kind, C, K = p
    x = t[0] & M32
    if kind == "andmask":
        return (x + C) & ((M32 << K) & M32)
    if kind == "shift":
        return (((x + C) & M32) >> K) << K
    if kind == "divmul":
        return (((x + C) & M32) // K) * K & M32
    if kind == "remneg":
        return (x + (((0 - x) & M32) % K)) & M32
    if kind == "remcomp":
        return (x + ((K - (x % K)) % K)) & M32
    raise KeyError(kind)


def v01_emit(p):
    kind, C, K = p
    if kind == "andmask":
        return "  return (x + %du) & 0x%08Xu;\n" % (C, (M32 << K) & M32)
    if kind == "shift":
        return "  return ((x + %du) >> %d) << %d;\n" % (C, K, K)
    if kind == "divmul":
        return "  return ((x + %du) / %du) * %du;\n" % (C, K, K)
    if kind == "remneg":
        return "  return x + (0u - x) %% %du;\n" % K
    if kind == "remcomp":
        return "  return x + (%du - (x %% %du)) %% %du;\n" % (K, K, K)
    raise KeyError(kind)


def v01_verify(p, timeout_ms=60000):
    x = z3.BitVec("x", 32)
    kind, C, K = p
    if kind == "andmask":
        e = (x + _bv32(C)) & _bv32((M32 << K) & M32)
    elif kind == "shift":
        e = z3.LShR(x + _bv32(C), K) << K
    elif kind == "divmul":
        e = z3.UDiv(x + _bv32(C), _bv32(K)) * _bv32(K)
    elif kind == "remneg":
        e = x + z3.URem(_bv32(0) - x, _bv32(K))
    elif kind == "remcomp":
        e = x + z3.URem(_bv32(K) - z3.URem(x, _bv32(K)), _bv32(K))
    else:
        raise KeyError(kind)
    post = z3.And(z3.UGE(e, x), z3.URem(e, _bv32(8)) == _bv32(0),
                  z3.ULT(e - x, _bv32(8)))
    s = z3.Solver()
    s.add(z3.ULE(x, _bv32(4294967288)))
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_long(),), dt
    return r, None, dt


# ---------------- V02 avg_ceil_u32 ----------------
V02_KINDS = ["or_xor", "and_xor_lowbit", "shift_or_lowbit", "sum_shift"]


def v02_candidates():
    return [(k, K) for k in range(4) for K in range(32)]


def v02_eval(p, t):
    k, K = p
    a, b = t[0] & M32, t[1] & M32
    if k == 0:
        return ((a | b) - ((a ^ b) >> K)) & M32
    if k == 1:
        return ((a & b) + ((a ^ b) >> K) + ((a ^ b) & 1)) & M32
    if k == 2:
        return ((a >> K) + (b >> K) + ((a | b) & 1)) & M32
    if k == 3:
        return (((a + b + 1) & M32) >> K) & M32
    raise KeyError(k)


def v02_emit(p):
    k, K = p
    if k == 0:
        return "  return (a | b) - ((a ^ b) >> %d);\n" % K
    if k == 1:
        return "  return (a & b) + ((a ^ b) >> %d) + ((a ^ b) & 1u);\n" % K
    if k == 2:
        return "  return (a >> %d) + (b >> %d) + ((a | b) & 1u);\n" % (K, K)
    if k == 3:
        return "  return (a + b + 1u) >> %d;\n" % K
    raise KeyError(k)


def v02_verify(p, timeout_ms=60000):
    k, K = p
    a, b = z3.BitVecs("a b", 32)
    if k == 0:
        e = (a | b) - z3.LShR(a ^ b, K)
    elif k == 1:
        e = (a & b) + z3.LShR(a ^ b, K) + ((a ^ b) & _bv32(1))
    elif k == 2:
        e = z3.LShR(a, K) + z3.LShR(b, K) + ((a | b) & _bv32(1))
    elif k == 3:
        e = z3.LShR(a + b + _bv32(1), K)
    else:
        raise KeyError(k)
    s64 = z3.ZeroExt(32, a) + z3.ZeroExt(32, b)
    e64 = z3.ZeroExt(32, e)
    post = z3.And(z3.UGE(e64 * _bv64(2), s64),
                  z3.ULT(e64 * _bv64(2), s64 + _bv64(2)),
                  z3.ULE(e64, _bv64(M32)))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_long(), m.eval(b).as_long()), dt
    return r, None, dt


# ---------------- V03 is_pow2_u32 (quantified contract, unrolled for Z3) ----------------
def _v03_cond_py(i, x):
    m = M32
    if i == 0:
        return x != 0 and (x & ((x - 1) & m)) == 0
    if i == 1:
        return x != 0 and (x & ((0 - x) & m)) == x
    if i == 2:
        return x != 0 and (x & ((~x + 1) & m)) == x
    if i == 3:
        return x != 0 and (((x - 1) & m) & x) == 0
    if i == 4:
        return x != 0 and (x ^ ((x - 1) & m)) == (((x << 1) - 1) & m)
    if i == 5:
        return x != 0 and (x | ((x - 1) & m)) == (((x << 1) - 1) & m)
    if i == 6:
        return x == 1 or (x > 1 and (x & ((x - 1) & m)) == 0)
    if i == 7:
        return ((x & ((x - 1) & m)) == 0) and x != 0
    if i == 8:
        return x != 0 and (x & ((x - 1) & m)) == 0 and x <= 0x80000000
    if i == 9:
        return x > 0 and (x & ((x - 1) & m)) == 0
    raise KeyError(i)


def _v03_cond_z3(i, x):
    one, zero = _bv32(1), _bv32(0)
    if i == 0:
        return z3.And(x != zero, (x & (x - one)) == zero)
    if i == 1:
        return z3.And(x != zero, (x & (zero - x)) == x)
    if i == 2:
        return z3.And(x != zero, (x & (~x + one)) == x)
    if i == 3:
        return z3.And(x != zero, ((x - one) & x) == zero)
    if i == 4:
        return z3.And(x != zero, (x ^ (x - one)) == ((x << 1) - one))
    if i == 5:
        return z3.And(x != zero, (x | (x - one)) == ((x << 1) - one))
    if i == 6:
        return z3.Or(x == one, z3.And(z3.UGT(x, one), (x & (x - one)) == zero))
    if i == 7:
        return z3.And((x & (x - one)) == zero, x != zero)
    if i == 8:
        return z3.And(x != zero, (x & (x - one)) == zero, z3.ULE(x, _bv32(0x80000000)))
    if i == 9:
        return z3.And(z3.UGT(x, zero), (x & (x - one)) == zero)
    raise KeyError(i)


def _v03_text(i):
    return [
        "(x != 0u) && ((x & (x - 1u)) == 0u)",
        "(x != 0u) && ((x & (0u - x)) == x)",
        "(x != 0u) && ((x & (~x + 1u)) == x)",
        "(x != 0u) && ((((x - 1u) & x)) == 0u)",
        "(x != 0u) && ((x ^ (x - 1u)) == ((x << 1) - 1u))",
        "(x != 0u) && ((x | (x - 1u)) == ((x << 1) - 1u))",
        "(x == 1u) || ((x > 1u) && ((x & (x - 1u)) == 0u))",
        "((x & (x - 1u)) == 0u) && (x != 0u)",
        "(x != 0u) && ((x & (x - 1u)) == 0u) && (x <= 0x80000000u)",
        "(x > 0u) && ((x & (x - 1u)) == 0u)",
    ][i]


def v03_candidates():
    return list(range(10))


def v03_eval(p, t):
    return 1 if _v03_cond_py(p, t[0] & M32) else 0


def v03_emit(p):
    return "  return %s ? 1 : 0;\n" % _v03_text(p)


def v03_verify(p, timeout_ms=60000):
    x = z3.BitVec("x", 32)
    e = z3.If(_v03_cond_z3(p, x), _bv32(1), _bv32(0))
    pow2 = z3.Or([x == _bv32(1 << k) for k in range(32)])
    P = z3.And(x != _bv32(0), pow2)
    post = z3.And(z3.Or(e == _bv32(0), e == _bv32(1)),
                  z3.Implies(e == _bv32(1), P),
                  z3.Implies(e != _bv32(1), z3.Not(P)))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_long(),), dt
    return r, None, dt


# ---------------- V04 sort3_i32 (pointer contract; model three cells) ----------------
V04_PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
V04_PERMS = list(itertools.permutations((0, 1, 2)))


def v04_candidates():
    return [tuple(s) for s in itertools.product(range(6), repeat=3)]


def v04_apply(seq, vals):
    v = list(vals)
    for pi in seq:
        i, j = V04_PAIRS[pi]
        if v[i] > v[j]:
            v[i], v[j] = v[j], v[i]
    return tuple(v)


def v04_eval(p, t):
    return v04_apply(p, t)


def v04_emit(p):
    lines = ["  int32_t x0 = *a;", "  int32_t x1 = *b;", "  int32_t x2 = *c;"]
    for pi in p:
        i, j = V04_PAIRS[pi]
        lines.append("  if (x%d > x%d) { int32_t tt = x%d; x%d = x%d; x%d = tt; }"
                     % (i, j, i, i, j, j))
    lines += ["  *a = x0;", "  *b = x1;", "  *c = x2;"]
    return "\n".join(lines) + "\n"


def v04_verify(p, timeout_ms=60000):
    a, b, c = [z3.BitVec(n, 32) for n in ("a", "b", "c")]
    v = [a, b, c]
    for pi in p:
        i, j = V04_PAIRS[pi]
        cond = v[i] > v[j]
        hi = z3.If(cond, v[i], v[j])
        lo = z3.If(cond, v[j], v[i])
        v[i], v[j] = lo, hi
    e = v
    post = z3.And(e[0] <= e[1], e[1] <= e[2],
                  z3.Or([z3.And(e[0] == [a, b, c][q[0]],
                                 e[1] == [a, b, c][q[1]],
                                 e[2] == [a, b, c][q[2]]) for q in V04_PERMS]))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_signed_long(), m.eval(b).as_signed_long(),
                   m.eval(c).as_signed_long()), dt
    return r, None, dt


# ---------------- V05 reverse_bytes_u32 ----------------
V05_PERMS = list(itertools.permutations((0, 8, 16, 24)))


def v05_candidates():
    return list(V05_PERMS)


def v05_eval(p, t):
    x = t[0] & M32
    return sum(((x >> (8 * i)) & 0xFF) << p[i] for i in range(4)) & M32


def v05_emit(p):
    terms = ["(((x >> %d) & 0xFFu) << %d)" % (8 * i, p[i]) for i in range(4)]
    return "  return " + " | ".join(terms) + ";\n"


def v05_verify(p, timeout_ms=60000):
    x = z3.BitVec("x", 32)
    # build from the emitted structure: ((x >> (8*i)) & 0xFF) << p[i]
    parts = [(z3.LShR(x, 8 * i) & _bv32(0xFF)) << p[i] for i in range(4)]
    e = parts[0] | parts[1] | parts[2] | parts[3]
    post = z3.And([((z3.LShR(e, 8 * i)) & _bv32(0xFF)) ==
                   ((z3.LShR(x, 8 * (3 - i))) & _bv32(0xFF)) for i in range(4)])
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(x).as_long(),), dt
    return r, None, dt


# ---------------- V06 max3_u32 ----------------
def v06_candidates():
    out = []
    for shape in (0, 1):
        for perm in itertools.permutations((0, 1, 2)):
            for o1 in range(2):
                for o2 in range(2):
                    out.append((shape, perm, o1, o2))
    return out


def _v06_py(op, p, q):
    return max(p, q) if op == 0 else min(p, q)


def _v06_z3(op, p, q):
    return z3.If(z3.UGE(p, q), p, q) if op == 0 else z3.If(z3.ULE(p, q), p, q)


def v06_eval(p, t):
    shape, perm, o1, o2 = p
    u, v, w = (t[i] for i in perm)
    if shape == 0:
        return _v06_py(o2, _v06_py(o1, u, v), w)
    return _v06_py(o2, u, _v06_py(o1, v, w))


def v06_emit(p):
    shape, perm, o1, o2 = p
    names = ["a", "b", "c"]
    u, v, w = (names[i] for i in perm)
    O = ["umax3", "umin3"]
    if shape == 0:
        return "  return %s(%s(%s, %s), %s);\n" % (O[o2], O[o1], u, v, w)
    return "  return %s(%s, %s(%s, %s));\n" % (O[o2], u, O[o1], v, w)


def v06_verify(p, timeout_ms=60000):
    a, b, c = [z3.BitVec(n, 32) for n in ("a", "b", "c")]
    shape, perm, o1, o2 = p
    vals = (a, b, c)
    u, v, w = (vals[i] for i in perm)
    e = (_v06_z3(o2, _v06_z3(o1, u, v), w) if shape == 0
         else _v06_z3(o2, u, _v06_z3(o1, v, w)))
    post = z3.And(z3.UGE(e, a), z3.UGE(e, b), z3.UGE(e, c),
                  z3.Or(e == a, e == b, e == c))
    s = z3.Solver()
    s.add(z3.Not(post))
    r, dt = _z3check(s, timeout_ms)
    if r == z3.sat:
        m = s.model()
        return r, (m.eval(a).as_long(), m.eval(b).as_long(), m.eval(c).as_long()), dt
    return r, None, dt


# --------------------------------------------------------------------------- #
def build_specs():
    return {
        "V01": {"candidates": v01_candidates(), "eval": v01_eval, "emit": v01_emit,
                "verify": v01_verify, "initial": (13,),
                "family": "alignment forms: (x+C)&maskK, ((x+C)>>K)<<K (K 1..5), "
                          "((x+C)/D)*D (D 2,4,8,16,32), x+(0-x)%D, x+(D-x%D)%D: 250"},
        "V02": {"candidates": v02_candidates(), "eval": v02_eval, "emit": v02_emit,
                "verify": v02_verify, "initial": (1, 2),
                "family": "ceil-average bit identities: (a|b)-((a^b)>>K), "
                          "(a&b)+((a^b)>>K)+((a^b)&1), (a>>K)+(b>>K)+((a|b)&1), "
                          "(a+b+1)>>K; K 0..31: 128"},
        "V03": {"candidates": v03_candidates(), "eval": v03_eval, "emit": v03_emit,
                "verify": v03_verify, "initial": (6,),
                "family": "10 hand-written power-of-two condition templates, "
                          "returned as cond ? 1 : 0: 10"},
        "V04": {"candidates": v04_candidates(), "eval": v04_eval, "emit": v04_emit,
                "verify": v04_verify, "initial": (3, 1, 2),
                "family": "3 compare-exchanges over 6 ordered pairs of 3 local values, "
                          "then write back *a,*b,*c: 6^3 = 216"},
        "V05": {"candidates": v05_candidates(), "eval": v05_eval, "emit": v05_emit,
                "verify": v05_verify, "initial": (0x12345678,),
                "family": "all 24 assignments of the 4 source bytes to the 4 output "
                          "byte positions (shift/mask/OR expression): 24"},
        "V06": {"candidates": v06_candidates(), "eval": v06_eval, "emit": v06_emit,
                "verify": v06_verify, "initial": (1, 2, 3),
                "family": "umax3/umin3 expression trees over a permutation of a,b,c "
                          "(2 shapes x 6 perms x 2 x 2): 48"},
    }


# --------------------------------------------------------------------------- #
# CBMC boundary harness
# --------------------------------------------------------------------------- #
MACRO_SHIM = "\n".join([
    "#define __CPROVER_requires(...)",
    "#define __CPROVER_ensures(...)",
    "#define __CPROVER_assigns(...)",
    "#define __CPROVER_loop_invariant(...)",
    "#define __CPROVER_decreases(...)",
    "#define __CPROVER_is_fresh(...) (1)",
    "#define __CPROVER_old(x) (x)",
    "",
])


def _uarg(a):
    return "%du" % a if a < (1 << 31) else "%dULL" % a


def build_boundary_harness(tid, source, vectors):
    lines = [MACRO_SHIM, source, "#include <stdio.h>", "int main(void) {"]
    if tid == "V04":
        for i, (v, e) in enumerate(vectors):
            lines.append("    { int32_t a = %d, b = %d, c = %d;"
                         % (v[0], v[1], v[2]))
            lines.append("      sort3_i32(&a, &b, &c);")
            lines.append("      if (!(a == %d && b == %d && c == %d)) { printf(\"FAIL V04 "
                         "vec %d: got %%d %%d %%d\\n\", a, b, c); return %d; }"
                         % (e[0], e[1], e[2], i, i + 1))
            lines.append("    }")
    elif tid == "V03":
        lines.append("    { int r;")
        for i, (v, e) in enumerate(vectors):
            lines.append("      r = is_pow2_u32(%du);" % v[0])
            lines.append("      if (r != %d) { printf(\"FAIL V03 vec %d: got %%d\\n\", r);"
                         " return %d; }" % (e, i, i + 1))
        lines.append("    }")
    else:
        fns = {"V01": "align_up_8_u32", "V02": "avg_ceil_u32", "V05": "reverse_bytes_u32",
               "V06": "max3_u32"}
        lines.append("    { uint32_t r;")
        for i, (v, e) in enumerate(vectors):
            args = ", ".join(_uarg(a) for a in v)
            lines.append("      r = %s(%s);" % (fns[tid], args))
            lines.append("      if (r != %dULL) { printf(\"FAIL %s vec %d: got %%llu "
                         "want %%llu\\n\", (unsigned long long)r, "
                         "(unsigned long long)%dULL); return %d; }"
                         % (e, tid, i, e, i + 1))
        lines.append("    }")
    lines.append("    printf(\"PASS %d vectors\\n\");" % len(vectors))
    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def run_boundary(tid, source, scratch, timeout=120):
    vectors = boundary_vectors(tid)
    harness = build_boundary_harness(tid, source, vectors)
    work = scratch / ("boundary_" + tid)
    work.mkdir(parents=True, exist_ok=True)
    cfile = work / (tid + "_boundary.c")
    exe = work / (tid + "_boundary")
    cfile.write_text(harness, encoding="utf-8")
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    rec = {"vectors": len(vectors), "compiler": cc, "status": "ERROR"}
    comp = _run([cc, "-std=c99", "-O1", "-Wall", "-Wextra",
                 "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 str(cfile), "-o", str(exe)], timeout=timeout)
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


def tool_versions():
    v = {"python": sys.version.split()[0], "platform": sys.platform,
         "z3_python": z3.get_version_string() if z3 is not None else None}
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
# transcription control (anti-triviality, mandatory)
# --------------------------------------------------------------------------- #
def _extract_ensures(text):
    out = []
    key = "__CPROVER_ensures("
    i = 0
    while True:
        j = text.find(key, i)
        if j < 0:
            break
        k = j + len(key)
        depth = 1
        start = k
        while k < len(text) and depth > 0:
            if text[k] == "(":
                depth += 1
            elif text[k] == ")":
                depth -= 1
            k += 1
        out.append(text[start:k - 1])
        i = k
    return out


def _strip_outer(s):
    s = s.strip()
    while True:
        if not (s.startswith("(") and s.endswith(")")):
            return s
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i != len(s) - 1:
                ok = False
                break
        if not ok:
            return s
        s = s[1:-1].strip()


def _split_top(expr, sep):
    out = []
    depth = 0
    start = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and expr.startswith(sep, i):
            out.append(expr[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    out.append(expr[start:])
    return out


def transcription_candidates(task):
    """Harvest candidate bodies from the frozen ensures text only (no oracle, no search)."""
    res = []
    for clause in _extract_ensures(task["prefix"]):
        for disj in _split_top(clause, "||"):
            s = _strip_outer(disj)
            m = re.match(r"^__CPROVER_return_value\s*==\s*(.+)$", s, re.S)
            if m:
                res.append("  return (%s);" % m.group(1).strip())
        if "__CPROVER_forall" not in clause and "__CPROVER_exists" not in clause:
            imp = _split_top(clause, "==>")
            if len(imp) == 2:
                cond = _strip_outer(imp[0])
                rhs = _strip_outer(imp[1])
                m = re.match(r"^__CPROVER_return_value\s*==\s*(.+)$", rhs, re.S)
                if m:
                    res.append("  if (%s) return (%s);" % (cond, m.group(1).strip()))
    # dedupe, preserve order
    seen = []
    for x in res:
        if x not in seen:
            seen.append(x)
    return seen


def run_control(scratch, write_path: Optional[Path] = None):
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    recs = []
    total_candidates = 0
    total_accepted = 0
    for t in tasks:
        tid = t["task_id"]
        cands = transcription_candidates(t)
        total_candidates += len(cands)
        crecs = []
        for body in cands:
            src = t["prefix"] + "\n" + body + "\n" + t["suffix"]
            r = get_scorer().score_one(t, src, scratch, timeout=CBMC_TIMEOUT)
            crecs.append({"body": body, "verdict": r.get("verdict"),
                          "properties_total": r.get("properties_total"),
                          "properties_failed": r.get("properties_failed")})
            if r.get("verdict") == "ACCEPTED":
                total_accepted += 1
        recs.append({"task_id": tid, "name": t["name"],
                     "n_transcription_candidates": len(cands),
                     "candidates": crecs,
                     "accepted": sum(1 for c in crecs if c["verdict"] == "ACCEPTED")})
    out = {
        "schema": "soma.somasynth.v0_2.transcription_control/1",
        "created_utc": utcnow(),
        "label": "MANDATORY ANTI-TRIVIALITY CONTROL - postcondition-transcription probe",
        "description": ("Harvest a candidate body purely syntactically from the frozen "
                        "ensures text: for every top-level || disjunct of the form "
                        "`__CPROVER_return_value == EXPR` emit `return (EXPR);`, and for "
                        "every clause `COND ==> __CPROVER_return_value == EXPR` emit "
                        "`if (COND) return (EXPR);`. Compile with the frozen prefix+suffix "
                        "and send to the frozen CBMC scorer. No oracle, no search."),
        "tasks_path": str(TASKS_PATH), "tasks_sha256": sha256_file(TASKS_PATH),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "records": recs,
        "summary": {
            "total_candidates": total_candidates,
            "tasks_with_candidates": sum(1 for r in recs
                                         if r["n_transcription_candidates"] > 0),
            "accepted_total": total_accepted,
            "control_pass_zero_accepted": total_accepted == 0,
            "n_tasks": len(recs),
        },
    }
    if write_path is not None:
        Path(write_path).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# validation (reference/oracle/mutant)
# --------------------------------------------------------------------------- #
def run_validation(args):
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    tmp = tempfile.TemporaryDirectory(prefix="v02_validate_")
    scratch = Path(tmp.name)
    records = []
    try:
        for t in tasks:
            tid = t["task_id"]
            ref_src = t["prefix"] + "\n" + t["reference_body"] + "\n" + t["suffix"]
            ref = get_scorer().score_one(t, ref_src, scratch, timeout=CBMC_TIMEOUT)
            br = run_boundary(tid, ref_src, scratch)
            mut_body = ("  (void)a; (void)b; (void)c;\n" if tid == "V04" else "  return 0;\n")
            mut_src = t["prefix"] + "\n" + mut_body + "\n" + t["suffix"]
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
                "known_bad_body": mut_body.strip(),
                "known_bad_cbmc_verdict": mut.get("verdict"),
                "known_bad_boundary_status": mut_br.get("status"),
                "precondition_ok_on_all_vectors": all(pre_ok(tid, v) for v, _ in
                                                      boundary_vectors(tid)),
            }
            records.append(rec)
            print("[validate]", tid, rec["reference_cbmc_verdict"],
                  rec["reference_boundary"]["status"], "mutant:",
                  rec["known_bad_cbmc_verdict"], rec["known_bad_boundary_status"], flush=True)
    finally:
        tmp.cleanup()

    refs_ok = all(r["reference_cbmc_verdict"] == "ACCEPTED" for r in records)
    bound_ok = all(r["reference_boundary"]["status"] == "PASS" for r in records)
    mut_ok = all(r["known_bad_cbmc_verdict"] == "REJECTED" for r in records)
    out = {
        "schema": "soma.somasynth.v0_2.reference_validation/1",
        "created_utc": utcnow(),
        "tasks_path": str(TASKS_PATH), "tasks_sha256": sha256_file(TASKS_PATH),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "tool_versions": tool_versions(),
        "records": records,
        "summary": {
            "n_tasks": len(records),
            "references_accepted": sum(r["reference_cbmc_verdict"] == "ACCEPTED"
                                       for r in records),
            "oracle_boundary_pass": sum(r["reference_boundary"]["status"] == "PASS"
                                        for r in records),
            "known_bad_rejected": sum(r["known_bad_cbmc_verdict"] == "REJECTED"
                                      for r in records),
            "all_reference_cbmc_ok": refs_ok,
            "all_oracle_boundary_ok": bound_ok,
            "all_known_bad_rejected": mut_ok,
            "validation_ok": refs_ok and bound_ok and mut_ok,
        },
    }
    Path(args.validation_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.validation_out, json.dumps(out["summary"]))
    return 0 if out["summary"]["validation_ok"] else 1


# --------------------------------------------------------------------------- #
# CEGIS
# --------------------------------------------------------------------------- #
def cegis(tid, spec, budget_s, deadline):
    t_start = time.monotonic()
    oracle = ORACLES[tid]
    tests = [spec["initial"]]
    stats = {"family": spec["family"], "family_size": len(spec["candidates"]),
             "initial_tests": len(tests), "cegis_rounds": 0,
             "counterexamples_added": 0, "z3_calls": 0, "z3_sat": 0, "z3_unsat": 0,
             "z3_unknown": 0, "z3_check_seconds": 0.0, "test_filter_seconds": 0.0}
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
        new_cex = []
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
                stats["params"] = (list(p) if isinstance(p, (list, tuple)) else p)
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
# sealed run
# --------------------------------------------------------------------------- #
def run_synthesis(args):
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    if protocol.get("schema") != "soma.somasynth.v0_2.protocol/1":
        print("bad protocol schema", file=sys.stderr)
        return 3
    checks = {
        "tasks_sha256": sha256_file(TASKS_PATH) == protocol["files"]["tasks"]["sha256"],
        "script_sha256": sha256_file(Path(__file__).resolve()) == protocol["files"]["script"]["sha256"],
    }
    if not all(checks.values()):
        print("PROTOCOL HASH MISMATCH", checks, file=sys.stderr)
        return 3
    validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
    validation_ok = bool(validation.get("summary", {}).get("validation_ok"))

    seed = int(protocol.get("seed", SEED))
    budget_s = float(args.budget_s if args.budget_s is not None
                     else protocol.get("budget_s_per_task", BUDGET_S))
    cbmc_timeout = int(args.cbmc_timeout if args.cbmc_timeout is not None
                       else protocol.get("cbmc_timeout_s", CBMC_TIMEOUT))

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    by = {t["task_id"]: t for t in tasks}
    only = ([x.strip() for x in args.only.split(",") if x.strip()] if args.only
            else list(by))
    specs = build_specs()
    records = []
    t_run = time.monotonic()
    tmp = tempfile.TemporaryDirectory(prefix="v02_run_")
    scratch = Path(tmp.name)
    try:
        for tid in only:
            t = by[tid]
            rec = {"task_id": tid, "name": t["name"], "fn": t["fn"],
                   "backend": t.get("backend")}
            print("[%s] synthesizing ..." % tid, flush=True)
            syn = cegis(tid, specs[tid], budget_s, time.monotonic() + budget_s)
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
            print("[%s] synthesized in %s s; CBMC ..." % (tid,
                  rec["synthesis"].get("wall_seconds")), flush=True)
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
        control = run_control(scratch)
        # write the control receipt too (same deterministic content)
        Path(CONTROL_PATH).write_text(json.dumps(control, indent=2) + "\n", encoding="utf-8")
    finally:
        tmp.cleanup()

    verified = [r["task_id"] for r in records
                if r.get("status") == "SYNTHESIZED_CBMC_VERIFIED"]
    complete = len(records) == 6 and set(only) == set(by)
    threshold = int(protocol.get("gate", {}).get("go_threshold", 3))
    control_pass = bool(control["summary"]["control_pass_zero_accepted"])
    gate_met = bool(complete and len(verified) >= threshold and control_pass
                    and validation_ok)
    summary = {
        "n_tasks": len(records), "complete": complete,
        "verified_count": len(verified), "verified_ids": verified,
        "validation_ok": validation_ok,
        "transcription_control": control["summary"],
        "gate": {"rule": protocol.get("gate", {}).get("rule"),
                 "go_threshold": threshold, "gate_met": gate_met,
                 "decision": ("REPAIR_FEASIBLE" if gate_met else "REPAIR_NOT_MET")},
        "run_seconds": round(time.monotonic() - t_run, 2),
        "seed": seed, "budget_s_per_task": budget_s,
        "cbmc_timeout_s": cbmc_timeout,
        "created_utc": utcnow(),
        "manual_per_input_patches_total": 0,
        "note": ("SomaSynth v0.2 repair: contract-guided completion in hand-written "
                 "families, relational/quantified contracts, mandatory transcription "
                 "control. Feasibility only; not a capability claim."),
    }
    result = {
        "schema": "soma.somasynth.v0_2.results/1",
        "created_utc": utcnow(),
        "design": DESIGN,
        "protocol": {"path": str(args.protocol),
                     "sha256": sha256_file(Path(args.protocol)),
                     "sealed_utc": protocol.get("sealed_utc")},
        "protocol_hash_checks": checks,
        "inputs": {"tasks_path": str(TASKS_PATH),
                   "tasks_sha256": sha256_file(TASKS_PATH),
                   "validation_sha256": sha256_file(VALIDATION_PATH),
                   "control_sha256": sha256_file(CONTROL_PATH)},
        "tool_versions": tool_versions(),
        "seed": seed, "budget_s_per_task": budget_s,
        "records": records,
        "transcription_control": control,
        "summary": summary,
        "limits": [
            "Hand-written sketch families: contract-guided completion, not open-ended "
            "program synthesis.",
            "Protocol/tasks were sealed before any synthesis run (no pre-seal smoke).",
            "Contracts are analyst-authored relational/quantified characterisations; "
            "prompt fidelity is inherited.",
            "Single deterministic seed; no variance study; tiny loop-free contracts.",
        ],
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.out)
    print("SUMMARY", json.dumps(summary))
    return 0 if gate_met else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="SomaSynth v0.2 repair (relational contracts)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--validation-out", default=str(VALIDATION_PATH))
    ap.add_argument("--control-out", default=str(CONTROL_PATH))
    ap.add_argument("--protocol", default=str(PROTOCOL_PATH))
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--cbmc-timeout", type=int, default=None)
    args = ap.parse_args(argv)
    if z3 is None:
        print("z3 unavailable: %r" % (Z3_IMPORT_ERROR,), file=sys.stderr)
        return 2
    if args.validate:
        return run_validation(args)
    if args.control:
        with tempfile.TemporaryDirectory(prefix="v02_control_") as td:
            out = run_control(Path(td), write_path=Path(args.control_out))
        print("WROTE", args.control_out, json.dumps(out["summary"]))
        return 0 if out["summary"]["control_pass_zero_accepted"] else 1
    if args.run:
        return run_synthesis(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

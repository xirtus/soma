#!/usr/bin/env python3
"""SomaSynth v0 -- contract-first CEGIS synthesis on the SomaWitness W01-W05 contracts.

CPU-only, no model, no GPU.  New mechanism for the post-kill moonshot agenda (priority 3):
the FROZEN SomaWitness contract is the generator's oracle, not an after-the-fact checker.

For each loop-free task in scope (W02, W04, W05) the pipeline is:

  1. a small hand-written SKETCH FAMILY is instantiated over a finite parameter domain
     (all candidates are ordinary C; the holes are the parameters);
  2. a finite test set, whose expected outputs come from an independent Python spec
     oracle written from the prompt wording, prunes the family;
  3. Z3 checks the candidate over EVERY in-precondition input (QF_BV: precondition AND
     candidate != postcondition is UNSAT);
  4. if Z3 returns a counterexample, it is added to the test set and the family is
     filtered again (counterexample-guided inductive synthesis, CEGIS);
  5. the emitted C body is spliced into the FROZEN `prefix` + `suffix` from
     somawitness_v0_trial_tasks.json and scored by the frozen SomaWitness CBMC 6.11.0
     pipeline (`experiment_somawitness_v0_trial.score_one`);
  6. a separate spec-oracle boundary + random-vector harness is compiled and run
     (clang, -fsanitize=undefined -fno-sanitize-recover=all).

The synthesizer reads only task['prefix'], task['suffix'], task['fn'] and the prompt's
contract.  task['reference_body'] is read ONLY after synthesis, to report whether the
machine-derived body happens to equal the human reference text.  It is never an input.

W01 (isqrt16) and W03 (slab_alloc_u32) are loop-bearing.  v0 has no loop-invariant
synthesis component, so they are NOT ATTEMPTED here; this probe's scope is the 3 loop-free
contracts, which is the "2/3 loop-free" branch of the SomaSynth gate.

Usage:
  python3 experiment_somasynth_v0.py                     # run, write the results JSON
  python3 experiment_somasynth_v0.py --budget-s 600 --cbmc-timeout 120
  python3 experiment_somasynth_v0.py --only W02,W04,W05 --out /tmp/x.json

Writes only the --out path.  All CBMC work happens in a temporary directory.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "somawitness_v0_trial_tasks.json"
DEFAULT_OUT = HERE / "somasynth_v0_results.json"
TRIAL_RUNNER = HERE / "experiment_somawitness_v0_trial.py"
SCHEMA = "soma.somasynth.v0.results/1"
DESIGN = "docs/soma-journal/SOMASYNTH_V0_DESIGN_2026-12-21.md"
SEED = 20261221

try:  # z3 is on this host; keep the script importable for --help without it
    import z3
    Z3_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    z3 = None
    Z3_IMPORT_ERROR = repr(exc)


# --------------------------------------------------------------------------- #
# small utilities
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
    """The frozen SomaWitness trial scorer (same CBMC pipeline, unchanged)."""
    global _SCORER
    if _SCORER is None:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import experiment_somawitness_v0_trial as mod  # noqa: WPS433
        _SCORER = mod
    return _SCORER


# --------------------------------------------------------------------------- #
# Independent spec oracle (written from the prompt wording, NOT from a body)
# --------------------------------------------------------------------------- #
def oracle_isqrt16(x: int) -> int:
    return int(math.isqrt(x))


def oracle_biquad(x, x1, x2, y1, y2, b0, b1, b2, a1, a2) -> int:
    acc = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
    v = acc >> 15  # Python >> on int is floor/arithmetic shift
    return 32767 if v > 32767 else (-32768 if v < -32768 else v)


def oracle_slab_alloc(bitmap: int) -> Tuple[int, int]:
    if bitmap == 0xFFFFFFFF:
        return -1, bitmap
    i = 0
    while (bitmap >> i) & 1:
        i += 1
    return i, (bitmap | (1 << i)) & 0xFFFFFFFF


def oracle_sum_multiples(bound: int, k: int) -> int:
    n = (bound - 1) // k
    return k * ((n * (n + 1)) // 2)


def oracle_dot2(a0, a1, x0, x1) -> int:
    return a0 * x0 + a1 * x1


# --------------------------------------------------------------------------- #
# preconditions / test generators
# --------------------------------------------------------------------------- #
W02_NAMES = ["x", "x1", "x2", "y1", "y2", "b0", "b1", "b2", "a1", "a2"]


def w02_acc(v: Dict[str, int]) -> int:
    return (v["b0"] * v["x"] + v["b1"] * v["x1"] + v["b2"] * v["x2"]
            - v["a1"] * v["y1"] - v["a2"] * v["y2"])


def w02_pre(v: Dict[str, int]) -> bool:
    return -(2 ** 31) <= w02_acc(v) <= 2 ** 31 - 1


def w02_random(rng: random.Random) -> Dict[str, int]:
    while True:
        v = {n: rng.randint(-32768, 32767) for n in W02_NAMES}
        if w02_pre(v):
            return v


def w05_pre(t: Tuple[int, int, int, int]) -> bool:
    a0, a1, x0, x1 = t
    return (abs(a0) <= 100000 and abs(a1) <= 100000 and abs(x0) <= 100000
            and abs(x1) <= 100000 and -(2 ** 31) <= a0 * x0 + a1 * x1 <= 2 ** 31 - 1)


def w05_random(rng: random.Random) -> Tuple[int, int, int, int]:
    while True:
        t = tuple(rng.randint(-100000, 100000) for _ in range(4))
        if w05_pre(t):
            return t


U64_MAX = (1 << 64) - 1


def w04_pre(bound: int, k: int) -> bool:
    if k < 1 or bound < 1 or bound > 2 ** 32 - 1:
        return False
    n = (bound - 1) // k
    return (n * (n + 1) // 2) <= U64_MAX // k


def w04_random(rng: random.Random) -> Tuple[int, int]:
    while True:
        b = rng.choice([rng.randint(1, 2 ** 32 - 1), rng.randint(1, 200)])
        k = rng.choice([rng.randint(1, 50), rng.randint(1, max(1, b))])
        if w04_pre(b, k):
            return b, k


# --------------------------------------------------------------------------- #
# Z3 equivalence checks  (precondition AND candidate != postcondition -> UNSAT)
# --------------------------------------------------------------------------- #
def _z3_result(solver, timeout_ms: int):
    solver.set(timeout=timeout_ms)
    t0 = time.monotonic()
    r = solver.check()
    dt = round(time.monotonic() - t0, 4)
    return r, dt


def _sext16(e):
    return z3.SignExt(48, e)  # 16 -> 64 bit


# ---------- W02: biquad_q15_value ----------
def w02_post_and_pre():
    """Z3 exprs for the frozen W02 postcondition/precondition; terms in signed basis."""
    v = {n: z3.BitVec(n, 16) for n in W02_NAMES}
    terms = [_sext16(v["b0"]) * _sext16(v["x"]),
             _sext16(v["b1"]) * _sext16(v["x1"]),
             _sext16(v["b2"]) * _sext16(v["x2"]),
             -_sext16(v["a1"]) * _sext16(v["y1"]),
             -_sext16(v["a2"]) * _sext16(v["y2"])]
    acc = terms[0] + terms[1] + terms[2] + terms[3] + terms[4]
    pre = z3.And(acc >= z3.BitVecVal(-(2 ** 31), 64),
                 acc <= z3.BitVecVal(2 ** 31 - 1, 64))
    return v, terms, acc, pre


def _clamp15_z3(e):
    return z3.If(e > z3.BitVecVal(32767, 32), z3.BitVecVal(32767, 32),
                 z3.If(e < z3.BitVecVal(-32768, 32), z3.BitVecVal(-32768, 32), e))


def verify_w02(c: Tuple[int, ...], s: int, clamped: bool, timeout_ms: int = 60000):
    """Returns (z3 result, counterexample dict or None, seconds)."""
    v, terms, acc, pre = w02_post_and_pre()
    post = _clamp15_z3(z3.Extract(31, 0, acc) >> 15)
    e = z3.Extract(31, 0, sum(ci * ti for ci, ti in zip(c, terms))) >> s
    cand = _clamp15_z3(e) if clamped else e
    solver = z3.Solver()
    solver.add(pre)
    solver.add(cand != post)
    r, dt = _z3_result(solver, timeout_ms)
    if r == z3.sat:
        m = solver.model()
        cex = {n: m.eval(v[n]).as_signed_long() for n in W02_NAMES}
        return r, cex, dt
    return r, None, dt


# ---------- W05: dot2_i32_exact ----------
def verify_w05(c: List[int], timeout_ms: int = 60000):
    a0, a1, x0, x1 = [z3.BitVec(n, 32) for n in ("a0", "a1", "x0", "x1")]
    S = lambda e: z3.SignExt(32, e)  # noqa: E731
    p00, p01, p10, p11 = S(a0) * S(x0), S(a0) * S(x1), S(a1) * S(x0), S(a1) * S(x1)
    acc = S(a0) * S(x0) + S(a1) * S(x1)
    pre = z3.And(a0 >= -100000, a0 <= 100000, a1 >= -100000, a1 <= 100000,
                 x0 >= -100000, x0 <= 100000, x1 >= -100000, x1 <= 100000,
                 acc >= z3.BitVecVal(-(2 ** 31), 64),
                 acc <= z3.BitVecVal(2 ** 31 - 1, 64))
    t = c[0] * p00 + c[1] * p01 + c[2] * p10 + c[3] * p11 + z3.BitVecVal(c[4], 64)
    cand = z3.Extract(31, 0, t)
    post = z3.Extract(31, 0, acc)
    solver = z3.Solver()
    solver.add(pre)
    solver.add(cand != post)
    r, dt = _z3_result(solver, timeout_ms)
    if r == z3.sat:
        m = solver.model()
        cex = tuple(m.eval(z).as_signed_long() for z in (a0, a1, x0, x1))
        return r, cex, dt
    return r, None, dt


# ---------- W04: sum_multiples_below_u64 ----------
def _bv64(x: int):
    return z3.BitVecVal(x % (1 << 64), 64)


def w04_z3_pre_and_post():
    b, k = z3.BitVecs("bound k", 64)
    n0 = z3.UDiv(b - _bv64(1), k)
    post = k * z3.UDiv(n0 * (n0 + _bv64(1)), _bv64(2))
    pre = z3.And(z3.UGE(k, _bv64(1)), z3.UGE(b, _bv64(1)), z3.ULE(b, _bv64(2 ** 32 - 1)),
                 z3.ULE(z3.UDiv(n0 * (n0 + _bv64(1)), _bv64(2)), z3.UDiv(_bv64(U64_MAX), k)))
    return b, k, pre, post


def w04_candidate_z3(b, k, p: Tuple[int, int, int, int, str]):
    A, B, C, D, mm = p
    n = z3.UDiv(b + _bv64(A), k + _bv64(B))
    q = z3.UDiv(n * (n + _bv64(C)), _bv64(D))
    mv = {"k": k, "n": n, "bound": b, "1": _bv64(1), "2": _bv64(2)}[mm]
    return q * mv


def verify_w04(p: Tuple[int, int, int, int, str], timeout_ms: int = 60000):
    b, k, pre, post = w04_z3_pre_and_post()
    cand = w04_candidate_z3(b, k, p)
    solver = z3.Solver()
    solver.add(pre)
    solver.add(cand != post)
    r, dt = _z3_result(solver, timeout_ms)
    if r == z3.sat:
        m = solver.model()
        cex = (m.eval(b).as_long(), m.eval(k).as_long())
        return r, cex, dt
    return r, None, dt


# --------------------------------------------------------------------------- #
# W02 synthesizer: candidate universe over (unit coefficients, shift, clamp)
# --------------------------------------------------------------------------- #
W02_SHIFTS = list(range(32))
W02_COEFFS = list(itertools.product((-1, 0, 1), repeat=5))


def w02_test_ok(cand: Tuple[Tuple[int, ...], int, bool], t: Dict[str, int]) -> bool:
    c, s, clamped = cand
    p = (t["b0"] * t["x"], t["b1"] * t["x1"], t["b2"] * t["x2"],
         -t["a1"] * t["y1"], -t["a2"] * t["y2"])
    a = sum(ci * pi for ci, pi in zip(c, p))
    v = (a >> s)
    if clamped:
        v = 32767 if v > 32767 else (-32768 if v < -32768 else v)
    return v == oracle_biquad(**t)


def synth_w02(budget_s: float, deadline: float) -> dict:
    t_start = time.monotonic()
    stats = {"family": "5 unit coefficients in {-1,0,1}; shift s in 0..31; clamp15 on/off",
             "family_size": len(W02_COEFFS) * len(W02_SHIFTS) * 2,
             "initial_tests": 0, "cegis_rounds": 0, "counterexamples_added": 0,
             "z3_calls": 0, "z3_sat": 0, "z3_unsat": 0, "z3_unknown": 0,
             "z3_check_seconds": 0.0, "test_filter_seconds": 0.0}
    rng = random.Random(SEED)

    # Initial seed: the hardened-185 ORIGINAL biquad vector (x=1000, b0=16384 -> 500).
    # A single seed is intentional: CEGIS then has real counterexample work to do.
    tests = [dict(x=1000, x1=0, x2=0, y1=0, y2=0, b0=16384, b1=0, b2=0, a1=0, a2=0)]
    stats["initial_tests"] = len(tests)

    universe = [(c, s, cl) for s in W02_SHIFTS for c in W02_COEFFS
                for cl in (True, False)]
    candidates = universe
    max_checks_per_round = 12

    while time.monotonic() < deadline:
        stats["cegis_rounds"] += 1
        t0 = time.monotonic()
        candidates = [cand for cand in candidates if all(w02_test_ok(cand, t) for t in tests)]
        stats["test_filter_seconds"] += round(time.monotonic() - t0, 4)
        stats["survivors_last_round"] = len(candidates)
        if not candidates:
            return {"found": False, "reason": "no family candidate survives the tests",
                    "stats": stats}

        new_cex: List[Dict[str, int]] = []
        for cand in candidates[:max_checks_per_round]:
            if time.monotonic() >= deadline:
                break
            remaining_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            r, cex, dt = verify_w02(*cand, timeout_ms=min(60000, remaining_ms))
            stats["z3_calls"] += 1
            stats["z3_check_seconds"] = round(stats["z3_check_seconds"] + dt, 4)
            if r == z3.unsat:
                stats["z3_unsat"] += 1
                stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
                stats["params"] = {"coefficients_signed_terms": list(cand[0]),
                                   "shift": cand[1], "clamp15": cand[2]}
                return {"found": True, "params": cand, "stats": stats}
            if r == z3.sat:
                stats["z3_sat"] += 1
                if cex not in tests:
                    new_cex.append(cex)
            else:
                stats["z3_unknown"] += 1

        if not new_cex:
            stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
            return {"found": False,
                    "reason": "round produced no new counterexample (timeouts only?)",
                    "stats": stats}
        tests.extend(new_cex)
        stats["counterexamples_added"] += len(new_cex)

    stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
    return {"found": False, "reason": "per-task budget exhausted", "stats": stats}


def emit_w02(c: Tuple[int, ...], s: int, clamped: bool) -> str:
    # signed basis: (b0*x, b1*x1, b2*x2, -a1*y1, -a2*y2)
    raw = ["((int64_t)b0 * x)", "((int64_t)b1 * x1)", "((int64_t)b2 * x2)",
           "((int64_t)a1 * y1)", "((int64_t)a2 * y2)"]
    signs = [1, 1, 1, -1, -1]
    eff = [ci * sg for ci, sg in zip(c, signs)]
    pieces = []
    for e, r in zip(eff, raw):
        if e == 0:
            continue
        pieces.append(("+ " if e == 1 else "- ") + r)
    expr = " ".join(pieces).strip()
    if expr.startswith("+"):
        expr = expr[1:].strip()
    lines = ["  int64_t acc64 = " + (expr if expr else "0") + ";",
             "  int32_t acc = (int32_t)acc64;",
             "  int32_t v = acc >> %d;" % s]
    lines.append("  return clamp15(v);" if clamped else "  return v;")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# W05 synthesizer: Z3 solves the unknown coefficients on the finite tests
# --------------------------------------------------------------------------- #
def w05_solve_coeffs(tests: List[Tuple[int, int, int, int]]):
    """Z3: find integer coefficients c0..c4 in [-2,2] consistent with the tests."""
    cs = [z3.Int("c%d" % i) for i in range(5)]
    solver = z3.Solver()
    for c in cs:
        solver.add(c >= -2, c <= 2)
    for (a0, a1, x0, x1) in tests:
        solver.add(cs[0] * a0 * x0 + cs[1] * a0 * x1 + cs[2] * a1 * x0
                   + cs[3] * a1 * x1 + cs[4] == a0 * x0 + a1 * x1)
    solver.set(timeout=30000)
    t0 = time.monotonic()
    r = solver.check()
    dt = round(time.monotonic() - t0, 4)
    if r == z3.sat:
        m = solver.model()
        return [m.eval(c).as_long() for c in cs], dt
    return None, dt


def synth_w05(budget_s: float, deadline: float) -> dict:
    t_start = time.monotonic()
    stats = {"family": "c0*(a0*x0)+c1*(a0*x1)+c2*(a1*x0)+c3*(a1*x1)+c4, ci in [-2,2]",
             "family_size": 5 ** 5, "initial_tests": 0, "cegis_rounds": 0,
             "counterexamples_added": 0, "z3_param_solves": 0, "z3_param_solve_seconds": 0.0,
             "z3_calls": 0, "z3_sat": 0, "z3_unsat": 0, "z3_unknown": 0,
             "z3_check_seconds": 0.0}
    rng = random.Random(SEED)
    tests = [w05_random(rng)]
    stats["initial_tests"] = len(tests)

    while time.monotonic() < deadline:
        stats["cegis_rounds"] += 1
        c, dt = w05_solve_coeffs(tests)
        stats["z3_param_solves"] += 1
        stats["z3_param_solve_seconds"] = round(stats["z3_param_solve_seconds"] + dt, 4)
        if c is None:
            return {"found": False, "reason": "no coefficients satisfy the tests",
                    "stats": stats}
        remaining_ms = max(1000, int((deadline - time.monotonic()) * 1000))
        r, cex, dt2 = verify_w05(c, timeout_ms=min(60000, remaining_ms))
        stats["z3_calls"] += 1
        stats["z3_check_seconds"] = round(stats["z3_check_seconds"] + dt2, 4)
        if r == z3.unsat:
            stats["z3_unsat"] += 1
            stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
            stats["params"] = {"coefficients": c}
            return {"found": True, "params": c, "stats": stats}
        if r == z3.sat:
            stats["z3_sat"] += 1
            stats["counterexamples_added"] += 1
            tests.append(cex)
            continue
        stats["z3_unknown"] += 1
        stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
        return {"found": False, "reason": "Z3 equivalence check returned unknown",
                "stats": stats}

    stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
    return {"found": False, "reason": "per-task budget exhausted", "stats": stats}


def emit_w05(c: List[int]) -> str:
    raw = ["((int64_t)a0 * x0)", "((int64_t)a0 * x1)",
           "((int64_t)a1 * x0)", "((int64_t)a1 * x1)"]
    terms = []
    for ci, r in zip(c[:4], raw):
        if ci == 0:
            continue
        if ci == 1:
            terms.append("+ " + r)
        elif ci == -1:
            terms.append("- " + r)
        else:
            terms.append("+ %d * %s" % (ci, r))
    if c[4] != 0:
        terms.append("%+d" % c[4])
    expr = " ".join(terms).strip()
    if expr.startswith("+"):
        expr = expr[1:].strip()
    if not expr:
        expr = "0"
    return "  int64_t t = %s;\n  return (int32_t)t;\n" % expr


# --------------------------------------------------------------------------- #
# W04 synthesizer: template enumeration over a closed-form normal-form family
# --------------------------------------------------------------------------- #
W04_FAMILY = [(A, B, C, D, mm)
              for A in (-1, 0, 1) for B in (0, 1) for C in (0, 1, 2)
              for D in (1, 2, 4) for mm in ("k", "n", "bound", "1", "2")]


def w04_eval(p: Tuple[int, int, int, int, str], b: int, k: int) -> int:
    A, B, C, D, mm = p
    n = (b + A) // (k + B)
    q = (n * (n + C)) // D
    return (q * {"k": k, "n": n, "bound": b, "1": 1, "2": 2}[mm]) % (1 << 64)


def synth_w04(budget_s: float, deadline: float) -> dict:
    t_start = time.monotonic()
    stats = {"family": "n=(bound+A)/(k+B); q=n*(n+C)/D; return q*M; "
                      "A in {-1,0,1}, B in {0,1}, C in {0,1,2}, D in {1,2,4}, "
                      "M in {k,n,bound,1,2}",
             "family_size": len(W04_FAMILY), "initial_tests": 0, "cegis_rounds": 0,
             "counterexamples_added": 0, "z3_calls": 0, "z3_sat": 0, "z3_unsat": 0,
             "z3_unknown": 0, "z3_check_seconds": 0.0, "test_filter_seconds": 0.0}
    rng = random.Random(SEED)
    tests = [(10, 3)]  # one seed test; CEGIS derives the rest
    stats["initial_tests"] = len(tests)

    candidates = W04_FAMILY
    max_checks_per_round = 12
    while time.monotonic() < deadline:
        stats["cegis_rounds"] += 1
        t0 = time.monotonic()
        candidates = [p for p in candidates
                      if all(w04_eval(p, b, k) == oracle_sum_multiples(b, k) for b, k in tests)]
        stats["test_filter_seconds"] += round(time.monotonic() - t0, 4)
        stats["survivors_last_round"] = len(candidates)
        if not candidates:
            return {"found": False, "reason": "no family candidate survives the tests",
                    "stats": stats}
        new_cex = []
        for p in candidates[:max_checks_per_round]:
            if time.monotonic() >= deadline:
                break
            remaining_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            r, cex, dt = verify_w04(p, timeout_ms=min(60000, remaining_ms))
            stats["z3_calls"] += 1
            stats["z3_check_seconds"] = round(stats["z3_check_seconds"] + dt, 4)
            if r == z3.unsat:
                stats["z3_unsat"] += 1
                stats["wall_seconds"] = round(time.monotonic() - t_start, 3)
                stats["params"] = {"A": p[0], "B": p[1], "C": p[2], "D": p[3], "M": p[4]}
                return {"found": True, "params": p, "stats": stats}
            if r == z3.sat:
                stats["z3_sat"] += 1
                if cex not in tests:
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


def emit_w04(p: Tuple[int, int, int, int, str]) -> str:
    A, B, C, D, mm = p
    if A == 0:
        bexpr = "bound"
    elif A < 0:
        bexpr = "(bound - %dULL)" % (-A)
    else:
        bexpr = "(bound + %dULL)" % A
    kexpr = "k" if B == 0 else "(k + %dULL)" % B
    if C == 0:
        te = "n * n"
    else:
        te = "n * (n + %dULL)" % C
    ret = {"k": "q * k", "n": "q * n", "bound": "q * bound",
           "1": "q * 1ULL", "2": "q * 2ULL"}[mm]
    return ("  uint64_t n = %s / %s;\n"
            "  uint64_t t = %s;\n"
            "  uint64_t q = t / %dULL;\n"
            "  return %s;\n" % (bexpr, kexpr, te, D, ret))


SYNTHS = {"W02": synth_w02, "W04": synth_w04, "W05": synth_w05}
EMIT = {"W02": emit_w02, "W04": emit_w04, "W05": emit_w05}


# --------------------------------------------------------------------------- #
# Spec-oracle boundary + random vector harness (compiled + run, UBSan on)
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


def boundary_vectors(tid: str, n_random: int = 64) -> List[Tuple[tuple, int]]:
    """(argument tuple, expected output) pairs from the spec oracle.

    The named boundary vectors are adapted from the SomaWitness / Harness-Hardening v1
    lineage (185 clamp vectors, 308 isqrt edges, 300 slab bitmap edges); they are
    re-labelled through the independent Python oracle above, never copied from a body.
    """
    rng = random.Random(SEED + 17)
    out: List[Tuple[tuple, int]] = []

    if tid == "W01":
        # 308 hardened isqrt edges (scaled to u16 by the W01 contract)
        named = [0, 1, 2, 3, 4, 8, 9, 15, 16, 24, 25, 255, 256, 65024, 65025,
                 65534, 65535, 0x7FFF, 0x8000, 0x7F]
        vecs = [((x,), oracle_isqrt16(x)) for x in named]
        while len(vecs) < len(named) + n_random:
            x = rng.randint(0, 65535)
            vecs.append(((x,), oracle_isqrt16(x)))
        return vecs

    if tid == "W03":
        # 300 slab_alloc hardened bitmap edges -> (index, new bitmap)
        named = [0x7FFFFFFF, 0xFFFFFFFE, 0x55555555, 0xAAAAAAAA, 0,
                 0xFFFFFFFF, 0x5, 0xFFFFFFFD, 0xFFFFFFFC, 0x80000000]
        vecs = [((bm,), oracle_slab_alloc(bm)) for bm in named]
        while len(vecs) < len(named) + n_random:
            bm = rng.randint(0, 0xFFFFFFFF)
            vecs.append(((bm,), oracle_slab_alloc(bm)))
        return vecs

    if tid == "W02":
        named = [
            (1000, 0, 0, 0, 0, 16384, 0, 0, 0, 0),     # 185 original vector -> 500
            (32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0),  # 185 positive clamp -> 32767
            (-32768, -32768, 0, 0, 0, 32767, 32767, 0, 0, 0),  # 185 negative clamp -> -32768
            (1, 0, 0, 0, 0, 1, 0, 0, 0, 0),
            (-1, 0, 0, 0, 0, 1, 0, 0, 0, 0),
            (-32768, 0, 0, 0, 0, 32767, 0, 0, 0, 0),
            (32767, 32767, 0, 0, 0, 32767, 1, 0, 0, 0),   # acc = 32767*32768 (clamp edge)
            (32767, 32767, 1, 0, 0, 32767, 1, 32767, 0, 0),  # near the 32768^2 edge
            (-32768, -32768, 0, 0, 0, 32767, 1, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (1234, -2345, 3456, 4567, -5678, 6789, 890, -1011, 1213, -1415),
        ]
        vecs = []
        for v in named:
            d = dict(zip(W02_NAMES, v))
            if w02_pre(d):
                vecs.append((tuple(v), oracle_biquad(*v)))
        while len(vecs) < len(named) + n_random:
            d = w02_random(rng)
            vecs.append((tuple(d[n] for n in W02_NAMES), oracle_biquad(**d)))
        return vecs

    if tid == "W04":
        named = [(1, 1), (2, 1), (2, 2), (5, 2), (10, 3), (11, 3), (13, 5), (100, 7),
                 (1000000, 999), (2 ** 32 - 1, 1), (2 ** 32 - 1, 2), (2 ** 32 - 1, 3),
                 (2 ** 32 - 2, 7), (2 ** 32 - 1, 2 ** 32 - 1), (123456789, 987654321),
                 (2 ** 32 - 1, 4), (65536, 3), (65537, 3)]
        vecs = []
        for b, k in named:
            if w04_pre(b, k):
                vecs.append(((b, k), oracle_sum_multiples(b, k)))
        while len(vecs) < len(named) + n_random:
            b, k = w04_random(rng)
            vecs.append(((b, k), oracle_sum_multiples(b, k)))
        return vecs

    if tid == "W05":
        named = [(0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1),
                 (1, -1, 1, 1), (100000, 1, 21474, 1), (-100000, 1, 21474, 1),
                 (100000, 0, 21474, 0), (-100000, 0, 21474, 0),
                 (100000, 100000, 100000, -100000), (100000, 100000, -100000, 100000),
                 (1000, -1000, 3, 7), (-1, -1, -1, -1), (1, 1, -1, -1),
                 (32768, 32768, 1, -1), (-1, 1, -1, 1), (99999, -99999, 100000, 100000)]
        vecs = []
        for v in named:
            if w05_pre(v):
                vecs.append((tuple(v), oracle_dot2(*v)))
        while len(vecs) < len(named) + n_random:
            v = w05_random(rng)
            vecs.append((tuple(v), oracle_dot2(*v)))
        return vecs

    raise KeyError(tid)


def build_boundary_harness(tid: str, source: str, vectors: List[Tuple[tuple, int]]) -> str:
    lines = [MACRO_SHIM, source, "#include <stdio.h>", "int main(void) {"]
    if tid == "W02":
        lines.append("    { int32_t r;")
        for i, (v, e) in enumerate(vectors):
            lines.append("      r = biquad_q15_value(%s);" % ", ".join(str(a) for a in v))
            lines.append("      if (r != (int32_t)(%d)) { printf(\"FAIL W02 vec %d: "
                         "got %%ld want %d\\n\", (long)r); return %d; }" % (e, i, e, i + 1))
        lines.append("    }")
    elif tid == "W04":
        lines.append("    { uint64_t r;")
        for i, (v, e) in enumerate(vectors):
            lines.append("      r = sum_multiples_below_u64(%dULL, %dULL);" % (v[0], v[1]))
            lines.append("      if (r != %dULL) { printf(\"FAIL W04 vec %d: got %%llu "
                         "want %d\\n\", (unsigned long long)r); return %d; }"
                         % (e, i, e, i + 1))
        lines.append("    }")
    elif tid == "W05":
        lines.append("    { int32_t r;")
        for i, (v, e) in enumerate(vectors):
            lines.append("      r = dot2_i32_exact(%d, %d, %d, %d);" % v)
            lines.append("      if (r != (int32_t)(%d)) { printf(\"FAIL W05 vec %d: "
                         "got %%ld want %d\\n\", (long)r); return %d; }" % (e, i, e, i + 1))
        lines.append("    }")
    else:
        raise KeyError(tid)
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
    if not cc:
        rec["detail"] = "no C compiler"
        return rec
    comp = _run([cc, "-std=c99", "-O1", "-Wall", "-Wextra",
                 "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 str(cfile), "-o", str(exe)], timeout=timeout)
    rec["compile_rc"] = comp["rc"]
    rec["compile_seconds"] = comp["seconds"]
    rec["compile_tail"] = comp["out"][-2000:]
    if comp["timed_out"] or comp["rc"] != 0:
        rec["status"] = "COMPILE_ERROR"
        return rec
    run = _run([str(exe)], timeout=timeout)
    rec["run_rc"] = run["rc"]
    rec["run_seconds"] = run["seconds"]
    rec["run_out"] = run["out"][-2000:]
    rec["status"] = "PASS" if (run["rc"] == 0 and "PASS" in run["out"]) else "FAIL"
    return rec


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def tool_versions() -> dict:
    v: Dict[str, Any] = {"python": sys.version.split()[0],
                         "platform": sys.platform}
    v["z3_python"] = (z3.get_version_string() if z3 is not None else None)
    v["z3_import_error"] = Z3_IMPORT_ERROR
    zb = shutil.which("z3") or "/opt/homebrew/bin/z3"
    if Path(zb).exists():
        r = _run([zb, "--version"], timeout=20)
        v["z3_binary"] = {"path": zb, "version": r["out"].strip().splitlines()[0] if r["out"] else ""}
    for tool in ("cbmc", "goto-cc", "goto-instrument", "clang"):
        path = shutil.which(tool)
        if path:
            r = _run([tool, "--version"], timeout=20)
            v[tool] = {"path": path, "version": (r["out"].strip().splitlines() or [""])[0]}
        else:
            v[tool] = None
    return v


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SomaSynth v0 contract-first CEGIS synthesis")
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--budget-s", type=float, default=600.0,
                    help="per-task synthesis budget in seconds (gate: 10-30 min)")
    ap.add_argument("--cbmc-timeout", type=int, default=120)
    ap.add_argument("--only", default="W02,W04,W05",
                    help="comma separated task ids to synthesize")
    args = ap.parse_args(argv)

    if z3 is None:
        print("z3 python module unavailable: %r" % (Z3_IMPORT_ERROR,), file=sys.stderr)
        return 2

    t_run = time.monotonic()
    tasks_path = Path(args.tasks)
    doc = json.loads(tasks_path.read_text(encoding="utf-8"))
    by = {t["task_id"]: t for t in doc["tasks"]}
    only = [x.strip() for x in args.only.split(",") if x.strip()]

    # contract integrity: prefix hashes must match the frozen file
    integrity = {}
    for tid, t in by.items():
        got = sha256_text(t["prefix"])
        integrity[tid] = {"prefix_sha256_file": t.get("prefix_sha256"),
                          "prefix_sha256_recomputed": got,
                          "ok": got == t.get("prefix_sha256")}

    if not all(x["ok"] for x in integrity.values()):
        print("contract prefix integrity failure", file=sys.stderr)
        return 3

    records: List[dict] = []
    tmp_owner = tempfile.TemporaryDirectory(prefix="somasynth_v0_")
    scratch = Path(tmp_owner.name)
    try:
        for tid in ("W01", "W02", "W03", "W04", "W05"):
            t = by[tid]
            rec: Dict[str, Any] = {"task_id": tid, "name": t["name"], "fn": t["fn"],
                                   "backend": t["backend"]}
            if tid not in only:
                rec["status"] = "NOT_ATTEMPTED_LOOP_BEARING"
                rec["status_note"] = ("loop-carrying contract: v0 has no loop-invariant "
                                      "synthesis component; out of the loop-free scope")
                if tid in ("W01", "W03"):
                    rec["oracle_boundary_vectors_available"] = len(boundary_vectors(tid, 0))
                records.append(rec)
                continue

            rec["status"] = "RUNNING"
            print("[%s] synthesizing (budget %g s) ..." % (tid, args.budget_s), flush=True)
            deadline = time.monotonic() + args.budget_s
            syn = SYNTHS[tid](args.budget_s, deadline)
            rec["synthesis"] = syn["stats"]

            if not syn.get("found"):
                rec["status"] = "UNSYNTHESIZED_BUDGET"
                rec["reason"] = syn.get("reason", "")
                print("[%s] UNSYNTHESIZED: %s" % (tid, rec["reason"]), flush=True)
                records.append(rec)
                continue

            if tid == "W02":
                body = emit_w02(*syn["params"])
            elif tid == "W04":
                body = emit_w04(syn["params"])
            else:
                body = emit_w05(syn["params"])
            rec["candidate_body"] = body
            rec["candidate_body_sha256"] = sha256_text(body)
            rec["manual_per_input_patches"] = 0

            # splice into the frozen contract: prefix + body + suffix (verbatim prefix)
            full = t["prefix"] + "\n" + body + "\n" + t["suffix"]
            rec["candidate_source_sha256"] = sha256_text(full)
            rec["candidate_source_chars"] = len(full)
            rec["contract_source_check"] = "prefix_verbatim" if t["prefix"] in full else "MISMATCH"

            # after-the-fact comparison to the human reference text (not an input)
            rn = re.sub(r"\s+", " ", t.get("reference_body", "")).strip()
            bn = re.sub(r"\s+", " ", body).strip()
            rec["body_equals_reference_body_after_ws_norm"] = (rn == bn)

            print("[%s] synthesized in %s s; running frozen CBMC scorer ..."
                  % (tid, rec["synthesis"].get("wall_seconds")), flush=True)
            sc = get_scorer().score_one(t, full, scratch, timeout=args.cbmc_timeout)
            rec["cbmc"] = sc
            print("[%s] CBMC verdict: %s" % (tid, sc.get("verdict")), flush=True)

            br = run_boundary(tid, full, scratch)
            rec["oracle_boundary"] = br
            print("[%s] boundary oracle: %s (%d vectors)"
                  % (tid, br.get("status"), br.get("vectors")), flush=True)

            if sc.get("verdict") == "ACCEPTED" and br.get("status") == "PASS":
                rec["status"] = "SYNTHESIZED_CBMC_VERIFIED"
            elif sc.get("verdict") == "ACCEPTED":
                rec["status"] = "CBMC_ACCEPTED_BOUNDARY_" + str(br.get("status"))
            else:
                rec["status"] = "CBMC_" + str(sc.get("verdict"))
            records.append(rec)
            print("[%s] status: %s" % (tid, rec["status"]), flush=True)
    finally:
        tmp_owner.cleanup()

    verified = [r["task_id"] for r in records
                if r.get("status") == "SYNTHESIZED_CBMC_VERIFIED"]
    tested = [r["task_id"] for r in records if r["task_id"] in only]
    gate_met = len(verified) >= 2
    summary = {
        "n_contracts_total": 5,
        "tested": tested,
        "not_attempted_loop_bearing": [x for x in ("W01", "W03") if x not in only],
        "synthesized_verified": len(verified),
        "verified_ids": verified,
        "gate_rule": ("GO if >=2/5 (or >=2/3 loop-free) contracts return a CBMC-verified "
                      "implementation within a fixed 10-30 minute per-task budget, with no "
                      "manual per-input patch or manual invariant authoring"),
        "gate_budget_seconds_per_task": args.budget_s,
        "gate_met": gate_met,
        "gate_scope": ("loop-free subset W02/W04/W05: %d/%d verified; overall %d/5"
                       % (len(verified), len(tested), len(verified))),
        "decision": ("GATE_MET_LOOP_FREE -> expand to fresh 10-spec set"
                     if gate_met else "GATE_NOT_MET"),
        "note": ("This is a mechanism probe on the 3 loop-free SomaWitness contracts, not a "
                 "capability or benchmark score. Hand-written sketch families bound the "
                 "claim; see the design note's limitations."),
        "manual_reference": {
            "source": "somawitness_v0_trial_tasks.json reference_verdict fields",
            "verdicts": {tid: t.get("reference_verdict") for tid, t in by.items()},
            "reference_body_used_as_synthesis_input": False,
            "manual_per_input_patches_in_synthesis": 0,
        },
        "run_seconds": round(time.monotonic() - t_run, 2),
        "created_utc": utcnow(),
    }

    result = {
        "schema": SCHEMA,
        "created_utc": utcnow(),
        "design": DESIGN,
        "inputs": {
            "tasks_path": str(tasks_path),
            "tasks_sha256": sha256_file(tasks_path),
            "trial_runner_path": str(TRIAL_RUNNER),
            "trial_runner_sha256": sha256_file(TRIAL_RUNNER) if TRIAL_RUNNER.exists() else None,
            "contract_prefix_integrity": integrity,
        },
        "tool_versions": tool_versions(),
        "scope": {
            "smt": "Z3 (python binding) QF_BV equivalence check; UNSAT = for all inputs",
            "checker": "CBMC 6.11.0 via frozen SomaWitness trial score_one pipeline",
            "oracle": "independent Python spec oracle + boundary/random C harness with UBSan",
            "no_llm": True, "no_gpu": True,
            "seed": SEED,
            "sketch_families": {k: v.get("family") for k, v in (
                ("W02", {"family": "5 unit coefficients in {-1,0,1}; shift 0..31; clamp15 on/off"}),
                ("W04", {"family": "n=(bound+A)/(k+B); q=n*(n+C)/D; q*M over A,B,C,D,M grid"}),
                ("W05", {"family": "c0*(a0*x0)+c1*(a0*x1)+c2*(a1*x0)+c3*(a1*x1)+c4, ci in [-2,2]"}),
            )},
        },
        "records": records,
        "summary": summary,
        "limits": [
            "Sketch families are hand-written per task; the solver fills holes, it does not "
            "discover the algorithm. This is 'contract-guided completion within a given "
            "grammar', not open-ended program synthesis.",
            "W02/W05 families enumerate small coefficient grids; W04 is a closed-form "
            "normal-form family whose shape was informed by the contract's own formula.",
            "Only 3 loop-free contracts were attempted. W01/W03 need loop invariants; "
            "v0 has no invariant synthesis and does not claim them.",
            "Contracts are the SomaWitness analyst-authored references; their fidelity to "
            "the NL prompts is inherited from SomaWitness and not re-audited here.",
            "Z3 and CBMC are trusted oracles; proofs are per-task full-input equivalence and "
            "CBMC VERIFICATION SUCCESSFUL, not independent metatheory.",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("WROTE", out)
    print("SUMMARY", json.dumps({k: summary[k] for k in
                                 ("tested", "verified_ids", "synthesized_verified",
                                  "gate_met", "decision")}))
    return 0 if gate_met else 1


if __name__ == "__main__":
    sys.exit(main())

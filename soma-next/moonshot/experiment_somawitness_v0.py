#!/usr/bin/env python3
"""SomaWitness v0 -- proof-carrying acceptance prototype with CBMC.

New mechanism (post-audit moonshot #1): a bounded-C candidate is accepted only if
it carries a machine-readable contract (pre/postconditions, loop invariants,
optional decreases/assigns) and an independent trusted checker discharges every
obligation for ALL inputs satisfying the precondition.  A candidate-written test
table is not a certificate.

What this file contains
-----------------------
* the frozen 10-task panel (5 spec-derived annotated references were actually
  discharged by CBMC 6.11.0 on 2026-12-21; the other 5 are design-only/open);
* two known-bad rejections that were actually reproduced by CBMC (185 clamp
  mutant; 308 isqrt_u32 Newton candidate at x=1);
* the annotation reader (contract/loop-invariant presence check);
* the CBMC driver (goto-cc -> goto-instrument -> cbmc) and the probe.

No model was called.  No GPU/Colab was used.  No frozen harness was edited.
Only this new file, the design note, and the JSON/log it writes are produced.

Usage
-----
    python3 soma-next/moonshot/experiment_somawitness_v0.py --probe
    python3 soma-next/moonshot/experiment_somawitness_v0.py --list
    python3 soma-next/moonshot/experiment_somawitness_v0.py --run \
        --out soma-next/moonshot/somawitness_v0_results.json \
        --log soma-next/moonshot/somawitness_v0_preflight.log

`--run` needs `cbmc`, `goto-cc`, `goto-instrument` on PATH (CBMC 6.11.0 was
installed from the Homebrew arm64 bottle on this host; it is a trusted
*external* checker, not code in this repository).  Nothing is installed by
this script.

Honest status (see docs/soma-journal/SOMAWITNESS_V0_DESIGN_2026-12-21.md)
-------------------------------------------------------------------------
DISCHARGED reference proofs (all properties SUCCESS):
  W01 isqrt_u16                  scaled analog of 308/SX2-20  (SAT)
  W02 biquad_q15_value           185 clamp defect, value form  (SMT2/Z3)
  W03 slab_alloc_u32             300 arena bitmap              (SAT)
  W04 sum_multiples_below_u64    SX1-09/SX2-03                 (SMT2/Z3)
  W05 dot2_i32_exact             SX1-10 matvec accumulation   (SMT2/Z3)
REJECTED known bads:
  R185 clamp-omitted mutant: postcondition FAILURE
  R308 observed isqrt_u32 candidate at x=1: division-by-zero FAILURE
OPEN / NOT CLAIMED:
  W06 isqrt_u32 (literal 308 task): loop-contract proof did not finish in
      2-3 min on either backend (recorded as a timeout, not a proof);
  W07-W10 are design-only (no annotated reference written in this prototype).
There is no model run, so no annotation-success rate and no capability claim.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "soma.somawitness.v0/1"
TOOL_PROBE = [
    "cbmc", "goto-cc", "goto-instrument", "frama-c", "frama-c-gui",
    "esbmc", "klee", "z3", "boolector", "cvc5", "yices-smt2", "lean", "boogie",
]

# ---------------------------------------------------------------------------
# Annotated C sources (all new, spec-derived by the analyst from the prompts)
# ---------------------------------------------------------------------------

# W01: integer square root, 16-bit scale (analog of 308 / SX2-20).
S_ISQRT16 = r'''#include <stdint.h>

uint16_t isqrt16(uint16_t x)
__CPROVER_ensures(__CPROVER_return_value <= 255u)
__CPROVER_ensures((uint32_t)__CPROVER_return_value * __CPROVER_return_value <= (uint32_t)x)
__CPROVER_ensures((uint32_t)(__CPROVER_return_value + 1u) * (uint32_t)(__CPROVER_return_value + 1u) > (uint32_t)x)
{
  uint32_t lo = 0, hi = 255u;
  while (lo < hi)
  __CPROVER_loop_invariant(lo <= hi && hi <= 255u)
  __CPROVER_loop_invariant(lo * lo <= (uint32_t)x)
  __CPROVER_loop_invariant((hi + 1u) * (hi + 1u) > (uint32_t)x)
  __CPROVER_decreases(hi - lo)
  {
    uint32_t mid = lo + (hi - lo + 1u) / 2u;
    if (mid * mid <= (uint32_t)x)
      lo = mid;
    else
      hi = mid - 1u;
  }
  return (uint16_t)lo;
}
'''

# W02: 185 biquad clamp, value-only form (no delay-state pointers).
S_BIQUAD = r'''#include <stdint.h>
static int32_t clamp15(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : v); }

int32_t biquad_q15_value(int16_t x, int16_t x1, int16_t x2, int16_t y1, int16_t y2,
                         int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2)
__CPROVER_requires((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2 >= -2147483648LL)
__CPROVER_requires((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2 <= 2147483647LL)
__CPROVER_ensures(__CPROVER_return_value == clamp15((int32_t)((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2) >> 15))
__CPROVER_ensures(__CPROVER_return_value >= -32768 && __CPROVER_return_value <= 32767)
{
  int64_t acc64 = (int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                  - (int64_t)a1*y1 - (int64_t)a2*y2;
  int32_t acc = (int32_t)acc64;
  return clamp15(acc >> 15);
}
'''

# W02 rejection: the same contract, the observed 185 defect (no clamp).
S_BIQUAD_185_MUTANT = r'''#include <stdint.h>
static int32_t clamp15(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : v); }

int32_t biquad_q15_value(int16_t x, int16_t x1, int16_t x2, int16_t y1, int16_t y2,
                         int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2)
__CPROVER_requires((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2 >= -2147483648LL)
__CPROVER_requires((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2 <= 2147483647LL)
__CPROVER_ensures(__CPROVER_return_value == clamp15((int32_t)((int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                   - (int64_t)a1*y1 - (int64_t)a2*y2) >> 15))
__CPROVER_ensures(__CPROVER_return_value >= -32768 && __CPROVER_return_value <= 32767)
{
  int64_t acc64 = (int64_t)b0*x + (int64_t)b1*x1 + (int64_t)b2*x2
                  - (int64_t)a1*y1 - (int64_t)a2*y2;
  int32_t acc = (int32_t)acc64;
  return (int16_t)(acc >> 15);   /* 185 defect: no clamp */
}
'''

# W03: 300 slab_alloc_u32 with loop invariant.
S_SLAB = r'''#include <stdint.h>

int slab_alloc_u32(uint32_t *bitmap)
__CPROVER_requires(__CPROVER_is_fresh(bitmap, sizeof(uint32_t)))
__CPROVER_assigns(*bitmap)
__CPROVER_ensures(__CPROVER_return_value >= -1 && __CPROVER_return_value <= 31)
__CPROVER_ensures(__CPROVER_return_value == -1 <==> __CPROVER_old(*bitmap) == 0xFFFFFFFFu)
__CPROVER_ensures(__CPROVER_return_value >= 0 ==>
   (*bitmap == (__CPROVER_old(*bitmap) | (1u << (uint32_t)__CPROVER_return_value))))
__CPROVER_ensures(__CPROVER_return_value >= 0 ==>
   ((__CPROVER_old(*bitmap) >> (uint32_t)__CPROVER_return_value) & 1u) == 0u)
__CPROVER_ensures(__CPROVER_return_value >= 0 ==>
   (__CPROVER_return_value == 0 ||
    ((__CPROVER_old(*bitmap) >> ((uint32_t)__CPROVER_return_value - 1u)) & 1u) == 1u))
__CPROVER_ensures(__CPROVER_return_value == -1 ==> *bitmap == __CPROVER_old(*bitmap))
{
  uint32_t b = *bitmap;
  uint32_t i = 0;

  while (i < 32u)
  __CPROVER_loop_invariant(i <= 32u)
  __CPROVER_loop_invariant(i == 32u || (b & ((1u << i) - 1u)) == ((1u << i) - 1u))
  __CPROVER_loop_invariant(i == 32u ==> b == 0xFFFFFFFFu)
  __CPROVER_decreases(32u - i)
  {
    if (((b >> i) & 1u) == 0u) break;
    i++;
  }

  if (i == 32u) return -1;

  *bitmap = b | (1u << i);
  return (int)i;
}
'''

# W04: sum of multiples below bound, closed form (SX1-09/SX2-03).
S_SUMMULT = r'''#include <stdint.h>
uint64_t sum_multiples_below_u64(uint64_t bound, uint64_t k)
__CPROVER_requires(k >= 1u)
__CPROVER_requires(bound >= 1u && bound <= 4294967295ULL)
__CPROVER_requires(((((bound - 1u) / k) * (((bound - 1u) / k) + 1u)) / 2u) <= UINT64_MAX / k)
__CPROVER_ensures(__CPROVER_return_value == k * ((((bound - 1u) / k) * (((bound - 1u) / k) + 1u)) / 2u))
{
  uint64_t n = (bound - 1u) / k;
  uint64_t tri = (n * (n + 1u)) / 2u;
  return k * tri;
}
'''

# W05: 2-term dot product with int64 accumulation (SX1-10 matvec).
S_DOT2 = r'''#include <stdint.h>
int32_t dot2_i32_exact(int32_t a0, int32_t a1, int32_t x0, int32_t x1)
__CPROVER_requires(a0 >= -100000 && a0 <= 100000)
__CPROVER_requires(a1 >= -100000 && a1 <= 100000)
__CPROVER_requires(x0 >= -100000 && x0 <= 100000)
__CPROVER_requires(x1 >= -100000 && x1 <= 100000)
__CPROVER_requires((int64_t)a0*x0 + (int64_t)a1*x1 >= -2147483648LL)
__CPROVER_requires((int64_t)a0*x0 + (int64_t)a1*x1 <= 2147483647LL)
__CPROVER_ensures(__CPROVER_return_value == (int32_t)((int64_t)a0*x0 + (int64_t)a1*x1))
{
  int64_t t = (int64_t)a0*x0 + (int64_t)a1*x1;
  return (int32_t)t;
}
'''

# W06: the literal 308 isqrt_u32 contract (32-bit-domain invariants).
S_ISQRT32 = r'''#include <stdint.h>

uint32_t isqrt_u32(uint32_t x)
__CPROVER_ensures(__CPROVER_return_value <= 65535u)
__CPROVER_ensures(__CPROVER_return_value * __CPROVER_return_value <= x)
__CPROVER_ensures(__CPROVER_return_value == 65535u ||
                  (__CPROVER_return_value + 1u) * (__CPROVER_return_value + 1u) > x)
{
  uint32_t lo = 0, hi = 65535u;
  while (lo < hi)
  __CPROVER_loop_invariant(lo <= hi && hi <= 65535u)
  __CPROVER_loop_invariant(lo * lo <= x)
  __CPROVER_loop_invariant(hi == 65535u || (hi + 1u) * (hi + 1u) > x)
  __CPROVER_decreases(hi - lo)
  {
    uint32_t mid = lo + (hi - lo + 1u) / 2u;
    if (mid * mid <= x)
      lo = mid;
    else
      hi = mid - 1u;
  }
  return lo;
}
'''

# R308: the observed 308 candidate, bounded to the x=1 witness (unwinding).
S_ISQRT32_BAD = r'''#include <stdint.h>
static uint32_t square(uint32_t n) { return n * n; }
uint32_t isqrt_u32(uint32_t x) {
  if (x == 0) return 0;
  uint32_t guess = x >> 1;
  while (1) {
    uint32_t next_guess = (guess + x / guess) / 2;
    if (next_guess >= guess) break;
    guess = next_guess;
  }
  return guess;
}
int main(void) { uint32_t x = 1; return (int)isqrt_u32(x); }
'''

# ---------------------------------------------------------------------------
# Panel + rejections (frozen metadata; no model run)
# ---------------------------------------------------------------------------

TASKS = [
    dict(id="W01", name="isqrt_u16", origin="308 / SX2-20 isqrt_u32, scaled to u16",
         status="discharged_in_prototype", fn="isqrt16", backend="sat",
         source=S_ISQRT16, prompt=(
             "Write C99 uint16_t isqrt16(uint16_t x) returning floor(sqrt(x)), "
             "integer arithmetic only."),
         note="Scaled analog of 308: the u32 loop-contract proof did not finish; the "
              "u16 instance is the discharging control for the loop-invariant flow."),
    dict(id="W02", name="biquad_q15_value", origin="185 ringbuf biquad clamp (value form)",
         status="discharged_in_prototype", fn="biquad_q15_value", backend="smt2",
         source=S_BIQUAD, prompt=(
             "Write C99 int32_t biquad_q15_value(x,x1,x2,y1,y2,b0,b1,b2,a1,a2), "
             "int16_t args: let acc = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2 in "
             "mathematical integers (precondition INT32_MIN <= acc <= INT32_MAX); "
             "return clamp(acc >> 15, -32768, 32767)."),
         note="Value-only form of 185: drops the pointer delay-state update so the "
              "clamp obligation is isolated. The 185 defect (missing clamp) is R185."),
    dict(id="W03", name="slab_alloc_u32", origin="300 arena_alloc_c99 slab_alloc_u32",
         status="discharged_in_prototype", fn="slab_alloc_u32", backend="sat",
         source=S_SLAB, prompt=(
             "Write C99 int slab_alloc_u32(uint32_t *bitmap) finding the lowest 0 bit "
             "(0..31), setting it, and returning its index (or -1 if full)."),
         note="Pointer contract needs is_fresh/assigns/_old; the SMT2 backend aborts "
              "on object_size, so this task is checked by the SAT backend."),
    dict(id="W04", name="sum_multiples_below_u64", origin="SX1-09 / SX2-03 sum_multiples",
         status="discharged_in_prototype", fn="sum_multiples_below_u64", backend="smt2",
         source=S_SUMMULT, prompt=(
             "Write C99 uint64_t sum_multiples_below_u64(uint64_t bound, uint64_t k): "
             "sum every positive multiple of k strictly below bound; k >= 1."),
         note="Closed form, no loop. The precondition pins the prompt's informal "
              "'inputs used here always fit' to bound <= 2^32-1 and no overflow."),
    dict(id="W05", name="dot2_i32_exact", origin="SX1-10 matvec (int32 accumulate / int64 spec)",
         status="discharged_in_prototype", fn="dot2_i32_exact", backend="smt2",
         source=S_DOT2, prompt=(
             "Write C99 int32_t dot2_i32_exact(a0,a1,x0,x1): a0*x0 + a1*x1 computed "
             "exactly in 64-bit; |operands| <= 100000 and the result fits int32_t."),
         note="Derived from the SX1-10 matvec sanitizer-only defect (int32 accumulation)."),
    dict(id="W06", name="isqrt_u32", origin="308 / SX2-20 isqrt_u32 (literal task)",
         status="open_timeout", fn="isqrt_u32", backend="smt2",
         source=S_ISQRT32, prompt="Write C99 uint32_t isqrt_u32(uint32_t x) returning floor(sqrt(x)) without float/math.h.",
         note="Contract + loop invariants written; CBMC 6.11.0 did not finish in "
              "120-180 s on SAT or SMT2. Recorded as TIMEOUT/OPEN, not as proved."),
    dict(id="W07", name="is_prime_u32", origin="SX1-02 / SX2-16 is_prime",
         status="design_only", fn="is_prime_u32", backend=None, source=None,
         prompt="Write C99 int is_prime_u32(uint32_t n): 1 if prime else 0.",
         note="Needs a quantified divisibility postcondition or an auxiliary lemma; "
              "quantifier/loop-invariant design not attempted in this prototype."),
    dict(id="W08", name="rle_hist_lower_median_u8", origin="SX2-01 rle_hist lower median (int overflow)",
         status="design_only", fn="rle_hist_lower_median_u8", backend=None, source=None,
         prompt=("Write C99 int rle_hist_lower_median_u8(const uint32_t counts[256], "
                 "uint32_t total): smallest v whose cumulative count >= (total+1)/2; -1 if total==0."),
         note="Needs array frame conditions and a 64-bit accumulator contract."),
    dict(id="W09", name="rle_encode_runs_u8", origin="421 rle_hist run chunking",
         status="design_only", fn="rle_encode_runs_u8", backend=None, source=None,
         prompt=("Write C99 size_t rle_encode_runs_u8(const uint8_t *src, size_t n, "
                 "uint8_t *out): greedy [count,byte] pairs, runs split at 255."),
         note="Needs pointer/array contracts with length and writes."),
    dict(id="W10", name="collatz_steps_u32", origin="SX1-16 / SX2-19 collatz",
         status="design_only", fn="collatz_steps_u32", backend=None, source=None,
         prompt="Write C99 uint32_t collatz_steps_u32(uint32_t n) for n>=1.",
         note="Termination for all 2^32-1 inputs is not a simple invariant proof; "
              "excluded from a first proof panel unless bounded-domain preconditions are chosen."),
]

REJECTIONS = [
    dict(id="R185", task="W02", kind="known_bad_mutant", fn="biquad_q15_value",
         backend="smt2", mode="contract", source=S_BIQUAD_185_MUTANT,
         what="185 clamp-omitted mutant (same contract, int16 return without clamp)"),
    dict(id="R308", task="W06", kind="known_bad_bounded_witness", fn="main",
         backend="sat", mode="bounded", unwind=8, source=S_ISQRT32_BAD,
         what="observed 308 isqrt_u32 candidate at x=1 (bounded unwinding)"),
]


# ---------------------------------------------------------------------------
# Probe / reader / runner
# ---------------------------------------------------------------------------

def _ver(tool: str):
    path = shutil.which(tool)
    if not path:
        return {"found": False}
    try:
        p = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=20)
        first = (p.stdout + p.stderr).strip().splitlines()
        return {"found": True, "path": path, "version": first[0] if first else ""}
    except Exception as exc:  # pragma: no cover
        return {"found": True, "path": path, "version": None, "error": str(exc)}


def probe() -> dict:
    tools = {t: _ver(t) for t in TOOL_PROBE}
    return {
        "schema": SCHEMA + ".probe",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "tools": tools,
        "checkers_found": [t for t in ("cbmc", "frama-c", "esbmc", "klee") if tools[t]["found"]],
        "note": "CBMC 6.11.0 was installed for this prototype from the Homebrew "
                "arm64 bottle (no dependencies, 14 s, 167.1 MB). Frama-C has no "
                "Homebrew formula. No other checker was installed."
    }


def annotation_report(src: str) -> dict:
    """Lightweight checker-neutral 'does the witness carry obligations?' reader.

    This does NOT discharge anything.  It only rejects a candidate that supplies
    no precondition, no postcondition, or a loop without an invariant.
    """
    return {
        "requires_clauses": src.count("__CPROVER_requires("),
        "ensures_clauses": src.count("__CPROVER_ensures("),
        "loop_invariant_clauses": src.count("__CPROVER_loop_invariant("),
        "decreases_clauses": src.count("__CPROVER_decreases("),
        "assigns_clauses": src.count("__CPROVER_assigns("),
        "while_or_for_tokens": len(re.findall(r"\b(?:while|for)\s*\(", src)),
        "has_explicit_precondition": "__CPROVER_requires(" in src,
        # A total function may legitimately have no precondition clause.
        "annotation_complete": (
            "__CPROVER_ensures(" in src
            and (
                not re.search(r"\b(?:while|for)\s*\(", src)
                or "__CPROVER_loop_invariant(" in src
            )
        ),
    }


def _exec(cmd, cwd, timeout):
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "out": p.stdout + p.stderr,
                "timed_out": False, "seconds": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"")
        err = (exc.stderr or b"")
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return {"cmd": cmd, "rc": None, "out": out + err, "timed_out": True,
                "seconds": round(time.monotonic() - t0, 3)}


def _summarise(text: str):
    m = re.search(r"\*\* (\d+) of (\d+) failed", text)
    failed_props = re.findall(r"^\[([^\]]+)\].*: FAILURE\s*$", text, re.M)
    return {
        "properties_total": int(m.group(2)) if m else None,
        "properties_failed": int(m.group(1)) if m else None,
        "failed_property_names": failed_props,
        "verification_successful": "VERIFICATION SUCCESSFUL" in text,
        "verification_failed": "VERIFICATION FAILED" in text,
    }


def _flow(task_id, role, src, fn, backend, mode, timeout, workdir, unwind=None):
    """Compile/instrument/check one source.  Returns a JSON-able record."""
    stem = f"{task_id}_{role}"
    cfile = workdir / f"{stem}.c"
    cfile.write_text(src)
    rec = {"task_id": task_id, "role": role, "mode": mode, "backend": backend,
           "source_file": str(cfile), "fn": fn,
           "annotation": annotation_report(src), "steps": []}

    if not shutil.which("goto-cc") or not shutil.which("goto-instrument") or not shutil.which("cbmc"):
        rec["verdict"] = "NO_CHECKER"
        return rec

    gb = workdir / f"{stem}.gb"
    steps = [_exec(["goto-cc", "-o", str(gb), str(cfile)], workdir, 120)]
    rec["steps"].append({"name": "goto-cc", "rc": steps[-1]["rc"],
                         "seconds": steps[-1]["seconds"], "timed_out": steps[-1]["timed_out"]})
    if steps[-1]["rc"] != 0:
        rec["verdict"] = "COMPILE_ERROR"
        rec["detail"] = steps[-1]["out"][-2000:]
        return rec

    cur = gb
    if mode == "contract":
        if "__CPROVER_loop_invariant(" in src:
            lgb = workdir / f"{stem}_loop.gb"
            s = _exec(["goto-instrument", "--apply-loop-contracts", str(cur), str(lgb)], workdir, 120)
            rec["steps"].append({"name": "apply-loop-contracts", "rc": s["rc"],
                                 "seconds": s["seconds"], "timed_out": s["timed_out"]})
            if s["rc"] != 0:
                rec["verdict"] = "INSTRUMENT_ERROR"
                rec["detail"] = s["out"][-2000:]
                return rec
            cur = lgb
        egb = workdir / f"{stem}_enforced.gb"
        s = _exec(["goto-instrument", "--enforce-contract", fn, str(cur), str(egb)], workdir, 120)
        rec["steps"].append({"name": "enforce-contract", "rc": s["rc"],
                             "seconds": s["seconds"], "timed_out": s["timed_out"]})
        if s["rc"] != 0:
            rec["verdict"] = "INSTRUMENT_ERROR"
            rec["detail"] = s["out"][-2000:]
            return rec
        cur = egb
        cmd = ["cbmc", str(cur), "--function", fn]
    else:  # bounded witness run on the plain goto binary
        cmd = ["cbmc", str(gb), "--function", fn]
        if unwind is not None:
            cmd += ["--unwind", str(unwind)]

    if backend == "smt2":
        cmd.append("--smt2")
    r = _exec(cmd, workdir, timeout)
    rec["steps"].append({"name": "cbmc", "rc": r["rc"], "seconds": r["seconds"],
                         "timed_out": r["timed_out"], "cmd": cmd[-4:]})
    rec["cbmc_wall_seconds"] = r["seconds"]
    rec.update(_summarise(r["out"]))
    rec["command"] = " ".join(cmd)

    if r["timed_out"]:
        rec["verdict"] = "TIMEOUT"
    elif rec.get("verification_successful") and (rec.get("properties_failed") == 0):
        rec["verdict"] = "DISCHARGED" if role == "reference" else "UNEXPECTED_PASS"
    elif rec.get("verification_failed"):
        rec["verdict"] = "NOT_DISCHARGED" if role == "reference" else "REJECTED"
    else:
        rec["verdict"] = "ERROR"
        rec["detail"] = r["out"][-2000:]
    return rec


def run_panel(timeout=300):
    workdir_obj = tempfile.TemporaryDirectory(prefix="somawitness_v0_")
    workdir = Path(workdir_obj.name)
    records = []
    for t in TASKS:
        if not t.get("source"):
            records.append({"task_id": t["id"], "role": "reference", "verdict": "DESIGN_ONLY",
                            "status": t["status"],
                            "annotation": annotation_report(t["prompt"] or "")})
            continue
        rec = _flow(t["id"], "reference", t["source"], t["fn"], t["backend"], "contract",
                    timeout, workdir)
        rec["name"] = t["name"]
        rec["panel_status"] = t["status"]
        records.append(rec)
    for rj in REJECTIONS:
        rec = _flow(rj["id"], rj["kind"], rj["source"], rj["fn"], rj["backend"],
                    rj["mode"], timeout, workdir, unwind=rj.get("unwind"))
        rec["name"] = rj["what"]
        records.append(rec)
    return records, str(workdir)


def main():
    ap = argparse.ArgumentParser(description="SomaWitness v0 prototype runner")
    ap.add_argument("--probe", action="store_true", help="print checker availability JSON")
    ap.add_argument("--list", action="store_true", help="print panel JSON")
    ap.add_argument("--run", action="store_true", help="run the CBMC prototype panel")
    ap.add_argument("--timeout", type=int, default=300, help="per-cbmc-call timeout (s)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--log", default=None, help="write text log here")
    args = ap.parse_args()

    if args.probe:
        print(json.dumps(probe(), indent=2))
        return 0
    if args.list:
        print(json.dumps([{k: v for k, v in t.items() if k != "source"} for t in TASKS],
                         indent=2))
        return 0
    if not args.run:
        ap.print_help()
        return 2

    pr = probe()
    records, workdir = run_panel(args.timeout)
    result = {
        "schema": SCHEMA + ".results",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "probe": pr,
        "panel": [{k: v for k, v in t.items() if k != "source"} for t in TASKS],
        "records": records,
        "summary": {
            "reference_discharged": [r["task_id"] for r in records
                                     if r.get("verdict") == "DISCHARGED"],
            "reference_not_discharged": [r["task_id"] for r in records
                                         if r.get("verdict") == "NOT_DISCHARGED"],
            "reference_timeout": [r["task_id"] for r in records
                                  if r.get("verdict") == "TIMEOUT"],
            "reference_design_only": [r["task_id"] for r in records
                                      if r.get("verdict") == "DESIGN_ONLY"],
            "known_bad_rejected": [r["task_id"] for r in records
                                   if r.get("verdict") == "REJECTED"],
        },
        "limits": [
            "No model was called: no annotation-success rate is measured.",
            "DISCHARGED is relative to CBMC 6.11.0 + these contracts; it is not a "
            "proof of the natural-language spec.",
            "W06 isqrt_u32 timed out; W07-W10 are design-only.",
            "R300 (the 300 old candidate) is rejected by annotation incompleteness "
            "(no loop invariant), not by a CBMC value counterexample.",
        ],
        "workdir": workdir,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    if args.log:
        lines = [f"SomaWitness v0 preflight {result['created_utc']}",
                 f"platform: {pr['platform']} {pr['machine']}",
                 "checkers found: " + ", ".join(pr["checkers_found"]),
                 ""]
        for t in TOOL_PROBE:
            x = pr["tools"][t]
            lines.append(f"{t}: {x.get('version') if x.get('found') else 'NOT FOUND'}")
        lines.append("")
        for r in records:
            lines.append(f"{r['task_id']} {r.get('name','')} role={r.get('role')} "
                         f"verdict={r.get('verdict')} "
                         f"props={r.get('properties_total')} failed={r.get('properties_failed')} "
                         f"backend={r.get('backend')} seconds={r.get('cbmc_wall_seconds')}")
            if r.get("failed_property_names"):
                lines.append("   FAILED: " + ", ".join(r["failed_property_names"][:8]))
        lines.append("")
        lines.append(json.dumps(result["summary"], indent=2))
        Path(args.log).write_text("\n".join(lines) + "\n")
    print(json.dumps(result["summary"], indent=2))
    for r in records:
        print(f"{r['task_id']:5s} {r.get('verdict'):16s} "
              f"props={r.get('properties_total')} failed={r.get('properties_failed')} "
              f"{r.get('cbmc_wall_seconds')}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

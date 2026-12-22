#!/usr/bin/env python3
"""SomaFuzz v0 gate — reusable secondary/diagnostic acceptance gate (CPU only).

Wraps the validated SomaFuzz v0 oracle corpus plus the original C harness
verifier behind a small API:

    from somafuzz_gate_v0 import load_gate
    gate = load_gate()
    r = gate.check(task_id, answer_text)
    if r["harness_ok"] is True and r["oracle_clean"] is True:
        ...  # r["verdict"] == "CLEAN"

`clean` is True only when BOTH the original benchmark harness passed AND the
SomaFuzz oracle corpus (same generators, seed and build modes as the v0 audit)
returned CLEAN.  A task without a v0 oracle is never reported clean; it gets
verdict "UNVERIFIED_SEMANTICS".

Scope: 63 C task oracles inside benchmark task ids 0..447 (50 core-family
tasks + 13 other C alt-pass tasks).  The corpus is finite (not a proof), C
only, and this is a secondary/diagnostic gate, not a full benchmark
replacement.  No model, GPU, or network is used.

No existing file is written by this module.  It imports the unchanged v0
experiment (`experiment_somafuzz_v0`) for the task registry, generators,
driver, compile/run path and audit verdicts.  The original benchmark verifier
`verify_c99_fenced` is loaded verbatim by AST extraction from
`soma_v2_engine.py` (so no torch/GPU import is needed).

CLI:
  python3 somafuzz_gate_v0.py --selftest
  python3 somafuzz_gate_v0.py --smoke
  python3 somafuzz_gate_v0.py --rescore --out somafuzz_gate_v0_rescore.json
"""
from __future__ import annotations

import argparse
import ast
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
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
V0_PATH = HERE / "experiment_somafuzz_v0.py"
ENGINE_PATH = HERE / "soma_v2_engine.py"
DEFAULT_AUDITED_RESULTS = HERE / "somafuzz_v0_results.json"
DEFAULT_SOURCE_RESULTS = HERE / "n1_01_somacross_full448_results.json"

GATE_SCHEMA = "soma.somafuzz.gate.v0/1"
RESCORE_SCHEMA = "soma.somafuzz.gate.rescore.v0/1"
GATE_VERSION = "0.1.0"

TASK_ID_MIN = 0
TASK_ID_MAX = 447
N_BENCHMARK_TASKS = TASK_ID_MAX - TASK_ID_MIN + 1
DEFAULT_SEED = 20261221
DEFAULT_N_RANDOM = 200
DEFAULT_TIMEOUT_S = 30.0

GATE_ORIGIN = "gate"
GATE_SOURCE = "somafuzz_gate_v0.check"

# Known benchmark errata (same single patch as the corrected benchmark and
# the v0 control): task 176's raw prompt harness expects 0x95 for
# bit_crc8([0x31],1); standard CRC-8 poly 0x07/init 0/MSB-first is 0x97, which
# is what the SomaFuzz oracle and the independent reference both give.
# Applied by default so the gate uses the same harness the canonical
# benchmark eval_items contain; the raw harness is available with
# apply_harness_errata=False and the patch is always reported.
HARNESS_ERRATA: Dict[int, dict] = {
    176: {
        "old": "0x95u",
        "new": "0x97u",
        "note": (
            "bit_crc8([0x31],1): standard CRC-8 poly 0x07 init 0 MSB-first = "
            "0x97; the raw prompt harness had 0x95 (known T1_03 errata, "
            "docs/soma-journal/T1_03_RESIDUAL_AUDIT.md)"
        ),
    },
}

def _load_v0():
    """Load the unchanged SomaFuzz v0 experiment module by path."""
    spec = importlib.util.spec_from_file_location("somafuzz_gate_v0_base", V0_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load SomaFuzz v0 module at %s" % V0_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["somafuzz_gate_v0_base"] = mod
    spec.loader.exec_module(mod)
    return mod


V0 = _load_v0()
_TASKS = V0.build_all_tasks()  # same registry object as the v0 experiment
ORACLE_TASK_IDS: frozenset[int] = frozenset(_TASKS)


class GateError(RuntimeError):
    """Raised when the gate inputs/reference files are not usable."""


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_original_c99_verifier(engine_path: Path = ENGINE_PATH):
    """Return the original `soma_v2_engine.verify_c99_fenced` function.

    Importing soma_v2_engine imports torch, which is not present in the
    default CPU Python here.  We therefore AST-extract the unchanged
    function source (plus its helper `extract_fenced_block`) and exec it in a
    minimal standard-library namespace.  The function body/semantics are the
    original verifier: fence extraction, forbidden construct checks, header
    hoisting, -Dmain rename, canonical `gcc -std=c99 -O2` build and
    acceptance-nonce check.
    """
    src = engine_path.read_text()
    tree = ast.parse(src)
    wanted = {"extract_fenced_block", "verify_c99_fenced"}
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if {n.name for n in nodes} != wanted:
        raise RuntimeError("original verifier functions not found in %s" % engine_path)
    future = ast.ImportFrom(module="__future__",
                            names=[ast.alias(name="annotations")], level=0)
    mod = ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[]))
    ns = {
        "re": re, "secrets": secrets, "shutil": shutil,
        "subprocess": subprocess, "tempfile": tempfile,
        "Path": Path, "Sequence": Sequence, "Tuple": Tuple,
    }
    exec(compile(mod, str(engine_path), "exec"), ns)
    verifier = ns["verify_c99_fenced"]
    verifier._somafuzz_gate_source_sha256 = hashlib.sha256(
        b"\n".join(ast.get_source_segment(src, n).encode() for n in nodes)
    ).hexdigest()
    verifier._somafuzz_gate_engine_sha256 = _sha256_file(engine_path)
    return verifier


def _empty_result(task_id, verdict: str, message: str, **extra) -> dict:
    out = {
        "schema": GATE_SCHEMA,
        "gate_version": GATE_VERSION,
        "task_id": task_id,
        "oracle_covered": False,
        "verdict": verdict,
        "clean": False,
        "harness_checked": False,
        "harness_ok": None,
        "oracle_clean": None,
        "oracle_verdict": None,
        "message": message,
    }
    out.update(extra)
    return out


class SomaFuzzGate:
    """Reusable SomaFuzz v0 gate (see module docstring for scope)."""

    def __init__(self, *, seed: int = DEFAULT_SEED, n_random: int = DEFAULT_N_RANDOM,
                 timeout_s: float = DEFAULT_TIMEOUT_S, include_gcc15: bool = True):
        if n_random < 0:
            raise ValueError("n_random must be >= 0")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.seed = int(seed)
        self.n_random = int(n_random)
        self.timeout_s = float(timeout_s)
        self.include_gcc15 = bool(include_gcc15)
        self._prompts: Optional[Dict[int, dict]] = None
        self._modes = None
        self._cases: Dict[int, Tuple[list, str]] = {}
        self._verifier = None
        self._harness_texts: Dict[Tuple[int, bool], Tuple[Optional[str], bool]] = {}

    # -- metadata ---------------------------------------------------------
    @property
    def task_ids(self) -> List[int]:
        return sorted(ORACLE_TASK_IDS)

    def covered(self, task_id) -> bool:
        try:
            return int(task_id) in ORACLE_TASK_IDS
        except Exception:
            return False

    def _get_prompts(self) -> Dict[int, dict]:
        if self._prompts is None:
            self._prompts = V0.load_prompt_specs()
        return self._prompts

    def _get_modes(self):
        if self._modes is None:
            self._modes = V0.discover_modes(include_gcc15=self.include_gcc15)
        return self._modes

    def _get_cases(self, tid: int):
        if tid not in self._cases:
            task = _TASKS[tid]
            rng = random.Random(self.seed * 1000003 + tid)
            cases = task.gen(rng, self.n_random)
            self._cases[tid] = (cases, V0.cases_to_text(cases))
        return self._cases[tid]

    def _get_harness(self, tid: int, apply_harness_errata: bool):
        key = (tid, bool(apply_harness_errata))
        if key not in self._harness_texts:
            spec = self._get_prompts().get(tid) or {}
            harness = (spec.get("harness") or "").strip()
            applied = False
            if apply_harness_errata and harness:
                er = HARNESS_ERRATA.get(tid)
                if er and er["old"] in harness:
                    harness = harness.replace(er["old"], er["new"])
                    applied = True
            self._harness_texts[key] = (harness or None, applied)
        return self._harness_texts[key]

    def coverage(self) -> dict:
        """Scope + corpus sizes for the 63 covered task oracles."""
        total = boundary = rand = 0
        per_task = {}
        families = sorted({_TASKS[t].family for t in ORACLE_TASK_IDS})
        for tid in sorted(ORACLE_TASK_IDS):
            cases, _ = self._get_cases(tid)
            nb = sum(1 for _a, tag in cases if tag != "rand")
            nr = len(cases) - nb
            total += len(cases)
            boundary += nb
            rand += nr
            per_task[tid] = {"family": _TASKS[tid].family, "name": _TASKS[tid].name,
                             "n_cases": len(cases), "n_boundary": nb, "n_random": nr}
        return {
            "benchmark_task_id_range": [TASK_ID_MIN, TASK_ID_MAX],
            "benchmark_tasks": N_BENCHMARK_TASKS,
            "oracle_covered_tasks": len(ORACLE_TASK_IDS),
            "oracle_task_ids": sorted(ORACLE_TASK_IDS),
            "uncovered_tasks": N_BENCHMARK_TASKS - len(ORACLE_TASK_IDS),
            "families": families,
            "seed": self.seed,
            "n_random_per_task": self.n_random,
            "corpus_cases_total": total,
            "corpus_cases_boundary": boundary,
            "corpus_cases_random": rand,
            "per_task": per_task,
        }

    # -- check ------------------------------------------------------------
    def check(self, task_id, answer_text: str, *, verify_harness: bool = True,
              apply_harness_errata: bool = True) -> dict:
        """Run the SomaFuzz v0 oracle corpus (and optionally the original
        harness verifier) on one candidate answer text.

        `clean` is True iff harness_ok is True and oracle_clean is True.
        If verify_harness=False the result is HARNESS_UNVERIFIED and never
        clean.  If the task has no v0 oracle the result is
        UNVERIFIED_SEMANTICS and never clean.
        """
        t0 = time.time()
        try:
            tid = int(task_id)
        except Exception:
            return _empty_result(task_id, "INVALID_TASK_ID", "task_id is not an integer",
                                 elapsed_s=round(time.time() - t0, 3))
        if tid < TASK_ID_MIN or tid > TASK_ID_MAX:
            return _empty_result(
                tid, "OUT_OF_SCOPE",
                "task id %d is outside the benchmark range %d..%d"
                % (tid, TASK_ID_MIN, TASK_ID_MAX),
                task_id_in_range=False, elapsed_s=round(time.time() - t0, 3))
        if tid not in ORACLE_TASK_IDS:
            return _empty_result(
                tid, "UNVERIFIED_SEMANTICS",
                "no SomaFuzz v0 oracle for task %d (63/448 covered); "
                "semantics are unverified, not clean" % tid,
                task_id_in_range=True, elapsed_s=round(time.time() - t0, 3))
        if not isinstance(answer_text, str) or not answer_text.strip():
            return _empty_result(
                tid, "INVALID_ANSWER", "answer_text must be a non-empty string",
                task_id_in_range=True, oracle_covered=True,
                elapsed_s=round(time.time() - t0, 3))

        task = _TASKS[tid]
        sha = _sha256_text(answer_text)
        harness_checked = bool(verify_harness)
        harness_ok: Optional[bool] = None
        harness_error = ""
        harness_sha = ""
        errata_applied = False
        if verify_harness:
            harness, errata_applied = self._get_harness(tid, apply_harness_errata)
            if not harness:
                harness_ok = False
                harness_error = "no prompt harness available for task %d" % tid
            else:
                harness_sha = _sha256_text(harness)
                try:
                    if self._verifier is None:
                        self._verifier = _load_original_c99_verifier()
                    ok, err = self._verifier(answer_text, harness)
                    harness_ok = bool(ok)
                    harness_error = "" if ok else str(err)[:400]
                except Exception as exc:  # fail closed
                    harness_ok = False
                    harness_error = "original verifier error: %r" % (exc,)

        # Oracle corpus: always run for a covered task (diagnostic value).
        oracle = self._run_oracle(tid, answer_text)
        oracle_clean = oracle["verdict"] == "CLEAN"

        if oracle["verdict"] == "GATE_UNAVAILABLE":
            verdict = "GATE_UNAVAILABLE"
        elif not harness_checked:
            verdict = "HARNESS_UNVERIFIED"
        elif harness_ok is not True:
            verdict = "HARNESS_FAIL"
        elif oracle_clean:
            verdict = "CLEAN"
        else:
            verdict = "ORACLE_FAIL"

        clean = bool(harness_ok is True and oracle_clean)
        return {
            "schema": GATE_SCHEMA,
            "gate_version": GATE_VERSION,
            "task_id": tid,
            "family": task.family,
            "name": task.name,
            "oracle_covered": True,
            "task_id_in_range": True,
            "text_sha256": sha,
            "verdict": verdict,
            "clean": clean,
            "harness_checked": harness_checked,
            "harness_ok": harness_ok,
            "harness_error": harness_error,
            "harness_sha256": harness_sha,
            "harness_errata_applied": bool(errata_applied),
            "oracle_clean": oracle_clean,
            "oracle_verdict": oracle["verdict"],
            "oracle": oracle,
            "n_cases": oracle.get("n_cases"),
            "seed": self.seed,
            "n_random": self.n_random,
            "timeout_s": self.timeout_s,
            "elapsed_s": round(time.time() - t0, 3),
        }

    def _run_oracle(self, tid: int, answer_text: str) -> dict:
        task = _TASKS[tid]
        modes = self._get_modes()
        if not modes:
            return {
                "verdict": "GATE_UNAVAILABLE", "clean": False,
                "n_cases": None, "n_boundary": None, "n_random": None,
                "value_wrong": False, "value_fail_count": 0,
                "value_failure_examples": [], "sanitizer_hits": [],
                "timeouts": [], "crashes": [], "oracle_errors": [],
                "compiled_value": False, "compiled_san": False,
                "unconsumed_token_modes": [], "modes": {},
                "error": "no C compiler mode available",
            }
        cases, cases_text = self._get_cases(tid)
        accepted = {"text": answer_text, "origin": GATE_ORIGIN, "source": GATE_SOURCE}
        with tempfile.TemporaryDirectory(prefix="somafuzz_gate_") as td:
            rec = V0.audit_candidate(task, accepted, cases, cases_text, modes,
                                     Path(td), timeout_s=self.timeout_s)
        mode_summary = {}
        for name, st in (rec.get("modes") or {}).items():
            mode_summary[name] = {
                "compiled": st.get("compiled"),
                "exit_code": st.get("exit_code"),
                "timed_out": st.get("timed_out"),
                "answered": st.get("answered"),
                "sanitizer_hit": st.get("sanitizer_hit"),
                "unconsumed_tokens": st.get("unconsumed_tokens"),
                "compile_error": st.get("compile_error"),
                "stderr_tail": st.get("stderr_tail"),
            }
        return {
            "verdict": rec["verdict"],
            "clean": rec["verdict"] == "CLEAN",
            "n_cases": rec["n_cases"],
            "n_boundary": rec["n_boundary"],
            "n_random": rec["n_random"],
            "value_wrong": rec["value_wrong"],
            "value_fail_count": rec["value_fail_count"],
            "value_failure_examples": rec["value_failure_examples"],
            "sanitizer_hits": rec["sanitizer_hits"],
            "timeouts": rec["timeouts"],
            "crashes": rec["crashes"],
            "oracle_errors": rec["oracle_errors"],
            "compiled_value": rec["compiled_value"],
            "compiled_san": rec["compiled_san"],
            "unconsumed_token_modes": rec["unconsumed_token_modes"],
            "modes": mode_summary,
        }


def load_gate(*, seed: int = DEFAULT_SEED, n_random: int = DEFAULT_N_RANDOM,
              timeout_s: float = DEFAULT_TIMEOUT_S,
              include_gcc15: bool = True) -> SomaFuzzGate:
    """Create a SomaFuzz v0 gate.  Loads no model and never touches a GPU."""
    return SomaFuzzGate(seed=seed, n_random=n_random, timeout_s=timeout_s,
                        include_gcc15=include_gcc15)


_DEFAULT_GATE: Optional[SomaFuzzGate] = None


def check(task_id, answer_text, **kwargs) -> dict:
    """Module-level convenience: check using a lazily created default gate."""
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = load_gate()
    return _DEFAULT_GATE.check(task_id, answer_text, **kwargs)


# ---------------------------------------------------------------------------
# Batch re-score of the 72 audited accepted texts
# ---------------------------------------------------------------------------

def load_audited_texts(audited_results_path=DEFAULT_AUDITED_RESULTS,
                       source_results_path=DEFAULT_SOURCE_RESULTS):
    """Load the 72 audited-v0 candidates and their accepted texts.

    The v0 results JSON stores candidate audit records (text_sha256 + source)
    but not the text itself.  The accepted text is recovered, unchanged, from
    the full-448 results via `V0.extract_accepted` and matched by
    (task_id, text_sha256).  Returns (v0_doc, source_doc, items).
    """
    ap = Path(audited_results_path)
    sp = Path(source_results_path)
    v0_doc = json.loads(ap.read_text())
    source_doc = json.loads(sp.read_text())
    accepted = V0.extract_accepted(source_doc.get("records") or [])
    by_key = {}
    for a in accepted:
        key = (int(a["task_id"]), _sha256_text(a["text"]))
        if key in by_key:
            raise GateError("ambiguous accepted text for task %s sha %s" % (a["task_id"], key[1]))
        by_key[key] = a
    items = []
    missing = []
    for i, c in enumerate(v0_doc.get("candidates") or []):
        key = (int(c["task_id"]), c["text_sha256"])
        a = by_key.get(key)
        if a is None:
            missing.append({"index": i, "task_id": c["task_id"],
                            "text_sha256": c["text_sha256"]})
            continue
        items.append({"index": i, "candidate": c, "text": a["text"],
                      "accepted_source": a.get("source")})
    if missing:
        raise GateError("could not recover %d audited accepted text(s) from %s: %r"
                        % (len(missing), sp, missing[:5]))
    return v0_doc, source_doc, items


def rescore_audited(gate: Optional[SomaFuzzGate] = None, *,
                    audited_results_path=DEFAULT_AUDITED_RESULTS,
                    source_results_path=DEFAULT_SOURCE_RESULTS,
                    limit: Optional[int] = None,
                    task_filter: Optional[Iterable[int]] = None,
                    log: Optional[Callable[[str], None]] = None) -> dict:
    """Re-score every audited accepted text with the gate (harness + oracle)."""
    gate = gate or load_gate()
    v0_doc, source_doc, items = load_audited_texts(audited_results_path, source_results_path)
    tf = set(int(t) for t in task_filter) if task_filter else None
    records = []
    for item in items:
        c = item["candidate"]
        if tf is not None and int(c["task_id"]) not in tf:
            continue
        if limit is not None and len(records) >= int(limit):
            break
        r = gate.check(int(c["task_id"]), item["text"], verify_harness=True)
        rec = {
            "index": item["index"],
            "task_id": int(c["task_id"]),
            "family": c.get("family"),
            "name": c.get("name"),
            "origin": c.get("origin"),
            "source": c.get("source"),
            "text_sha256": c.get("text_sha256"),
            "verdict": r["verdict"],
            "clean": r["clean"],
            "harness_ok": r["harness_ok"],
            "harness_checked": r["harness_checked"],
            "oracle_clean": r["oracle_clean"],
            "oracle_verdict": r["oracle_verdict"],
            "saved_verdict": c.get("verdict"),
            "matches_saved_verdict": r["oracle_verdict"] == c.get("verdict"),
            "saved_value_fail_count": c.get("value_fail_count"),
            "value_fail_count": (r.get("oracle") or {}).get("value_fail_count"),
            "n_cases": r.get("n_cases"),
            "elapsed_s": r.get("elapsed_s"),
        }
        records.append(rec)
        if log is not None:
            log("T%-3d %-14s %-28s %-11s harness=%-4s oracle=%-20s saved=%s"
                % (rec["task_id"], rec["family"], rec["name"], rec["verdict"],
                   str(rec["harness_ok"]), rec["oracle_verdict"], rec["saved_verdict"]))

    vc = Counter(r["verdict"] for r in records)
    oc = Counter(r["oracle_verdict"] for r in records)
    oracle_fail = [r for r in records
                   if r["harness_ok"] is True and r["oracle_clean"] is False]
    harness_fail = [r for r in records if r["harness_ok"] is False]
    harness_unverified = [r for r in records if not r["harness_checked"]]
    mismatch = [r for r in records if not r["matches_saved_verdict"]]
    by_family = {}
    for r in records:
        d = by_family.setdefault(r["family"], {
            "audited": 0, "clean": 0, "oracle_fail": 0, "harness_fail": 0})
        d["audited"] += 1
        if r["clean"]:
            d["clean"] += 1
        if r["harness_ok"] is True and r["oracle_clean"] is False:
            d["oracle_fail"] += 1
        if r["harness_ok"] is False:
            d["harness_fail"] += 1

    counts = {
        "audited": len(records),
        "clean": sum(1 for r in records if r["clean"] and r["verdict"] == "CLEAN"),
        "oracle_fail": len(oracle_fail),
        "harness_only_ok_but_oracle_fail": len(oracle_fail),
        "harness_fail": len(harness_fail),
        "harness_unverified": len(harness_unverified),
        "unverified_semantics": vc.get("UNVERIFIED_SEMANTICS", 0),
        "out_of_scope": vc.get("OUT_OF_SCOPE", 0),
        "harness_ok": sum(1 for r in records if r["harness_ok"] is True),
        "oracle_clean": sum(1 for r in records if r["oracle_clean"] is True),
        "by_verdict": dict(sorted(vc.items())),
        "by_oracle_verdict": dict(sorted(oc.items())),
        "saved_verdict_matches": len(records) - len(mismatch),
        "saved_verdict_mismatches": len(mismatch),
        "saved_verdict_mismatch_task_ids": sorted(r["task_id"] for r in mismatch),
        "harness_fail_task_ids": sorted(r["task_id"] for r in harness_fail),
    }

    coverage = gate.coverage()
    return {
        "schema": RESCORE_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_version": GATE_VERSION,
        "gate_module": str(Path(__file__).resolve()),
        "partial": bool(tf is not None or limit is not None),
        "settings": {
            "seed": gate.seed, "n_random": gate.n_random,
            "timeout_s": gate.timeout_s, "include_gcc15": gate.include_gcc15,
            "verify_harness": True,
            "harness_errata": {str(k): v for k, v in HARNESS_ERRATA.items()},
        },
        "inputs": {
            "audited_results": str(Path(audited_results_path).resolve()),
            "audited_results_sha256": _sha256_file(Path(audited_results_path)),
            "source_results": str(Path(source_results_path).resolve()),
            "source_results_sha256": _sha256_file(Path(source_results_path)),
            "experiment_somafuzz_v0": str(V0_PATH),
            "experiment_somafuzz_v0_sha256": _sha256_file(V0_PATH),
            "soma_v2_engine": str(ENGINE_PATH),
            "soma_v2_engine_sha256": _sha256_file(ENGINE_PATH),
        },
        "scope": {
            "benchmark_task_id_range": [TASK_ID_MIN, TASK_ID_MAX],
            "benchmark_tasks": N_BENCHMARK_TASKS,
            "oracle_covered_tasks": coverage["oracle_covered_tasks"],
            "uncovered_tasks": coverage["uncovered_tasks"],
            "oracle_task_ids": coverage["oracle_task_ids"],
            "families": coverage["families"],
            "language": "C99 only",
            "corpus_cases_total": coverage["corpus_cases_total"],
            "corpus_cases_boundary": coverage["corpus_cases_boundary"],
            "corpus_cases_random": coverage["corpus_cases_random"],
            "note": ("finite C-only secondary gate: clean = harness pass AND oracle CLEAN; "
                     "not a proof of correctness and not a 448-task replacement gate"),
        },
        "counts": counts,
        "saved_counts_all_audited": (v0_doc.get("counts") or {}).get("all_audited"),
        "by_family": dict(sorted(by_family.items())),
        "candidates": records,
    }


# ---------------------------------------------------------------------------
# Self-tests / CLI
# ---------------------------------------------------------------------------

def _selftest(gate: SomaFuzzGate) -> int:
    ok, total, bad = V0.run_selftests()
    print("oracle selftests: %d/%d ok" % (ok, total))
    for b in bad[:10]:
        print("  FAIL:", b)
    ids = gate.task_ids
    print("gate coverage: %d/%d benchmark task ids; %d C families"
          % (len(ids), N_BENCHMARK_TASKS, len({_TASKS[t].family for t in ids})))
    print("covered task ids:", " ".join(str(t) for t in ids))
    coverage = gate.coverage()
    print("corpus: %d distinct cases = %d boundary + %d random (seed %d, n_random %d)"
          % (coverage["corpus_cases_total"], coverage["corpus_cases_boundary"],
             coverage["corpus_cases_random"], gate.seed, gate.n_random))
    # No-oracle path must be UNVERIFIED_SEMANTICS, never clean.
    r0 = gate.check(0, "int main(void){return 0;}\n")
    ok0 = (r0["verdict"] == "UNVERIFIED_SEMANTICS" and r0["clean"] is False
           and r0["oracle_covered"] is False and r0["oracle_clean"] is None)
    print("no-oracle task 0 -> %s clean=%s oracle_covered=%s: %s"
          % (r0["verdict"], r0["clean"], r0["oracle_covered"], "OK" if ok0 else "FAIL"))
    r1 = gate.check(448, "int main(void){return 0;}\n")
    ok1 = r1["verdict"] == "OUT_OF_SCOPE" and r1["clean"] is False
    print("out-of-range task 448 -> %s: %s" % (r1["verdict"], "OK" if ok1 else "FAIL"))
    all_ok = (ok == total and ok0 and ok1 and len(ids) == 63)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def _smoke(gate: SomaFuzzGate) -> int:
    """Run a couple of real compile/run checks on audited accepted texts."""
    v0_doc, _source_doc, items = load_audited_texts()
    by_tid = {}
    for it in items:
        by_tid.setdefault(int(it["candidate"]["task_id"]), it)
    plan = [(168, "known-clean"), (175, "known-oracle-fail"),
            (176, "harness-errata-corrected"), (0, "no-oracle")]
    out = []
    for tid, label in plan:
        if tid == 0:
            r = gate.check(0, "int main(void){return 0;}\n")
        else:
            it = by_tid.get(tid)
            if it is None:
                print("smoke: task %d not in audited results; skipped" % tid)
                continue
            r = gate.check(tid, it["text"], verify_harness=True)
        out.append({"task_id": tid, "label": label, "verdict": r["verdict"],
                    "clean": r["clean"], "harness_ok": r["harness_ok"],
                    "oracle_clean": r["oracle_clean"],
                    "oracle_verdict": r["oracle_verdict"],
                    "n_cases": r.get("n_cases")})
        print("smoke T%-3d %-24s verdict=%-16s clean=%-5s harness_ok=%-5s "
              "oracle_clean=%-5s oracle_verdict=%s"
              % (tid, label, r["verdict"], r["clean"], r["harness_ok"],
                 r["oracle_clean"], r["oracle_verdict"]))
    ok = all((x["verdict"] == "CLEAN" and x["clean"] and x["harness_ok"]
              and x["oracle_clean"]) for x in out if x["task_id"] in (168, 176)) \
        and all((x["verdict"] == "ORACLE_FAIL" and x["harness_ok"] is True
                 and x["oracle_clean"] is False) for x in out if x["task_id"] == 175) \
        and all((x["verdict"] == "UNVERIFIED_SEMANTICS" and x["clean"] is False)
                for x in out if x["task_id"] == 0)
    print("smoke:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="SomaFuzz v0 secondary gate (63 C oracles; CPU only; no model)")
    ap.add_argument("--selftest", action="store_true",
                    help="oracle spot tests + coverage/no-oracle metadata checks (no compile)")
    ap.add_argument("--smoke", action="store_true",
                    help="run a few representative gate checks on audited accepted texts")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score all 72 audited accepted texts with the gate")
    ap.add_argument("--out", default=None, help="write rescore JSON summary here")
    ap.add_argument("--only-task", type=int, action="append", default=None,
                    help="restrict --rescore to a task id (repeatable)")
    ap.add_argument("--limit", type=int, default=None,
                    help="limit number of candidates for --rescore")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                    help="per-run timeout seconds (same default as v0)")
    ap.add_argument("--no-gcc15", action="store_true",
                    help="skip the gcc-15 value build (fewer builds; not the v0 default)")
    args = ap.parse_args(argv)

    if not (args.selftest or args.smoke or args.rescore):
        ap.print_help()
        return 0

    gate = load_gate(seed=args.seed, n_random=args.n_random,
                     timeout_s=args.timeout, include_gcc15=not args.no_gcc15)
    rc = 0
    if args.selftest:
        rc |= _selftest(gate)
    if args.smoke:
        rc |= _smoke(gate)
    if args.rescore:
        t0 = time.time()
        out = rescore_audited(gate, limit=args.limit, task_filter=args.only_task,
                              log=print)
        c = out["counts"]
        print()
        print("rescore: audited=%d clean=%d oracle_fail=%d "
              "harness_only_ok_but_oracle_fail=%d harness_fail=%d "
              "harness_unverified=%d saved_matches=%d/%d"
              % (c["audited"], c["clean"], c["oracle_fail"],
                 c["harness_only_ok_but_oracle_fail"], c["harness_fail"],
                 c["harness_unverified"], c["saved_verdict_matches"], c["audited"]))
        print("by_oracle_verdict:", json.dumps(c["by_oracle_verdict"], sort_keys=True))
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
            print("wrote", args.out)
        print("elapsed %.1fs" % (time.time() - t0))
    return rc


if __name__ == "__main__":
    sys.exit(main())

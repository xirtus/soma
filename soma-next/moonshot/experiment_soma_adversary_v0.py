#!/usr/bin/env python3
"""SomaAdversary v0 -- oracle-guided boundary/mutation falsifier at equal budget.

Post-audit moonshot #2 (see docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md
section 3 item 2).  CPU only, no model, no Colab/GPU, read-only reuse of the
three SomaFuzz audit modules and their oracles/generators.

The pilot compares, on all 203 accepted C answers of Succession v0 / v0.1 / v0.2:

  adaptive        -- shared seeds + oracle-guided boundary/mutation search
  sf_randgen      -- same seeds + SomaFuzz seeded random-generator cases (primary baseline)
  sf_corpus_sample-- same seeds + uniform sample of the fixed SomaFuzz corpus
  sf_corpus_prefix-- same seeds + boundary-first prefix of the fixed SomaFuzz corpus

Every arm gets exactly BUDGET evaluations per candidate (initial shared seeds count).
The pre-registered gate is in the design doc:
    adaptive found >= 2 * fixed-random found   AND   reference block >= 29/30
otherwise KILL.

Subcommands/flags: --dry-run (preflight only, no compilation), --selftest,
--only-corpus, --only-task, --budget, --seed, --out, --keep-tmp.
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RECOVERY = REPO / ".soma-colab-runtime" / "wave338-recovery"

DEFAULT_SEED = 20261221
DEFAULT_BUDGET = 64
N_SHARED_SEEDS = 8
BATCH = 8
DEFAULT_TIMEOUT = 10.0
DEFAULT_OUT = HERE / "soma_adversary_v0_results.json"

UINT32_MAX = 2 ** 32 - 1
UINT64_MAX = 2 ** 64 - 1
INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1

# Expected corpus sizes (guards the pilot against silently reading a different set).
EXPECT_CANDIDATES = {"v0": 72, "v01": 52, "v02": 79}
EXPECT_TASKS = {"v0": 63, "v01": 80, "v02": 120}
EXPECT_AUDIT_VALUE_WRONG = {"v0": 12, "v01": 8, "v02": 11}

# ---------------------------------------------------------------------------
# Read-only module loading
# ---------------------------------------------------------------------------

_M = {}


def _load(name: str, fname: str):
    if name in _M:
        return _M[name]
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    assert spec is not None and spec.loader is not None, fname
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _M[name] = mod
    return mod


def modules():
    sfv0 = _load("experiment_somafuzz_v0", "experiment_somafuzz_v0.py")
    sfv1 = _load("experiment_somafuzz_v01_audit", "experiment_somafuzz_v01_audit.py")
    sfv2 = _load("experiment_somafuzz_v02_audit", "experiment_somafuzz_v02_audit.py")
    return sfv0, sfv1, sfv2


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hseed(*parts: Any) -> int:
    """Deterministic 64-bit seed from string parts (stable across processes)."""
    h = hashlib.sha256(("|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(h[:8], "big")


# ---------------------------------------------------------------------------
# Task view (common adapter over FuzzTask / AuditTask)
# ---------------------------------------------------------------------------


@dataclass
class TaskView:
    key: str                 # "v0:175" / "v01:SX1-09/base" / "v02:SX2-01/base"
    corpus: str              # v0 | v01 | v02
    tid: str                 # "175" / "SX1-09/base"
    family: str
    kind: str                # oracle kind name (v0: the task name)
    variant: str             # normal | silent
    entry: str
    obj: Any
    cases: List[Tuple[tuple, str]]  # the published SomaFuzz audit corpus
    proto: str
    body: str

    def check(self, args: tuple, got: tuple) -> Tuple[bool, str]:
        try:
            return self.obj.check(args, got)
        except Exception as exc:  # noqa: BLE001
            return False, "ORACLE_ERROR: %r" % (exc,)

    def expected(self, args: tuple) -> Optional[tuple]:
        """Oracle expectation, or None when the v0 task uses a custom property check."""
        if self.corpus == "v0":
            if getattr(self.obj, "expect", None) is None:
                return None
            return tuple(self.obj.expect(args))
        if self.corpus == "v01":
            _, sfv1, _ = modules()
            return tuple(sfv1.oracle(self.kind, self.variant, args))
        _, _, sfv2 = modules()
        return tuple(sfv2.oracle(self.kind, self.variant, args))


class TaskSet:
    """All tasks of the three corpora plus deterministic shared seeds/baselines."""

    def __init__(self, keep_corpora: Optional[Sequence[str]] = None):
        sfv0, sfv1, sfv2 = modules()
        self.tasks: Dict[str, TaskView] = {}
        self.corpus_meta: Dict[str, dict] = {}

        # ---- v0: FuzzTask tasks, corpus from the audit generator (seed*1000003+tid, n=200)
        if keep_corpora is None or "v0" in keep_corpora:
            T0 = sfv0.build_all_tasks()
            for tid in sorted(T0):
                t = T0[tid]
                rng = random.Random(DEFAULT_SEED * 1000003 + tid)
                cases = t.gen(rng, 200)
                key = "v0:%d" % tid
                self.tasks[key] = TaskView(key=key, corpus="v0", tid=str(tid),
                                           family=t.family, kind=t.name, variant="normal",
                                           entry=t.name, obj=t, cases=cases,
                                           proto=t.proto, body=t.body)
            self.corpus_meta["v0"] = {
                "tasks": len(T0), "source": "experiment_somafuzz_v0.py build_all_tasks()",
                "corpus": "task.gen(random.Random(20261221*1000003+tid), 200)",
            }

        # ---- v0.1
        if keep_corpora is None or "v01" in keep_corpora:
            doc = json.loads((HERE / "succession_v01_tasks.json").read_text())
            T1 = sfv1.build_tasks(doc, 80)
            for tid, t in T1.items():
                key = "v01:%s" % tid
                self.tasks[key] = TaskView(key=key, corpus="v01", tid=tid, family=t.family,
                                           kind=t.kind, variant=t.variant,
                                           entry=t.entry_function, obj=t, cases=t.cases,
                                           proto=t.proto, body=t.body)
            self.v01_doc = doc
            self.corpus_meta["v01"] = {"tasks": len(T1),
                                       "source": "succession_v01_tasks.json + experiment_somafuzz_v01_audit.build_tasks(doc,80)"}

        # ---- v0.2
        if keep_corpora is None or "v02" in keep_corpora:
            doc = json.loads((HERE / "succession_v02_tasks.json").read_text())
            T2 = sfv2.build_tasks(doc, 80)
            for tid, t in T2.items():
                key = "v02:%s" % tid
                self.tasks[key] = TaskView(key=key, corpus="v02", tid=tid, family=t.family,
                                           kind=t.kind, variant=t.variant,
                                           entry=t.entry_function, obj=t, cases=t.cases,
                                           proto=t.proto, body=t.body)
            self.v02_doc = doc
            self.corpus_meta["v02"] = {"tasks": len(T2),
                                       "source": "succession_v02_tasks.json + experiment_somafuzz_v02_audit.build_tasks(doc,80)"}

        self.stats_cache: Dict[str, "TaskStats"] = {}
        self.ledger_task: Dict[str, dict] = {}
        self.ledger_candidate: Dict[str, dict] = {}

    # ---- deterministic per-task helpers --------------------------------

    def shared_seeds(self, key: str, n: int = N_SHARED_SEEDS) -> List[tuple]:
        """Same initial seeds for every arm: deterministic sample of the audit boundary corpus."""
        t = self.tasks[key]
        rng = random.Random(_hseed("somadversary-v0", DEFAULT_SEED, "seeds", key))
        boundary = [c for c in t.cases if c[1] != "rand"]
        chosen: List[Tuple[tuple, str]] = []
        seen = set()

        def take(pool):
            idx = list(range(len(pool)))
            rng.shuffle(idx)
            for i in idx:
                args = pool[i][0]
                if repr(args) in seen:
                    continue
                seen.add(repr(args))
                chosen.append(pool[i])
                if len(chosen) >= n:
                    return

        take(boundary)
        if len(chosen) < n:
            take(t.cases)
        return [c[0] for c in chosen[:n]]

    def random_cases(self, key: str, n: int) -> List[tuple]:
        """Fresh SomaFuzz random-generator cases (seeded; tag == 'rand' only)."""
        sfv0, sfv1, sfv2 = modules()
        t = self.tasks[key]
        rng = random.Random(_hseed("somadversary-v0", DEFAULT_SEED, "randgen", key))
        out: List[tuple] = []
        seen = set()
        for attempt in range(8):
            if t.corpus == "v0":
                cs = t.obj.gen(rng, n + 16)
            elif t.corpus == "v01":
                cs = sfv1.make_cases(t.kind, t.variant, rng, n + 16)
            else:
                cs = sfv2.make_cases(t.kind, t.variant, rng, n + 16)
            for args, tag in cs:
                if tag != "rand":
                    continue
                k = repr(args)
                if k in seen:
                    continue
                seen.add(k)
                out.append(args)
                if len(out) >= n:
                    return out
        return out[:n]

    def corpus_sample(self, key: str, n: int, exclude: Sequence[tuple] = ()) -> List[tuple]:
        t = self.tasks[key]
        ex = {repr(a) for a in exclude}
        pool = [a for a, _tag in t.cases if repr(a) not in ex]
        rng = random.Random(_hseed("somadversary-v0", DEFAULT_SEED, "sample", key))
        if len(pool) <= n:
            return pool
        return [pool[i] for i in rng.sample(range(len(pool)), n)]

    def corpus_prefix(self, key: str, n: int, exclude: Sequence[tuple] = ()) -> List[tuple]:
        t = self.tasks[key]
        ex = {repr(a) for a in exclude}
        out = [a for a, _tag in t.cases if repr(a) not in ex]
        return out[:n]

    def stats(self, key: str) -> "TaskStats":
        if key not in self.stats_cache:
            self.stats_cache[key] = analyze_task(self.tasks[key])
        return self.stats_cache[key]


# ---------------------------------------------------------------------------
# Candidate loaders
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    cid: str
    corpus: str
    task_key: str
    audit_value_wrong: bool
    audit_verdict: str
    origin: str
    code: str
    code_sha256: str
    raw_sha256: str


def load_candidates(ts: TaskSet) -> List[Candidate]:
    sfv0, sfv1, sfv2 = modules()
    out: List[Candidate] = []

    # v0 accepted C texts: re-extracted from the SomaCross full-448 record exactly
    # as experiment_somafuzz_v0.extract_accepted does, then scoped to the 63 tasks.
    if "v0" in ts.corpus_meta:
        res0 = json.loads((HERE / "somafuzz_v0_results.json").read_text())
        key_by_sha = {}
        for c in res0["candidates"]:
            key_by_sha[(str(c["task_id"]), c["text_sha256"])] = c
        recs = json.loads((HERE / "n1_01_somacross_full448_results.json").read_text())["records"]
        acc = sfv0.extract_accepted(recs)
        for a in acc:
            key = "v0:%s" % a["task_id"]
            if key not in ts.tasks:
                continue
            rawsha = _sha256(a["text"])
            rec = key_by_sha.get((str(a["task_id"]), rawsha))
            if rec is None:
                continue
            code = sfv0.candidate_code(a["text"])
            cid = "v0:%s:%s" % (a["task_id"], rawsha[:12])
            out.append(Candidate(cid=cid, corpus="v0", task_key=key,
                                 audit_value_wrong=(rec.get("verdict") == "VALUE_WRONG"),
                                 audit_verdict=str(rec.get("verdict")), origin=str(a.get("origin")),
                                 code=code, code_sha256=_sha256(code), raw_sha256=rawsha))

    for corpus, docattr, resfile, ansfile in (
        ("v01", "v01_doc", "somafuzz_v01_audit_results.json", "succession_v01_results.answers.jsonl"),
        ("v02", "v02_doc", "somafuzz_v02_audit_results.json", "succession_v02_results.answers.jsonl"),
    ):
        if corpus not in ts.corpus_meta:
            continue
        res = json.loads((HERE / resfile).read_text())
        by_sha = {c["text_sha256"]: c for c in res["candidates"]}
        rows = [json.loads(l) for l in (RECOVERY / ansfile).read_text().splitlines() if l.strip()]
        for a in rows:
            if not a.get("pass"):
                continue
            key = "%s:%s" % (corpus, a["task_id"])
            if key not in ts.tasks:
                continue
            code = sfv0.candidate_code(a["final_raw"])
            csha = _sha256(code)
            rec = by_sha.get(csha)
            if rec is None:
                continue
            cid = "%s:%s:%s" % (corpus, a["task_id"], csha[:12])
            out.append(Candidate(cid=cid, corpus=corpus, task_key=key,
                                 audit_value_wrong=(rec.get("verdict") == "VALUE_WRONG"),
                                 audit_verdict=str(rec.get("verdict")),
                                 origin="candidate", code=code, code_sha256=csha,
                                 raw_sha256=_sha256(a["final_raw"])))
    out.sort(key=lambda c: (c.corpus, c.task_key, c.cid))
    return out


# ---------------------------------------------------------------------------
# Task analysis: value ranges, list relations, dimension scalars
# ---------------------------------------------------------------------------


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


@dataclass
class TaskStats:
    nargs: int
    scalar_idx: List[int]
    list_idx: List[int]
    scalar_range: Dict[int, Tuple[int, int]]
    scalar_pool: Dict[int, List[int]]
    length_range: Dict[int, Tuple[int, int]]
    length_seen: Dict[int, List[int]]
    elem_range: Dict[int, Tuple[int, int]]
    elem_pool: Dict[int, List[int]]
    alphabet: Dict[int, Optional[List[int]]]
    was_sorted: Dict[int, bool]
    dim_scalars: List[int]
    # list arg index -> (relation kind, scalar indices) e.g. ("eq",(1,)) or ("sq",(2,))
    relations: Dict[int, Tuple[str, Tuple[int, ...]]]
    pair_le: List[Tuple[int, int]]
    pair_eq: List[Tuple[int, int]]
    sort_lists: bool


def analyze_task(t: TaskView) -> TaskStats:
    cases = [a for a, _tag in t.cases]
    nargs = len(cases[0])
    scalar_idx = [i for i in range(nargs) if all(_is_int(c[i]) for c in cases)]
    list_idx = [i for i in range(nargs) if all(isinstance(c[i], (list, tuple)) for c in cases)]

    scalar_range, scalar_pool = {}, {}
    length_range, length_seen, elem_range, elem_pool, alphabet = {}, {}, {}, {}, {}
    was_sorted = {}

    for i in scalar_idx:
        vs = [c[i] for c in cases]
        scalar_range[i] = (min(vs), max(vs))
    for i in list_idx:
        ln = [len(c[i]) for c in cases]
        length_range[i] = (min(ln), max(ln))
        length_seen[i] = sorted(set(ln))
        es = [v for c in cases for v in c[i]]
        elem_range[i] = (min(es) if es else 0, max(es) if es else 0)
        alphabet[i] = sorted(set(es)) if 0 < len(set(es)) <= 8 else None
        was_sorted[i] = all(list(c[i]) == sorted(c[i]) for c in cases)
    # boundary-only pools (the "boundary grammar").
    boundary = [a for a, tag in t.cases if tag != "rand"]
    for i in scalar_idx:
        vs = [a[i] for a in boundary]
        scalar_pool[i] = sorted(set(vs))
    for i in list_idx:
        es = [v for a in boundary for v in a[i]]
        elem_pool[i] = sorted(set(es))

    # ---- dimension / shape relations -------------------------------------
    # For each list index find a formula over scalar args that equals its length in
    # every corpus case: len == s_i, s_i^2, 2*s_i, 3*s_i, s_i*s_j, s_i-1, s_i+1.
    relations: Dict[int, Tuple[str, Tuple[int, ...]]] = {}
    dims = set()
    for j in list_idx:
        L = [len(c[j]) for c in cases]
        found: List[Tuple[str, Tuple[int, ...]]] = []
        for i in scalar_idx:
            s = [c[i] for c in cases]
            if all(v == l for v, l in zip(s, L)):
                found.append(("eq", (i,)))
            if all(v * v == l for v, l in zip(s, L)):
                found.append(("sq", (i,)))
            if all(2 * v == l for v, l in zip(s, L)):
                found.append(("2x", (i,)))
            if all(3 * v == l for v, l in zip(s, L)):
                found.append(("3x", (i,)))
            if all(v - 1 == l for v, l in zip(s, L)):
                found.append(("m1", (i,)))
            if all(v + 1 == l for v, l in zip(s, L)):
                found.append(("p1", (i,)))
        for a in range(len(scalar_idx)):
            for b in range(a + 1, len(scalar_idx)):
                ia, ib = scalar_idx[a], scalar_idx[b]
                if all(c[ia] * c[ib] == l for c, l in zip(cases, L)):
                    found.append(("prod", (ia, ib)))
        # prefer a simple relation
        pref = ["eq", "sq", "3x", "2x", "m1", "p1", "prod"]
        found.sort(key=lambda x: pref.index(x[0]))
        if found:
            relations[j] = found[0]
            dims.update(found[0][1])
        # also treat any scalar that participates in any matching relation as a dim
        for kind, ids in found:
            dims.update(ids)

    # ---- pairwise scalar invariants observed over the whole corpus --------
    pair_le, pair_eq = [], []
    for a in range(len(scalar_idx)):
        for b in range(a + 1, len(scalar_idx)):
            ia, ib = scalar_idx[a], scalar_idx[b]
            sv = [(c[ia], c[ib]) for c in cases]
            if all(x <= y for x, y in sv):
                pair_le.append((ia, ib))
            elif all(x >= y for x, y in sv):
                pair_le.append((ib, ia))
            if all(x == y for x, y in sv):
                pair_eq.append((ia, ib))

    sort_lists = t.kind in _SORT_PRESERVING
    return TaskStats(nargs=nargs, scalar_idx=scalar_idx, list_idx=list_idx,
                     scalar_range=scalar_range, scalar_pool=scalar_pool,
                     length_range=length_range, length_seen=length_seen,
                     elem_range=elem_range, elem_pool=elem_pool, alphabet=alphabet,
                     was_sorted=was_sorted, dim_scalars=sorted(dims),
                     relations=relations, pair_le=pair_le, pair_eq=pair_eq,
                     sort_lists=sort_lists)


# kinds whose input array(s) must be sorted (prompt precondition); after mutation we
# sort them non-decreasing.  Rotated-bsearch arrays accept a sorted array as a
# 0-rotation, so sorting stays inside the precondition.
_SORT_PRESERVING = {
    "upper_bound_i32", "count_occurrences_sorted_i32", "rotated_bsearch_i32",
    "intersect_sorted_i32", "two_sum_sorted_i32",
    "lower_bound_i32", "merge_sorted_i32",
}


# ---------------------------------------------------------------------------
# Boundary grammar (numeric pool per slot)
# ---------------------------------------------------------------------------

_COMMON = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 24, 25, 27,
           31, 32, 33, 49, 63, 64, 65, 97, 100, 101, 127, 128, 129, 254, 255, 256,
           257, 511, 512, 513, 999, 1000, 1023, 1024, 1025, 32767, 32768, 32769,
           65521, 65535, 65536, 65537, 65539, 1000000, 1000003, 1000033,
           INT32_MIN, INT32_MIN + 1, INT32_MAX - 1, INT32_MAX,
           2 ** 32 - 2, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1,
           2 ** 32 + 2, 2 ** 32 + 3, 2 ** 32 - 3, 2 ** 32 - 5,
           2 ** 63 - 1, 2 ** 63, 2 ** 63 + 1, 2 ** 63 + 2,
           2 ** 64 - 2, 2 ** 64 - 1,
           0xAAAAAAAA, 0x55555555, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555,
           0xFFFF0000, 0x0000FFFF, 0x0F0F0F0F, 0x12345678, 123456789,
           6074000000, 6074000999, 6074001000, 4294967291, 4294967295,
           626331, 837799, 77031, 6171, 871, 1674216078,
           4294836225, 4294967290, 4294967292, 4294967293, 4294967294]


def boundary_pool(lo: int, hi: int, extra: Sequence[int] = ()) -> List[int]:
    s = set(int(v) for v in extra if lo <= v <= hi)
    for v in _COMMON:
        if lo <= v <= hi:
            s.add(v)
    for b in range(0, 65):
        for v in (2 ** b - 1, 2 ** b, 2 ** b + 1, 2 ** b - 2, 2 ** b + 2):
            if lo <= v <= hi:
                s.add(v)
    s.add(lo)
    s.add(hi)
    return sorted(s)


# ---------------------------------------------------------------------------
# Mutation + validation
# ---------------------------------------------------------------------------


def _clone(args):
    return tuple(list(x) if isinstance(x, list) else x for x in args)


def _repaired(t: TaskView, st: TaskStats, args: tuple) -> Optional[tuple]:
    """Repair coupled values after a structural change; None when out of domain."""
    args = list(args)
    if t.kind == "hist_lower_median":
        # args = (counts[256], total); total must equal sum(counts) by the prompt.
        if len(args) != 2 or not isinstance(args[0], list):
            return None
        s = sum(args[0])
        if s > UINT32_MAX:
            return None
        args[1] = s
    if t.kind == "rle_decode_runs":
        arr = args[0]
        if len(arr) % 2 != 0:
            return None
        for k in range(0, len(arr), 2):
            if not (1 <= arr[k] <= 255):
                return None
        if sum(arr[k] for k in range(0, len(arr), 2)) > 4096:
            return None
    if t.kind.startswith("ringbuf_"):
        buf, cap, head, count = args[0], args[1], args[2], args[3]
        if cap < 1 or len(buf) != cap or not (0 <= head < cap) or not (0 <= count <= cap):
            return None
    if st.sort_lists:
        for j in st.list_idx:
            args[j] = sorted(args[j])
    if t.kind == "rotated_bsearch_i32":
        # prompt precondition: strictly increasing -> no duplicates after mutation
        args[0] = sorted(set(args[0]))
    return tuple(args)


_TYPE_BOUNDS = {
    "int": (INT32_MIN, INT32_MAX), "int32_t": (INT32_MIN, INT32_MAX),
    "unsigned": (0, UINT32_MAX), "unsigned int": (0, UINT32_MAX),
    "uint32_t": (0, UINT32_MAX), "int64_t": (-(2 ** 63), 2 ** 63 - 1),
    "uint64_t": (0, UINT64_MAX), "size_t": (0, UINT64_MAX),
    "long long": (-(2 ** 63), 2 ** 63 - 1),
    "unsigned long long": (0, UINT64_MAX), "uint16_t": (0, 65535),
    "uint8_t": (0, 255), "bool": (0, 1),
}


def _type_bound(ty: str):
    ty = ty.replace("const", "").replace("restrict", "").strip()
    ty = re.sub(r"\s+", " ", ty)
    return _TYPE_BOUNDS.get(ty)


def _output_bound(t: TaskView):
    """Range the declared C signature permits for the oracle's output tuple.

    Any expected value outside it means the mutated input has no representable
    answer (the audit generators deliberately stayed inside); such a case is
    outside the prompt domain and must not be counted as a candidate failure.
    """
    sig = t.proto.strip().rstrip(";")
    mm = re.match(r"^(.*?)\s+(\w+)\s*\(", sig)
    if not mm:
        return None
    ret = mm.group(1).strip()
    bounds = []
    if ret != "void":
        b = _type_bound(ret)
        if b:
            bounds.append(b)
    try:
        inside = sig[sig.index("(") + 1:sig.rindex(")")]
    except ValueError:
        return None
    # out-array pointer params can hold values of another type than the return
    # value (e.g. size_t count + int32 elements), so allow the union.
    for p in inside.split(","):
        p = p.strip()
        if "*" in p:
            b = _type_bound(p.split("*")[0])
        elif "[" in p:
            b = _type_bound(p.split("[")[0])
        else:
            b = None
        if b:
            bounds.append(b)
    if not bounds:
        return None
    return (min(b[0] for b in bounds), max(b[1] for b in bounds))


def _expected_in_bound(t: TaskView, exp) -> bool:
    if exp is None:
        return True
    b = _output_bound(t)
    if b is None:
        return True
    lo, hi = b
    for v in exp:
        if not _is_int(v) or not (lo <= v <= hi):
            return False
    return True


def validate_case(t: TaskView, st: TaskStats, args: tuple) -> bool:
    """Cheap, conservative prompt-domain validity for a mutated case."""
    if len(args) != st.nargs:
        return False
    for i in st.scalar_idx:
        lo, hi = st.scalar_range[i]
        if not (lo <= args[i] <= hi):
            return False
    for i in st.list_idx:
        L = args[i]
        if len(L) > 4096:
            return False
        lo, hi = st.elem_range[i]
        if any(not (lo <= v <= hi) for v in L):
            return False
    # shape relations must hold after every mutation (resize + crossover + dims)
    for j, (rkind, ids) in st.relations.items():
        L = len(args[j])
        if rkind == "eq" and args[ids[0]] != L:
            return False
        if rkind == "sq" and args[ids[0]] * args[ids[0]] != L:
            return False
        if rkind == "2x" and 2 * args[ids[0]] != L:
            return False
        if rkind == "3x" and 3 * args[ids[0]] != L:
            return False
        if rkind == "m1" and args[ids[0]] - 1 != L:
            return False
        if rkind == "p1" and args[ids[0]] + 1 != L:
            return False
        if rkind == "prod" and args[ids[0]] * args[ids[1]] != L:
            return False
    # small enumerated value alphabets are prompt domains (e.g. dutch_flag 0/1/2)
    for i in st.list_idx:
        alpha = st.alphabet.get(i)
        if alpha is not None and len(alpha) <= 4 and any(v not in alpha for v in args[i]):
            return False
    for a, b in st.pair_le:
        if not (args[a] <= args[b]):
            return False
    for a, b in st.pair_eq:
        if args[a] != args[b]:
            return False
    try:
        if t.corpus in ("v01", "v02"):
            exp = t.expected(args)
        elif getattr(t.obj, "expect", None) is not None:
            exp = t.obj.expect(args)
        else:
            exp = None
    except Exception:
        return False
    if not _expected_in_bound(t, exp):
        return False
    return True


def _set_scalar(st: TaskStats, args: list, i: int, v: int) -> None:
    lo, hi = st.scalar_range[i]
    args[i] = max(lo, min(hi, int(v)))


def _sync_relation(st: TaskStats, args: list, j: int, newlen: int) -> bool:
    """After resizing list j to newlen, sync its dimension scalar(s); False if impossible."""
    rel = st.relations.get(j)
    if rel is None:
        return True  # no dimension coupling -> free length (shape is implicit)
    kind, ids = rel
    if kind == "eq":
        i = ids[0]
        lo, hi = st.scalar_range[i]
        if not (lo <= newlen <= hi):
            return False
        args[i] = newlen
        return True
    if kind == "sq":
        i = ids[0]
        r = int(round(math.isqrt(newlen)))
        if r * r != newlen:
            return False
        lo, hi = st.scalar_range[i]
        if not (lo <= r <= hi):
            return False
        args[i] = r
        return True
    if kind == "3x":
        i = ids[0]
        if newlen % 3:
            return False
        v = newlen // 3
        lo, hi = st.scalar_range[i]
        if not (lo <= v <= hi):
            return False
        args[i] = v
        return True
    if kind == "2x":
        i = ids[0]
        if newlen % 2:
            return False
        v = newlen // 2
        lo, hi = st.scalar_range[i]
        if not (lo <= v <= hi):
            return False
        args[i] = v
        return True
    if kind in ("m1", "p1"):
        i = ids[0]
        v = newlen + 1 if kind == "m1" else newlen - 1
        lo, hi = st.scalar_range[i]
        if not (lo <= v <= hi):
            return False
        args[i] = v
        return True
    return False  # product relations are not resized here


def _length_candidates(st: TaskStats, j: int, cur: int) -> List[int]:
    cands = {cur, cur + 1, cur - 1, cur * 2, max(0, cur // 2),
             0, 1, 2, 3, 4, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129,
             254, 255, 256, 257, 511, 512, 1024, 4095, 4096}
    for v in st.length_seen.get(j, []):
        cands.add(v)
    return sorted(x for x in cands if 0 <= x <= 4096)


def mutate_case(t: TaskView, st: TaskStats, args: tuple, rng: random.Random,
                archive: Sequence[tuple]) -> Optional[tuple]:
    """One mutation (or crossover) of a valid case.  Returns None when invalid/duplicate."""
    a = [list(x) if isinstance(x, list) else x for x in args]
    sc = [i for i in st.scalar_idx if i not in st.dim_scalars]
    ops = ["snap", "local", "double", "bitflip", "setedge", "elem", "fill",
           "crossover", "resize", "fillgrow"]
    if not st.list_idx:
        ops = ["snap", "local", "double", "bitflip", "setedge"]
    if not sc and not st.list_idx:
        return None
    if not st.list_idx:
        ops = [o for o in ops if o in ("snap", "local", "double", "bitflip", "setedge")]
    if not sc:
        ops = [o for o in ops if o not in ("snap", "local", "double", "bitflip", "setedge")]
        if not st.list_idx:
            return None
    op = rng.choice(ops)

    if op in ("snap", "local", "double", "bitflip", "setedge"):
        i = rng.choice(sc)
        lo, hi = st.scalar_range[i]
        pool = boundary_pool(lo, hi, st.scalar_pool.get(i, []))
        if op == "snap":
            a[i] = rng.choice(pool)
        elif op == "local":
            a[i] = a[i] + rng.choice([-3, -2, -1, 1, 2, 3])
        elif op == "double":
            a[i] = a[i] * rng.choice([2, 3, 10]) if rng.random() < 0.7 else (a[i] // 2)
        elif op == "bitflip":
            v = abs(int(a[i]))
            b = rng.randrange(0, max(1, v.bit_length() + 1))
            a[i] = a[i] ^ (1 << b) if a[i] >= 0 else a[i] + (1 << b)
        elif op == "setedge":
            a[i] = rng.choice([lo, hi, hi - 1 if hi > lo else hi])
        _set_scalar(st, a, i, a[i])

    elif op == "elem" and st.list_idx:
        j = rng.choice(st.list_idx)
        L = a[j]
        if not L:
            return None
        k = rng.randrange(len(L))
        lo, hi = st.elem_range[j]
        alpha = st.alphabet[j]
        if alpha is not None and rng.random() < 0.6:
            L[k] = rng.choice(alpha)
        else:
            r = rng.random()
            if r < 0.45:
                L[k] = rng.choice(boundary_pool(lo, hi, st.elem_pool.get(j, [])))
            elif r < 0.65:
                L[k] = L[k] + rng.choice([-1, 1, 2, -2, 10])
            elif r < 0.8:
                L[k] = L[k] * rng.choice([2, 3, 10])
            elif r < 0.9 and len(L) > 1:
                L[k] = L[rng.randrange(len(L))]
            else:
                L[k] = rng.choice([lo, hi])
            L[k] = max(lo, min(hi, int(L[k])))

    elif op == "fill" and st.list_idx:
        j = rng.choice(st.list_idx)
        L = a[j]
        if not L:
            return None
        lo, hi = st.elem_range[j]
        alpha = st.alphabet[j]
        if alpha is not None:
            v = rng.choice(alpha)
        else:
            v = rng.choice([rng.choice(L), rng.choice(boundary_pool(lo, hi, st.elem_pool.get(j, []))),
                            lo, hi])
        a[j] = [v] * len(L)

    elif op == "fillgrow" and st.list_idx:
        j = rng.choice(st.list_idx)
        L = a[j]
        lo, hi = st.elem_range[j]
        alpha = st.alphabet[j]
        if alpha is not None:
            v = rng.choice(alpha)
        else:
            v = rng.choice([rng.choice(L) if L else lo, lo, hi])
        lp = [x for x in _length_candidates(st, j, len(L)) if x >= 1]
        newlen = rng.choice(lp)
        a[j] = [v] * newlen
        if not _sync_relation(st, a, j, newlen):
            return None

    elif op == "resize" and st.list_idx:
        j = rng.choice(st.list_idx)
        cur = len(a[j])
        lp = [x for x in _length_candidates(st, j, cur) if x != cur]
        if not lp:
            return None
        newlen = rng.choice(lp)
        L = a[j]
        if newlen < cur:
            a[j] = L[:newlen]
        else:
            fill = rng.choice(L) if L else st.elem_range[j][0]
            a[j] = L + [fill] * (newlen - cur)
        if not _sync_relation(st, a, j, newlen):
            return None

    elif op == "crossover":
        # element-wise crossover with another archive member with identical shape.
        donors = [x for x in archive if x is not args and len(x) == len(a)
                  and all((isinstance(x[i], list) == isinstance(a[i], list)) for i in range(len(a)))
                  and all((len(x[i]) == len(a[i])) for i in range(len(a)) if isinstance(a[i], list))]
        if not donors:
            return None
        d = rng.choice(donors)
        for i in range(len(a)):
            if isinstance(a[i], list):
                for k in range(len(a[i])):
                    if rng.random() < 0.5:
                        a[i][k] = d[i][k]
            elif rng.random() < 0.5:
                a[i] = d[i]

    out = tuple(a)
    out = _repaired(t, st, out)
    if out is None:
        return None
    if not validate_case(t, st, out):
        return None
    if repr(out) == repr(args):
        return None
    return out


# ---------------------------------------------------------------------------
# Fitness / archive scoring
# ---------------------------------------------------------------------------


def input_pressure(args: tuple) -> float:
    """Cheap boundary-pressure heuristic purely from the input shape (no oracle needed)."""
    nums: List[int] = []
    lens: List[int] = []
    for x in args:
        if isinstance(x, (list, tuple)):
            lens.append(len(x))
            nums.extend(abs(int(v)) for v in x)
        elif _is_int(x):
            nums.append(abs(int(x)))
    bits = max((v.bit_length() for v in nums), default=0)
    ln = max(lens, default=0)
    return bits / 64.0 + min(ln, 256) / 256.0 * 0.5 + (0.1 if lens else 0.0)


# ---------------------------------------------------------------------------
# Compile + run helpers
# ---------------------------------------------------------------------------


def _pick_mode():
    sfv0, _, _ = modules()
    modes = [m for m in sfv0.discover_modes(include_gcc15=False) if m.name == "clang_O2"]
    return modes[0] if modes else None


def _value_modes():
    """clang -O2 first, then gcc-15 -O2 (the GNU-extension graph answers need it)."""
    sfv0, _, _ = modules()
    out = [m for m in sfv0.discover_modes(include_gcc15=True)
           if not m.sanitizer and m.name in ("clang_O2", "gcc15_O2")]
    out.sort(key=lambda m: 0 if m.name == "clang_O2" else 1)
    return out


class Builder:
    """Compiles candidate + generated driver once; runs arbitrary case batches."""

    def __init__(self, tmp_root: Path, timeout: float = DEFAULT_TIMEOUT):
        sfv0, _, _ = modules()
        self.sfv0 = sfv0
        self.tmp_root = tmp_root
        self.timeout = timeout
        self.mode = _pick_mode()
        self.modes = _value_modes() or ([self.mode] if self.mode else [])
        self._n = 0
        self.compiled = 0
        self.compile_fails = 0
        self.answers_total = 0
        self.last_mode = None

    def build(self, t: TaskView, code: str) -> Optional[Path]:
        sfv0 = self.sfv0
        self._n += 1
        wd = self.tmp_root / ("c%05d" % self._n)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "cand.c").write_text(sfv0.BASE_HEADERS + "\n" + code)
        (wd / "driver.c").write_text(sfv0.driver_source(t.obj))
        for mi, mode in enumerate(self.modes):
            cobj = wd / ("cand%d.o" % mi)
            dobj = wd / ("driver%d.o" % mi)
            exe = wd / ("run%d" % mi)
            ok, err = sfv0._compile_tu(mode.cc, mode.flags, wd / "cand.c", cobj,
                                       extra=["-Dmain=__soma_candidate_main"])
            if not ok:
                continue
            ok, err = sfv0._compile_tu(mode.cc, mode.flags, wd / "driver.c", dobj)
            if not ok:
                continue
            try:
                p = subprocess.run([mode.cc] + mode.flags + [str(cobj), str(dobj), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=120)
            except Exception:
                continue
            if p.returncode != 0:
                continue
            self.compiled += 1
            self.last_mode = mode.name
            return exe
        self.compile_fails += 1
        return None

    def run_batch(self, exe: Path, cases: Sequence[tuple]):
        """Run one batch; return (got_by_index, timed_out, exit_code, stderr_tail)."""
        sfv0 = self.sfv0
        text = sfv0.cases_to_text([(c, "x") for c in cases])
        timed_out = False
        try:
            p = subprocess.run([str(exe)], input=text, capture_output=True, text=True,
                               timeout=self.timeout)
            rc, out, errout = p.returncode, p.stdout or "", p.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            out = exc.stdout or ""
            errout = exc.stderr or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(errout, bytes):
                errout = errout.decode("utf-8", "replace")
            rc = None
        got, _begun = sfv0.parse_driver_output(out)
        return got, timed_out, rc, (errout or "")[-500:]


def judge_batch(t: TaskView, cases: Sequence[tuple], got: Dict[int, tuple]):
    """Return list of (ok, msg) for answered cases (None when unanswered)."""
    out = []
    for i, args in enumerate(cases):
        if i in got:
            ok, msg = t.check(args, got[i])
            out.append((ok, msg, got[i]))
        else:
            out.append((None, "", None))
    return out


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def run_static_arm(exe: Path, builder: Builder, t: TaskView, cases: Sequence[tuple]):
    """Evaluate a fixed list of cases in one batch.  Returns (found, evals, witness)."""
    got, timed_out, rc, err = builder.run_batch(exe, cases)
    js = judge_batch(t, cases, got)
    n_eval = sum(1 for j in js if j[0] is not None)
    for i, (ok, msg, g) in enumerate(js):
        if ok is False and not str(msg).startswith("ORACLE_ERROR"):
            return True, n_eval, witness_record(t, cases[i], g, msg)
    return False, n_eval, None


def witness_record(t: TaskView, args: tuple, got: Optional[tuple], msg: str) -> dict:
    rec = {"args_repr": repr(args)[:4000], "got": list(got) if got is not None else None,
           "msg": str(msg)[:800]}
    try:
        exp = t.expected(args)
        rec["expected"] = list(exp) if exp is not None else None
    except Exception:
        rec["expected"] = None
    return rec


def run_adaptive_arm(exe: Path, builder: Builder, t: TaskView, st: TaskStats,
                     shared: Sequence[tuple], budget: int, seed: int):
    """Adaptive loop: shared seeds first, then oracle-guided mutations in batches."""
    rng = random.Random(_hseed("somadversary-v0", seed, "adaptive", t.key))
    archive: List[tuple] = []
    seen = set()
    seen_out = set()
    scores: Dict[str, float] = {}
    evaluated = 0
    first_witness = None

    def evaluate_batch(cases: List[tuple]):
        nonlocal evaluated, first_witness
        got, timed_out, rc, err = builder.run_batch(exe, cases)
        js = judge_batch(t, cases, got)
        n = 0
        for i, args in enumerate(cases):
            ok, msg, g = js[i]
            if ok is None:
                continue
            n += 1
            if ok is False and not str(msg).startswith("ORACLE_ERROR"):
                if first_witness is None:
                    first_witness = witness_record(t, args, g, msg)
            # novelty / pressure fitness
            sig = None
            if g is not None:
                sig = hashlib.sha1(repr(g).encode()).hexdigest()
                if sig not in seen_out:
                    seen_out.add(sig)
            elif t.corpus != "v0":
                try:
                    exp = t.expected(args)
                    sig = hashlib.sha1(repr(exp).encode()).hexdigest()
                    if sig not in seen_out:
                        seen_out.add(sig)
                except Exception:
                    pass
            nov = 1.0 if sig is not None and len(seen_out) <= max(3, len(archive)) else 0.0
            scores[repr(args)] = 1.0 + 2.0 * nov + input_pressure(args)
            archive.append(args)
        evaluated += n
        return n

    # round 0: the shared initial seeds (same for every arm)
    queue = [c for c in shared][:budget]
    evaluate_batch(queue)
    for c in queue:
        seen.add(repr(c))

    while evaluated < budget and first_witness is None:
        need = min(BATCH, budget - evaluated)
        batch: List[tuple] = []
        attempts = 0
        while len(batch) < need and attempts < 200:
            attempts += 1
            # parent choice: 50% weighted toward high-fitness archive, else uniform
            if archive and rng.random() < 0.7:
                ws = [scores.get(repr(x), 1.0) for x in archive]
                tot = sum(ws)
                r = rng.random() * tot
                acc = 0.0
                parent = archive[-1]
                for x, w in zip(archive, ws):
                    acc += w
                    if acc >= r:
                        parent = x
                        break
            else:
                parent = rng.choice(archive) if archive else queue[-1]
            child = mutate_case(t, st, parent, rng, archive)
            if child is None:
                continue
            k = repr(child)
            if k in seen:
                continue
            seen.add(k)
            batch.append(child)
        if not batch:
            break
        # cross-check: a child that duplicates a seed already evaluated is skipped
        evaluate_batch(batch)
        if evaluated < budget and first_witness is None and rng.random() < 0.1:
            # small restart pressure: re-seed parent pool (no evaluation)
            pass

    return first_witness is not None, evaluated, first_witness


# ---------------------------------------------------------------------------
# Reference control
# ---------------------------------------------------------------------------


def control_references(ts: TaskSet) -> List[dict]:
    """Deterministic 30-reference calibration set + the full known-clean reference pool."""
    sfv0, sfv1, sfv2 = modules()
    refs: List[dict] = []   # primary 30
    pool: List[dict] = []   # all known-clean references

    # v0: experiment_somafuzz_control_v0.REFERENCES (63 references, audit CLEAN)
    if "v0" in ts.corpus_meta:
        c0 = _load("experiment_somafuzz_control_v0", "experiment_somafuzz_control_v0.py")
        ids = sorted(c0.REFERENCES)
        for tid in ids:
            key = "v0:%d" % tid
            if key in ts.tasks:
                pool.append({"ref_id": "v0:%d" % tid, "task_key": key, "code": c0.REFERENCES[tid],
                             "source": "experiment_somafuzz_control_v0.REFERENCES"})
        step = max(1, len(ids) // 10)
        for tid in ids[::step][:10]:
            key = "v0:%d" % tid
            refs.append({"ref_id": "v0:%d" % tid, "task_key": key,
                         "code": c0.REFERENCES[tid],
                         "source": "experiment_somafuzz_control_v0.REFERENCES"})

    for corpus, docattr in (("v01", "v01_doc"), ("v02", "v02_doc")):
        if corpus not in ts.corpus_meta:
            continue
        doc = getattr(ts, docattr)
        raw = {t["task_id"]: t["reference_solution_c"] for t in doc["tasks"]
               if t.get("reference_solution_c")}
        ids = sorted(k for k in raw if ("%s:%s" % (corpus, k)) in ts.tasks)
        # known-bad reference from the v0.2 audit: SX2-01 (total==UINT32_MAX) is
        # excluded from the control set, never silently counted as a pass.
        known_bad = set()
        if corpus == "v02":
            known_bad = {"SX2-01/base", "SX2-01/invariant", "SX2-01/coverage"}
        clean = [k for k in ids if k not in known_bad]
        for k in clean:
            key = "%s:%s" % (corpus, k)
            pool.append({"ref_id": key, "task_key": key,
                         "code": sfv0.candidate_code(raw[k]),
                         "source": "succession_%s_tasks.json:reference_solution_c" % corpus})
        step = max(1, len(clean) // 10)
        for k in clean[::step][:10]:
            key = "%s:%s" % (corpus, k)
            refs.append({"ref_id": key, "task_key": key,
                         "code": sfv0.candidate_code(raw[k]),
                         "source": "succession_%s_tasks.json:reference_solution_c" % corpus})

    # de-dupe (if the two strides coincide with previous)
    seen = set()
    out = []
    for r in refs:
        if r["ref_id"] in seen:
            continue
        seen.add(r["ref_id"])
        out.append(r)
    return out, pool


# ---------------------------------------------------------------------------
# Dry run / preflight
# ---------------------------------------------------------------------------


def dry_run(ts: TaskSet, candidates: Sequence[Candidate]) -> dict:
    sfv0, sfv1, sfv2 = modules()
    by_corpus = {}
    for corpus in ("v0", "v01", "v02"):
        cs = [c for c in candidates if c.corpus == corpus]
        ts_keys = [k for k in ts.tasks if ts.tasks[k].corpus == corpus]
        nb = sum(len([1 for _a, tag in ts.tasks[k].cases if tag != "rand"]) for k in ts_keys)
        nr = sum(len([1 for _a, tag in ts.tasks[k].cases if tag == "rand"]) for k in ts_keys)
        by_corpus[corpus] = {
            "candidates": len(cs), "tasks": len(ts_keys),
            "value_wrong": sum(1 for c in cs if c.audit_value_wrong),
            "boundary_cases": nb, "random_cases": nr,
        }
    # seed + baseline construction self-check (no compilation)
    shared_ok = 0
    for k in ts.tasks:
        if len(ts.shared_seeds(k)) == N_SHARED_SEEDS:
            shared_ok += 1
    refs, pool = control_references(ts)
    return {
        "candidates": len(candidates),
        "tasks": len(ts.tasks),
        "by_corpus": by_corpus,
        "value_wrong_total": sum(1 for c in candidates if c.audit_value_wrong),
        "tasks_with_shared_seeds": shared_ok,
        "budget_per_candidate_per_arm": DEFAULT_BUDGET,
        "shared_seeds": N_SHARED_SEEDS,
        "arms": ["adaptive", "sf_randgen", "sf_corpus_sample", "sf_corpus_prefix"],
        "control_references_primary": len(refs),
        "control_references_pool": len(pool),
        "control_primary_ids": [r["ref_id"] for r in refs],
        "toolchain": {"clang": shutil.which("clang"), "gcc15": shutil.which("gcc-15")},
    }


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


def selftest() -> int:
    ok = 0
    fail = []
    ts = TaskSet()
    sfv0, sfv1, sfv2 = modules()

    # basic corpus counts
    by_corpus = {}
    for k, t in ts.tasks.items():
        by_corpus.setdefault(t.corpus, []).append(k)
    for c, n in EXPECT_TASKS.items():
        if len(by_corpus.get(c, [])) != n:
            fail.append("task count %s" % c)
        else:
            ok += 1

    cands = load_candidates(ts)
    for c, n in EXPECT_CANDIDATES.items():
        if sum(1 for x in cands if x.corpus == c) != n:
            fail.append("candidate count %s" % c)
        else:
            ok += 1
    for c, n in EXPECT_AUDIT_VALUE_WRONG.items():
        if sum(1 for x in cands if x.corpus == c and x.audit_value_wrong) != n:
            fail.append("value-wrong count %s" % c)
        else:
            ok += 1

    # determinism of shared seeds
    k = next(iter(ts.tasks))
    a = ts.shared_seeds(k)
    b = ts.shared_seeds(k)
    if a == b and len(a) == N_SHARED_SEEDS:
        ok += 1
    else:
        fail.append("shared seeds deterministic")

    # shared seed validity (oracle accepts / check has no ORACLE_ERROR)
    bad = 0
    for kk in list(ts.tasks)[:40]:
        st = ts.stats(kk)
        for a in ts.shared_seeds(kk):
            if not validate_case(ts.tasks[kk], st, a):
                bad += 1
    if bad == 0:
        ok += 1
    else:
        fail.append("shared seeds validity (%d)" % bad)

    # mutation smoke test: generate 300 mutations for several tasks; ensure valid
    rng = random.Random(7)
    for kk in list(ts.tasks)[:15] + list(ts.tasks)[-10:]:
        t = ts.tasks[kk]
        st = ts.stats(kk)
        seeds = ts.shared_seeds(kk)
        arch = list(seeds)
        for _ in range(120):
            child = mutate_case(t, st, rng.choice(arch), rng, arch)
            if child is not None:
                if not validate_case(t, st, child):
                    fail.append("invalid mutation %s" % kk)
                    break
                arch.append(child)
    ok += 1

    # judge: oracle mismatch detection on a known witness arg set
    # task 308 isqrt(1) -> 1 expected
    key = "v0:308"
    if key in ts.tasks:
        t = ts.tasks[key]
        chk = t.check((1,), (0,))
        if chk[0] is False and not chk[1].startswith("ORACLE_ERROR"):
            ok += 1
        else:
            fail.append("oracle check 308")
        # the true answer must pass the oracle
        chk2 = t.check((1,), (1,))
        if chk2[0] is True:
            ok += 1
        else:
            fail.append("oracle accept 308")

    # budget arithmetic
    if DEFAULT_BUDGET == N_SHARED_SEEDS + 7 * BATCH:
        ok += 1
    else:
        fail.append("budget arithmetic")

    # reference control set count and deterministic ids
    refs, pool = control_references(ts)
    if len(refs) == 30 and len({r["ref_id"] for r in refs}) == 30:
        ok += 1
    else:
        fail.append("control refs (%d)" % len(refs))

    print("selftest: %d passed, %d failed" % (ok, len(fail)))
    for f in fail[:20]:
        print("  FAIL:", f)
    return 0 if not fail else 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SomaAdversary v0 pilot (adaptive vs fixed-random, equal budget)")
    ap.add_argument("--dry-run", action="store_true", help="load inputs and print the plan; no compilation")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--only-corpus", action="append", default=[])
    ap.add_argument("--only-task", action="append", default=[],
                    help="task key / suffix (e.g. v0:308 or 308)")
    ap.add_argument("--limit-candidates", type=int, default=0)
    ap.add_argument("--keep-tmp", default="")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--control-all", action="store_true",
                    help="also run adaptive on the full known-clean reference pool")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    keep = [c for c in args.only_corpus if c]
    ts = TaskSet(keep_corpora=keep or None)
    if args.only_task:
        wanted = set()
        for x in args.only_task:
            wanted.add(x)
            for k in list(ts.tasks):
                if k.endswith(x) or ("/" + x) in k:
                    wanted.add(k)
        ts.tasks = {k: v for k, v in ts.tasks.items() if k in wanted or any(
            k.endswith(":" + x) for x in args.only_task)}
        for k in list(ts.stats_cache):
            if k not in ts.tasks:
                del ts.stats_cache[k]

    candidates = [c for c in load_candidates(ts) if c.task_key in ts.tasks]
    if args.limit_candidates:
        candidates = candidates[:args.limit_candidates]

    if args.dry_run:
        info = dry_run(ts, candidates)
        print(json.dumps(info, indent=1)[:20000])
        return 0

    # ---------------- real run -------------------------------------------
    t0 = time.time()
    mode = _pick_mode()
    if mode is None:
        print("[error] no clang value mode available")
        return 2
    print("[mode] %s %s" % (mode.name, " ".join(mode.flags)), flush=True)
    print("[scope] tasks=%d candidates=%d budget=%d shared=%d" %
          (len(ts.tasks), len(candidates), args.budget, N_SHARED_SEEDS), flush=True)

    tmp_root = Path(args.keep_tmp) if args.keep_tmp else Path(tempfile.mkdtemp(prefix="somadversary_"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    builder = Builder(tmp_root, timeout=args.timeout)

    arms = ["adaptive", "sf_randgen", "sf_corpus_sample", "sf_corpus_prefix"]
    records: List[dict] = []
    arm_summary = {a: {"found": 0, "evals": 0, "found_candidates": []} for a in arms}
    n_shared = N_SHARED_SEEDS
    extra = args.budget - n_shared

    try:
        # ---------------- candidate arms --------------------------------
        for ci, cand in enumerate(candidates, 1):
            t = ts.tasks[cand.task_key]
            st = ts.stats(cand.task_key)
            sh = ts.shared_seeds(cand.task_key, min(n_shared, args.budget))

            exe = builder.build(t, cand.code)
            rec = {"cid": cand.cid, "corpus": cand.corpus, "task_key": cand.task_key,
                   "task_id": cand.task_key.split(":", 1)[1],
                   "family": t.family, "kind": t.kind, "audit_value_wrong": cand.audit_value_wrong,
                   "audit_verdict": cand.audit_verdict, "code_sha256": cand.code_sha256,
                   "arms": {}}
            rec["compiled_mode"] = builder.last_mode if exe is not None else None
            if exe is None:
                rec["compile_fail"] = True
                records.append(rec)
                continue

            # adaptive
            found, ev, wit = run_adaptive_arm(exe, builder, t, st, sh, args.budget, args.seed)
            rec["arms"]["adaptive"] = {"found": found, "evals": ev, "witness": wit}
            # fixed-random generator baseline: shared seeds + fresh SomaFuzz random cases
            rc = list(sh) + ts.random_cases(cand.task_key, max(0, extra))[:max(0, extra)]
            f, ev, wit = run_static_arm(exe, builder, t, rc[:args.budget])
            rec["arms"]["sf_randgen"] = {"found": f, "evals": ev, "witness": wit}
            # uniform sample of the fixed SomaFuzz corpus (shared seeds included)
            cs = list(sh) + ts.corpus_sample(cand.task_key, max(0, extra), exclude=sh)
            f, ev, wit = run_static_arm(exe, builder, t, cs[:args.budget])
            rec["arms"]["sf_corpus_sample"] = {"found": f, "evals": ev, "witness": wit}
            # boundary-first prefix of the fixed SomaFuzz corpus (strong baseline)
            cp = list(sh) + ts.corpus_prefix(cand.task_key, max(0, extra), exclude=sh)
            f, ev, wit = run_static_arm(exe, builder, t, cp[:args.budget])
            rec["arms"]["sf_corpus_prefix"] = {"found": f, "evals": ev, "witness": wit}

            for a in arms:
                if rec["arms"][a]["found"]:
                    arm_summary[a]["found"] += 1
                    arm_summary[a]["found_candidates"].append(cand.cid)
                arm_summary[a]["evals"] += rec["arms"][a]["evals"]
            records.append(rec)

            tags = []
            for a in arms:
                if rec["arms"][a]["found"]:
                    tags.append(a + ":FOUND")
            print("[%d/%d] %-30s %-24s audit=%-12s %s" %
                  (ci, len(candidates), cand.cid[:30], t.kind[:22],
                   cand.audit_verdict, " ".join(tags) or "-"), flush=True)
            sys.stdout.flush()

        # ---------------- reference control ------------------------------
        control_out = {"primary": [], "summary": {}}
        if not args.no_control:
            refs, pool = control_references(ts)
            for ri, r in enumerate(refs, 1):
                key = r["task_key"]
                if key not in ts.tasks:
                    continue
                t = ts.tasks[key]
                st = ts.stats(key)
                sh = ts.shared_seeds(key, min(n_shared, args.budget))
                exe = builder.build(t, r["code"])
                out = {"ref_id": r["ref_id"], "source": r["source"], "compiled": exe is not None,
                       "pass": False}
                if exe is not None:
                    found, ev, wit = run_adaptive_arm(exe, builder, t, st, sh,
                                                      args.budget, args.seed)
                    out["pass"] = not found
                    out["found_mismatch"] = found
                    out["evals"] = ev
                    out["witness"] = wit
                control_out["primary"].append(out)
                print("[control %d/%d] %-28s %s" %
                      (ri, len(refs), r["ref_id"], "PASS" if out["pass"] else "MISMATCH"), flush=True)
            npass = sum(1 for x in control_out["primary"] if x["pass"])
            control_out["summary"]["primary_pass"] = npass
            control_out["summary"]["primary_total"] = len(control_out["primary"])
            control_out["summary"]["primary_ids"] = [r["ref_id"] for r in refs]

            if args.control_all:
                # adaptive only on the whole known-clean pool (secondary robustness)
                extra_out = []
                for ri, r in enumerate(pool, 1):
                    if r["ref_id"] in set(control_out["summary"]["primary_ids"]):
                        continue
                    key = r["task_key"]
                    if key not in ts.tasks:
                        continue
                    t = ts.tasks[key]
                    st = ts.stats(key)
                    sh = ts.shared_seeds(key, min(n_shared, args.budget))
                    exe = builder.build(t, r["code"])
                    out = {"ref_id": r["ref_id"], "pass": False, "compiled": exe is not None}
                    if exe is not None:
                        found, ev, wit = run_adaptive_arm(exe, builder, t, st, sh,
                                                          args.budget, args.seed)
                        out["pass"] = not found
                        out["found_mismatch"] = found
                        out["evals"] = ev
                        out["witness"] = wit
                    extra_out.append(out)
                    print("[control-all %d/%d] %-28s %s" % (ri, len(pool), r["ref_id"],
                                                           "PASS" if out["pass"] else "MISMATCH"),
                          flush=True)
                control_out["extended"] = extra_out
                control_out["summary"]["extended_pass"] = sum(1 for x in extra_out if x["pass"])
                control_out["summary"]["extended_total"] = len(extra_out)
    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)

    # ---------------- summary -------------------------------------------
    baseline_primary = "sf_randgen"
    a_found = arm_summary["adaptive"]["found"]
    b_found = arm_summary[baseline_primary]["found"]
    ref_pass = control_out["summary"].get("primary_pass", None)
    ref_total = control_out["summary"].get("primary_total", 0)
    ref_ok = (ref_pass is not None and ref_pass >= 29 and ref_total >= 30)
    gate_ratio = (a_found / b_found) if b_found else float("inf")
    gate_met = bool(a_found >= 2 * b_found and ref_ok)
    verdict = "PASS" if gate_met else "KILL"

    summary = {
        "candidates": len(candidates),
        "audit_value_wrong": sum(1 for c in candidates if c.audit_value_wrong),
        "arms": {a: {"found_value_wrong": arm_summary[a]["found"],
                     "evals": arm_summary[a]["evals"],
                     "found_candidates": arm_summary[a]["found_candidates"]} for a in arms},
        "lift_over_sf_randgen": gate_ratio,
        "lift_over_sf_corpus_sample": (a_found / arm_summary["sf_corpus_sample"]["found"]
                                       if arm_summary["sf_corpus_sample"]["found"] else None),
        "lift_over_sf_corpus_prefix": (a_found / arm_summary["sf_corpus_prefix"]["found"]
                                       if arm_summary["sf_corpus_prefix"]["found"] else None),
        "control": control_out["summary"],
        "gate": {"adaptive_found": a_found, "primary_baseline": baseline_primary,
                 "baseline_found": b_found, "needed_2x": 2 * b_found,
                 "reference_pass": ref_pass, "reference_total": ref_total,
                 "reference_ok": ref_ok, "met": gate_met, "verdict": verdict},
        "elapsed_s": round(time.time() - t0, 1),
        "compile_stats": {"compiled": builder.compiled, "compile_fails": builder.compile_fails},
    }
    out = {
        "schema": "soma.soma_adversary.v0/1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {
            "somafuzz_v0_results_sha256": _sha256_file(HERE / "somafuzz_v0_results.json"),
            "somafuzz_v01_results_sha256": _sha256_file(HERE / "somafuzz_v01_audit_results.json"),
            "somafuzz_v02_results_sha256": _sha256_file(HERE / "somafuzz_v02_audit_results.json"),
            "somafuzz_v0_script_sha256": _sha256_file(HERE / "experiment_somafuzz_v0.py"),
            "somafuzz_v01_script_sha256": _sha256_file(HERE / "experiment_somafuzz_v01_audit.py"),
            "somafuzz_v02_script_sha256": _sha256_file(HERE / "experiment_somafuzz_v02_audit.py"),
        },
        "protocol": {
            "seed": args.seed, "budget_per_candidate_per_arm": args.budget,
            "shared_seed_cases": n_shared, "batch": BATCH,
            "arms": {
                "adaptive": "shared seeds then oracle-guided mutation/crossover (7 batches x 8)",
                "sf_randgen": "shared seeds + fresh SomaFuzz random-generator cases (primary baseline)",
                "sf_corpus_sample": "shared seeds + uniform sample of fixed SomaFuzz corpus",
                "sf_corpus_prefix": "shared seeds + boundary-first prefix of fixed SomaFuzz corpus",
            },
            "primary_baseline": baseline_primary,
            "gate": "adaptive_found >= 2 * sf_randgen_found AND control refs >= 29/30",
        },
        "summary": summary,
        "control": control_out,
        "candidates": records,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1) + "\n")
    print("[done] %.1fs out=%s" % (time.time() - t0, outp), flush=True)
    print("[summary] %s" % json.dumps(summary["gate"]), flush=True)
    print("[arms] " + json.dumps({a: arm_summary[a]["found"] for a in arms}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

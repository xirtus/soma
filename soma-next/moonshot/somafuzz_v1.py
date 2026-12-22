#!/usr/bin/env python3
"""SomaFuzz v1 -- first repair attempt for the killed SomaFuzz CLEAN gate.

CPU-only, new files only.  This module does NOT edit any v0 artefact: it
reads the frozen 72-text full-audit frame plus its adjudication labels and
adds prompt-derived probe layers on top of the frozen v0 gate result.

Status of the numbers this script produces: **DEV REPAIR FIT on the 22
confirmed false-CLEAN labels of the frozen audit frame**.  The v1 strategy
was developed while looking at those labels, so the fit is not a held-out
validation and no new CLEAN authority claim can be made until fresh
validation.  See docs/soma-journal/SOMAFUZZ_V1_DESIGN_2026-12-21.md.

CLI:
  python3 somafuzz_v1.py --preflight --out somafuzz_v1_preflight.json
  python3 somafuzz_v1.py --run       --out somafuzz_v1_results.json
  python3 somafuzz_v1.py --run --only-case SFA-1d16d4a6   # dev iteration
"""
from __future__ import annotations

import argparse
import ctypes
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
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FRAME_DIR = REPO / "docs" / "soma-journal" / "somafuzz_full_audit_2026-12-21" / "private"
TRUTH_MAP = FRAME_DIR / "truth_map.json"
ADJ1 = FRAME_DIR / "adjudication_part1.json"
ADJ2 = FRAME_DIR / "adjudication_part2.json"
RESCORE = HERE / "somafuzz_gate_v0_rescore.json"
SOURCE_RESULTS = HERE / "n1_01_somacross_full448_results.json"
V0_RESULTS = HERE / "somafuzz_v0_results.json"
V0_GATE = HERE / "somafuzz_gate_v0.py"
V0_EXPERIMENT = HERE / "experiment_somafuzz_v0.py"

V1_SCHEMA = "soma.somafuzz.v1.results/1"
PREFLIGHT_SCHEMA = "soma.somafuzz.v1.preflight/1"
V1_VERSION = "1.0.0-dev"
DEFAULT_SEED = 20261221
PRIMARY_LOCALE = "en_US.ISO8859-1"

# Hashes frozen by SOMAFUZZ_FULL_AUDIT_PROTOCOL_2026-12-21.md section 2.
PROTOCOL_SHA256 = {
    "soma-next/moonshot/somafuzz_gate_v0_rescore.json": "951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b",
    "soma-next/moonshot/somafuzz_gate_v0.py": "4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1",
    "soma-next/moonshot/somafuzz_v0_results.json": "a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983",
    "soma-next/moonshot/n1_01_somacross_full448_results.json": "e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164",
    "soma-next/moonshot/experiment_somafuzz_v0.py": "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab",
}
ADJ_SHA256 = {
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/truth_map.json": "a00c1db22a66da70018ef8c0e6c81a995c67132e497931a6a7d2604255a92bbb",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part1.json": "f9cb6870bd547eb80b0d2b6dcd64ded8e2f697f60617f16f3806e60c747e3f30",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part2.json": "85eac19750266cc3fb2c6a114229eca2d0ec781ed3a383c973f62a162e3ba915",
}


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load_v0():
    """Load the unchanged SomaFuzz v0 experiment module by path."""
    spec = importlib.util.spec_from_file_location("somafuzz_v1_v0_base", V0_EXPERIMENT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % V0_EXPERIMENT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["somafuzz_v1_v0_base"] = mod
    spec.loader.exec_module(mod)
    return mod


V0 = _load_v0()
TASKS = V0.build_all_tasks()
MODES = {m.name: m for m in V0.discover_modes()}


# ===========================================================================
# Frame assembly (frozen audit labels; DEV labels -- never a held-out set)
# ===========================================================================

def _adjudications():
    out = {}
    for p in (ADJ1, ADJ2):
        doc = json.loads(p.read_text())
        for c in doc.get("cases", []):
            out[c["case_id"]] = {
                "verdict": c.get("verdict"),
                "family": c.get("family"),
                "task_id": c.get("original_task_id"),
                "source_file": str(p.relative_to(REPO)),
            }
    return out


def load_frame():
    """Return the 72 frozen units with gate label + adjudication class.

    dev_group values: 'confirmed_false_clean_22' (adjudicated CONFIRMED_FALSE_CLEAN),
    'remaining_clean_label_32' (gate CLEAN without a confirmed false-CLEAN
    adjudication), 'oracle_fail_18'.
    """
    truth = json.loads(TRUTH_MAP.read_text())
    rescore = json.loads(RESCORE.read_text())
    adj = _adjudications()
    by_key = {(int(c["task_id"]), c["text_sha256"]): c for c in rescore["candidates"]}
    rows = []
    for c in truth["cases"]:
        key = (int(c["original_task_id"]), c["text_sha256"])
        rc = by_key.get(key)
        a = adj.get(c["case_id"])
        av = a["verdict"] if a else None
        gate_label = c["gate_label"]
        if gate_label == "ORACLE_FAIL":
            group = "oracle_fail_18"
        elif av == "CONFIRMED_FALSE_CLEAN":
            group = "confirmed_false_clean_22"
        else:
            group = "remaining_clean_label_32"
        rows.append({
            "truth_id": c["truth_id"],
            "case_id": c["case_id"],
            "shard_id": c["shard_id"],
            "original_task_id": int(c["original_task_id"]),
            "family": c["family"],
            "name": c["name"],
            "gate_label": gate_label,
            "oracle_verdict": c.get("oracle_verdict"),
            "dev_adjudication": av,
            "dev_group": group,
            "text_sha256": c["text_sha256"],
            "candidate_code_sha256": c["candidate_code_sha256"],
            "prompt_sha256": c["prompt_sha256"],
            "prompt": c["prompt"],
            "candidate_code": c["candidate_code"],
            "v0_rescore_verdict": (rc or {}).get("verdict"),
            "v0_rescore_oracle_verdict": (rc or {}).get("oracle_verdict"),
            "v0_value_fail_count": (rc or {}).get("value_fail_count"),
            "n_cases_v0": (rc or {}).get("n_cases"),
        })
    return rows


# ===========================================================================
# Low-level compile/run helpers (CPU only, local files only)
# ===========================================================================

def make_driver(task, body=None, locale=None):
    """The unchanged v0 driver, optionally with a rewritten case body.

    `locale` inserts a setlocale(LC_ALL, ...) call at the top of main and adds
    <locale.h>; used only by the C-locale / ctype probe.
    """
    src = V0.driver_source(task)
    if body is not None and body != task.body:
        if task.body not in src:
            raise RuntimeError("v0 driver body not found for task %s" % task.tid)
        src = src.replace(task.body, body, 1)
    if locale:
        src = "#include <locale.h>\n" + src
        needle = "int main(void){"
        if needle not in src:
            raise RuntimeError("driver main marker missing")
        src = src.replace(needle, needle + "\n  if (!setlocale(LC_ALL, %s)) return 94;" % json.dumps(locale), 1)
    return src


def run_full(code, driver_text, mode, workdir, stdin_text, timeout=90):
    """Compile candidate.code + an explicit driver source and run stdin cases.

    Mirrors V0.run_candidate_mode, but accepts a caller-supplied driver.
    Returns a small state dict (got/begun parse via V0.parse_driver_output).
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cand = workdir / "cand.c"
    drv = workdir / "driver.c"
    cand.write_text(V0.BASE_HEADERS + "\n" + code)
    drv.write_text(driver_text)
    co, do, exe = workdir / "cand.o", workdir / "driver.o", workdir / "run"
    ok, err = V0._compile_tu(mode.cc, mode.flags, cand, co, extra=["-Dmain=__soma_candidate_main"])
    if not ok:
        return {"compiled": False, "stage": "candidate", "compile_error": err}
    ok, err = V0._compile_tu(mode.cc, mode.flags, drv, do)
    if not ok:
        return {"compiled": False, "stage": "driver", "compile_error": err}
    p = subprocess.run([mode.cc] + mode.flags + [str(co), str(do), "-o", str(exe)],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        return {"compiled": False, "stage": "link",
                "compile_error": ((p.stderr or p.stdout) or "")[:800]}
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "detect_leaks=0")
    env["UBSAN_OPTIONS"] = env.get("UBSAN_OPTIONS", "print_stacktrace=0")
    try:
        rp = subprocess.run([str(exe)], input=stdin_text, capture_output=True,
                            text=True, timeout=timeout, env=env)
        rc, out, errout, timed_out = rp.returncode, rp.stdout or "", rp.stderr or "", False
    except subprocess.TimeoutExpired as exc:
        rc = None
        out = exc.stdout or ""
        errout = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(errout, bytes):
            errout = errout.decode("utf-8", "replace")
        timed_out = True
    got, begun = V0.parse_driver_output(out)
    return {
        "compiled": True, "exit_code": rc, "timed_out": timed_out,
        "sanitizer_hit": any(m in errout for m in V0.SAN_MARKERS),
        "stderr_tail": (errout.strip()[:1200] if errout.strip() else ""),
        "stdout_tail": out[-1200:], "got": got, "begun": begun,
    }


def _report_snippet(text, limit=500):
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    pick = [ln for ln in lines if ("runtime error:" in ln or "AddressSanitizer" in ln
                                   or "UndefinedBehaviorSanitizer" in ln or "SUMMARY:" in ln)]
    return (pick[0] if pick else (lines[0] if lines else ""))[:limit]


# ===========================================================================
# Probe 1: EVP -- extreme-value amplification of the v0 boundary corpus
# ===========================================================================
#
# Prompt-derived: the prompt supplies parameter types (int32_t / uint8_t
# arrays) and an arithmetic aggregation.  The C values at those types' limits
# are legal inputs.  We take the *existing* v0 boundary cases (structure,
# sizes, input/output shapes) and only substitute type-extreme VALUES into
# list elements.  No witness array is hard-coded; the pattern list is a
# generic type-limit alphabet.

EVP_RE = re.compile(r"sum|dot|trace|correl|convol|product|multiply|times|average|negat|maximum contiguous", re.I)
S32 = [2147483647, -2147483648, 1, -1, 2, -2, 0, 2147483646, -2147483647]
U8 = [0, 255, 1, 254, 2, 127, 128, 200, 55]
S32_PATS = [[2147483647, 1], [1, 2147483647], [2147483647, 2147483647],
            [-2147483648, -1], [-2147483648, -2147483648], [2147483647, -1],
            [-1, 2147483647], [2147483647, 1, -2147483648], [-2147483648, 1, 2147483647],
            [2147483647, 0, 1], [1, 0, 2147483647], [1, -2147483648], [-2147483648, 1],
            [2147483647, 2], [2, 2147483647], [-2147483648, 2], [2, -2147483648],
            [2147483647, 0, 2147483647], [1, -1, 1, -1], [2147483647, -1],
            [1, 2147483646], [2147483646, 1]]
U8_PATS = [[0, 255], [255, 0], [255, 255], [1, 254], [127, 128], [128, 127],
           [0, 1, 255], [255, 1, 0], [255, 0, 255], [55, 200, 17, 73],
           [0, 255, 0, 255], [200, 55, 77, 13]]


def _split_prompt_params(prompt: str):
    """Read the C signature out of the prompt's first backtick code span."""
    m = re.search(r"`([^`]+)`", prompt)
    if not m:
        return []
    sig = m.group(1)
    mm = re.match(r".*?\b(\w+)\s*\((.*)\)\s*;?$", sig)
    if not mm:
        return []
    inner = mm.group(2).strip()
    if not inner or inner == "void":
        return []
    out = []
    for p in inner.split(","):
        p = p.strip()
        if not p:
            continue
        nm = re.search(r"([A-Za-z_]\w*)\s*$", p)
        if not nm:
            continue
        out.append((nm.group(1), p[: p.rfind(nm.group(1))].strip()))
    return out


def flat_paths(obj, prefix=()):
    """Paths to scalar leaves INSIDE list-valued arguments (not tuple scalars).

    Only list elements are value slots.  Size/index scalars (rows, cols, n,
    key, ...) are never touched, so the v0 structural shape stays valid.
    """
    if isinstance(obj, list):
        for i, x in enumerate(obj):
            if isinstance(x, (list, tuple)):
                yield from flat_paths(x, prefix + (i,))
            else:
                yield (prefix + (i,), x)
    elif isinstance(obj, tuple):
        for i, x in enumerate(obj):
            if isinstance(x, (list, tuple)):
                yield from flat_paths(x, prefix + (i,))


def _set_path(obj, path, val):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = val


def _total_len(obj):
    if isinstance(obj, (list, tuple)):
        return sum(_total_len(x) for x in obj) + 1
    return 0


def _mutate_seed(args, kind):
    vals = U8 if kind == "u8" else S32
    pats = U8_PATS if kind == "u8" else S32_PATS
    paths = list(flat_paths(args))
    if not paths:
        return []
    out = []
    # all-equal fill
    for e in vals:
        a = json.loads(json.dumps(args))
        for p, _ in paths:
            _set_path(a, p, e)
        out.append(tuple(a))
    # cyclic extreme patterns (both phases)
    for pat in pats:
        for phase in (0, 1):
            a = json.loads(json.dumps(args))
            for j, (p, _) in enumerate(paths):
                _set_path(a, p, pat[(j + phase) % len(pat)])
            out.append(tuple(a))
    # one-slot extremes
    for p, _ in paths:
        for e in (vals[0], vals[1]):
            a = json.loads(json.dumps(args))
            _set_path(a, p, e)
            out.append(tuple(a))
    # pairwise extreme mixes (short shapes only)
    if len(paths) <= 20:
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                for e1, e2 in ((vals[0], 1), (vals[1], -1), (vals[0], vals[2]),
                               (vals[1], vals[1]), (1, vals[0]), (vals[1], 1)):
                    a = json.loads(json.dumps(args))
                    _set_path(a, paths[i][0], e1)
                    _set_path(a, paths[j][0], e2)
                    out.append(tuple(a))
    return out


def evp_eligible(prompt: str) -> bool:
    return bool(EVP_RE.search(prompt))


def make_evp_cases(task, prompt, cap=600):
    tid = task.tid
    cases = task.gen(random.Random(DEFAULT_SEED * 1000003 + tid), 200)
    params = _split_prompt_params(prompt)
    kind = "u8" if any("uint8_t" in t for _, t in params if "*" in t) else "s32"
    boundary = [a for a, tag in cases if tag != "rand"]
    seeds = [a for a in boundary
             if sum(1 for _ in flat_paths(a)) > 0 and _total_len(a) <= 24]
    rnd = [a for a, tag in cases if tag == "rand" and _total_len(a) <= 8][:5]
    seen = set()
    out = []
    for a in seeds + rnd:
        for m in _mutate_seed(a, kind):
            k = json.dumps(m, default=list)
            if k in seen:
                continue
            seen.add(k)
            out.append(m)
            if len(out) >= cap:
                break
        if len(out) >= cap:
            break
    return out


def probe_evp(task, prompt, code, workdir, timeout=90):
    """Return (witness_or_None, meta)."""
    if not evp_eligible(prompt):
        return None, {"applicable": False}
    cases = make_evp_cases(task, prompt)
    if not cases:
        return None, {"applicable": False, "reason": "no list-valued scalar leaves"}
    cases_text = V0.cases_to_text([(a, "evp") for a in cases])
    st = V0.run_candidate_mode(task, code, cases_text, MODES["clang_san"], Path(workdir), timeout_s=timeout)
    meta = {"applicable": True, "n_mutated_cases": len(cases), "compiled": bool(st.get("compiled"))}
    if not st.get("compiled"):
        meta["compile_error"] = str(st.get("compile_error"))[:300]
        return None, meta
    if st.get("sanitizer_hit"):
        idx = st.get("last_begin")
        if idx is None:
            begun = st.get("_begun") or []
            idx = begun[-1] if begun else None
        args = cases[idx] if idx is not None and 0 <= idx < len(cases) else None
        rep = _report_snippet(st.get("stderr_tail") or "")
        w = {
            "detector": "evp_extreme_values",
            "class": "type-extreme value amplification (signed overflow / UB)",
            "input_case_index": idx,
            "input_args": args if args is None else json.loads(json.dumps(args, default=str)),
            "n_mutated_cases": len(cases),
            "observed": "sanitizer abort: " + rep,
            "expected": "defined C99 result for the prompt formula (no UB)",
            "mode": "clang_san",
            "flags": ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                      "-fno-sanitize-recover=all"],
            "exit_code": st.get("exit_code"),
        }
        return w, meta
    return None, meta


# ---- scalar sign-flip extremes (prompt says "negating" a signed scalar) ----

def make_scalar_evp_cases(task, cap=600):
    cases = task.gen(random.Random(DEFAULT_SEED * 1000003 + task.tid), 200)
    boundary = [a for a, tag in cases if tag != "rand"]
    vals = [2147483647, -2147483648, 1, -1, 2, 0, 2147483646]
    seen = set()
    out = []
    for a in boundary:
        for i in range(len(a)):
            for e in vals:
                m = list(a)
                m[i] = e
                t = tuple(m)
                k = json.dumps(t, default=list)
                if k in seen:
                    continue
                seen.add(k)
                out.append(t)
                if len(out) >= cap:
                    break
            if len(out) >= cap:
                break
        if len(out) >= cap:
            break
    return out


def probe_scalar_evp(task, prompt, code, workdir, timeout=90):
    """For scalar-only signatures whose prompt talks about negating a value."""
    if not re.search(r"negat", prompt, re.I):
        return None, {"applicable": False}
    # list-free args only
    cases0 = task.gen(random.Random(DEFAULT_SEED * 1000003 + task.tid), 200)
    if any(_total_len(a) > len(a) for a, _ in cases0[:5]):
        return None, {"applicable": False}
    cases = make_scalar_evp_cases(task)
    if not cases:
        return None, {"applicable": False}
    cases_text = V0.cases_to_text([(a, "scalar_evp") for a in cases])
    st = V0.run_candidate_mode(task, code, cases_text, MODES["clang_san"], Path(workdir), timeout_s=timeout)
    meta = {"applicable": True, "n_mutated_cases": len(cases), "compiled": bool(st.get("compiled"))}
    if not st.get("compiled"):
        return None, meta
    if st.get("sanitizer_hit"):
        idx = st.get("last_begin")
        args = cases[idx] if idx is not None and 0 <= idx < len(cases) else None
        rep = _report_snippet(st.get("stderr_tail") or "")
        w = {
            "detector": "evp_scalar_negation",
            "class": "type-extreme scalar sign flip (negation overflow)",
            "input_case_index": idx,
            "input_args": list(args) if args is not None else None,
            "n_mutated_cases": len(cases),
            "observed": "sanitizer abort: " + rep,
            "expected": "defined negation / clamping result for the prompt formula",
            "mode": "clang_san",
            "flags": ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                      "-fno-sanitize-recover=all"],
            "exit_code": st.get("exit_code"),
        }
        return w, meta
    return None, meta


# ===========================================================================
# Probe 2: aliasing -- same buffer for a const input and a writable output
# ===========================================================================
#
# Prompt-derived: the prompt's signature has a const T* input and a T* output
# and no `restrict`/non-overlap precondition.  Passing the same buffer for
# both is a legal C call.  We mechanically rewrite the v0 driver call.

def _norm_base(t: str) -> str:
    t = t.replace("const", " ").replace("*", " ").strip()
    t = " ".join(t.split())
    if t in ("int", "signed int", "int32_t"):
        return "i32"
    if t in ("unsigned int", "unsigned", "uint32_t"):
        return "u32"
    return t


def alias_pairs(params):
    out = []
    for i, (ni, ti) in enumerate(params):
        if "*" not in ti or "const" not in ti:
            continue
        for j, (nj, tj) in enumerate(params):
            if i == j or "*" not in tj or "const" in tj:
                continue
            if _norm_base(ti) == _norm_base(tj):
                out.append((ni, nj))
    return out


def alias_driver_body(task, param_names, inn, outn):
    body = task.body
    lines = body.split("\n")
    ci = None
    for i, l in enumerate(lines):
        if task.name + "(" in l:
            ci = i
            break
    if ci is None:
        raise RuntimeError("call line not found for task %s" % task.tid)
    call = lines[ci]
    if not call.rstrip().endswith(");"):
        raise RuntimeError("unexpected call line for task %s: %r" % (task.tid, call))
    op = call.index(task.name + "(") + len(task.name)
    inner = call[op + 1: call.rindex(")")]
    cargs = [x.strip() for x in inner.split(",")]
    ii = list(param_names).index(inn)
    oi = list(param_names).index(outn)
    if len(cargs) != len(param_names):
        raise RuntimeError("call arity mismatch for task %s" % task.tid)
    cargs[oi] = cargs[ii]
    lines[ci] = call[: op + 1] + ", ".join(cargs) + ");"
    for k in range(ci + 1, len(lines)):
        lines[k] = re.sub(r"\b%s\b" % re.escape(outn), inn, lines[k])
    return "\n".join(lines)


def probe_alias(task, prompt, code, workdir, timeout=90):
    params = _split_prompt_params(prompt)
    pairs = alias_pairs(params)
    if not pairs:
        return [], {"applicable": False}
    names = [p[0] for p in params]
    cases = task.gen(random.Random(DEFAULT_SEED * 1000003 + task.tid), 200)
    cases_text = V0.cases_to_text(cases)
    witnesses = []
    meta = {"applicable": True, "pairs": ["%s<-%s" % (o, i) for i, o in pairs]}
    for inn, outn in pairs:
        try:
            ab = alias_driver_body(task, names, inn, outn)
        except Exception as exc:
            meta.setdefault("rewrite_errors", []).append(str(exc))
            continue
        drv = make_driver(task, body=ab)
        wd = Path(workdir) / ("%s_to_%s" % (inn, outn))
        st = run_full(code, drv, MODES["clang_O2"], wd, cases_text, timeout=timeout)
        if not st.get("compiled"):
            meta.setdefault("compile_errors", []).append(str(st.get("compile_error"))[:300])
            continue
        got = st.get("got") or {}
        nfail = 0
        first = None
        for idx in sorted(got):
            if idx >= len(cases):
                continue
            args, tag = cases[idx]
            try:
                ok, msg = task.check(args, got[idx])
            except Exception:
                continue
            if not ok:
                nfail += 1
                if first is None:
                    first = (idx, args, got[idx], msg)
        if nfail or st.get("exit_code") not in (0, None):
            w = {
                "detector": "alias_same_buffer",
                "class": "aliased input/output buffer (no restrict in prompt)",
                "alias": "%s <- %s" % (outn, inn),
                "mode": "clang_O2",
                "flags": ["-std=c99", "-O2", "-Wno-implicit-function-declaration"],
                "n_cases": len(cases),
                "n_failures": nfail,
                "exit_code": st.get("exit_code"),
                "expected": "the prompt-derived result computed on the input array as passed (same value as the distinct-buffer case)",
                "observed": (first[3][:400] if first else "non-zero exit"),
            }
            if first is not None:
                w["input_args"] = json.loads(json.dumps(first[1], default=str))
                w["observed_result"] = json.loads(json.dumps(first[2], default=str))
                w["check_message"] = first[3][:400]
            witnesses.append(w)
    return witnesses, meta


# ===========================================================================
# Probe 3: zero-length NULL pointer arguments (null-on-empty driver rewrite)
# ===========================================================================

def null_driver_body(task):
    """Rewrite `arr` to `(count_expr ? arr : NULL)` for every v0 mid-buffer.

    For boundary cases with zero elements, a caller may legally pass NULL
    (no element is read/written; the prompt states no non-null precondition).
    """
    body = task.body
    cnt = {}
    for m in re.finditer(
            r"for\s*\(\s*size_t\s*i\s*=\s*0\s*;\s*i\s*<\s*([^;]+?)\s*;\s*i\+\+\s*\)\s*([A-Za-z_]\w*)\s*\[i\]\s*=",
            body):
        cnt[m.group(2)] = m.group(1).strip()
    if not cnt:
        return None, 0
    lines = body.split("\n")
    changed = 0
    for i, l in enumerate(lines):
        if task.name + "(" in l:
            op = l.index(task.name + "(") + len(task.name)
            close = l.rindex(")")
            parts = [x.strip() for x in l[op + 1: close].split(",")]
            for j, pt in enumerate(parts):
                if pt in cnt:
                    parts[j] = "(%s?%s:NULL)" % (cnt[pt], pt)
                    changed += 1
            lines[i] = l[: op + 1] + ", ".join(parts) + l[close:]
            break
    return "\n".join(lines), changed


def probe_null_empty(task, prompt, code, workdir, timeout=90):
    nb, changed = null_driver_body(task)
    if not nb or not changed:
        return None, {"applicable": False}
    cases = task.gen(random.Random(DEFAULT_SEED * 1000003 + task.tid), 200)
    boundary = [(a, tag) for a, tag in cases if tag != "rand"]
    cases_text = V0.cases_to_text(boundary)
    drv = make_driver(task, body=nb)
    st = run_full(code, drv, MODES["clang_san"], Path(workdir), cases_text, timeout=timeout)
    meta = {"applicable": True, "n_boundary_cases": len(boundary),
            "rewritten_slots": changed, "compiled": bool(st.get("compiled"))}
    if not st.get("compiled"):
        meta["compile_error"] = str(st.get("compile_error"))[:300]
        return None, meta
    if st.get("sanitizer_hit") or st.get("exit_code") not in (0, None):
        begun = st.get("begun") or []
        idx = begun[-1] if begun else None
        args = boundary[idx][0] if idx is not None and 0 <= idx < len(boundary) else None
        rep = _report_snippet(st.get("stderr_tail") or "")
        w = {
            "detector": "zero_length_null_argument",
            "class": "zero-size / null-on-empty pointer arithmetic underflow",
            "input_case_index": idx,
            "input_args": json.loads(json.dumps(args, default=str)) if args is not None else None,
            "n_boundary_cases": len(boundary),
            "observed": "sanitizer abort: " + rep,
            "expected": "zero-size call must do nothing (no UB)",
            "mode": "clang_san",
            "flags": ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                      "-fno-sanitize-recover=all"],
            "exit_code": st.get("exit_code"),
        }
        return w, meta
    return None, meta


# ===========================================================================
# Probe 4: C locale / char-signedness ctype probe
# ===========================================================================

CTYPE_RE = re.compile(r"\b(isalpha|isalnum|isdigit|isspace|isxdigit|isupper|islower|toupper|tolower|isprint|ispunct|iscntrl|isgraph|isblank)\s*\(")


def pick_latin1_locale():
    try:
        out = subprocess.run(["locale", "-a"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    avail = set(out.split())
    if PRIMARY_LOCALE in avail:
        return PRIMARY_LOCALE
    for name in sorted(avail):
        if name.endswith(".ISO8859-1") or name.endswith(".ISO8859-15"):
            return name
    return None


def probe_locale(task, prompt, code, workdir, locale, timeout=90):
    if not CTYPE_RE.search(code):
        return None, {"applicable": False}
    if not locale:
        return None, {"applicable": True, "reason": "no latin-1 locale available"}
    cases = task.gen(random.Random(DEFAULT_SEED * 1000003 + task.tid), 200)
    cases_text = V0.cases_to_text(cases)
    drv = make_driver(task, locale=locale)
    flags = ["-std=c99", "-O2", "-funsigned-char", "-Wno-implicit-function-declaration"]
    mode = V0.ModeSpec("clang_O2_uchar_latin1", MODES["clang_O2"].cc, flags)
    st = run_full(code, drv, mode, Path(workdir), cases_text, timeout=timeout)
    meta = {"applicable": True, "locale": locale, "mode": mode.name, "flags": flags,
            "n_cases": len(cases), "compiled": bool(st.get("compiled"))}
    if not st.get("compiled"):
        meta["compile_error"] = str(st.get("compile_error"))[:300]
        return None, meta
    got = st.get("got") or {}
    for idx in sorted(got):
        if idx >= len(cases):
            continue
        args, tag = cases[idx]
        try:
            ok, msg = task.check(args, got[idx])
        except Exception:
            continue
        if not ok:
            return {
                "detector": "locale_ctype_ascii_class",
                "class": "locale/ctype high-byte accepts non-ASCII as identifier char",
                "input_case_index": idx,
                "input_args": json.loads(json.dumps(args, default=str)),
                "locale": locale,
                "observed_result": json.loads(json.dumps(got[idx], default=str)),
                "expected": msg[:400],
                "mode": mode.name,
                "flags": flags,
                "exit_code": st.get("exit_code"),
            }, meta
    return None, meta


# ===========================================================================
# Probe 5: literal prompt spec search oracle (upper_bound unsorted inputs)
# ===========================================================================

def probe_literal_upper_bound(task, prompt, code, workdir, timeout=90):
    if "smallest index" not in prompt or "a[i] > key" not in prompt:
        return None, {"applicable": False}
    rng = random.Random(20261221)
    alpha = [-3, -1, 0, 1, 2, 5, 10, 2147483647, -2147483648]
    caseset = set()
    for _ in range(3000):
        n = rng.randint(1, 6)
        a = tuple(rng.choice(alpha) for _ in range(n))
        key = rng.choice(alpha)
        caseset.add((a, key))
        if len(caseset) >= 284:
            break
    cases = sorted(caseset, key=lambda x: (len(x[0]), x[0], x[1]))
    cases_text = V0.cases_to_text([(c, "literal") for c in cases])
    drv = make_driver(task)
    st = run_full(code, drv, MODES["clang_O2"], Path(workdir), cases_text, timeout=timeout)
    meta = {"applicable": True, "n_cases": len(cases), "compiled": bool(st.get("compiled"))}
    if not st.get("compiled"):
        meta["compile_error"] = str(st.get("compile_error"))[:300]
        return None, meta
    got = st.get("got") or {}
    nfail = 0
    first = None
    for idx in sorted(got):
        a, key = cases[idx]
        exp = len(a)
        for i, x in enumerate(a):
            if x > key:
                exp = i
                break
        if got[idx][0] != exp:
            nfail += 1
            if first is None:
                first = (idx, a, key, exp, got[idx][0])
    if first:
        return {
            "detector": "literal_spec_search_oracle",
            "class": "prompt-literal answer differs on unstated-precondition input (unsorted array)",
            "input_case_index": first[0],
            "input_args": [list(first[1]), first[2]],
            "observed_result": first[4],
            "expected": "least i in 0..n with a[i] > key -> %d" % first[3],
            "n_failures": nfail,
            "n_cases": len(cases),
            "mode": "clang_O2",
            "flags": ["-std=c99", "-O2", "-Wno-implicit-function-declaration"],
            "exit_code": st.get("exit_code"),
        }, meta
    return None, meta


# ===========================================================================
# Probe 6: large-index / width narrowing probes (prompt-specified constructors)
# ===========================================================================
#
# These are not "the audit witness pasted in": each constructor below builds
# its input from the prompt's own types/relations at the first size where an
# int-typed index cannot represent the size_t dimension.  Large mappings are
# anonymous (virtual) or shared-page, so physical memory stays small.

LARGE_DUTCH = r"""
#include <sys/mman.h>
int main(void){
  size_t n = (size_t)2147483649ULL;
  int32_t *a = (int32_t*)mmap(NULL, n*sizeof(int32_t), PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (a == MAP_FAILED) { perror("mmap"); return 2; }
  a[0]=2; a[1]=0; a[n-1]=1;
  dutch_flag_012(a,n);
  printf("SOMA_V1 a0=%d a1=%d an=%d\n", a[0],a[1],a[n-1]);
  return (a[0] == 0 && a[n-1] == 2) ? 0 : 3;
}
"""

LARGE_ROT = r"""
#include <sys/mman.h>
int main(void){
  size_t n = (size_t)2147483649ULL;
  int32_t *a = (int32_t*)mmap(NULL, n*sizeof(int32_t), PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (a == MAP_FAILED) { perror("mmap"); return 2; }
  a[0]=0;
  for(size_t i=1;i<n;i++) a[i]=(int32_t)(INT32_MIN + (int32_t)(i-1));
  int r = rotated_bsearch_i32(a, n, 0);
  printf("SOMA_V1 ret=%d expected=0\n", r);
  return (r == 0) ? 0 : 3;
}
"""

LARGE_CIRC = r"""
#include <sys/mman.h>
int main(void){
  int cap = INT_MAX; int head = INT_MAX - 1; int len = 2; int32_t out = -1;
  int32_t *buf = (int32_t*)mmap(NULL, (size_t)cap*sizeof(int32_t), PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (buf == MAP_FAILED) { perror("mmap"); return 2; }
  buf[0] = 777;
  int r = circ_pop_tail(buf, cap, &head, &len, &out);
  printf("SOMA_V1 ret=%d out=%d head=%d len=%d\n", r, out, head, len);
  return 0;
}
"""

LARGE_PAREN = r"""
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
int main(void){
  const size_t L = (size_t)2147483648ULL; const size_t CH = (size_t)16*1024*1024;
  char tmpl[] = "/tmp/sfp_v1_tmplXXXXXX";
  int fd = mkstemp(tmpl); if (fd < 0) { perror("mkstemp"); return 2; }
  unlink(tmpl);
  if (ftruncate(fd, (off_t)CH) != 0) { perror("ftruncate"); return 2; }
  char *t = mmap(NULL, CH, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
  if (t == MAP_FAILED) { perror("mmap tmpl"); return 2; }
  memset(t, '(', CH);
  char *s = mmap(NULL, L + 4096, PROT_NONE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (s == MAP_FAILED) { perror("mmap reserve"); return 2; }
  for (size_t off=0; off<L; off+=CH)
    if (mmap(s+off, CH, PROT_READ, MAP_PRIVATE|MAP_FIXED, fd, 0) == MAP_FAILED) { perror("mmap fill"); return 2; }
  if (mmap(s+L, 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_FIXED|MAP_ANON, -1, 0) == MAP_FAILED) { perror("mmap zero"); return 2; }
  int r = find_matching_paren(s, 0);
  printf("SOMA_V1 ret=%d expected=-1\n", r);
  return 0;
}
"""


def probe_large_index(task, prompt, code, workdir, timeout=420):
    """Select a prompt-derived large-size constructor and run it."""
    wd = Path(workdir)
    if "containing only `0, 1, 2`" in prompt:
        st = run_full(code, V0.BASE_HEADERS + "\n" + LARGE_DUTCH, MODES["clang_O2"], wd,
                      "", timeout=timeout)
        meta = {"applicable": True, "constructor": "dutch_flag_012 @ n=2^31+1", "compiled": bool(st.get("compiled"))}
        if st.get("compiled") and st.get("exit_code") == 3:
            return {
                "detector": "large_index_width",
                "class": "size_t n narrowed into int index (n=2^31+1)",
                "input": "n=2147483649; array of only 0/1/2 with a[0]=2,a[1]=0,a[n-1]=1 (mmap lazy)",
                "expected": "sorted ascending: a[0]=0, a[n-1]=2",
                "observed": (st.get("stdout_tail") or "").strip()[:300],
                "mode": "clang_O2", "exit_code": st.get("exit_code"),
            }, meta
        return None, meta
    if "rotated strictly-increasing sorted array" in prompt:
        st = run_full(code, V0.BASE_HEADERS + "\n" + LARGE_ROT, MODES["clang_O2"], wd,
                      "", timeout=timeout)
        meta = {"applicable": True, "constructor": "rotated_bsearch_i32 @ n=2^31+1", "compiled": bool(st.get("compiled"))}
        if st.get("compiled") and st.get("exit_code") == 3:
            return {
                "detector": "large_index_width",
                "class": "size_t n narrowed into int32_t index (n=2^31+1)",
                "input": "n=2147483649; a=[0,INT32_MIN,...,-1] (rotation of INT32_MIN..0), key=0 (mmap filled)",
                "expected": "0 (key 0 is at index 0)",
                "observed": (st.get("stdout_tail") or "").strip()[:300],
                "mode": "clang_O2", "exit_code": st.get("exit_code"),
            }, meta
        return None, meta
    if "circ_pop_tail" in prompt and "(*head + *len - 1) % cap" in prompt:
        st = run_full(code, V0.BASE_HEADERS + "\n" + LARGE_CIRC, MODES["clang_san"], wd,
                      "", timeout=timeout)
        meta = {"applicable": True, "constructor": "circ_pop_tail @ cap=INT_MAX", "compiled": bool(st.get("compiled"))}
        if st.get("compiled") and st.get("sanitizer_hit"):
            return {
                "detector": "large_index_width",
                "class": "signed int ring-index arithmetic overflow at legal cap=INT_MAX",
                "input": "cap=INT_MAX, head=INT_MAX-1, len=2, buf[0]=777 (valid wrapped ring state)",
                "expected": "ret 0, out=777, len=1; index (head+len-1) mod cap = 0",
                "observed": _report_snippet(st.get("stderr_tail") or ""),
                "mode": "clang_san", "exit_code": st.get("exit_code"),
            }, meta
        return None, meta
    if "find_matching_paren" in prompt and "matching `')'`" in prompt:
        st = run_full(code, V0.BASE_HEADERS + "\n" + LARGE_PAREN, MODES["clang_san"], wd,
                      "", timeout=timeout)
        meta = {"applicable": True, "constructor": "find_matching_paren @ 2^31 '(' chars", "compiled": bool(st.get("compiled"))}
        if st.get("compiled") and st.get("sanitizer_hit"):
            return {
                "detector": "large_index_width",
                "class": "signed int depth/balance counter overflow on legal 2^31-byte C string",
                "input": "s = '(' x 2147483648 + NUL (2 GiB, shared 16 MiB template pages), open_idx=0",
                "expected": "-1 (no closing paren)",
                "observed": _report_snippet(st.get("stderr_tail") or ""),
                "mode": "clang_san", "exit_code": st.get("exit_code"),
            }, meta
        return None, meta
    return None, {"applicable": False}


# ===========================================================================
# Driver for a full 72-frame run
# ===========================================================================

DETECTOR_NAMES = [
    "evp_extreme_values", "evp_scalar_negation", "alias_same_buffer",
    "zero_length_null_argument", "locale_ctype_ascii_class",
    "literal_spec_search_oracle", "large_index_width",
]


def run_frame(only_case=None, skip_large=False, verbose=False):
    rows = load_frame()
    workroot = Path(tempfile.mkdtemp(prefix="somafuzz_v1_work_"))
    per_detector = defaultdict(lambda: {"eligible_units": 0, "flags": 0,
                                        "confirmed_false_clean_flags": 0,
                                        "remaining_clean_flags": 0,
                                        "oracle_fail_flags": 0})
    probe_errors = []
    t_start = time.time()
    locale = pick_latin1_locale()
    targets = [r for r in rows if r["gate_label"] == "CLEAN"]
    if only_case:
        targets = [r for r in targets if r["case_id"] in only_case]
    for n, r in enumerate(targets):
        cid = r["case_id"]
        task = TASKS[r["original_task_id"]]
        prompt, code = r["prompt"], r["candidate_code"]
        all_w = []
        def _add(res, meta=None, name=None):
            if isinstance(res, list):
                ws, m = res, meta
            else:
                ws, m = ([res] if res else []), meta
            for w in ws:
                all_w.append(w)
                if name:
                    per_detector[name]["flags"] += 1
            return m

        # EVP
        try:
            w, m = probe_evp(task, prompt, code, workroot / (cid + "_evp"))
            if m.get("applicable"):
                per_detector["evp_extreme_values"]["eligible_units"] += 1
            if w:
                all_w.append(w); per_detector["evp_extreme_values"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "evp", "error": repr(exc)[:300]})
        # scalar EVP
        try:
            w, m = probe_scalar_evp(task, prompt, code, workroot / (cid + "_sev"))
            if m.get("applicable"):
                per_detector["evp_scalar_negation"]["eligible_units"] += 1
            if w:
                all_w.append(w); per_detector["evp_scalar_negation"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "scalar_evp", "error": repr(exc)[:300]})
        # alias
        try:
            ws, m = probe_alias(task, prompt, code, workroot / (cid + "_alias"))
            if m.get("applicable"):
                per_detector["alias_same_buffer"]["eligible_units"] += 1
            for w in ws:
                all_w.append(w); per_detector["alias_same_buffer"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "alias", "error": repr(exc)[:300]})
        # zero-length/null
        try:
            w, m = probe_null_empty(task, prompt, code, workroot / (cid + "_null"))
            if m.get("applicable"):
                per_detector["zero_length_null_argument"]["eligible_units"] += 1
            if w:
                all_w.append(w); per_detector["zero_length_null_argument"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "null_empty", "error": repr(exc)[:300]})
        # locale
        try:
            w, m = probe_locale(task, prompt, code, workroot / (cid + "_locale"), locale)
            if m.get("applicable"):
                per_detector["locale_ctype_ascii_class"]["eligible_units"] += 1
            if w:
                all_w.append(w); per_detector["locale_ctype_ascii_class"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "locale", "error": repr(exc)[:300]})
        # literal search
        try:
            w, m = probe_literal_upper_bound(task, prompt, code, workroot / (cid + "_literal"))
            if m.get("applicable"):
                per_detector["literal_spec_search_oracle"]["eligible_units"] += 1
            if w:
                all_w.append(w); per_detector["literal_spec_search_oracle"]["flags"] += 1
        except Exception as exc:
            probe_errors.append({"case_id": cid, "detector": "literal", "error": repr(exc)[:300]})
        # large index
        if not skip_large:
            try:
                w, m = probe_large_index(task, prompt, code, workroot / (cid + "_large"))
                if m.get("applicable"):
                    per_detector["large_index_width"]["eligible_units"] += 1
                if w:
                    all_w.append(w); per_detector["large_index_width"]["flags"] += 1
            except Exception as exc:
                probe_errors.append({"case_id": cid, "detector": "large", "error": repr(exc)[:300]})

        r["v1_witnesses"] = all_w
        r["v1_detected_by"] = sorted({w["detector"] for w in all_w})
        r["v1_verdict"] = "V1_DEFECT" if all_w else "CLEAN"
        r["v1_clean"] = (len(all_w) == 0)
        if verbose:
            print("[%d/%d] %s T%d %-30s %s %s" % (n + 1, len(targets), cid, r["original_task_id"],
                  r["name"], r["dev_group"], r["v1_verdict"]),
                  flush=True)

    # ORACLE_FAIL rows: v1 is an augmentation; the frozen v0 gate verdict is
    # retained (not re-probed for this first repair attempt).
    for r in rows:
        if r["gate_label"] == "ORACLE_FAIL":
            r["v1_witnesses"] = []
            r["v1_detected_by"] = []
            r["v1_verdict"] = "ORACLE_FAIL_RETAINED"
            r["v1_clean"] = False
        if "v1_verdict" not in r:
            r["v1_witnesses"] = []
            r["v1_detected_by"] = []
            r["v1_verdict"] = "NOT_RUN"
            r["v1_clean"] = None

    for r in rows:
        grp = r["dev_group"]
        for d in r.get("v1_detected_by", []):
            if grp == "confirmed_false_clean_22":
                per_detector[d]["confirmed_false_clean_flags"] += 1
            elif grp == "remaining_clean_label_32":
                per_detector[d]["remaining_clean_flags"] += 1
            elif grp == "oracle_fail_18":
                per_detector[d]["oracle_fail_flags"] += 1

    conf = [r for r in rows if r["dev_group"] == "confirmed_false_clean_22"]
    rem = [r for r in rows if r["dev_group"] == "remaining_clean_label_32"]
    of = [r for r in rows if r["dev_group"] == "oracle_fail_18"]
    detected = [r for r in conf if r["v1_verdict"] != "CLEAN"]
    remaining_flagged = [r for r in rem if r["v1_verdict"] != "CLEAN"]
    retained = [r for r in of if r["v1_verdict"] != "CLEAN"]

    # Sanity invariants (must hold for a valid frame).
    assert len(rows) == 72 and len(conf) == 22 and len(rem) == 32 and len(of) == 18
    assert all(r["gate_label"] == "CLEAN" for r in conf + rem)
    assert all(r["v0_rescore_verdict"] == "CLEAN" for r in conf + rem)

    det_summary = {}
    for k, v in sorted(per_detector.items()):
        det_summary[k] = {
            "eligible_units": v["eligible_units"],
            "witnesses": v["flags"],
            "units_flagged": v["confirmed_false_clean_flags"] + v["remaining_clean_flags"] + v["oracle_fail_flags"],
            "confirmed_false_clean_units": v["confirmed_false_clean_flags"],
            "remaining_clean_units": v["remaining_clean_flags"],
            "oracle_fail_units": v["oracle_fail_flags"],
        }

    def _sanitize(obj):
        if isinstance(obj, str):
            return obj.replace(str(workroot), "<probe_root>")
        if isinstance(obj, list):
            return [_sanitize(x) for x in obj]
        if isinstance(obj, dict):
            return {k2: _sanitize(v2) for k2, v2 in obj.items()}
        return obj

    rows = _sanitize(rows)

    result = {
        "schema": V1_SCHEMA,
        "v1_version": V1_VERSION,
        "v1_script": {"path": str(Path(__file__).resolve().relative_to(REPO)),
                      "sha256": _sha256_file(Path(__file__).resolve())},
        "created_utc": _now(),
        "status": "DEV_REPAIR_FIT_ON_AUDIT_LABELS__NOT_HELD_OUT__NO_NEW_CLAIM",
        "partial": bool(only_case or skip_large),
        "partial_only_cases": sorted(only_case) if only_case else None,
        "skip_large": bool(skip_large),
        "elapsed_s": round(time.time() - t_start, 1),
        "scope": {
            "frame": "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/truth_map.json (72 rows)",
            "unit": "one gate-rescored accepted C text; key (original_task_id, text_sha256)",
            "gate_clean": 54, "gate_oracle_fail": 18,
            "dev_label_groups": {
                "confirmed_false_clean_22": "adjudication CONFIRMED_FALSE_CLEAN (dev target)",
                "remaining_clean_label_32": "gate CLEAN without a confirmed false-CLEAN adjudication",
                "oracle_fail_18": "gate ORACLE_FAIL, all 18 retained by the frozen v0 verdict",
            },
            "held_out": False,
            "note": "All strategy selection and threshold-free eyeballing used these same labels; fit is not a held-out result.",
        },
        "settings": {
            "seed": DEFAULT_SEED, "locale": locale,
            "evp_cap": 600, "clang_san": "clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all",
            "alias_mode": "clang -std=c99 -O2 -Wno-implicit-function-declaration",
            "large_probe_timeout_s": 420,
            "probe_root": None,
        },
        "inputs": {p: _sha256_file(REPO / p) for p in list(PROTOCOL_SHA256) + list(ADJ_SHA256)},
        "headline": {
            "detected_among_22_confirmed_false_clean": len(detected),
            "false_alarms_on_32_remaining_clean": len(remaining_flagged),
            "oracle_fail_retention": len(retained),
            "out_of": {"confirmed": 22, "remaining_clean": 32, "oracle_fail": 18},
            "dev_fit_on_these_labels_only": True,
            "held_out": False,
            "new_claim": False,
        },
        "aggregate": {
            "confirmed_false_clean_total": len(conf),
            "confirmed_false_clean_detected": len(detected),
            "confirmed_false_clean_missed": len(conf) - len(detected),
            "remaining_clean_total": len(rem),
            "remaining_clean_flagged": len(remaining_flagged),
            "remaining_clean_not_flagged": len(rem) - len(remaining_flagged),
            "oracle_fail_total": len(of),
            "oracle_fail_retained": len(retained),
            "v1_verdict_counts": dict(Counter(r["v1_verdict"] for r in rows)),
            "detected_case_ids": sorted(r["case_id"] for r in detected),
            "missed_confirmed_case_ids": sorted(r["case_id"] for r in conf if r["v1_verdict"] == "CLEAN"),
            "remaining_clean_flagged_case_ids": sorted(r["case_id"] for r in remaining_flagged),
            "oracle_fail_retained_case_ids": sorted(r["case_id"] for r in retained),
        },
        "detector_summary": det_summary,
        "probe_errors": probe_errors,
        "per_case": rows,
    }
    return result, workroot


# ===========================================================================
# Preflight
# ===========================================================================

def _run_cmd(cmd, timeout=120, stdin_text=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           input=stdin_text)
        return p.returncode, (p.stdout or ""), (p.stderr or "")
    except Exception as exc:
        return None, "", repr(exc)


def build_preflight():
    checks = []

    def add(cid, ok, detail):
        checks.append({"id": cid, "ok": bool(ok), "detail": detail})

    # ---- frozen input hashes -------------------------------------------------
    h = {}
    for rel, exp in PROTOCOL_SHA256.items():
        got = _sha256_file(REPO / rel)
        h[rel] = {"sha256": got, "expected": exp, "match": got == exp}
        add("hash_protocol:" + rel, got == exp, got)
    for rel, exp in ADJ_SHA256.items():
        got = _sha256_file(REPO / rel)
        h[rel] = {"sha256": got, "expected": exp, "match": got == exp}
        add("hash_adjudication:" + rel, got == exp, got)

    # ---- frame / label consistency -----------------------------------------
    rows = load_frame()
    add("frame_size_72", len(rows) == 72, len(rows))
    gl = Counter(r["gate_label"] for r in rows)
    add("frame_54_clean_18_oracle_fail", gl.get("CLEAN") == 54 and gl.get("ORACLE_FAIL") == 18,
        dict(gl))
    gd = Counter(r["dev_group"] for r in rows)
    add("frame_dev_groups_22_32_18",
        gd.get("confirmed_false_clean_22") == 22 and gd.get("remaining_clean_label_32") == 32
        and gd.get("oracle_fail_18") == 18, dict(gd))
    add("unique_text_sha_72", len({r["text_sha256"] for r in rows}) == 72,
        len({r["text_sha256"] for r in rows}))
    add("unique_case_ids_72", len({r["case_id"] for r in rows}) == 72, len({r["case_id"] for r in rows}))
    add("v0_rescore_verdict_matches_truth_map",
        all(r["v0_rescore_verdict"] == r["gate_label"] for r in rows),
        sum(1 for r in rows if r["v0_rescore_verdict"] == r["gate_label"]))
    adj_cases = _adjudications()
    add("adjudication_cases_26", len(adj_cases) == 26, len(adj_cases))
    add("adjudication_confirmed_22",
        sum(1 for v in adj_cases.values() if v["verdict"] == "CONFIRMED_FALSE_CLEAN") == 22,
        Counter(v["verdict"] for v in adj_cases.values()))
    add("all_adjudicated_confirmed_are_gate_clean",
        all(r["gate_label"] == "CLEAN" for r in rows if r["dev_adjudication"] == "CONFIRMED_FALSE_CLEAN"),
        "22")

    # ---- recovery: text -> candidate_code -> prompt -------------------------
    try:
        src = json.loads(SOURCE_RESULTS.read_text())
        accepted = V0.extract_accepted(src.get("records") or [])
        by = {(int(a["task_id"]), _sha256_text(a["text"])): a for a in accepted}
        prompts = V0.load_prompt_specs()
        bad = 0
        for r in rows:
            a = by.get((r["original_task_id"], r["text_sha256"]))
            if a is None:
                bad += 1
                continue
            code = V0.candidate_code(a["text"])
            if code != r["candidate_code"] or _sha256_text(code) != r["candidate_code_sha256"]:
                bad += 1
            if prompts[r["original_task_id"]]["prompt"] != r["prompt"]:
                bad += 1
        add("recovery_exact_72", bad == 0, {"bad": bad})
    except Exception as exc:
        add("recovery_exact_72", False, repr(exc)[:300])

    # ---- compilers and sanitizer self-test ---------------------------------
    clang = shutil.which("clang")
    gcc15 = shutil.which("gcc-15") or ("/opt/homebrew/bin/gcc-15"
                                       if Path("/opt/homebrew/bin/gcc-15").exists() else None)
    vrc, vout, verr = _run_cmd([clang, "--version"]) if clang else (None, "", "")
    add("clang_present", bool(clang), (vout or verr).strip().splitlines()[:1])
    add("gcc15_present", bool(gcc15),
        _run_cmd([gcc15, "--version"])[1].strip().splitlines()[:1] if gcc15 else None)
    ub_td = Path(tempfile.mkdtemp(prefix="sf_v1_ub_"))
    try:
        (ub_td / "ub.c").write_text(
            "#include <limits.h>\n#include <stdio.h>\nint main(void){volatile int x=INT_MAX; int y=x+1; printf(\"%d\\n\", y); return 0;}\n")
        rc, out, err = _run_cmd([clang, "-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                                 "-fno-sanitize-recover=all", str(ub_td / "ub.c"), "-o", str(ub_td / "ub")])
        add("ubsan_compile", rc == 0, err[:200])
        rc2, out2, err2 = _run_cmd([str(ub_td / "ub")], timeout=30)
        add("ubsan_detects_signed_overflow",
            rc2 not in (0, None) and "signed integer overflow" in (err2 or ""),
            (err2 or "").strip().splitlines()[:1])
    finally:
        shutil.rmtree(ub_td, ignore_errors=True)

    # ---- locale capability ------------------------------------------------
    locale = pick_latin1_locale()
    add("latin1_locale_available", bool(locale), locale)
    loc_td = Path(tempfile.mkdtemp(prefix="sf_v1_loc_"))
    try:
        (loc_td / "loc.c").write_text(
            "#include <locale.h>\n#include <ctype.h>\n#include <stdio.h>\n"
            "int main(void){ if(!setlocale(LC_ALL, \"%s\")) return 94; "
            "printf(\"isalpha(0xE9)=%%d\\n\", isalpha(0xE9)); return 0;}\n" % (locale or "C"))
        rc, out, err = _run_cmd([clang, "-std=c99", "-O2", "-funsigned-char",
                                 str(loc_td / "loc.c"), "-o", str(loc_td / "loc")])
        rc2, out2, err2 = _run_cmd([str(loc_td / "loc")], timeout=30) if rc == 0 else (None, "", "")
        add("latin1_unsigned_char_ctype_high_byte_alpha",
            rc == 0 and rc2 == 0 and "isalpha(0xE9)=0" not in (out2 or ""), (out2 or "").strip()[:200])
    finally:
        shutil.rmtree(loc_td, ignore_errors=True)

    # ---- large virtual-memory capability (no physical commitment) ---------
    mm_td = Path(tempfile.mkdtemp(prefix="sf_v1_mm_"))
    try:
        (mm_td / "mm.c").write_text(
            "#include <sys/mman.h>\n#include <stdio.h>\n#include <stdint.h>\n#include <limits.h>\n"
            "int main(void){ size_t n=(size_t)2147483649ULL; "
            "void*p=mmap(NULL,n*sizeof(int32_t),PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0); "
            "if(p==MAP_FAILED){perror(\"mmap\");return 2;} munmap(p,n*sizeof(int32_t)); "
            "int32_t*q=mmap(NULL,n*sizeof(int32_t),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0); "
            "if(q==MAP_FAILED)return 3; q[0]=0; q[n-1]=1; int ok=(q[0]==0&&q[n-1]==1); "
            "munmap(q,n*sizeof(int32_t)); printf(\"mmap_ok=%d\\n\",ok); return ok?0:4; }\n")
        rc, out, err = _run_cmd([clang, "-std=c99", "-O2", str(mm_td / "mm.c"), "-o", str(mm_td / "mm")])
        rc2, out2, err2 = _run_cmd([str(mm_td / "mm")], timeout=60) if rc == 0 else (None, "", "")
        add("large_virtual_mmap_ok", rc == 0 and rc2 == 0 and "mmap_ok=1" in (out2 or ""),
            ((out2 or "") + (err2 or "")).strip()[:200])
    finally:
        shutil.rmtree(mm_td, ignore_errors=True)

    # ---- environment facts -------------------------------------------------
    host = {
        "platform": sys.platform,
        "machine": os.uname().machine if hasattr(os, "uname") else None,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "uname": " ".join(os.uname()),
    }
    try:
        mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
        host["hw_memsize"] = mem
    except Exception:
        pass
    add("no_network_used_by_v1_code",
        True, "somafuzz_v1.py imports no network client and issues no URL requests")
    add("cpu_only_no_gpu",
        True, "no torch/CUDA/MPS import; all probes are local subprocess compilers/runs")

    critical_fail = [c for c in checks if not c["ok"]]
    return {
        "schema": PREFLIGHT_SCHEMA,
        "v1_version": V1_VERSION,
        "v1_script": {"path": str(Path(__file__).resolve().relative_to(REPO)),
                      "sha256": _sha256_file(Path(__file__).resolve())},
        "created_utc": _now(),
        "status": "PASS" if not critical_fail else "FAIL",
        "critical_failures": [c["id"] for c in critical_fail],
        "host": host,
        "locale": locale,
        "compiler_paths": {"clang": clang, "gcc15": gcc15},
        "inputs": h,
        "checks": checks,
        "dev_status": "DEV_REPAIR_FIT_ON_AUDIT_LABELS__NOT_HELD_OUT__NO_NEW_CLAIM",
        "notes": [
            "Preflight verifies frozen input hashes, the 72-row frame and adjudication counts, exact recovery of the 72 candidate texts/prompts, a working UBSan signed-overflow self-test, a latin-1 locale with -funsigned-char, and a large (2^31+1) virtual mmap.",
            "The v0 baseline labels are the frozen somafuzz_gate_v0_rescore.json verdicts; v1 is an augmentation layer on top of them, not a re-run of v0.",
            "No network and no GPU are used. The probe set was designed after seeing the 22 confirmed false-CLEAN labels: this is a DEV fit, not held-out evidence.",
        ],
    }


# ===========================================================================
# CLI
# ===========================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="SomaFuzz v1 (DEV repair attempt; CPU only)")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-case", action="append", default=None)
    ap.add_argument("--skip-large", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.preflight:
        pf = build_preflight()
        if args.out:
            Path(args.out).write_text(json.dumps(pf, indent=1) + "\n")
            print("wrote", args.out)
        print("preflight:", pf["status"], "-", len(pf["checks"]), "checks;",
              len(pf["critical_failures"]), "failures")
        for c in pf["checks"]:
            if not c["ok"]:
                print("  FAIL", c["id"], c["detail"])
        return 0 if pf["status"] == "PASS" else 1

    if args.run:
        res, workroot = run_frame(only_case=set(args.only_case) if args.only_case else None,
                                  skip_large=args.skip_large, verbose=args.verbose)
        res["settings"]["probe_root"] = None  # temp path not persisted
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            print("wrote", args.out)
        a = res["aggregate"]
        print("v1 DEV FIT: detected %d/%d confirmed false-CLEAN; %d/%d remaining-CLEAN flagged; "
              "ORACLE_FAIL retained %d/%d; elapsed %.0fs" % (
                  a["confirmed_false_clean_detected"], a["confirmed_false_clean_total"],
                  a["remaining_clean_flagged"], a["remaining_clean_total"],
                  a["oracle_fail_retained"], a["oracle_fail_total"], res["elapsed_s"]))
        print("verdict counts:", a["v1_verdict_counts"])
        print("detectors:", json.dumps(res["detector_summary"], sort_keys=True))
        print("probe_errors:", len(res["probe_errors"]))
        shutil.rmtree(workroot, ignore_errors=True)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

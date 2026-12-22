#!/usr/bin/env python3
"""SomaWitness v0 trial runner -- ONE-ATTEMPT model trial of proof-carrying C.

Scope: the 5-task DISCHARGED SUBSET only (W01-W05) whose spec-derived, annotated
reference contracts CBMC 6.11.0 discharged in SomaWitness v0
(soma-next/moonshot/somawitness_v0_results.json).  W06 (isqrt_u32) timed out and
W07-W10 are design-only, so the >=4/10 gate CANNOT be claimed from this run.
Results on this 5-task subset are DESCRIPTIVE ONLY.  The full 10-task gate is
recorded in the protocol for when the panel is ready.

The trial (argparse):
  python3 experiment_somawitness_v0_trial.py --dry-run [--flat-dir .]
  python3 experiment_somawitness_v0_trial.py --yes-run-gpu --out .../out.json
  python3 experiment_somawitness_v0_trial.py --score-only --generation ... --out .../out.json

Modes:
  --dry-run (default): stdlib-only file/hash/schema checks; never imports torch.
  --yes-run-gpu: loads Qwen2.5-Coder-1.5B-Instruct on a CUDA device, generates
      ONE greedy answer per task (no retry, no feedback), then scores each answer
      with CBMC (needs cbmc/goto-cc/goto-instrument on PATH; on a T4 without
      CBMC the generation is saved and `--score-only` must be run on a CPU host
      that has CBMC).  Writes <out>.preregistration.json BEFORE the first token
      (after tokenizer prompt rendering), <out>.generation.json, then <out>.
  --score-only: no model import; scores an existing generation JSON with CBMC.

Gate (frozen in somawitness_v0_trial_tasks.json):
  full panel n=10: GO iff >=4/10 candidates are ACCEPTED (annotation complete and
  CBMC VERIFICATION SUCCESSFUL with zero failed properties); kill otherwise or
  on human-edited proof / annotation burden.  This 5-task subset sets
  gate_claim_allowed=false -> decision DESCRIPTIVE_ONLY (accepted/5 reported).

No existing file is modified.  Only stdlib is imported in dry-run/score-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TRIAL_VERSION = "somawitness-v0-trial/1.0.0"
SCHEMA = "soma.somawitness.v0.trial/1"
PREREG_SCHEMA = "soma.somawitness.v0.trial.preregistration/1"
GENERATION_SCHEMA = "soma.somawitness.v0.trial.generation/1"
TASKS_SCHEMA = "soma.somawitness.v0.trial_tasks/1"
PREREG_SCHEMA_EXPECTED = "soma.somawitness.v0.trial.preregistration/1"

TASKS_FILENAME = "somawitness_v0_trial_tasks.json"
MAIN_SCRIPT_FILENAME = "experiment_somawitness_v0.py"
TASKS_REQUIRED_IDS = ["W01", "W02", "W03", "W04", "W05"]
FULL_PANEL_N = 10
GATE_MIN_ACCEPTED = 4

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEED_DEFAULT = 20261221

# Frozen decode: one attempt = one greedy completion, no sampling, no retry.
MAX_NEW_TOKENS = 800
DECODE = {
    "do_sample": False,
    "num_return_sequences": 1,
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": 1.0,
}
CBMC_TIMEOUT_S = 120

MARK = "__SOMAWITNESS_BODY__"
FENCE_RE = re.compile(r"```(?:[cC]|c99)?\s*\n(.*?)```", re.S)

VERDICTS = ("ACCEPTED", "REJECTED", "TIMEOUT", "ANNOTATION_INCOMPLETE",
            "COMPILE_ERROR", "INSTRUMENT_ERROR", "PARSE_ERROR", "EMPTY_OUTPUT", "ERROR")


# --------------------------------------------------------------------------- #
# stdlib helpers
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def atomic_write_json(path: Path, obj: Any, exclusive: bool = False) -> None:
    path = Path(path)
    if exclusive and path.exists():
        raise FileExistsError(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run(cmd: List[str], cwd: Optional[str] = None, timeout: int = 120) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "out": p.stdout + p.stderr,
                "timed_out": False, "seconds": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or b""
        err = exc.stderr or b""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return {"cmd": cmd, "rc": None, "out": out + err, "timed_out": True,
                "seconds": round(time.monotonic() - t0, 3)}


def _tool_versions() -> dict:
    out = {}
    for tool in ("cbmc", "goto-cc", "goto-instrument"):
        path = shutil.which(tool)
        if not path:
            out[tool] = None
            continue
        try:
            p = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=20)
            lines = (p.stdout + p.stderr).strip().splitlines()
            out[tool] = {"path": path, "version": lines[0] if lines else ""}
        except Exception as exc:  # noqa: BLE001
            out[tool] = {"path": path, "error": str(exc)}
    return out


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
def load_tasks(path: Path) -> Tuple[dict, List[str]]:
    problems: List[str] = []
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != TASKS_SCHEMA:
        problems.append("tasks schema mismatch: %r" % (d.get("schema"),))
    tasks = d.get("tasks") or []
    ids = [t.get("task_id") for t in tasks]
    scope = d.get("scope")
    gate = d.get("gate") or {}
    if len(set(ids)) != len(ids):
        problems.append("duplicate task ids: %r" % (ids,))
    if scope == "discharged_subset":
        if ids != TASKS_REQUIRED_IDS:
            problems.append("task ids are %r, expected %r" % (ids, TASKS_REQUIRED_IDS))
        if gate.get("gate_claim_allowed") is not False:
            problems.append("gate_claim_allowed must be false for the 5-task discharged subset")
        if len(tasks) != 5:
            problems.append("expected 5 tasks, got %d" % len(tasks))
    elif scope == "full_panel_10":
        # The full 10-task gate panel is the future configuration: n=10 and
        # gate_claim_allowed=true is what turns the >=4/10 GO/KILL into a claim.
        if len(tasks) != FULL_PANEL_N:
            problems.append("full_panel_10 needs %d tasks, got %d" % (FULL_PANEL_N, len(tasks)))
        if gate.get("gate_claim_allowed") is not True:
            problems.append("gate_claim_allowed must be true for full_panel_10")
    else:
        problems.append("unknown scope %r (expected discharged_subset or full_panel_10)" % (scope,))
    for t in tasks:
        for k in ("task_id", "name", "fn", "backend", "task_prompt", "skeleton",
                  "user_prompt", "prefix", "suffix", "reference_body"):
            if k not in t:
                problems.append("%s missing field %s" % (t.get("task_id"), k))
        if t.get("user_prompt_sha256") != sha256_text(t.get("user_prompt", "")):
            problems.append("%s user_prompt sha mismatch" % t.get("task_id"))
        if MARK not in t.get("skeleton", ""):
            problems.append("%s skeleton lacks the body marker" % t.get("task_id"))
        if t.get("needs_loop_invariant") and "__CPROVER_loop_invariant(" not in t.get("reference_body", ""):
            problems.append("%s needs loop invariant but reference body has none" % t.get("task_id"))
    if d.get("system_prompt_sha256") != sha256_text(d.get("system_prompt", "")):
        problems.append("system_prompt sha mismatch")
    return d, problems


# --------------------------------------------------------------------------- #
# Candidate parsing: extract fenced code, locate the function body, splice the
# frozen contract if the candidate did not keep the official prefix verbatim.
# --------------------------------------------------------------------------- #
def extract_candidate_code(raw: str) -> str:
    if not raw or not raw.strip():
        return ""
    m = FENCE_RE.search(raw)
    code = m.group(1) if m else raw
    i = code.find("#include")
    if i > 0:
        code = code[i:]
    j = code.find("#include")
    if j < 0:
        # keep text (may still compile); no includes is fine for these tasks
        return code.strip() + "\n"
    return code.strip() + "\n"


def _scan_body(code: str, fn: str) -> Optional[Tuple[int, int]]:
    """Return (open_brace_index, close_brace_index) of the definition of fn.

    Minimal, comment/string-aware brace scanner.  Returns None when the function
    definition cannot be located.
    """
    i = 0
    n = len(code)
    # states: 0 normal, 1 line comment, 2 block comment, 3 string, 4 char
    state = 0
    while i < n:
        c = code[i]
        if state == 0:
            if c == "/" and i + 1 < n and code[i + 1] == "/":
                state = 1
                i += 2
                continue
            if c == "/" and i + 1 < n and code[i + 1] == "*":
                state = 2
                i += 2
                continue
            if c == '"':
                state = 3
                i += 1
                continue
            if c == "'":
                state = 4
                i += 1
                continue
            m = re.match(r"\b%s\s*\(" % re.escape(fn), code[i:])
            if m and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
                j = i + m.end() - 1  # at '('
                depth = 0
                k = j
                st = 0
                while k < n:
                    ch = code[k]
                    if st == 0:
                        if ch == "/" and k + 1 < n and code[k + 1] == "*":
                            st = 2
                            k += 2
                            continue
                        if ch == "/" and k + 1 < n and code[k + 1] == "/":
                            st = 1
                            k += 2
                            continue
                        if ch == '"':
                            st = 3
                        elif ch == "'":
                            st = 4
                        elif ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                break
                    elif st == 1:
                        if ch == "\n":
                            st = 0
                    elif st == 2:
                        if ch == "*" and k + 1 < n and code[k + 1] == "/":
                            st = 0
                            k += 1
                    elif st == 3:
                        if ch == "\\":
                            k += 1
                        elif ch == '"':
                            st = 0
                    elif st == 4:
                        if ch == "\\":
                            k += 1
                        elif ch == "'":
                            st = 0
                    k += 1
                if k >= n:
                    i += 1
                    continue
                # find first '{' after the parameter list (skips contract clauses)
                l = k + 1
                while l < n and code[l] != "{":
                    l += 1
                if l >= n:
                    i += 1
                    continue
                # match braces from l
                d = 0
                r = l
                st = 0
                while r < n:
                    ch = code[r]
                    if st == 0:
                        if ch == "/" and r + 1 < n and code[r + 1] == "*":
                            st = 2
                            r += 2
                            continue
                        if ch == "/" and r + 1 < n and code[r + 1] == "/":
                            st = 1
                            r += 2
                            continue
                        if ch == '"':
                            st = 3
                        elif ch == "'":
                            st = 4
                        elif ch == "{":
                            d += 1
                        elif ch == "}":
                            d -= 1
                            if d == 0:
                                return (l, r)
                    elif st == 1:
                        if ch == "\n":
                            st = 0
                    elif st == 2:
                        if ch == "*" and r + 1 < n and code[r + 1] == "/":
                            st = 0
                            r += 1
                    elif st == 3:
                        if ch == "\\":
                            r += 1
                        elif ch == '"':
                            st = 0
                    elif st == 4:
                        if ch == "\\":
                            r += 1
                        elif ch == "'":
                            st = 0
                    r += 1
                return None
        elif state == 1:
            if c == "\n":
                state = 0
        elif state == 2:
            if c == "*" and i + 1 < n and code[i + 1] == "/":
                state = 0
                i += 1
        elif state == 3:
            if c == "\\":
                i += 1
            elif c == '"':
                state = 0
        elif state == 4:
            if c == "\\":
                i += 1
            elif c == "'":
                state = 0
        i += 1
    return None


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def prepare_candidate(task: dict, raw: str) -> dict:
    """Extract code and produce the exact source to check.

    If the candidate kept the official prefix (signature + contract) verbatim up
    to whitespace, the candidate file is used as-is.  Otherwise the candidate's
    function body is spliced into the frozen official prefix+suffix, so candidate
    -written pre/postconditions can never weaken the official spec.
    """
    code = extract_candidate_code(raw)
    if not code:
        return {"ok": False, "verdict": "EMPTY_OUTPUT", "reason": "empty generation"}
    fn = task["fn"]
    prefix = task["prefix"]
    suffix = task["suffix"]
    verbatim = _norm_ws(prefix) in _norm_ws(code)
    if verbatim:
        final = code
        contract_source = "candidate_verbatim"
    else:
        span = _scan_body(code, fn)
        if span is None:
            return {"ok": False, "verdict": "PARSE_ERROR",
                    "reason": "could not locate the %s function definition" % fn}
        body = code[span[0] + 1:span[1]]
        final = prefix + body + suffix
        contract_source = "official_spliced"
    # candidate-side annotation stats (body only, after splice)
    span = _scan_body(final, fn)
    body = final[span[0] + 1:span[1]] if span else final
    has_loop = bool(re.search(r"\b(?:while|for)\s*\(", body))
    ninv = body.count("__CPROVER_loop_invariant(")
    ndecreases = body.count("__CPROVER_decreases(")
    annotation_complete = (not has_loop) or (ninv > 0)
    return {"ok": True, "code": final, "contract_source": contract_source,
            "has_loop": has_loop, "loop_invariant_clauses": ninv,
            "decreases_clauses": ndecreases,
            "annotation_complete": annotation_complete,
            "code_chars": len(final)}


# --------------------------------------------------------------------------- #
# CBMC scoring of one candidate
# --------------------------------------------------------------------------- #
def _parse_cbmc(text: str) -> dict:
    m = re.search(r"\*\* (\d+) of (\d+) failed", text)
    failed = re.findall(r"^\[([^\]]+)\].*: FAILURE\s*$", text, re.M)
    return {
        "properties_total": int(m.group(2)) if m else None,
        "properties_failed": int(m.group(1)) if m else None,
        "failed_property_names": failed,
        "verification_successful": "VERIFICATION SUCCESSFUL" in text,
        "verification_failed": "VERIFICATION FAILED" in text,
    }


def cbmc_ready() -> bool:
    return all(shutil.which(x) for x in ("cbmc", "goto-cc", "goto-instrument"))


def score_one(task: dict, raw: str, scratch: Path, timeout: int = CBMC_TIMEOUT_S) -> dict:
    """Score a raw candidate answer.  Returns a record; never raises on bad input."""
    rec: dict = {"task_id": task["task_id"], "name": task["name"], "backend": task["backend"]}
    prep = prepare_candidate(task, raw)
    if not prep.get("ok"):
        rec.update({"verdict": prep["verdict"], "detail": prep.get("reason", "")})
        return rec
    rec.update({k: prep[k] for k in ("contract_source", "has_loop", "loop_invariant_clauses",
                                      "decreases_clauses", "annotation_complete", "code_chars")})
    if not prep["annotation_complete"]:
        rec["verdict"] = "ANNOTATION_INCOMPLETE"
        rec["detail"] = ("candidate has a loop but supplies no __CPROVER_loop_invariant; "
                         "rejected as a proof (not called wrong)")
        return rec
    if not cbmc_ready():
        rec["verdict"] = "ERROR"
        rec["detail"] = "CBMC toolchain (cbmc/goto-cc/goto-instrument) not on PATH"
        return rec

    work = Path(scratch) / task["task_id"]
    work.mkdir(parents=True, exist_ok=True)
    cfile = work / (task["task_id"] + ".c")
    cfile.write_text(prep["code"], encoding="utf-8")
    gb = work / (task["task_id"] + ".gb")
    steps: List[dict] = []

    r = _run(["goto-cc", "-o", str(gb), str(cfile)], cwd=str(work), timeout=120)
    steps.append({"name": "goto-cc", "rc": r["rc"], "seconds": r["seconds"],
                  "timed_out": r["timed_out"]})
    if r["timed_out"]:
        rec["verdict"] = "TIMEOUT"
        return rec
    if r["rc"] != 0:
        rec["verdict"] = "COMPILE_ERROR"
        rec["detail"] = r["out"][-2000:]
        return rec

    cur = gb
    if "__CPROVER_loop_invariant(" in prep["code"]:
        lgb = work / (task["task_id"] + "_loop.gb")
        r = _run(["goto-instrument", "--apply-loop-contracts", str(cur), str(lgb)],
                 cwd=str(work), timeout=120)
        steps.append({"name": "apply-loop-contracts", "rc": r["rc"], "seconds": r["seconds"],
                      "timed_out": r["timed_out"]})
        if r["timed_out"]:
            rec["verdict"] = "TIMEOUT"
            return rec
        if r["rc"] != 0:
            rec["verdict"] = "INSTRUMENT_ERROR"
            rec["detail"] = r["out"][-2000:]
            return rec
        cur = lgb

    egb = work / (task["task_id"] + "_enforced.gb")
    r = _run(["goto-instrument", "--enforce-contract", task["fn"], str(cur), str(egb)],
             cwd=str(work), timeout=120)
    steps.append({"name": "enforce-contract", "rc": r["rc"], "seconds": r["seconds"],
                  "timed_out": r["timed_out"]})
    if r["timed_out"]:
        rec["verdict"] = "TIMEOUT"
        return rec
    if r["rc"] != 0:
        rec["verdict"] = "INSTRUMENT_ERROR"
        rec["detail"] = r["out"][-2000:]
        return rec

    cmd = ["cbmc", str(egb), "--function", task["fn"]]
    if task["backend"] == "smt2":
        cmd.append("--smt2")
    r = _run(cmd, cwd=str(work), timeout=timeout)
    steps.append({"name": "cbmc", "rc": r["rc"], "seconds": r["seconds"],
                  "timed_out": r["timed_out"]})
    rec["steps"] = steps
    rec["cbmc_wall_seconds"] = r["seconds"]
    rec.update(_parse_cbmc(r["out"]))
    if r["timed_out"]:
        rec["verdict"] = "TIMEOUT"
    elif rec.get("verification_successful") and rec.get("properties_failed") == 0:
        rec["verdict"] = "ACCEPTED"
    elif rec.get("verification_failed"):
        rec["verdict"] = "REJECTED"
    else:
        rec["verdict"] = "ERROR"
        rec["detail"] = r["out"][-2000:]
    return rec


def score_generation(generation: dict, tasks_doc: dict, timeout: int,
                     scratch: Optional[Path] = None) -> dict:
    by = {t["task_id"]: t for t in tasks_doc["tasks"]}
    gens = {g["task_id"]: g for g in generation.get("generations", [])}
    tmp_owner = None
    if scratch is None:
        tmp_owner = tempfile.TemporaryDirectory(prefix="somawitness_score_")
        scratch = Path(tmp_owner.name)
    records = []
    for t in tasks_doc["tasks"]:
        g = gens.get(t["task_id"])
        if g is None:
            records.append({"task_id": t["task_id"], "name": t["name"],
                            "verdict": "ERROR", "detail": "no generation for this task"})
            continue
        rec = score_one(t, g.get("raw_answer", ""), scratch, timeout)
        rec["tokens_generated"] = g.get("tokens_generated")
        rec["generation_seconds"] = g.get("seconds")
        rec["raw_answer_sha256"] = g.get("raw_answer_sha256")
        records.append(rec)
    if tmp_owner is not None:
        tmp_owner.cleanup()
    counts: Dict[str, int] = {}
    for r in records:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    accepted = [r["task_id"] for r in records if r["verdict"] == "ACCEPTED"]
    n = len(tasks_doc["tasks"])
    gate_allowed = bool(tasks_doc.get("gate", {}).get("gate_claim_allowed"))
    if gate_allowed and n == FULL_PANEL_N:
        decision = "GO" if len(accepted) >= GATE_MIN_ACCEPTED else "KILL"
    else:
        decision = "DESCRIPTIVE_ONLY"
    return {
        "records": records,
        "summary": {"n_tasks": n, "accepted": len(accepted), "accepted_ids": accepted,
                    "verdict_counts": dict(sorted(counts.items())),
                    "gate_claim_allowed": gate_allowed,
                    "decision": decision,
                    "gate_min_accepted_for_full_10": GATE_MIN_ACCEPTED},
    }


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
def _check_reference_sources(flat_dir: Path, tasks_doc: dict, timeout: int) -> dict:
    """Optional --check-references: re-run CBMC on the 5 reference annotations."""
    import importlib.util
    p = flat_dir / MAIN_SCRIPT_FILENAME
    if not p.exists():
        return {"ok": False, "detail": "missing %s in flat dir" % p}
    spec = importlib.util.spec_from_file_location("somawitness_v0_main", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src_by = {t["id"]: t for t in mod.TASKS}
    out = {}
    with tempfile.TemporaryDirectory(prefix="somawitness_refcheck_") as td:
        for t in tasks_doc["tasks"]:
            src = src_by[t["task_id"]]["source"]
            rec = mod._flow(t["task_id"], "reference", src, t["fn"], t["backend"],
                            "contract", timeout, Path(td))
            out[t["task_id"]] = {"verdict": rec.get("verdict"),
                                 "properties_total": rec.get("properties_total"),
                                 "properties_failed": rec.get("properties_failed"),
                                 "cbmc_wall_seconds": rec.get("cbmc_wall_seconds")}
    ok = all(v["verdict"] == "DISCHARGED" for v in out.values())
    return {"ok": ok, "results": out}


def dry_run(args: argparse.Namespace) -> int:
    flat = Path(args.flat_dir).expanduser().resolve() if args.flat_dir else Path(__file__).resolve().parent
    tasks_path = Path(args.tasks).expanduser().resolve() if args.tasks else flat / TASKS_FILENAME
    problems: List[str] = []
    report: dict = {"schema": SCHEMA + ".dryrun", "created_utc": utcnow(),
                    "trial_version": TRIAL_VERSION, "model_called": False,
                    "torch_imported": "torch" in sys.modules, "flat_dir": str(flat),
                    "tasks_path": str(tasks_path)}
    if not tasks_path.exists():
        problems.append("tasks file not found: %s" % tasks_path)
        tasks_doc = None
    else:
        tasks_doc, problems = load_tasks(tasks_path)
        report["tasks_sha256"] = sha256_file(tasks_path)
        report["tasks_canonical_sha256"] = canonical_sha(tasks_doc)
        report["scope"] = tasks_doc.get("scope")
        report["gate_claim_allowed"] = tasks_doc.get("gate", {}).get("gate_claim_allowed")
        report["task_ids"] = [t["task_id"] for t in tasks_doc["tasks"]]
        report["task_names"] = [t["name"] for t in tasks_doc["tasks"]]
        report["task_user_prompt_chars"] = [len(t["user_prompt"]) for t in tasks_doc["tasks"]]
    report["tools"] = _tool_versions()
    report["cbmc_ready"] = cbmc_ready()
    report["model"] = MODEL_ID
    report["decode"] = DECODE
    report["seed_default"] = SEED_DEFAULT
    report["cbmc_timeout_s"] = CBMC_TIMEOUT_S
    report["staging_files"] = [TASKS_FILENAME, Path(__file__).name,
                               MAIN_SCRIPT_FILENAME, "somawitness_v0_results.json"]
    report["staging_note"] = ("copy the 4 files flat into one directory (e.g. /content/somawitness_v0); "
                             "run from there with --flat-dir .")
    report["gate"] = (tasks_doc or {}).get("gate")
    report["checks_passed"] = len(problems) == 0
    report["problems"] = problems
    if args.check_references and tasks_doc is not None and cbmc_ready():
        report["reference_check"] = _check_reference_sources(flat, tasks_doc, args.timeout)
        if not report["reference_check"].get("ok"):
            problems.append("--check-references: at least one reference did not discharge")
            report["checks_passed"] = False
    if args.out:
        atomic_write_json(Path(args.out).expanduser().resolve(), report)
    print("[somawitness-trial] DRY RUN (no model loaded, no GPU): %d checks, %d problems" % (
        (len(report.get("task_ids", [])) + 6), len(problems)))
    for k in ("tasks_sha256", "scope", "gate_claim_allowed", "cbmc_ready", "model"):
        print("  %s: %s" % (k, report.get(k)))
    for p in problems:
        print("  PROBLEM:", p)
    if args.json:
        print(json.dumps(report, indent=2))
    return 0 if not problems else 1


# --------------------------------------------------------------------------- #
# GPU pass + preregistration
# --------------------------------------------------------------------------- #
def _chat_prompt(tok, tasks_doc: dict, task: dict) -> Tuple[str, int]:
    msgs = [{"role": "system", "content": tasks_doc["system_prompt"]},
            {"role": "user", "content": task["user_prompt"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ntok = int(tok(text, return_tensors="pt")["input_ids"].shape[1])
    return text, ntok


def run_gpu(args: argparse.Namespace) -> int:
    flat = Path(args.flat_dir).expanduser().resolve() if args.flat_dir else Path(__file__).resolve().parent
    tasks_path = Path(args.tasks).expanduser().resolve() if args.tasks else flat / TASKS_FILENAME
    if not args.out:
        raise SystemExit("--yes-run-gpu requires --out PATH")
    out = Path(args.out).expanduser().resolve()
    prereg_path = out.with_name(out.stem + ".preregistration.json")
    gen_path = out.with_name(out.stem + ".generation.json")
    for p in (out, prereg_path, gen_path):
        if p.exists():
            raise SystemExit("refusing to overwrite existing file: %s" % p)
    for p in (out, prereg_path, gen_path):
        if p.exists():
            raise SystemExit("refusing to overwrite existing file: %s" % p)

    tasks_doc, problems = load_tasks(tasks_path)
    if problems:
        raise SystemExit("tasks preflight failed: " + "; ".join(problems))

    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise SystemExit("--yes-run-gpu requires a CUDA device")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rendered = []
    for t in tasks_doc["tasks"]:
        text, ntok = _chat_prompt(tok, tasks_doc, t)
        rendered.append({"task_id": t["task_id"], "chat_prompt_sha256": sha256_text(text),
                         "chat_prompt_chars": len(text), "chat_prompt_tokens": ntok,
                         "user_prompt_tokens": int(tok(t["user_prompt"], return_tensors="pt")["input_ids"].shape[1])})

    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "device_name": torch.cuda.get_device_name(0),
           "device_capability": list(torch.cuda.get_device_capability(0)),
           "dtype": "torch.bfloat16"}
    prereg = {
        "schema": PREREG_SCHEMA,
        "trial_version": TRIAL_VERSION,
        "created_utc": utcnow(),
        "scope": tasks_doc["scope"],
        "scope_note": tasks_doc["scope_note"],
        "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "gate": tasks_doc["gate"],
        "tasks_file": str(tasks_path),
        "tasks_file_sha256": sha256_file(tasks_path),
        "tasks_canonical_sha256": canonical_sha(tasks_doc),
        "n_tasks": len(tasks_doc["tasks"]),
        "task_ids": [t["task_id"] for t in tasks_doc["tasks"]],
        "task_names": [t["name"] for t in tasks_doc["tasks"]],
        "model": {"id": MODEL_ID, "loader": "transformers.AutoModelForCausalLM.from_pretrained",
                  "dtype": "torch.bfloat16", "device_map": {"": 0}, "trust_remote_code": False},
        "decode": DECODE,
        "seed": args.seed,
        "seed_rule": "gseed = seed*1000003 + task_index*97; torch.manual_seed(gseed); torch.cuda.manual_seed_all(gseed)",
        "attempts_per_task": 1,
        "feedback": None,
        "prompts": {"system_prompt_sha256": tasks_doc["system_prompt_sha256"],
                    "per_task": rendered},
        "scoring": {
            "checker": "CBMC 6.11.0 (cbmc/goto-cc/goto-instrument on PATH)",
            "pipeline": ["goto-cc", "goto-instrument --apply-loop-contracts (when a loop invariant is supplied)",
                         "goto-instrument --enforce-contract FN", "cbmc --function FN [--smt2]"],
            "accept": "VERIFICATION SUCCESSFUL and zero failed properties after official contract splice",
            "annotation_rule": "candidate body must contain >=1 __CPROVER_loop_invariant(...) for every loop it contains; otherwise ANNOTATION_INCOMPLETE",
            "contract_rule": ("the official prefix (signature + pre/post) is frozen in the task skeleton; if the "
                              "candidate prefix is verbatim up to whitespace the file is used as-is, otherwise the "
                              "candidate body is spliced into the official prefix+suffix (candidate pre/post cannot weaken)"),
            "verdicts": list(VERDICTS),
            "timeout_s": args.timeout,
            "backend": {t["task_id"]: t["backend"] for t in tasks_doc["tasks"]},
            "score_on_cpu_host_if_no_cbmc": ("python3 experiment_somawitness_v0_trial.py --score-only "
                                              "--generation <out>.generation.json --out <results.json>"),
        },
        "preflight_dryrun_checks_passed": True,
        "environment": env,
        "command_line": {"argv": sys.argv, "out": str(out), "flat_dir": str(flat)},
    }
    prereg["run_id"] = "swt_" + canonical_sha(prereg)[:16]
    atomic_write_json(prereg_path, prereg, exclusive=True)
    print("[somawitness-trial] pre-registered %s (run_id=%s) BEFORE any token" % (
        prereg_path, prereg["run_id"]), flush=True)

    print("[somawitness-trial] loading %s ..." % MODEL_ID, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, trust_remote_code=False)
    model.eval()

    generations = []
    for i, t in enumerate(tasks_doc["tasks"]):
        text = None
        # rebuild chat text exactly as used for the prompt hash
        msgs = [{"role": "system", "content": tasks_doc["system_prompt"]},
                {"role": "user", "content": t["user_prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        gseed = args.seed * 1000003 + i * 97
        torch.manual_seed(gseed)
        torch.cuda.manual_seed_all(gseed)
        t0 = time.time()
        with torch.no_grad():
            seq = model.generate(**enc, do_sample=False, num_return_sequences=1,
                                 max_new_tokens=MAX_NEW_TOKENS,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        secs = time.time() - t0
        row = seq[0]
        ntok = int(row.shape[0]) - in_len
        raw = tok.decode(row[in_len:], skip_special_tokens=True)
        generations.append({
            "task_id": t["task_id"], "index": 0, "generator_seed": gseed,
            "tokens_generated": ntok, "seconds": round(secs, 3),
            "raw_answer": raw, "raw_answer_sha256": sha256_text(raw),
            "chat_prompt_sha256": rendered[i]["chat_prompt_sha256"],
        })
        print("[somawitness-trial] gen %s: %d tokens, %.1fs" % (t["task_id"], ntok, secs), flush=True)

    generation = {"schema": GENERATION_SCHEMA, "run_id": prereg["run_id"],
                  "created_utc": utcnow(), "model": MODEL_ID, "decode": DECODE,
                  "seed": args.seed, "tasks_sha256": prereg["tasks_file_sha256"],
                  "preregistration_sha256": sha256_file(prereg_path),
                  "generations": generations}
    atomic_write_json(gen_path, generation)
    print("[somawitness-trial] wrote generation %s" % gen_path, flush=True)

    del model
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    if not cbmc_ready():
        print("[somawitness-trial] CBMC unavailable on this host; scoring PENDING. "
              "Run --score-only on a CPU host with CBMC.", flush=True)
        return 3

    sg = score_generation(generation, tasks_doc, args.timeout)
    result = {
        "schema": SCHEMA, "trial_version": TRIAL_VERSION, "created_utc": utcnow(),
        "run_id": prereg["run_id"], "model": MODEL_ID,
        "scope": tasks_doc["scope"], "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "tasks_sha256": prereg["tasks_file_sha256"], "preregistration_sha256": sha256_file(prereg_path),
        "generation_sha256": sha256_file(gen_path),
        "summary": sg["summary"], "records": sg["records"],
        "note": ("Scope is the 5-task discharged subset. No capability claim and no >=4/10 gate "
                 "claim: decision is DESCRIPTIVE_ONLY (accepted/5)."),
    }
    atomic_write_json(out, result)
    print("[somawitness-trial] DECISION %s accepted=%d/%d" % (
        sg["summary"]["decision"], sg["summary"]["accepted"], sg["summary"]["n_tasks"]), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Score-only
# --------------------------------------------------------------------------- #
def run_score_only(args: argparse.Namespace) -> int:
    if not args.generation:
        raise SystemExit("--score-only requires --generation PATH")
    flat = Path(args.flat_dir).expanduser().resolve() if args.flat_dir else Path(__file__).resolve().parent
    tasks_path = Path(args.tasks).expanduser().resolve() if args.tasks else flat / TASKS_FILENAME
    tasks_doc, problems = load_tasks(tasks_path)
    if problems:
        raise SystemExit("tasks preflight failed: " + "; ".join(problems))
    gen_path = Path(args.generation).expanduser().resolve()
    generation = json.loads(gen_path.read_text(encoding="utf-8"))
    if generation.get("schema") != GENERATION_SCHEMA:
        raise SystemExit("unexpected generation schema: %r" % generation.get("schema"))
    if not cbmc_ready():
        raise SystemExit("CBMC toolchain (cbmc/goto-cc/goto-instrument) not on PATH")
    sg = score_generation(generation, tasks_doc, args.timeout)
    result = {
        "schema": SCHEMA, "trial_version": TRIAL_VERSION, "created_utc": utcnow(),
        "run_id": generation.get("run_id"), "model": generation.get("model", MODEL_ID),
        "scope": tasks_doc["scope"], "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "tasks_sha256": sha256_file(tasks_path), "generation_sha256": sha256_file(gen_path),
        "summary": sg["summary"], "records": sg["records"],
        "note": ("Scope is the 5-task discharged subset. No capability claim and no >=4/10 gate "
                 "claim: decision is DESCRIPTIVE_ONLY (accepted/5)."),
    }
    if args.out:
        out = Path(args.out).expanduser().resolve()
        if out.exists() and not args.overwrite:
            raise SystemExit("refusing to overwrite existing file: %s (use --overwrite)" % out)
        atomic_write_json(out, result)
    print(json.dumps(result["summary"], indent=2))
    for r in sg["records"]:
        print("%-4s %-22s props=%s failed=%s %.2fs" % (
            r.get("task_id"), r.get("verdict"), r.get("properties_total"),
            r.get("properties_failed"), r.get("cbmc_wall_seconds") or 0.0))
    return 0


# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="flat staging dir (default: this script's directory)")
    p.add_argument("--tasks", type=Path, default=None,
                   help="default: <flat-dir>/ %s" % TASKS_FILENAME)
    p.add_argument("--out", type=Path, default=None,
                   help="result JSON path; refused if it already exists for a GPU run")
    p.add_argument("--generation", type=Path, default=None,
                   help="--score-only: path to <out>.generation.json")
    p.add_argument("--dry-run", action="store_true", help="(default) stdlib checks only")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="required to import torch / load the model / generate once")
    p.add_argument("--score-only", action="store_true",
                   help="no model import; score an existing generation JSON with CBMC")
    p.add_argument("--check-references", action="store_true",
                   help="dry-run only: re-discharge the 5 annotated references with CBMC")
    p.add_argument("--json", action="store_true", help="dry-run: print machine-readable report")
    p.add_argument("--model", default=MODEL_ID, choices=[MODEL_ID])
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--timeout", type=int, default=CBMC_TIMEOUT_S,
                   help="per-cbmc-call timeout seconds (default %d)" % CBMC_TIMEOUT_S)
    p.add_argument("--overwrite", action="store_true",
                   help="--score-only: allow replacing --out")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.yes_run_gpu and args.score_only:
        raise SystemExit("choose either --yes-run-gpu or --score-only")
    if args.score_only:
        return run_score_only(args)
    if args.yes_run_gpu:
        return run_gpu(args)
    return dry_run(args)


if __name__ == "__main__":
    sys.exit(main())

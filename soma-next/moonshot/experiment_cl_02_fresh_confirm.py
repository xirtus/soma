#!/usr/bin/env python3
r"""experiment_cl_02_fresh_confirm.py — CL-02 fresh-panel, fixed-dose confirmation.

Design / pre-registration: docs/soma-journal/CL_02_FRESH_CONFIRM_DESIGN_2026-12-21.md

Question: does the CL-02 dose-gate pass queue_stack_c99 <-> vec_c99 direction
(both directions, alpha=.65, reused *UNSEEN_10 panels) survive on fresh,
semantically validated panels with the CURRENT hardened verifier?

Pre-registered protocol (fixed before any fresh outcome):
  * skills: queue_stack_c99, vec_c99 only (two skills, NOT the old 4x4 grid)
  * alpha: 0.65 only (no other dose; no alpha sweep)
  * two fresh panels: dev and sealed replication, 10 tasks per skill per split
    (2 splits x 2 skills x 10 = 40 tasks, all new prompts/symbols/constants)
  * per split: bare-host baseline on both target panels (2 x 10 = 20 greedy
    evals) + both cross directions at alpha=.65 (2 x 10 = 20 greedy evals)
    => 40 greedy task evaluations per split, 80 for both splits.
  * greedy only, max_new_tokens=220, one deterministic seed 20261218.
  * verifier: CURRENT hardened verify_c99_fenced (soma_v2_engine.py,
    sha256 d89ac6e6…) for BOTH skills.  This intentionally replaces CL-02's
    W300-era mixed routing (old snapshot for queue_stack; gcc-only
    run_vec_c_test for vec_c99) — a documented verifier-era difference.
  * gate (pre-registered):
      - direction passes iff wins > losses AND losses == 0 (zero task-level
        losses) on that split;
      - dev gate passes iff BOTH directions pass on the fresh dev panel;
      - sealed replication is run once and only after the dev gate passed;
      - confirmation iff BOTH directions also pass on the sealed panel.
  * oracle-clean scoring: SomaFuzz v0/gate covers 63 SomaCross task ids and
    none of these fresh tasks.  Oracle-clean scoring is therefore UNAVAILABLE;
    we pre-register to report harness-clean (verify_c99_fenced) separately and
    never call it oracle-clean.  The claim is harness-clean only.
  * kill-shot: if either direction disappears / is negative on dev, close the
    cycle claim and do not run sealed; any task-level loss on sealed (or a
    disappeared direction) closes the cycle claim.

Interface (exact):
  python3 soma-next/moonshot/experiment_cl_02_fresh_confirm.py --preflight
  python3 soma-next/moonshot/experiment_cl_02_fresh_confirm.py --dry-run \
      --split dev [--out /tmp/cl_02_fresh_dryrun_dev.json]
  python -u soma-next/moonshot/experiment_cl_02_fresh_confirm.py --yes-run-gpu \
      --split dev --out /tmp/cl_02_fresh_dev_results.json
  python -u soma-next/moonshot/experiment_cl_02_fresh_confirm.py --yes-run-gpu \
      --split sealed --dev-result /tmp/cl_02_fresh_dev_results.json \
      --out /tmp/cl_02_fresh_sealed_results.json

GPU execution is opt-in via --yes-run-gpu (there is no --run alias).  The
sealed split refuses to run unless a dev result file proves the dev gate
passed, refuses to overwrite an existing sealed output, and writes a
one-time lock file next to the sealed output.  There is no alpha override.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EXPERIMENT = "CL_02_FRESH_CONFIRM"
SCHEMA = "soma.cl02.fresh_confirm.v1"
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

TASKS_FILE = HERE / "cl02_fresh_tasks.json"
MANIFEST_FILE = HERE / "cl02_fresh_manifest.json"

# Commitments made before any fresh-panel outcome is seen.
EXPECTED_TASKS_SHA256 = "47bbe0507ae0a6264e24ce5dadbfe8b68f31ae148346d9ccaea5175411544381"
EXPECTED_MANIFEST_SHA256 = "6c207d5407fb1ae80ff9ec5941cf5a147858e7b11ce09dc07ce922b53aa02ba7"
EXPECTED_SPLIT_SHA256 = {
    "dev": "a02ebc50947fc1ae959b7c32872575f2d569da642a129518c0113b86bc1348ea",
    "sealed": "e81dd8cf421224fc430aaf4c6f2153ed7a2b79f569655934437a0a9bb2af5fa4",
}
EXPECTED_SEEDS = {
    "task_generation_seed": 20261221,
    "oracle_case_seed": 20261221,
    "greedy_decode_seed": 20261218,
}

SKILLS = ("queue_stack_c99", "vec_c99")
# Only the two cross directions; no self-cells, no other skills, no other dose.
DIRECTIONS = (("queue_stack_c99", "vec_c99"), ("vec_c99", "queue_stack_c99"))
SPLITS = ("dev", "sealed")
ALPHA = 0.65
ALPHAS = (ALPHA,)
N_TASKS = 10
MAX_NEW_TOKENS = 220
SEED = 20261218

C99_ENGINE = HERE / "soma_v2_engine.py"
C99_ENGINE_SHA256 = "d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5"
OLD_C99_SNAPSHOT = HERE / "soma_v2_engine.py.pre_t1_03"
OLD_C99_SNAPSHOT_SHA256 = "2e6ead6bf3e99126d419635306bfb0719889edbf88011e1543bfcd615ee404f7"
VEC_OLD_VERIFIER = HERE / "experiment_wave155_vec_c99_rsi.py"
VEC_OLD_VERIFIER_SHA256 = "60eb6ec2f75c9be4f591053223aeee90ad975f9f88c90340b69d5256da371671"

CL02_SCRIPT = HERE / "experiment_cl_02_sg_dose_02.py"
CL02_RESULT = HERE / "cl_02_sg_dose_02_results.json"

DEFAULT_PREFLIGHT_OUT = "/tmp/cl_02_fresh_cpu_preflight.json"
DEFAULT_DRY_RUN_OUT = "/tmp/cl_02_fresh_dryrun_{split}.json"
DEFAULT_DEV_OUT = "/tmp/cl_02_fresh_dev_results.json"
DEFAULT_SEALED_OUT = "/tmp/cl_02_fresh_sealed_results.json"

# ---------------------------------------------------------------------------
# Pure-stdlib helpers (safe on a CPU laptop: no torch import).
# ---------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def _load_json(path):
    with open(path, "r") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Fresh task panel: loading, commitment checks, distinctness from old panels.
# ---------------------------------------------------------------------------


def _old_panel_constants() -> dict:
    """AST-extract the reused *_UNSEEN_10 panels + system prompts (no imports)."""
    out = {}
    for fname, names in (
        ("experiment_wave269_queue_stack_c99_rsi.py",
         ("QS_SYS", "QS_UNSEEN_10", "QS_TRAIN_8")),
        ("experiment_wave155_vec_c99_rsi.py",
         ("VEC_SYS", "VEC_UNSEEN_10", "VEC_TRAIN_8")),
    ):
        tree = ast.parse((HERE / fname).read_text())
        for node in tree.body:
            if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in names):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _system_prompts(old: dict | None = None) -> dict:
    if old is None:
        old = _old_panel_constants()
    return {"queue_stack_c99": old["QS_SYS"], "vec_c99": old["VEC_SYS"]}


def _split_tasks(tasks: list, split: str) -> dict:
    return {
        skill: [t for t in tasks if t["split"] == split and t["skill"] == skill]
        for skill in SKILLS
    }


def load_fresh_tasks(verify_commitment: bool = True) -> dict:
    """Load cl02_fresh_tasks.json, check structure + commitment digests."""
    raw = TASKS_FILE.read_bytes()
    doc = json.loads(raw)
    tasks = doc["tasks"]
    if len(tasks) != 40:
        raise SystemExit(f"fresh tasks: expected 40, got {len(tasks)}")
    for split in SPLITS:
        for skill in SKILLS:
            got = [t for t in tasks if t["split"] == split and t["skill"] == skill]
            if len(got) != N_TASKS:
                raise SystemExit(
                    f"fresh tasks: {split}/{skill} expected {N_TASKS}, got {len(got)}")
    ids = [t["task_id"] for t in tasks]
    syms = [t["symbol"] for t in tasks]
    if len(set(ids)) != 40:
        raise SystemExit("fresh tasks: duplicate task_id")
    if len(set(syms)) != 40:
        raise SystemExit("fresh tasks: duplicate symbol")
    if verify_commitment:
        got = _sha256_bytes(raw)
        if got != EXPECTED_TASKS_SHA256:
            raise SystemExit(
                "fresh tasks commitment mismatch:\n  got      " + got +
                "\n  expected " + EXPECTED_TASKS_SHA256)
        man_raw = MANIFEST_FILE.read_bytes()
        if _sha256_bytes(man_raw) != EXPECTED_MANIFEST_SHA256:
            raise SystemExit("fresh manifest commitment mismatch")
        man = json.loads(man_raw)
        if man.get("tasks_sha256") != got:
            raise SystemExit("manifest tasks_sha256 != task file digest")
        for split in SPLITS:
            h = _sha256_bytes(_canon([t for t in tasks if t["split"] == split]))
            if h != EXPECTED_SPLIT_SHA256[split] or man["split_sha256"][split] != h:
                raise SystemExit(f"split digest mismatch for {split}: {h}")
        seeds = doc.get("seeds", {})
        for k, v in EXPECTED_SEEDS.items():
            if seeds.get(k) != v:
                raise SystemExit(f"seed mismatch for {k}: {seeds.get(k)} != {v}")
    return doc


# ---------------------------------------------------------------------------
# Hardened verifier loader (AST extraction, torch-free) for CPU preflight.
# ---------------------------------------------------------------------------


def _load_verify_c99_from_source(engine_path: Path):
    """Extract `extract_fenced_block` + `verify_c99_fenced` verbatim, no torch."""
    src = engine_path.read_text()
    tree = ast.parse(src)
    wanted = {"extract_fenced_block", "verify_c99_fenced"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if {n.name for n in nodes} != wanted:
        raise SystemExit(f"verifier functions not found in {engine_path}")
    fut = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    mod = ast.fix_missing_locations(ast.Module(body=[fut] + nodes, type_ignores=[]))
    ns = {"re": re, "secrets": secrets, "shutil": shutil, "subprocess": subprocess,
          "tempfile": tempfile, "Path": Path, "Sequence": Sequence, "Tuple": Tuple}
    exec(compile(mod, str(engine_path), "exec"), ns)
    return ns["verify_c99_fenced"]


# ---------------------------------------------------------------------------
# SomaFuzz oracle coverage check.
# ---------------------------------------------------------------------------


def _somafuzz_oracle_coverage() -> dict:
    """Is SomaFuzz v0 oracle coverage available for THESE fresh tasks?"""
    out = {
        "checked": True,
        "oracle_covered_fresh_tasks": 0,
        "oracle_clean_scoring_available": False,
        "scoring_mode": "harness_clean_only",
        "note": (
            "SomaFuzz v0/gate oracle coverage is keyed to 63 SomaCross task ids; its vec_c99 "
            "coverage is ids 188-197 = the old VEC_UNSEEN_10 only, and queue_stack_c99 old ids "
            "are not among the fresh-task ids. None of the 40 new cl02_fresh_* tasks has a "
            "SomaFuzz oracle. Oracle-clean scoring is therefore UNAVAILABLE; we report "
            "harness-clean (verify_c99_fenced) separately and never label it oracle-clean."
        ),
    }
    try:
        import somafuzz_gate_v0 as sfg  # CPU import (torch-free by design)
        gate = sfg.load_gate()
        ids = list(gate.task_ids)
        out["gate_importable"] = True
        out["oracle_task_ids_count"] = len(ids)
        out["oracle_task_id_range"] = [min(ids), max(ids)] if ids else None
        out["old_vec_unseen10_ids_covered"] = [t for t in ids if 188 <= t <= 197]
        out["fresh_task_ids_covered"] = []
    except Exception as exc:  # pragma: no cover - diagnostic only
        out["gate_importable"] = False
        out["error"] = repr(exc)[:300]
    return out


# ---------------------------------------------------------------------------
# Cascade / host state (reuse the CL-02 protocol constants).
# ---------------------------------------------------------------------------


def _cl02():
    """Import the frozen CL-02 helper module (pure stdlib at import time)."""
    import experiment_cl_02_sg_dose_02 as cl02
    return cl02


def _cascade_state(explicit=None) -> dict:
    cl02 = _cl02()
    if explicit:
        path = Path(explicit)
        source = "explicit --cascade"
    else:
        sel, src = cl02.select_default_cascade()
        path = Path(sel) if sel else cl02.CASCADE_REPO_PATH
        source = src
    scan = cl02._scan_cascade(path)
    wanted = ("queue_stack_c99", "vec_c99")
    members = {s: scan.get("members", {}).get(s) for s in wanted}
    members_match_expected = True
    for s in wanted:
        exp = cl02.EXPECTED_CASCADE_MEMBERS[s]
        got = members.get(s) or {}
        if (got.get("member") != exp["member"] or got.get("bytes") != exp["bytes"]
                or got.get("sha256") != exp["sha256"]):
            members_match_expected = False
    return {
        "path": str(path),
        "source": source,
        "present": scan.get("present"),
        "bytes": scan.get("bytes"),
        "sha256": scan.get("sha256"),
        "pinned_v47_sha256": cl02.EXPECTED_CASCADE_SHA256,
        "pinned_v47_match": scan.get("sha256") == cl02.EXPECTED_CASCADE_SHA256,
        "active_members": members,
        "active_members_match_pinned": members_match_expected,
    }


# ---------------------------------------------------------------------------
# Preflight: structure / commitment / distinctness / reference-solution checks.
# ---------------------------------------------------------------------------


def _structure_checks(doc, old) -> dict:
    tasks = doc["tasks"]
    ids = [t["task_id"] for t in tasks]
    syms = [t["symbol"] for t in tasks]
    old_text = "\n".join(str(v) for v in old.values())
    old_prompts = {p for k in ("QS_UNSEEN_10", "VEC_UNSEEN_10", "QS_TRAIN_8", "VEC_TRAIN_8")
                   for p, _ in old[k]}
    old_harness = {h for k in ("QS_UNSEEN_10", "VEC_UNSEEN_10", "QS_TRAIN_8", "VEC_TRAIN_8")
                   for _, h in old[k]}
    sym_collide = sorted(s for s in syms if s in old_text)
    prompt_collide = [t["task_id"] for t in tasks if t["prompt"] in old_prompts]
    harness_collide = [t["task_id"] for t in tasks if t["harness"] in old_harness]
    per = {(s, k): sum(1 for t in tasks if t["split"] == s and t["skill"] == k)
           for s in SPLITS for k in SKILLS}
    return {
        "n_tasks": len(tasks),
        "per_split_skill": {f"{s}/{k}": per[(s, k)] for s in SPLITS for k in SKILLS},
        "counts_ok": all(v == N_TASKS for v in per.values()) and len(tasks) == 40,
        "unique_task_ids": len(set(ids)) == len(ids) == 40,
        "unique_symbols": len(set(syms)) == len(syms) == 40,
        "symbol_collisions_with_old_panels": sym_collide,
        "prompt_collisions_with_old_panels": prompt_collide,
        "harness_collisions_with_old_panels": harness_collide,
        "distinct_new_symbols": len(sym_collide) == 0,
        "distinct_new_prompts": len(prompt_collide) == 0,
        "distinct_new_harnesses": len(harness_collide) == 0,
        "every_task_has_oracle_cases": all(len(t.get("oracle_cases", [])) >= 2 for t in tasks),
        "oracle_case_count": sum(len(t.get("oracle_cases", [])) for t in tasks),
        "every_task_has_reference_solution": all(bool(t.get("reference_solution")) for t in tasks),
        "every_task_has_harness": all(bool(t.get("harness")) for t in tasks),
        "seeds": doc.get("seeds"),
    }


def _compile_checks(doc) -> dict:
    """Compile & run 40 references + 40 stubs through the hardened verifier."""
    cur = _load_verify_c99_from_source(C99_ENGINE)
    old = _load_verify_c99_from_source(OLD_C99_SNAPSHOT)
    ref_fail = []
    old_ref_fail = []
    stub_pass = []
    t0 = time.time()
    for t in doc["tasks"]:
        ok, msg = cur(t["reference_solution"], t["harness"])
        if not ok:
            ref_fail.append({"task_id": t["task_id"], "symbol": t["symbol"], "msg": msg})
        ok_old, msg_old = old(t["reference_solution"], t["harness"])
        if not ok_old:
            old_ref_fail.append({"task_id": t["task_id"], "symbol": t["symbol"],
                                 "msg": msg_old[:160]})
        stub = "int cl02_fresh_stub_only(void){return 0;}"
        ok_s, _ = cur(stub, t["harness"])
        if ok_s:
            stub_pass.append(t["task_id"])
    return {
        "current_verifier_reference_pass": 40 - len(ref_fail),
        "current_verifier_reference_fail": ref_fail,
        "current_verifier_stub_pass_unexpected": stub_pass,
        "old_snapshot_reference_pass": 40 - len(old_ref_fail),
        "old_snapshot_reference_fail": old_ref_fail,
        "old_snapshot_note": (
            "old pre-T1-03 snapshot lacks <stdlib.h>; some new references use strtol and are "
            "expected to fail there. Scoring uses the current hardened verifier only."
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }


def preflight_state(do_compile_checks: bool = True) -> dict:
    doc = load_fresh_tasks(verify_commitment=True)
    old = _old_panel_constants()
    struct = _structure_checks(doc, old)
    cs = _cascade_state()
    ver = {
        "current_c99_engine": {
            "path": str(C99_ENGINE), "present": C99_ENGINE.is_file(),
            "sha256": _sha256_file(C99_ENGINE), "expected_sha256": C99_ENGINE_SHA256,
            "matches_expected": _sha256_file(C99_ENGINE) == C99_ENGINE_SHA256,
        },
        "old_c99_snapshot": {
            "path": str(OLD_C99_SNAPSHOT), "present": OLD_C99_SNAPSHOT.is_file(),
            "sha256": _sha256_file(OLD_C99_SNAPSHOT),
            "expected_sha256": OLD_C99_SNAPSHOT_SHA256,
            "matches_expected": _sha256_file(OLD_C99_SNAPSHOT) == OLD_C99_SNAPSHOT_SHA256,
            "role": "provenance only (CL-02 era, NOT used for scoring)",
        },
        "old_vec_run_vec_c_test_file": {
            "path": str(VEC_OLD_VERIFIER), "present": VEC_OLD_VERIFIER.is_file(),
            "sha256": _sha256_file(VEC_OLD_VERIFIER),
            "matches_expected": _sha256_file(VEC_OLD_VERIFIER) == VEC_OLD_VERIFIER_SHA256,
            "role": "provenance only (CL-02 era vec branch, NOT used for scoring)",
        },
        "scoring_verifier": {
            "function": "verify_c99_fenced",
            "engine_path": str(C99_ENGINE),
            "engine_sha256": C99_ENGINE_SHA256,
            "used_for": ["queue_stack_c99", "vec_c99"],
            "changed_vs_cl02": True,
            "change_note": (
                "CL-02 scored queue_stack with the W300 pre-T1-03 snapshot and vec_c99 with "
                "run_vec_c_test (gcc -std=c99 -O2). CL-02-fresh scores BOTH skills with the "
                "current hardened verify_c99_fenced (d89ac6e6…). This is a deliberate "
                "verifier-era sensitivity difference, not a same-verifier replication."
            ),
        },
    }
    p = {
        "created_utc": _now_utc(),
        "python": sys.version.split()[0],
        "torch_installed_in_this_python": importlib.util.find_spec("torch") is not None,
        "transformers_installed_in_this_python": (
            importlib.util.find_spec("transformers") is not None),
        "c_compiler": shutil.which("gcc") or shutil.which("cc"),
        "host_model_id": HOST_1P5B,
        "host_model_local_cache_found": (Path.home() / ".cache" / "huggingface" / "hub" /
                                         ("models--" + HOST_1P5B.replace("/", "--"))).exists(),
        "tasks_file": str(TASKS_FILE),
        "tasks_sha256": _sha256_file(TASKS_FILE),
        "expected_tasks_sha256": EXPECTED_TASKS_SHA256,
        "tasks_commitment_match": _sha256_file(TASKS_FILE) == EXPECTED_TASKS_SHA256,
        "manifest_file": str(MANIFEST_FILE),
        "manifest_sha256": _sha256_file(MANIFEST_FILE),
        "expected_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "manifest_commitment_match": _sha256_file(MANIFEST_FILE) == EXPECTED_MANIFEST_SHA256,
        "split_sha256": {
            s: _sha256_bytes(_canon([t for t in doc["tasks"] if t["split"] == s]))
            for s in SPLITS
        },
        "expected_split_sha256": EXPECTED_SPLIT_SHA256,
        "structure": struct,
        "verifiers": ver,
        "cascade": cs,
        "soma_fuzz_oracle_coverage": _somafuzz_oracle_coverage(),
        "cl02_protocol_module_sha256": _sha256_file(CL02_SCRIPT),
        "cl02_reused_panel_result_sha256": _sha256_file(CL02_RESULT),
    }
    if do_compile_checks:
        p["compile_checks"] = _compile_checks(doc)
    p["checks"] = _required_checks(p)
    p["required_checks_all_pass"] = all(p["checks"].values())
    return p


def _required_checks(p: dict) -> dict:
    s = p["structure"]
    v = p["verifiers"]
    c = p["cascade"]
    out = {
        "tasks_commitment_match": p["tasks_commitment_match"],
        "manifest_commitment_match": p["manifest_commitment_match"],
        "split_digests_match": p["split_sha256"] == EXPECTED_SPLIT_SHA256,
        "counts_40": s["counts_ok"],
        "unique_ids_40": s["unique_task_ids"],
        "unique_symbols_40": s["unique_symbols"],
        "symbols_distinct_from_old": s["distinct_new_symbols"],
        "prompts_distinct_from_old": s["distinct_new_prompts"],
        "harnesses_distinct_from_old": s["distinct_new_harnesses"],
        "oracle_cases_present": s["every_task_has_oracle_cases"],
        "references_present": s["every_task_has_reference_solution"],
        "current_engine_sha_ok": v["current_c99_engine"]["matches_expected"],
        "old_snapshot_sha_ok": v["old_c99_snapshot"]["matches_expected"],
        "v47_cascade_pinned_ok": bool(c["pinned_v47_match"] and c["active_members_match_pinned"]),
        "gcc_or_cc_present": bool(p["c_compiler"]),
        "oracle_coverage_unavailable_recorded": (
            p["soma_fuzz_oracle_coverage"]["oracle_clean_scoring_available"] is False),
    }
    if "compile_checks" in p:
        cc = p["compile_checks"]
        out["all_40_references_pass_current_hardened"] = (
            cc["current_verifier_reference_pass"] == 40 and not cc["current_verifier_reference_fail"])
        out["all_40_stubs_fail_current_hardened"] = (
            cc["current_verifier_stub_pass_unexpected"] == [])
    return {k: bool(v) for k, v in out.items()}


def run_preflight(args) -> int:
    pf = preflight_state(do_compile_checks=True)
    print(json.dumps(pf, indent=2))
    out = Path(args.out) if args.out else Path(DEFAULT_PREFLIGHT_OUT)
    _write_json(out, pf)
    print(f"[CL02F] WROTE {out}", flush=True)
    return 0 if pf["required_checks_all_pass"] else 3


# ---------------------------------------------------------------------------
# Gate arithmetic (pure; exercised by --dry-run).
# ---------------------------------------------------------------------------


def _as_bool_list(x, n, what):
    if not isinstance(x, (list, tuple)) or len(x) != n:
        raise ValueError(f"{what}: expected {n} booleans, got {x!r}")
    return [bool(v) for v in x]


def evaluate_direction(prior, target, baseline, cell) -> dict:
    base = _as_bool_list(baseline[target]["greedy"], N_TASKS, f"baseline[{target}]")
    g = _as_bool_list(cell["greedy"], N_TASKS, f"cell[{prior}->{target}]")
    if int(baseline[target]["greedy_total"]) != int(sum(base)):
        raise ValueError(f"baseline total inconsistent for {target}")
    if int(cell["greedy_total"]) != int(sum(g)):
        raise ValueError(f"cell total inconsistent for {prior}->{target}")
    if abs(float(cell.get("alpha", ALPHA)) - ALPHA) > 1e-12:
        raise ValueError(f"cell alpha {cell.get('alpha')} != fixed alpha {ALPHA}")
    gains = [i for i in range(N_TASKS) if g[i] and not base[i]]
    losses = [i for i in range(N_TASKS) if base[i] and not g[i]]
    delta = int(sum(g) - sum(base))
    if delta != len(gains) - len(losses):
        raise ValueError(f"gains/losses mismatch for {prior}->{target}")
    passes = (len(gains) > len(losses)) and (len(losses) == 0)
    return {
        "prior": prior,
        "target": target,
        "alpha": ALPHA,
        "baseline_total": int(sum(base)),
        "mounted_total": int(sum(g)),
        "gains": len(gains),
        "losses": len(losses),
        "gain_task_indices": gains,
        "loss_task_indices": losses,
        "delta": delta,
        "passes_direction": bool(passes),
        "passes_rule": "wins > losses AND losses == 0 (zero task-level losses)",
    }


def kill_shot_reasons(directions) -> list:
    """Reasons a split closes the cycle claim (dev or sealed split)."""
    reasons = []
    for d in directions:
        tag = f"{d['prior']}->{d['target']}"
        if d["losses"] > 0:
            reasons.append(f"{tag}: task-level regression on task(s) {d['loss_task_indices']}")
        if d["delta"] <= 0 or d["gains"] == 0:
            reasons.append(f"{tag}: direction disappeared or negative "
                           f"(delta={d['delta']}, wins={d['gains']}, losses={d['losses']})")
    return reasons


def evaluate_split(baseline, cells) -> dict:
    """Pre-registered gate for one split (10 tasks per skill)."""
    if set(baseline.keys()) != set(SKILLS):
        raise ValueError(f"baseline skills {sorted(baseline)} != {list(SKILLS)}")
    keys = [(c["prior"], c["target"]) for c in cells]
    if sorted(keys) != sorted(DIRECTIONS):
        raise ValueError(f"cells must be exactly the two cross directions; got {keys}")
    for c in cells:
        if abs(float(c.get("alpha", ALPHA)) - ALPHA) > 1e-12:
            raise ValueError("only fixed alpha 0.65 is allowed")
    by = {(c["prior"], c["target"]): c for c in cells}
    dirs = [evaluate_direction(p, t, baseline, by[(p, t)]) for p, t in DIRECTIONS]
    passed = all(d["passes_direction"] for d in dirs)
    reasons = kill_shot_reasons(dirs)
    return {
        "alpha": ALPHA,
        "alphas": [ALPHA],
        "tasks_per_skill": N_TASKS,
        "baseline_totals": {s: int(baseline[s]["greedy_total"]) for s in SKILLS},
        "directions": dirs,
        "split_gate_passed": bool(passed),
        "kill_shot_triggered": bool(reasons),
        "kill_shot_reasons": reasons,
        "verdict": "SPLIT_GATE_PASS" if passed else "SPLIT_GATE_FAIL_KILL_SHOT",
    }


def _verdict_dev(ev) -> str:
    return ("DEV_GATE_PASS__AWAITING_SEALED_REPLICATION" if ev["split_gate_passed"]
            else "DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED")


def _verdict_sealed(ev, dev_passed) -> str:
    if dev_passed and ev["split_gate_passed"]:
        return "SEALED_GATE_PASS__FRESH_CYCLE_CONFIRMED__HARNESS_CLEAN_ONLY"
    if ev["split_gate_passed"] and not dev_passed:
        return "SEALED_GATE_PASS_WITHOUT_DEV_PASS__INVALID_SEQUENCE"
    return "SEALED_GATE_FAIL__CYCLE_CLAIM_CLOSED"


# ---------------------------------------------------------------------------
# Synthetic dry-run (no torch, no model, no inference).
# ---------------------------------------------------------------------------


def _synth_baseline():
    base = [True, True, True, True, True, True, False, False, False, False]
    return {s: {"greedy": list(base), "greedy_total": int(sum(base))} for s in SKILLS}


def _synth_cell(prior, target, base, gains, losses):
    arr = list(base[target]["greedy"])
    absent = [i for i, v in enumerate(arr) if not v][:gains]
    present = [i for i, v in enumerate(arr) if v][-losses:] if losses else []
    for i in absent:
        arr[i] = True
    for i in present:
        arr[i] = False
    return {"prior": prior, "target": target, "alpha": ALPHA, "greedy": arr,
            "greedy_total": int(sum(arr))}


def _synth_split(gains_losses_by_direction, base=None):
    if base is None:
        base = _synth_baseline()
    cells = []
    for (p, t), (ga, lo) in zip(DIRECTIONS, gains_losses_by_direction):
        cells.append(_synth_cell(p, t, base, ga, lo))
    return base, cells, evaluate_split(base, cells)


def _dry_run_checks(doc, struct) -> dict:
    c = {}
    c["alpha_count_one"] = len(ALPHAS) == 1 and ALPHAS[0] == 0.65
    c["two_skills_only"] = list(SKILLS) == ["queue_stack_c99", "vec_c99"]
    c["two_cross_directions"] = len(DIRECTIONS) == 2 and all(p != t for p, t in DIRECTIONS)
    c["forty_tasks_total"] = len(doc["tasks"]) == 40
    c["ten_per_skill_per_split"] = all(v == 10 for v in struct["per_split_skill"].values())
    c["per_split_evals_40"] = 2 * N_TASKS + 2 * N_TASKS == 40
    c["both_splits_evals_80"] = 2 * 40 == 80
    c["no_oracle_clean_scoring"] = (
        _somafuzz_oracle_coverage()["oracle_clean_scoring_available"] is False)
    c["unique_symbols"] = struct["unique_symbols"]
    c["distinct_from_old_panels"] = (struct["distinct_new_symbols"]
                                     and struct["distinct_new_prompts"]
                                     and struct["distinct_new_harnesses"])
    c["every_task_has_oracle_cases"] = struct["every_task_has_oracle_cases"]

    # Both directions positive with zero losses on dev -> dev gate passes.
    _, _, dev_pass = _synth_split([(2, 0), (1, 0)])
    c["dev_pass_both_positive_zero_loss"] = dev_pass["split_gate_passed"] is True

    # One direction disappears (delta 0) -> dev gate fails.
    _, _, dev_disappear = _synth_split([(0, 0), (1, 0)])
    c["dev_fail_when_direction_disappears"] = dev_disappear["split_gate_passed"] is False
    c["disappear_triggers_kill_shot"] = dev_disappear["kill_shot_triggered"] is True

    # A direction is negative -> dev gate fails.
    _, _, dev_neg = _synth_split([(0, 2), (1, 0)])
    c["dev_fail_when_direction_negative"] = (
        dev_neg["split_gate_passed"] is False and dev_neg["kill_shot_triggered"] is True)

    # wins > losses but a task-level loss exists -> still fails (zero-loss rule).
    _, _, dev_loss = _synth_split([(2, 1), (1, 0)])
    c["loss_with_more_wins_still_fails"] = (
        dev_loss["split_gate_passed"] is False and dev_loss["kill_shot_triggered"] is True
        and dev_loss["directions"][0]["gains"] == 2 and dev_loss["directions"][0]["losses"] == 1)

    # Delta arithmetic / gain-loss indices.
    d0 = dev_pass["directions"][0]
    c["delta_equals_gains_minus_losses"] = d0["delta"] == d0["gains"] - d0["losses"]
    c["gain_indices_count_matches"] = len(d0["gain_task_indices"]) == d0["gains"]

    # Sealed pass after dev pass -> confirmed; sealed regression -> closed.
    _, _, sealed_pass = _synth_split([(1, 0), (2, 0)])
    _, _, sealed_loss = _synth_split([(1, 1), (2, 0)])
    c["sealed_pass_after_dev_pass_confirms"] = (
        dev_pass["split_gate_passed"] and sealed_pass["split_gate_passed"])
    c["sealed_any_loss_closes_claim"] = (
        sealed_loss["split_gate_passed"] is False
        and sealed_loss["kill_shot_triggered"] is True)
    c["verdict_sealed_pass_string"] = (
        _verdict_sealed(sealed_pass, True)
        == "SEALED_GATE_PASS__FRESH_CYCLE_CONFIRMED__HARNESS_CLEAN_ONLY")
    c["verdict_sealed_fail_string"] = (
        _verdict_sealed(sealed_loss, True) == "SEALED_GATE_FAIL__CYCLE_CLAIM_CLOSED")
    c["verdict_dev_fail_string"] = (
        _verdict_dev(dev_loss) == "DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED")
    c["cycle_claimed_only_after_sealed_pass"] = (
        _verdict_sealed(sealed_pass, True).startswith("SEALED_GATE_PASS")
        and not _verdict_dev(dev_pass).startswith("SEALED"))
    c["sealed_without_dev_invalid"] = (
        _verdict_sealed(sealed_pass, False)
        == "SEALED_GATE_PASS_WITHOUT_DEV_PASS__INVALID_SEQUENCE")
    return c


def run_dry_run(args, out_path) -> int:
    doc = load_fresh_tasks(verify_commitment=True)
    struct = _structure_checks(doc, _old_panel_constants())
    checks = _dry_run_checks(doc, struct)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SystemExit(f"[CL02F][dry-run] SELF-TEST FAILED: {failed}")
    print(f"[CL02F][dry-run] SELF-TEST PASS ({len(checks)} checks)", flush=True)
    print(f"[CL02F][dry-run] split={args.split} alpha={ALPHA} skills={list(SKILLS)} "
          f"directions={list(DIRECTIONS)} tasks/skill/split={N_TASKS}", flush=True)
    print(f"[CL02F][dry-run] per-split evals=40 (20 baseline + 20 directional); both splits=80",
          flush=True)
    print("[CL02F][dry-run] NO torch, NO GPU, NO model, NO inference (synthetic booleans only)",
          flush=True)
    out = {
        "experiment": EXPERIMENT,
        "schema": SCHEMA,
        "dry_run": True,
        "warning": "SYNTHETIC SELF-TEST DATA — NOT AN EXPERIMENT RESULT",
        "created_utc": _now_utc(),
        "split": args.split,
        "alpha": ALPHA,
        "tasks": {"file": str(TASKS_FILE), "sha256": _sha256_file(TASKS_FILE),
                  "n_tasks": 40},
        "structure": struct,
        "selftest": {"checks": checks, "n_checks_passed": len(checks)},
    }
    _write_json(out_path, out)
    print(f"[CL02F][dry-run] WROTE {out_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# GPU run (same host/eval path as CL-02; fixed alpha; 2 skills only).
# ---------------------------------------------------------------------------


def _load_prompts_for_split(doc, split):
    """Return {skill: (sys_prompt, [(prompt, harness), ...])} for one split."""
    old = _old_panel_constants()
    sysp = {"queue_stack_c99": old["QS_SYS"], "vec_c99": old["VEC_SYS"]}
    out = {}
    for skill in SKILLS:
        items = [(t["prompt"], t["harness"]) for t in doc["tasks"]
                 if t["split"] == split and t["skill"] == skill]
        out[skill] = (sysp[skill], items)
    return out


def _check_dev_result_for_sealed(path: Path, expected_cascade_sha: str | None) -> dict:
    """Verify the dev result passed the pre-registered gate; return proof."""
    if not path.is_file():
        raise SystemExit(f"[CL02F] --dev-result not found: {path}")
    sha = _sha256_file(path)
    d = json.loads(path.read_text())
    if d.get("dry_run") is not False:
        raise SystemExit("[CL02F] sealed refuses: --dev-result is a dry-run file")
    if d.get("split") != "dev":
        raise SystemExit("[CL02F] sealed refuses: --dev-result is not a dev result")
    if d.get("split") != "dev" or d.get("summary", {}).get("split_gate_passed") is not True:
        raise SystemExit("[CL02F] sealed refuses: dev gate did NOT pass (kill-shot closes claim)")
    if d.get("tasks_sha256") != EXPECTED_TASKS_SHA256:
        raise SystemExit("[CL02F] sealed refuses: dev result used a different task file")
    if d.get("alpha") != ALPHA:
        raise SystemExit("[CL02F] sealed refuses: dev result alpha != 0.65")
    v = d.get("verifiers", {})
    if (v.get("current_c99_engine_sha256") != C99_ENGINE_SHA256):
        raise SystemExit("[CL02F] sealed refuses: dev result verifier mismatch")
    if d.get("cascade", {}).get("sha256") != expected_cascade_sha:
        raise SystemExit("[CL02F] sealed refuses: dev result cascade mismatch")
    # Recompute the gate from raw booleans so the flag cannot be spoofed.
    rec = evaluate_split(d["baseline"], d["cells"])
    if rec["split_gate_passed"] is not True:
        raise SystemExit("[CL02F] sealed refuses: recomputed dev gate did not pass")
    return {
        "path": str(path),
        "sha256": sha,
        "split": "dev",
        "split_gate_passed": True,
        "directions": [
            {"prior": x["prior"], "target": x["target"], "gains": x["gains"],
             "losses": x["losses"], "delta": x["delta"]}
            for x in rec["directions"]],
    }


def run_gpu(args, out_path: Path) -> int:
    t0 = time.time()
    split = args.split
    doc = load_fresh_tasks(verify_commitment=True)
    out_path = Path(out_path)
    cascade_state = _cascade_state(args.cascade)

    if split == "sealed":
        if not args.dev_result:
            raise SystemExit(
                "[CL02F] --split sealed requires --dev-result PATH (dev gate proof)")
        dev_proof = _check_dev_result_for_sealed(Path(args.dev_result),
                                                  cascade_state["sha256"])
        if out_path.exists():
            raise SystemExit(
                f"[CL02F] sealed is ONE-TIME: output already exists: {out_path}")
        lock = out_path.with_name(out_path.name + ".sealed_once_lock")
        if lock.exists():
            raise SystemExit(f"[CL02F] sealed is ONE-TIME: lock already exists: {lock}")
        lock.write_text(json.dumps({
            "created_utc": _now_utc(), "split": "sealed", "out": str(out_path),
            "dev_result": dev_proof, "tasks_sha256": EXPECTED_TASKS_SHA256}, indent=2))
    else:
        dev_proof = None
        if out_path.exists():
            raise SystemExit(
                f"[CL02F] dev output already exists: {out_path} (refusing to overwrite)")

    pf = preflight_state(do_compile_checks=False)
    if not pf["required_checks_all_pass"]:
        bad = [k for k, v in pf["checks"].items() if not v]
        raise SystemExit(f"[CL02F] static preflight checks failed: {bad}")

    print("=" * 94, flush=True)
    print(f"[CL02F] fresh-panel fixed-dose confirmation — split={split} alpha={ALPHA}", flush=True)
    print(f"[CL02F] host={HOST_1P5B} skills={list(SKILLS)} directions={list(DIRECTIONS)}",
          flush=True)
    print(f"[CL02F] out={out_path}", flush=True)
    print("=" * 94, flush=True)

    # Cascade (pinned v4.7, same resolution order as CL-02).
    if not cascade_state["present"]:
        raise SystemExit(f"[CL02F] cascade not found: {cascade_state['path']}")
    if not (cascade_state["pinned_v47_match"] and cascade_state["active_members_match_pinned"]):
        print("[CL02F] WARNING: cascade is NOT the pinned v4.7 state; sensitivity only.",
              flush=True)
    cascade_path = Path(cascade_state["path"])
    print(f"[CL02F] cascade={cascade_path} sha256={cascade_state['sha256']} "
          f"pinned_v47={cascade_state['pinned_v47_match']}", flush=True)

    if not (pf["torch_installed_in_this_python"] and pf["transformers_installed_in_this_python"]):
        raise SystemExit("[CL02F] GPU run requires torch+transformers in this python; "
                         "use --preflight / --dry-run on CPU.")
    import torch  # noqa: E402
    import transformers  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
    from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
        O1MaskWrapper, quantize_spine_asym_4bit_inplace)
    from experiment_mb079_r002_svd_guarded_10node_hive import (  # noqa: E402
        apply_svd_guarded_hive)
    import soma_v2_engine  # noqa: E402  (current hardened engine)
    from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402

    if not torch.cuda.is_available():
        raise SystemExit("[CL02F] CUDA is not available; use --dry-run/--preflight on CPU.")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[CL02F] GPU={gpu_name} dtype={dtype} torch={torch.__version__} "
          f"transformers={transformers.__version__} cuda={torch.version.cuda}", flush=True)
    if not (shutil.which("gcc") or shutil.which("cc")):
        raise SystemExit("[CL02F] no gcc/cc on PATH; verify_c99_fenced needs a C compiler")
    engine_sha = _sha256_file(C99_ENGINE)
    if engine_sha != C99_ENGINE_SHA256:
        raise SystemExit(f"[CL02F] current engine sha drift: {engine_sha}")
    verify_fn = getattr(soma_v2_engine, "verify_c99_fenced")
    print(f"[CL02F] verifier=verify_c99_fenced current hardened sha256={engine_sha} "
          f"(used for BOTH skills; changed vs CL-02)", flush=True)

    cl02 = _cl02()
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for pp in host.parameters():
        pp.requires_grad_(False)
    n_params = sum(pp.numel() for pp in host.parameters())
    n_q4 = quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_layers = sorted({0, 4, 8, 12, 16, 20, 24, n_layers - 1})
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(
            host.model.layers[i], sink=4, win=128, enabled=(i not in full_layers))
    o1_layers = [i for i in range(n_layers) if i not in full_layers]
    host_commit = getattr(getattr(host, "config", None), "_commit_hash", None)
    tok_commit = getattr(tok, "init_kwargs", {}).get("_commit_hash")
    print(f"[CL02F] host ready: {n_params/1e9:.3f}B params, Q4_1 group=64 on {n_q4} "
          f"matrices, O1-KV on {len(o1_layers)}/{n_layers} layers ({time.time()-t0:.1f}s)",
          flush=True)

    tasks = _load_prompts_for_split(doc, split)
    for s in SKILLS:
        if len(tasks[s][1]) != N_TASKS:
            raise RuntimeError(f"{s}: expected {N_TASKS} tasks, got {len(tasks[s][1])}")
    print("[CL02F] panel lengths: " +
          " ".join(f"{s}={len(tasks[s][1])}" for s in SKILLS), flush=True)

    with tempfile.TemporaryDirectory(prefix="cl02f_carts_") as td:
        carts = {s: cl02._load_cart_from_cascade(s, device, cascade_path, td)
                 for s in SKILLS}
    keys = sorted(carts[SKILLS[0]].keys())
    mismatch = {s: len(set(carts[s].keys()) ^ set(keys)) for s in SKILLS}
    print(f"[CL02F] cart keys={len(keys)} key_mismatches={mismatch}", flush=True)
    if any(mismatch.values()):
        raise RuntimeError("cartridge key mismatch across the two skills")

    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in keys
    }
    row_norms = compute_row_norms(base_weights)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    baseline = {}
    for target in SKILLS:
        sys_p, items = tasks[target]
        bt0 = time.time()
        g = cl02._eval_greedy_panel(torch, host, tok, device, sys_p, items,
                                     MAX_NEW_TOKENS, verify_fn)
        baseline[target] = {
            "greedy": [bool(x) for x in g],
            "greedy_total": int(sum(g)),
            "elapsed_s": round(time.time() - bt0, 2),
        }
        print(f"[CL02F] baseline target={target} greedy={int(sum(g))}/{N_TASKS} "
              f"({time.time()-t0:.1f}s)", flush=True)

    records = []
    for cidx, (prior, target) in enumerate(DIRECTIONS, 1):
        reset0 = time.time()
        cl02.reset_weights(host, base_weights)
        apply_svd_guarded_hive(host, base_weights, [carts[prior]], orthogonal=True)
        orth = {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            - base_weights[k]
            for k in keys
        }
        apply_dora_weights(host, base_weights, row_norms, orth, alpha=ALPHA)
        torch.manual_seed(SEED)
        sys_p, items = tasks[target]
        ct0 = time.time()
        g = cl02._eval_greedy_panel(torch, host, tok, device, sys_p, items,
                                     MAX_NEW_TOKENS, verify_fn)
        tot = int(sum(g))
        btot = baseline[target]["greedy_total"]
        bg = baseline[target]["greedy"]
        gains = [i for i in range(N_TASKS) if g[i] and not bg[i]]
        losses = [i for i in range(N_TASKS) if bg[i] and not g[i]]
        rec = {
            "prior": prior, "target": target, "alpha": ALPHA, "seed": SEED,
            "greedy": [bool(x) for x in g], "greedy_total": tot,
            "baseline_total": btot, "delta": int(tot - btot),
            "gains": gains, "losses": losses,
            "mount_elapsed_s": round(ct0 - reset0, 2),
            "elapsed_s": round(time.time() - ct0, 2),
        }
        records.append(rec)
        print(f"[CL02F] cell {cidx}/{len(DIRECTIONS)} prior={prior} alpha={ALPHA:.2f} "
              f"target={target} greedy={tot}/{N_TASKS} baseline={btot}/{N_TASKS} "
              f"delta={int(tot-btot):+d} gains={gains} losses={losses} "
              f"({time.time()-t0:.1f}s)", flush=True)
    cl02.reset_weights(host, base_weights)

    summary = evaluate_split(baseline, records)
    summary["split"] = split
    summary["verdict"] = (_verdict_dev(summary) if split == "dev"
                          else _verdict_sealed(summary, True))
    summary["harness_clean"] = True
    summary["oracle_clean"] = None
    summary["claim_scope"] = "harness_clean_only_no_somafuzz_oracle_coverage"
    summary["cycle_claimed"] = bool(split == "sealed" and summary["split_gate_passed"])
    summary["fresh_cycle_confirmed_harness_clean"] = bool(
        split == "sealed" and summary["split_gate_passed"])
    summary["dev_gate_passed"] = (True if split == "sealed"
                                  else bool(summary["split_gate_passed"]))

    print("=" * 94, flush=True)
    for d in summary["directions"]:
        print(f"[CL02F] direction {d['prior']} -> {d['target']}: gains={d['gains']} "
              f"losses={d['losses']} delta={d['delta']:+d} "
              f"passes={d['passes_direction']}", flush=True)
    print(f"[CL02F] split_gate_passed={summary['split_gate_passed']} "
          f"verdict={summary['verdict']} cycle_claimed={summary['cycle_claimed']}", flush=True)
    print("=" * 94, flush=True)

    out = {
        "experiment": EXPERIMENT,
        "schema": SCHEMA,
        "dry_run": False,
        "status": "completed",
        "created_utc": _now_utc(),
        "split": split,
        "alpha": ALPHA,
        "design_doc": "docs/soma-journal/CL_02_FRESH_CONFIRM_DESIGN_2026-12-21.md",
        "host": HOST_1P5B,
        "host_revision": {"model_commit_hash": host_commit,
                          "tokenizer_commit_hash": tok_commit,
                          "note": "from_pretrained without a pinned revision (same as CL-02)"},
        "seed": SEED,
        "task_seeds": doc.get("seeds"),
        "tasks_sha256": EXPECTED_TASKS_SHA256,
        "tasks_file": str(TASKS_FILE),
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "split_sha256": EXPECTED_SPLIT_SHA256[split],
        "panel": {"split": split, "tasks_per_skill": N_TASKS,
                  "n_tasks": 2 * N_TASKS,
                  "task_ids": [t["task_id"] for t in doc["tasks"]
                               if t["split"] == split],
                  "symbols": {s: [t["symbol"] for t in doc["tasks"]
                                  if t["split"] == split and t["skill"] == s]
                              for s in SKILLS}},
        "device": {
            "name": gpu_name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "dtype": str(dtype), "torch": torch.__version__,
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
        },
        "protocol": {
            "active_skills": list(SKILLS),
            "alphas": list(ALPHAS),
            "alpha_mode": "fixed 0.65 only (no sweep)",
            "directions": [list(d) for d in DIRECTIONS],
            "self_cells": "not run (only the two cross directions are pre-registered)",
            "tasks_per_cell": N_TASKS,
            "n_baseline_cells_per_split": 2,
            "n_baseline_task_evals_per_split": 2 * N_TASKS,
            "n_directional_cells_per_split": 2,
            "n_directional_task_evals_per_split": 2 * N_TASKS,
            "total_task_evals_per_split": 40,
            "total_task_evals_both_splits": 80,
            "decoding": "greedy only (do_sample=False), max_new_tokens=220, no Bo4",
            "dose_definition": (
                "alpha=0.65 applied via apply_dora_weights after "
                "apply_svd_guarded_hive(host, base_weights, [prior_cart], orthogonal=True) "
                "from the bare host weight state; orth = mounted - base"),
            "gate_rule": (
                "direction passes iff wins > losses AND losses == 0 (zero task-level losses); "
                "dev gate = both directions pass; confirm = both directions also pass on sealed"),
            "kill_shot": (
                "either direction disappears/negative on dev closes the claim and sealed is not "
                "run; any task-level loss (or disappearance) on sealed closes the claim"),
            "seed_scope": (
                "torch.manual_seed(20261218)/cuda.manual_seed_all at start and before each "
                "direction; greedy decoding consumes no RNG"),
            "verifier_mode": "current_hardened_verify_c99_fenced",
            "verifier_routing": {s: "verify_c99_fenced" for s in SKILLS},
            "verifier_change_vs_cl02": (
                "CL-02: queue_stack -> W300 pre-T1-03 snapshot, vec -> run_vec_c_test (gcc). "
                "CL-02-fresh: BOTH -> current hardened verify_c99_fenced (d89ac6e6…). "
                "Documented verifier-era sensitivity difference."),
            "task_system_prompts": {s: tasks[s][0] for s in SKILLS},
            "oracle_clean_scoring": "UNAVAILABLE (no SomaFuzz oracle coverage for fresh tasks)",
            "scoring_mode": "harness_clean_only",
        },
        "verifiers": {
            "current_c99_engine_sha256": engine_sha,
            "current_c99_engine_expected_sha256": C99_ENGINE_SHA256,
            "function": "verify_c99_fenced",
            "used_for": list(SKILLS),
            "old_c99_snapshot_sha256": _sha256_file(OLD_C99_SNAPSHOT),
            "old_vec_verifier_sha256": _sha256_file(VEC_OLD_VERIFIER),
            "old_verifiers_used_for_scoring": False,
            "note": "current hardened verify_c99_fenced for both skills; old W300 routing unused",
        },
        "cascade": cascade_state,
        "host_state": {
            "description": ("bare Qwen2.5-Coder-1.5B-Instruct + Q4_1(g64) + O1MaskWrapper "
                            "(sink=4, win=128; full layers excluded); NO cartridge until a "
                            "prior is mounted"),
            "quantization": {"function": "quantize_spine_asym_4bit_inplace",
                             "group_size": 64, "matrices_quantized": n_q4},
            "o1_kv": {"class": "O1MaskWrapper", "sink": 4, "win": 128,
                      "enabled_layers": o1_layers, "full_layers": full_layers,
                      "n_layers": n_layers},
            "n_params": int(n_params),
            "cartridge_keys_count": len(keys),
            "base_state": "bare host (no cartridge)",
        },
        "preflight": pf,
        "baseline": baseline,
        "cells": records,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 2),
        "notes": [
            "Fresh panels only: 2 splits x 2 skills x 10 tasks = 40 new tasks; no *_UNSEEN_10 "
            "prompt, symbol or harness was reused.",
            "One fixed dose alpha=0.65, two cross directions, bare-host baseline per target. "
            "No other alpha or skill was run.",
            "Verifier is the current hardened verify_c99_fenced for BOTH skills; this differs "
            "from CL-02's W300-era mixed verifier routing (documented sensitivity).",
            "SomaFuzz oracle coverage does not cover the fresh tasks: oracle_clean is null; the "
            "claim is harness-clean only. Do not pool with CL-02.",
            "Greedy only, one deterministic seed 20261218; no Bo4, no repeat seeds.",
        ],
    }
    out["cascade"].pop("pinned_sha256", None)
    if split == "sealed":
        out["dev_result_proof"] = dev_proof
        out["sealed_one_time"] = {"lock": str(out_path.with_name(out_path.name +
                                                                 ".sealed_once_lock"))}
    _write_json(out_path, out)
    print(f"[CL02F] WROTE {out_path} ({time.time()-t0:.1f}s total)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_out(split: str, mode: str) -> str:
    if mode == "preflight":
        return DEFAULT_PREFLIGHT_OUT
    if mode == "dry-run":
        return DEFAULT_DRY_RUN_OUT.format(split=split)
    return DEFAULT_DEV_OUT if split == "dev" else DEFAULT_SEALED_OUT


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preflight", action="store_true",
                   help="CPU preflight: commitments, distinctness, refs vs hardened verifier")
    g.add_argument("--dry-run", action="store_true",
                   help="CPU synthetic self-test of gate arithmetic; no torch/GPU/model")
    g.add_argument("--yes-run-gpu", action="store_true",
                   help="ACTUALLY run the fresh-panel fixed-dose GPU confirmation (opt-in)")
    ap.add_argument("--split", choices=list(SPLITS), default="dev",
                    help="fresh panel split: dev (default) or sealed (one-time replication)")
    ap.add_argument("--out", default=None, help="output JSON path")
    ap.add_argument("--cascade", default=None,
                    help="cascade override (default: pinned v4.7 repo copy, then /tmp copy)")
    ap.add_argument("--dev-result", default=None,
                    help="sealed split only: dev result JSON that proves the dev gate passed")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.preflight:
        return run_preflight(args)
    if args.dry_run:
        out = Path(args.out) if args.out else Path(_default_out(args.split, "dry-run"))
        return run_dry_run(args, out)
    if not args.yes_run_gpu:
        print(__doc__)
        print("[CL02F] Nothing run. Actual GPU interface requires --yes-run-gpu "
              "(no --run alias); CPU checks are --preflight / --dry-run.",
              file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(_default_out(args.split, "gpu"))
    return run_gpu(args, out)


if __name__ == "__main__":
    sys.exit(main())

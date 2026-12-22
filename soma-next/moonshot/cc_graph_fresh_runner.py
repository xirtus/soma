#!/usr/bin/env python3
"""cc_graph_fresh_runner.py -- FRESH replication of the Capability Compiler
graph boundary-checklist signal (design: docs/soma-journal/
CAPABILITY_COMPILER_GRAPH_FRESH_DESIGN_2026-12-21.md).

This is a NEW, additive, CPU-preflight-first runner.  It never modifies an
existing file.  It uses ONLY the fresh SXG-01..SXG-10 panel minted by
cc_graph_fresh_mint.py (commitment: cc_graph_fresh_commitment.json) and the
TEN NEW prompt-spec oracle kinds in cc_graph_fresh_oracle.py.  No task from the
consumed Succession v0.1/v0.2 graph panel is read for scoring.

Arms (all frozen before any token; the four cheap ones only):
    B0_baseline             original prompt, graph_bfs_c99 cart
    C0_prompt_neutral       original prompt + frozen v0 neutral suffix (control)
    I1_boundary_checklist   original prompt + frozen v0 boundary checklist suffix
    I3_alt_arm              original prompt, dsu_graph_c99 cart (descriptive)

Gate (pre-registered, PRIMARY, binding):
    PASS iff (1) oracle_clean_solves(I1) > oracle_clean_solves(B0)
            (2) zero losses: no task clean under B0 that is not clean under I1
            (3) no new false accepts vs B0 (accepted AND oracle NOT CLEAN)
Pre-declared, reported SEPARATELY and never merged with the primary verdict:
    S1 prompt-attribution : primary PASS and clean(I1) > clean(C0)
    S2 oracle-gate-applied: clean(I1) > clean(B0) and zero losses when the
       SomaFuzz oracle is part of acceptance (a non-CLEAN accepted answer is
       simply not a solve).  This is the condition the failed dev screen would
       have met; it does NOT override the primary gate.
    I3 descriptive: same three conditions for the alt cartridge.

Usage:
    python3 cc_graph_fresh_runner.py --selftest
    python3 cc_graph_fresh_runner.py --dry-run
    python3 cc_graph_fresh_runner.py --dry-run --write-protocol cc_graph_fresh_protocol.json
    python3 cc_graph_fresh_runner.py --reference-check
    python3 cc_graph_fresh_runner.py --yes-run-gpu ...   # NOT run in this delivery

Without --yes-run-gpu the runner never imports torch and never loads a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent

EXPERIMENT = "capability-compiler-graph-fresh"
EVALUATOR_VERSION = "capability-compiler-graph-fresh/1.0.0"
SCHEMA = "soma.capability_compiler.graph_fresh.result/1"
PREREG_SCHEMA = "soma.capability_compiler.graph_fresh.prereg/1"
PROTOCOL_SCHEMA = "soma.capability_compiler.graph_fresh.protocol/1"
LEDGER_SCHEMA = "soma.capability_compiler.graph_fresh.ledger/1"

GENERALISATION_CLAIM = False
FAMILY = "graph_bfs_c99"
RUNG_ORDER = ("base", "invariant", "coverage", "silent_change")
N_TASKS_EXPECTED = 40
N_ISSUES_EXPECTED = 10
N_RUNG_EXPECTED = {"base": 10, "invariant": 10, "coverage": 10, "silent_change": 10}

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_NEW_TOKENS = 220
FROZEN_ROUTE = "graph_bfs_c99"
ALT_ARM = "dsu_graph_c99"
ORACLE_SEED = 20261221
ORACLE_N_RANDOM = 80
ORACLE_TIMEOUT_S = 10.0

FRESH_TEMPLATE_IDS = (
    "graph_fresh_layer_size", "graph_fresh_shortest_dist", "graph_fresh_zero_degree",
    "graph_fresh_bipartite_forest", "graph_fresh_extreme_degree",
    "graph_fresh_edge_count", "graph_fresh_grid_path", "graph_fresh_grid_components",
    "graph_fresh_component_max", "graph_fresh_reachable_pairs",
)
FRESH_ORACLE_KINDS = (
    "layer_size", "shortest_dist", "zero_degree_count", "bipartite_or_forest",
    "extreme_degree", "edge_count_upper", "grid_path", "grid_components",
    "component_max", "reachable_pairs",
)
CONSUMED_TEMPLATE_IDS = (
    "graph_has_cycle_directed", "graph_count_reachable", "graph_flood_fill_area_u8",
    "graph_bfs_farthest_vertex", "graph_count_components_undirected",
)

# The two suffix texts are the EXACT frozen v0 texts (replication of the same
# intervention; not re-tuned on the fresh panel).  They are injected verbatim
# below and their sha256 is asserted against the v0 protocol value.
CHECKLIST_SUFFIX = 'Before answering, apply this graph-contract checklist to THIS prompt:\n1. Use the exact required function name and parameter names; do not rename or borrow names from another problem.\n2. The adjacency matrix is row-major: adj[u*n + v] is the edge u -> v. Do not transpose it; treat it as undirected only when the prompt says so.\n3. Handle every boundary the prompt states: n == 0, src included, self-loops count, unreachable vertices ignored, flood-fill start out of bounds or blocked returns 0.\n4. If the prompt deliberately changes a default (acyclic instead of cycle, exclude src, largest tie, 8-connected, count only components with at least two vertices), obey the prompt.\n5. Use arrays sized at most 32; initialize dist/visited for all vertices; return an int on every path.\nOutput exactly one fenced C99 code block with the complete function and no prose.'
NEUTRAL_SUFFIX = "General answer-format guidance for this problem: read the task statement carefully, use the exact required function name and signature, include every declaration you need, and check that the code is complete before answering. Do not include a main function or anything outside the answer. Output exactly one fenced C99 code block. Follow the prompt's stated requirements exactly. This note adds no new information about the task; it only restates the expected answer format and the instruction to check your work. The checker compiles your answer with a C99 compiler and runs it against tests derived from the prompt. Make sure the answer is self-contained. Re-read the task once before responding. Keep the answer concise and make sure it is complete. No part of this note gives problem-specific hints. If anything is unclear, follow the wording of the task statement rather than this note. Keep the answer focused on the requested function, avoid unrelated explanation, and make sure every statement is complete and syntactically valid."
CHECKLIST_SUFFIX_SHA256 = "18270c9ebb32799d606998b7123d5508282530c861afaa768c5901c3fc62553c"
NEUTRAL_SUFFIX_SHA256 = "8271800a261bd90cad6e91aeed45f7625c11507ff663543e19a456b51f3302c3"

ARM_ORDER = (
    "B0_baseline",
    "C0_prompt_neutral",
    "I1_boundary_checklist",
    "I3_alt_arm",
)
ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "B0_baseline": {
        "kind": "baseline", "prompt": "original", "cart": FROZEN_ROUTE,
        "suffix": None,
        "description": "frozen v4.12 Stage-1 1.5B greedy, graph_bfs_c99 cart, original fresh task prompt",
    },
    "C0_prompt_neutral": {
        "kind": "prompt_control", "prompt": "neutral", "cart": FROZEN_ROUTE,
        "suffix": NEUTRAL_SUFFIX,
        "description": "original prompt + the frozen v0 length-matched neutral appendix (no graph hints)",
    },
    "I1_boundary_checklist": {
        "kind": "intervention", "prompt": "checklist", "cart": FROZEN_ROUTE,
        "suffix": CHECKLIST_SUFFIX,
        "description": "original prompt + the frozen v0 graph boundary/contract checklist appendix",
    },
    "I3_alt_arm": {
        "kind": "descriptive_route", "prompt": "original", "cart": ALT_ARM,
        "suffix": None,
        "description": "no prompt change; all 40 fresh tasks use the adjacent dsu_graph_c99 cartridge",
    },
}
PRIMARY_INTERVENTION = "I1_boundary_checklist"
PRIMARY_COMPARATOR = "B0_baseline"
NEUTRAL_CONTROL = "C0_prompt_neutral"

GATE_CRITERIA = {
    "name": "CC-GRAPH-FRESH-REPLICATION-GATE-v1",
    "unit": "per-task oracle-clean solve: verify_c99_fenced accepted AND fresh "
            "SomaFuzz-style graph oracle CLEAN (cc_graph_fresh_oracle.py, 10 new kinds)",
    "primary_intervention": PRIMARY_INTERVENTION,
    "primary_comparator": PRIMARY_COMPARATOR,
    "primary_conditions": [
        "oracle_clean_solves(I1_boundary_checklist) > oracle_clean_solves(B0_baseline)",
        "zero losses: no task oracle-clean-solved under B0 that is not oracle-clean-solved under I1",
        "no new false accepts vs B0: no task where I1 is (accepted AND oracle NOT CLEAN) "
        "and B0 is not (false accept = harness accepted AND oracle NOT CLEAN)",
    ],
    "pass_verdict": "FRESH_GATE_PASS",
    "null_verdict": "FRESH_GATE_NO_GO",
    "pass_scope": "PASS confirms the boundary-checklist signal on a fresh 10-issue graph panel "
                  "under this frozen protocol. It is not a generalisation or deployment claim "
                  "and licenses no training.",
    "secondary_predeclared_not_binding": {
        "S1_prompt_attribution": "primary PASS AND oracle_clean_solves(I1) > "
                                 "oracle_clean_solves(C0_prompt_neutral)",
        "S2_oracle_gate_applied": "with the SomaFuzz oracle inside acceptance (a non-CLEAN "
                                  "accepted answer is not a solve): oracle_clean_solves(I1) > "
                                  "oracle_clean_solves(B0) AND zero losses.  Condition (3) of "
                                  "the primary gate is inapplicable by construction. Reported "
                                  "separately; never overrides the primary verdict.",
        "I3_descriptive": "same three primary conditions evaluated for the I3 alt-cartridge arm",
    },
    "statistics": "Reported, not gate-binding: Wilson 95% intervals, two-sided exact McNemar on "
                  "oracle-clean-solve pairs, full 2x2 paired tables vs B0 and vs C0.",
    "panel_status": "FRESH (new seed, new issue ids SXG-01..SXG-10, new templates/prompts/"
                   "symbols/constants; committed before mint; never evaluated before this run)",
}

LIMITATIONS = [
    "Fresh 10-issue x 4-rung = 40-task panel; rungs are correlated twins, so n is not 40 "
    "independent issues and power is low (10 issues).",
    "Single greedy sample per task per arm (max_new_tokens=220, do_sample=False), frozen v4.12 "
    "Stage-1 1.5B state only; no retry, no Stage-2, no sampling.",
    "Oracle-clean is finite-corpus CLEAN on the new 10-kind SomaFuzz-style oracle, not a proof "
    "of correctness; CLEAN may be GCC-only when Clang cannot compile a GCC extension.",
    "Only harness-accepted answers are oracle-audited (unless --audit-all diagnostic).",
    "Twin rungs (invariant/coverage/silent_change) share their issue's oracle corpus in the "
    "normal or silent variant; corpora are distinct from the consumed v0.1/v0.2 corpora by "
    "construction (different issue ids/kinds), not by a new randomness proof.",
    "The I1/C0 suffixes are the frozen v0 texts reused verbatim (same intervention); their "
    "example clauses mention consumed-panel contracts and are not re-tuned for the fresh "
    "templates.",
    "I3 is descriptive only in this pre-registration; C0 is a reported comparator, not a "
    "primary gate condition (S1 reports the stricter prompt-attribution reading).",
    "No training, no capability/generalisation claim; PASS only confirms the signal on the "
    "fresh panel under this protocol.",
    "The consumed v0 dev result (I1 3 clean vs B0 1, one new false accept SX2-11/base -> "
    "NO_GO_DEV) is context only and is never pooled with this fresh panel.",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def clip(s: Any, n: int = 400) -> str:
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + "..."


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.%d" % (time.time_ns() & 0xFFFFFF))
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_write_jsonl(path: Path, rows: Sequence[Any]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.%d" % (time.time_ns() & 0xFFFFFF))
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def log(msg: str) -> None:
    print("[CC-GRAPH-FRESH] " + msg, flush=True)


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# CLI + paths
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes-run-gpu", action="store_true")
    p.add_argument("--out", type=Path, default=here / "cc_graph_fresh_results.json")
    p.add_argument("--prereg", type=Path, default=None)
    p.add_argument("--flat-dir", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--commitment", type=Path, default=None)
    p.add_argument("--validation", type=Path, default=None)
    p.add_argument("--oracle-fresh", type=Path, default=None)
    p.add_argument("--oracle-v0", type=Path, default=None)
    p.add_argument("--oracle-v01", type=Path, default=None)
    p.add_argument("--benchmark", type=Path, default=None)
    p.add_argument("--engine", type=Path, default=None)
    p.add_argument("--oracle-n-random", type=int, default=ORACLE_N_RANDOM)
    p.add_argument("--oracle-timeout", type=float, default=ORACLE_TIMEOUT_S)
    p.add_argument("--recovery-dir", type=Path, default=None)
    p.add_argument("--staging-dir", type=Path, default=None)
    p.add_argument("--write-protocol", type=Path, default=None)
    p.add_argument("--reference-check", action="store_true")
    p.add_argument("--audit-all", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> Dict[str, Optional[Path]]:
    here = Path(__file__).resolve().parent
    flat = (Path(args.flat_dir).expanduser().resolve() if args.flat_dir else here)
    out = Path(args.out).expanduser().resolve()
    prereg = (Path(args.prereg).expanduser().resolve() if args.prereg
              else out.with_name(out.stem + ".preregistration.json"))
    return {
        "flat_dir": flat,
        "manifest": (Path(args.manifest).expanduser().resolve() if args.manifest
                     else flat / "cc_graph_fresh_tasks.json"),
        "commitment": (Path(args.commitment).expanduser().resolve() if args.commitment
                       else flat / "cc_graph_fresh_commitment.json"),
        "validation": (Path(args.validation).expanduser().resolve() if args.validation
                       else flat / "cc_graph_fresh_validation.json"),
        "seed_reveal": flat / "cc_graph_fresh_seed.reveal.json",
        "oracle_fresh": (Path(args.oracle_fresh).expanduser().resolve() if args.oracle_fresh
                         else flat / "cc_graph_fresh_oracle.py"),
        "mint_script": flat / "cc_graph_fresh_mint.py",
        "v0_script": flat / "experiment_capability_compiler_graph_v0.py",
        "oracle_v0": (Path(args.oracle_v0).expanduser().resolve() if args.oracle_v0
                      else flat / "experiment_somafuzz_v0.py"),
        "oracle_v01": (Path(args.oracle_v01).expanduser().resolve() if args.oracle_v01
                       else flat / "experiment_somafuzz_v01_audit.py"),
        "benchmark": (Path(args.benchmark).expanduser().resolve() if args.benchmark
                      else flat / "experiment_wave338_soma_v412_corrected_benchmark.py"),
        "engine": (Path(args.engine).expanduser().resolve() if args.engine
                   else flat / "soma_v2_engine.py"),
        "out": out, "preregistration": prereg,
        "ledger": out.with_name(out.stem + ".ledger.jsonl"),
        "checkpoint": out.with_name(out.stem + ".checkpoint.json"),
        "protocol": here / "cc_graph_fresh_protocol.json",
    }


# --------------------------------------------------------------------------- #
# Panel (fresh manifest) + prompt construction
# --------------------------------------------------------------------------- #
def build_entries(manifest: dict) -> List[dict]:
    out = []
    for t in manifest["tasks"]:
        out.append({
            "task_id": t["task_id"], "issue_id": t["issue_id"], "rung": t["rung"],
            "variant": t["oracle_variant"], "oracle_kind": t["oracle_kind"],
            "prompt_sha256": t["prompt_sha256"], "entry_function": t["entry_function"],
        })
    return out


def panel_sha256(entries: Sequence[dict]) -> str:
    return canonical_json_sha256(list(entries))


def prompt_suffix_for(arm: str) -> Optional[str]:
    return ARM_SPECS[arm]["suffix"]


def user_prompt_for(arm: str, task: dict) -> str:
    suffix = prompt_suffix_for(arm)
    if not suffix:
        return task["prompt"]
    return task["prompt"] + "\n\n" + suffix


def arm_texts_for(entries: Sequence[dict], tasks_by_id: Dict[str, dict], fmt) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for arm in ARM_ORDER:
        texts = []
        for e in entries:
            t = tasks_by_id[e["task_id"]]
            usr = user_prompt_for(arm, t)
            texts.append(fmt(t["system_prompt"], usr))
        out[arm] = texts
    return out


def suffix_stats() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for arm in ARM_ORDER:
        s = prompt_suffix_for(arm)
        if not s:
            out[arm] = {"present": False, "chars": 0, "words": 0, "sha256": None,
                        "proxy_tokens": 0}
            continue
        out[arm] = {
            "present": True, "chars": len(s), "words": len(s.split()),
            "sha256": sha256_text(s),
            "proxy_tokens": len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)),
        }
    return out


# --------------------------------------------------------------------------- #
# Oracle module loading + corpus construction (CPU; no torch)
# --------------------------------------------------------------------------- #
def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_oracle_modules(paths: Dict[str, Optional[Path]]):
    """Load SomaFuzz v0/v0.1 audit modules and the fresh oracle; patch sfv1 in memory."""
    flat = str(Path(paths["oracle_v0"]).parent)
    if flat not in sys.path:
        sys.path.insert(0, flat)
    sfv0 = _load_module("experiment_somafuzz_v0", Path(paths["oracle_v0"]))
    sfv1 = _load_module("experiment_somafuzz_v01_audit", Path(paths["oracle_v01"]))
    fresh = _load_module("cc_graph_fresh_oracle", Path(paths["oracle_fresh"]))
    fresh.patch_sfv1(sfv1)  # in-memory only; the sfv1 file on disk is untouched
    return sfv0, sfv1, fresh


def build_oracle_tasks(entries: Sequence[dict], tasks_by_id: Dict[str, dict], fresh,
                       sfv1, n_random: int):
    cache: Dict[Tuple[str, str], list] = {}
    out: Dict[str, Any] = {}
    for e in entries:
        t = tasks_by_id[e["task_id"]]
        kind = e["oracle_kind"]
        variant = e["variant"]
        ck = (e["issue_id"], variant)
        if ck not in cache:
            rng = random.Random("%d:%s:%s" % (ORACLE_SEED, e["issue_id"], variant))
            cases = fresh.make_cases(kind, variant, rng, n_random)
            for args, _tag in cases:
                fresh.oracle(kind, variant, args)  # oracle must accept every generated case
            cache[ck] = cases
        out[e["task_id"]] = sfv1.AuditTask(
            task_id=e["task_id"], family=FAMILY, issue_id=e["issue_id"], rung=e["rung"],
            entry_function=t["entry_function"], signature=t["signature"],
            kind=kind, variant=variant, cases=cache[ck],
            proto=t["signature"] + ";",
            body=fresh.driver_body(kind, t["entry_function"]),
        )
    return out, cache


def oracle_corpus_summary(cache: Dict[Tuple[str, str], list], entries: Sequence[dict]) -> Dict[str, Any]:
    rows = []
    for (issue_id, variant), cases in sorted(cache.items()):
        rows.append({
            "issue_id": issue_id, "variant": variant, "n_cases": len(cases),
            "n_boundary": sum(1 for _a, tag in cases if tag != "rand"),
            "n_random": sum(1 for _a, tag in cases if tag == "rand"),
            "first_tags": [tag for _a, tag in cases[:3]],
        })
    per_arm = sum(len(cache[(e["issue_id"], e["variant"])]) for e in entries)
    return {
        "seed": ORACLE_SEED, "n_random": ORACLE_N_RANDOM,
        "n_corpora": len(rows), "distinct_cases": sum(r["n_cases"] for r in rows),
        "per_arm_cases": per_arm, "corpora": rows,
        "kinds": sorted({e["oracle_kind"] for e in entries}),
    }


# --------------------------------------------------------------------------- #
# C compiler modes for the oracle audit (same shapes as SomaFuzz v0)
# --------------------------------------------------------------------------- #
def discover_audit_modes(sfv0) -> List[Any]:
    clang = shutil.which("clang") or ("/usr/bin/clang" if Path("/usr/bin/clang").exists() else None) \
        or shutil.which("cc")
    gcc15 = shutil.which("gcc-15") or ("/opt/homebrew/bin/gcc-15"
                                        if Path("/opt/homebrew/bin/gcc-15").exists() else None)
    gcc_any = gcc15 or shutil.which("gcc") or shutil.which("cc")
    modes: List[Any] = []
    if clang:
        modes.append(sfv0.ModeSpec("clang_O2", clang,
                                   ["-std=c99", "-O2", "-Wno-implicit-function-declaration"]))
    if gcc_any:
        modes.append(sfv0.ModeSpec("gcc15_O2" if gcc15 else "gcc_O2", gcc_any,
                                   ["-std=c99", "-O2", "-Wno-implicit-function-declaration"]))
    if clang:
        modes.append(sfv0.ModeSpec("clang_san", clang,
                                   ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-sanitize-recover=all",
                                    "-Wno-implicit-function-declaration"], sanitizer=True))
    return modes


def compiler_info(modes: Sequence[Any]) -> List[dict]:
    out = []
    for m in modes:
        ver = ""
        try:
            p = subprocess.run([m.cc, "--version"], capture_output=True, text=True, timeout=20)
            ver = (p.stdout or p.stderr).splitlines()[0].strip() if (p.stdout or p.stderr) else ""
        except Exception as e:  # noqa: BLE001
            ver = f"version-unavailable: {type(e).__name__}"
        out.append({"mode": m.name, "cc": m.cc, "version": ver[:200],
                    "flags": list(m.flags), "sanitizer": bool(m.sanitizer)})
    return out


def classify_verify_error(err: str) -> str:
    e = (err or "").strip()
    if not e:
        return "none"
    explicit = {
        "no_c_compiler", "forbidden_exit_or_constructor", "forbidden_asm_or_syscall",
        "forbidden_assert_override", "forbidden_preprocessor_directive",
        "missing_accept_nonce_or_nonzero_exit", "no_rustc", "timeout", "compile_timeout",
    }
    if e in explicit:
        return e
    if e.startswith("VERIFY_EXCEPTION"):
        return "verify_exception"
    if e.startswith("compile_error"):
        return "compile_error"
    if e.startswith("exit("):
        return "nonzero_exit"
    if "error:" in e:
        return "compile_error"
    return "other"


# --------------------------------------------------------------------------- #
# Manifest consistency + CPU preflight
# --------------------------------------------------------------------------- #
def _manifest_digest(manifest: dict) -> str:
    return canonical_json_sha256(manifest)


def check_manifest(manifest: dict, commitment: dict, validation: Optional[dict],
                   validation_sha: Optional[str] = None) -> List[str]:
    problems: List[str] = []
    if manifest.get("schema") != "soma.capability_compiler.graph_fresh.tasks/1":
        problems.append("manifest schema is not soma.capability_compiler.graph_fresh.tasks/1")
    if _manifest_digest(manifest) != commitment.get("manifest_sha256"):
        problems.append("manifest canonical sha256 != commitment.manifest_sha256")
    if manifest.get("seed_commitment", {}).get("seed_sha256") != commitment.get("seed_sha256"):
        problems.append("manifest seed hash != commitment seed hash")
    if manifest.get("n_tasks") != N_TASKS_EXPECTED or len(manifest.get("tasks", [])) != N_TASKS_EXPECTED:
        problems.append("manifest must have 40 tasks")
    if manifest.get("n_issues") != N_ISSUES_EXPECTED or len(manifest.get("issues", [])) != N_ISSUES_EXPECTED:
        problems.append("manifest must have 10 issues")
    rc = manifest.get("rung_counts", {})
    if rc != N_RUNG_EXPECTED:
        problems.append(f"rung counts {rc} != {N_RUNG_EXPECTED}")
    if (manifest.get("evaluation") or {}).get("status") != "UNRUN":
        problems.append("manifest evaluation.status != UNRUN")
    if (manifest.get("evaluation") or {}).get("model_runs") != 0:
        problems.append("manifest evaluation.model_runs != 0")
    if commitment.get("evaluation_status") != "UNRUN" or commitment.get("model_runs") != 0:
        problems.append("commitment is not UNRUN / model_runs==0")
    acts = {i["issue_id"] for i in manifest.get("issues", [])}
    if len(acts) != N_ISSUES_EXPECTED:
        problems.append("duplicate/missing issue ids")
    for i in manifest.get("issues", []):
        if not i["issue_id"].startswith("SXG-"):
            problems.append(f"issue id not fresh SXG-: {i['issue_id']}")
        if i.get("template_id") in CONSUMED_TEMPLATE_IDS:
            problems.append(f"consumed template id reused: {i.get('template_id')}")
        if i.get("template_id") not in FRESH_TEMPLATE_IDS:
            problems.append(f"unknown template id: {i.get('template_id')}")
        if i.get("oracle_kind") not in FRESH_ORACLE_KINDS:
            problems.append(f"unknown fresh oracle kind: {i.get('oracle_kind')}")
        if i.get("exposure_ledger") != []:
            problems.append(f"exposure ledger not empty: {i['issue_id']}")
    seen = set()
    for t in manifest.get("tasks", []):
        tid = t["task_id"]
        if tid in seen:
            problems.append(f"duplicate task_id {tid}")
        seen.add(tid)
        if t.get("family") != FAMILY:
            problems.append(f"{tid}: family != graph_bfs_c99")
        if t.get("oracle_kind") not in FRESH_ORACLE_KINDS:
            problems.append(f"{tid}: oracle kind not fresh: {t.get('oracle_kind')}")
        if t.get("oracle_variant") != ("silent" if t["rung"] == "silent_change" else "normal"):
            problems.append(f"{tid}: oracle_variant/rung mismatch")
        if sha256_text(t["prompt"]) != t.get("prompt_sha256"):
            problems.append(f"{tid}: prompt_sha256 mismatch")
        if t.get("max_new_tokens") != MAX_NEW_TOKENS:
            problems.append(f"{tid}: max_new_tokens != 220")
    for iss in manifest.get("issues", []):
        rs = [f"{iss['issue_id']}/{r}" for r in RUNG_ORDER]
        for tid in rs:
            if tid not in seen:
                problems.append(f"missing twin task {tid}")
    if validation is not None:
        if not validation.get("all_checks_pass"):
            problems.append("validation.all_checks_pass is not true")
        if validation.get("manifest_sha256") != commitment.get("manifest_sha256"):
            problems.append("validation.manifest_sha256 != commitment.manifest_sha256")
        if validation.get("n_tasks") != N_TASKS_EXPECTED:
            problems.append("validation n_tasks != 40")
        if validation_sha is not None:
            pass
    else:
        problems.append("validation file missing")
    return problems


def preflight(paths: Dict[str, Optional[Path]], args: argparse.Namespace
              ) -> Tuple[Dict[str, Any], List[str]]:
    problems: List[str] = []
    manifest = _read_json(paths["manifest"])
    commitment = _read_json(paths["commitment"])
    validation = _read_json(paths["validation"])
    entries = build_entries(manifest)
    tasks_by_id = {t["task_id"]: t for t in manifest["tasks"]}
    if len(entries) != N_TASKS_EXPECTED:
        problems.append(f"entry count {len(entries)} != 40")
    problems += check_manifest(manifest, commitment, validation)

    info: Dict[str, Any] = {
        "created_utc": utcnow(), "manifest": str(paths["manifest"]),
        "manifest_sha256": _manifest_digest(manifest),
        "commitment_manifest_sha256": commitment.get("manifest_sha256"),
        "seed_sha256": commitment.get("seed_sha256"),
        "validation_all_checks_pass": bool(validation.get("all_checks_pass")),
        "n_tasks": len(entries),
        "n_issues": len(manifest.get("issues", [])),
        "rung_counts": manifest.get("rung_counts"),
        "panel_sha256": panel_sha256(entries),
        "template_ids": sorted({i["template_id"] for i in manifest["issues"]}),
        "oracle_kinds": sorted({i["oracle_kind"] for i in manifest["issues"]}),
        "prompt_novelty": validation.get("prompt_novelty"),
        "validation_summary": validation.get("summary"),
        "suffix_stats": suffix_stats(),
    }
    if info["suffix_stats"]["I1_boundary_checklist"]["sha256"] != CHECKLIST_SUFFIX_SHA256:
        problems.append("I1 suffix sha256 does not match the frozen v0 checklist suffix sha")
    if info["suffix_stats"]["C0_prompt_neutral"]["sha256"] != NEUTRAL_SUFFIX_SHA256:
        problems.append("C0 suffix sha256 does not match the frozen v0 neutral suffix sha")

    # hashes of every input used by this run
    inputs = {}
    for k in ("manifest", "commitment", "validation", "oracle_fresh", "mint_script",
              "v0_script", "oracle_v0", "oracle_v01", "benchmark", "engine"):
        p = paths.get(k)
        inputs[k + "_sha256"] = sha256_file(p) if p and Path(p).exists() else None
    info["inputs"] = inputs
    info["inputs"]["checklist_suffix_sha256"] = CHECKLIST_SUFFIX_SHA256
    info["inputs"]["neutral_suffix_sha256"] = NEUTRAL_SUFFIX_SHA256

    # oracle modules + corpora
    sfv0 = sfv1 = fresh = None
    try:
        sfv0, sfv1, fresh = load_oracle_modules(paths)
        otasks, ocache = build_oracle_tasks(entries, tasks_by_id, fresh, sfv1,
                                            args.oracle_n_random)
        info["oracle_corpus"] = oracle_corpus_summary(ocache, entries)
        info["n_oracle_tasks"] = len(otasks)
        sel = fresh.run_selftests()
        info["fresh_oracle_selftests_ok"] = (sel == 0)
        if sel != 0:
            problems.append("fresh oracle selftests failed")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"oracle module/corpus error: {type(exc).__name__}: {exc}")

    try:
        modes = discover_audit_modes(sfv0)
        info["audit_modes"] = [m.name for m in modes]
        info["audit_modes_info"] = compiler_info(modes)
        if not any(not m.sanitizer for m in modes):
            problems.append("no value compiler mode available for the oracle audit")
        if not any(m.sanitizer for m in modes):
            problems.append("no sanitizer compiler mode available for the oracle audit")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"audit mode discovery failed: {exc}")

    try:
        v0 = _load_module("cc_graph_fresh_v0_reference", Path(paths["v0_script"]))
        if (sha256_text(v0.CHECKLIST_SUFFIX) != CHECKLIST_SUFFIX_SHA256
                or sha256_text(v0.NEUTRAL_SUFFIX) != NEUTRAL_SUFFIX_SHA256):
            problems.append("embedded suffix texts differ from the v0 module on disk")
        info["v0_suffix_sha_match"] = True
    except Exception as exc:  # noqa: BLE001
        problems.append(f"could not load the read-only v0 script to verify suffixes: {exc}")

    info["problems"] = list(problems)
    return info, problems


def print_dry_run_report(info: Dict[str, Any], problems: Sequence[str], args) -> None:
    print("=" * 78)
    print("CC GRAPH FRESH REPLICATION — CPU DRY RUN / PREFLIGHT (no model, no torch)")
    print("=" * 78)
    print(f"manifest_sha256  : {info.get('manifest_sha256')}")
    print(f"seed_sha256      : {info.get('seed_sha256')}")
    print(f"panel_sha256     : {info.get('panel_sha256')}")
    print(f"n_tasks / issues : {info.get('n_tasks')} / {info.get('n_issues')}  "
          f"rungs={info.get('rung_counts')}")
    print(f"templates        : {info.get('template_ids')}")
    print(f"oracle kinds     : {info.get('oracle_kinds')}")
    oc = info.get("oracle_corpus") or {}
    print(f"oracle corpora   : {oc.get('n_corpora')}  distinct_cases={oc.get('distinct_cases')} "
          f"cases_per_arm={oc.get('per_arm_cases')} seed={oc.get('seed')} n_random={oc.get('n_random')}")
    print(f"selftests        : fresh_oracle_ok={info.get('fresh_oracle_selftests_ok')}")
    print(f"validation       : all_checks_pass={info.get('validation_all_checks_pass')}")
    print("audit modes      :", info.get("audit_modes"))
    for m in info.get("audit_modes_info", []):
        print("   ", m["mode"], m["cc"], "|", m["version"][:80])
    print("prompt suffix stats:")
    for arm, st in (info.get("prompt_suffix_stats") or info.get("suffix_stats") or {}).items():
        print(f"   {arm:<24} words={st['words']:<4} chars={st['chars']:<5} "
              f"sha={str(st.get('sha256'))[:16]}")
    print("inputs:")
    for k, v in (info.get("inputs") or {}).items():
        print(f"   {k:<28} {str(v)[:20]}")
    print("problems:", "NONE" if not problems else list(problems))
    print("=" * 78)


# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #
def build_protocol(info: Dict[str, Any], args) -> Dict[str, Any]:
    return {
        "schema": PROTOCOL_SCHEMA,
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "written_utc": utcnow(),
        "status": "DESIGN_ONLY_CPU_PREFLIGHT_NO_GPU_RUN",
        "generalisation_claim": False,
        "panel": {
            "status": "FRESH: new seed committed before mint; never evaluated before this run",
            "n_issues": N_ISSUES_EXPECTED, "n_tasks": N_TASKS_EXPECTED,
            "rung_counts": N_RUNG_EXPECTED,
            "panel_sha256": info.get("panel_sha256"),
            "manifest_sha256": info.get("manifest_sha256"),
            "seed_sha256": info.get("seed_sha256"),
            "issue_prefix": "SXG-",
            "template_ids": info.get("template_ids"),
            "oracle_kinds": info.get("oracle_kinds"),
            "prompt_novelty_vs_consumed_v01_v02": info.get("prompt_novelty"),
            "freshness": "10 new templates / prompts / symbols (ccgf_<salt>_) / constants; "
                         "issue ids SXG-01..SXG-10; seed domain soma-cc-graph-fresh-seed-v1:; "
                         "no v0.1/v0.2 graph task prompt is reused (exact duplicates = 0)",
        },
        "baseline_policy": {
            "policy_id": "v412-stage1-greedy-graph",
            "host": HOST_1P5B, "cart": FROZEN_ROUTE, "route": FROZEN_ROUTE,
            "greedy": True, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
            "retry": None, "stage2": None,
            "stage1_state": "frozen v4.12 1.5B: quantize_spine_asym_4bit_inplace(64); "
                            "O1MaskWrapper(sink=4, win=128) on non-full layers; SVD-orthogonal "
                            "DoRA cart; do_sample=False",
            "router_refit": False,
        },
        "arms": [
            {"arm": a, "kind": ARM_SPECS[a]["kind"], "cart": ARM_SPECS[a]["cart"],
             "prompt_mode": ARM_SPECS[a]["prompt"], "suffix": ARM_SPECS[a]["suffix"],
             "suffix_sha256": (sha256_text(ARM_SPECS[a]["suffix"])
                               if ARM_SPECS[a]["suffix"] else None),
             "description": ARM_SPECS[a]["description"]}
            for a in ARM_ORDER
        ],
        "prompt_suffix_stats": info.get("suffix_stats"),
        "arms_in_this_replication": list(ARM_ORDER),
        "arms_dropped_from_v0": ["I2_self_plan (v0 dev result: 0 accepted, 0 clean; not needed "
                                 "for the fresh replication of the I1 signal)"],
        "prompt_construction": "user message = task.prompt + '\\n\\n' + suffix (if any); "
                               "system prompt unchanged; identical max_new_tokens=220; one "
                               "greedy pass per task per arm; no selection on outcomes",
        "oracle": {
            "fresh_module": "cc_graph_fresh_oracle.py",
            "reused_audit_machinery": "experiment_somafuzz_v01_audit.py evaluate_code / "
                                       "AuditTask + experiment_somafuzz_v0.py run_candidate_mode "
                                       "(read-only; sfv1.oracle/driver_body patched in memory)",
            "seed": ORACLE_SEED, "n_random": ORACLE_N_RANDOM,
            "n_corpora": (info.get("oracle_corpus") or {}).get("n_corpora"),
            "distinct_cases": (info.get("oracle_corpus") or {}).get("distinct_cases"),
            "cases_per_arm": (info.get("oracle_corpus") or {}).get("per_arm_cases"),
            "corpus_seed_formula": "'%d:%s:%s' % (20261221, issue_id, variant) with the NEW "
                                   "SXG-01..SXG-10 issue ids (so corpora are new)",
            "kinds": list(FRESH_ORACLE_KINDS),
            "consumed_kinds_not_reused": ["has_cycle", "count_reachable", "flood_fill",
                                          "bfs_farthest", "count_components"],
            "variants": "silent_change rung -> silent oracle variant; other rungs -> normal",
            "verdict_rule": "SomaFuzz v0.1 ordering: CLEAN iff no VALUE_WRONG/TIMEOUT/"
                            "CRASH_OR_INCOMPLETE/SANITIZER_ONLY/COMPILE_FAIL/"
                            "DRIVER_TOKEN_MISMATCH across the audit modes",
            "modes": info.get("audit_modes"),
            "modes_info": info.get("audit_modes_info"),
            "audit_scope": "harness-accepted answers only (unless --audit-all)",
            "oracle_clean_solve": "verify_c99_fenced accepts AND oracle verdict CLEAN",
            "false_accept": "verify_c99_fenced accepts AND oracle verdict is not CLEAN",
        },
        "gate": GATE_CRITERIA,
        "secondary_conditions_predeclared": GATE_CRITERIA["secondary_predeclared_not_binding"],
        "statistics": "Wilson 95%, exact two-sided McNemar on clean-solve pairs, 2x2 paired "
                      "tables: reported, not gate-binding",
        "expected_compute": {
            "gpu": "4 arms x 40 tasks = 160 greedy sequences, <=220 new tokens each, 1.5B host; "
                   "basis: v0 ran 200 sequences in 100 s on T4 (plus model load/prepare_cascade "
                   "~4-8 min expected); planning ceiling <0.5 Colab compute units",
            "cpu": "dry-run seconds; reference-check all 40 references x 3 modes over the new "
                   "corpora (minutes); oracle audit of accepted answers only (expected tiny)",
            "this_delivery": "CPU only: no GPU, no model called, no torch import",
        },
        "inputs": info.get("inputs"),
        "required_followup": "After this fresh-panel PASS, any further claim needs an "
                             "independent replication; no training is licensed by this protocol.",
        "limitations": LIMITATIONS,
    }


def write_protocol(path: Path, info: Dict[str, Any], args) -> None:
    proto = build_protocol(info, args)
    atomic_write_json(Path(path), proto)
    log(f"wrote protocol {path}")


# --------------------------------------------------------------------------- #
# CPU reference check (all 40 fresh references through the fresh oracle)
# --------------------------------------------------------------------------- #
def do_reference_check(paths, args) -> int:
    manifest = _read_json(paths["manifest"])
    entries = build_entries(manifest)
    tasks_by_id = {t["task_id"]: t for t in manifest["tasks"]}
    sfv0, sfv1, fresh = load_oracle_modules(paths)
    otasks, ocache = build_oracle_tasks(entries, tasks_by_id, fresh, sfv1,
                                        args.oracle_n_random)
    modes = discover_audit_modes(sfv0)
    try:
        v0 = _load_module("cc_graph_fresh_v0_reference", Path(paths["v0_script"]))
    except Exception:  # noqa: BLE001
        v0 = None
    engine_src = Path(paths["engine"]).read_text(encoding="utf-8")
    try:
        import ast
        tree = ast.parse(engine_src)
        segs = [ast.get_source_segment(engine_src, n) for n in tree.body
                if isinstance(n, ast.FunctionDef)
                and n.name in ("extract_fenced_block", "verify_c99_fenced")]
        ns: Dict[str, Any] = {}
        exec("from __future__ import annotations\nimport re, secrets, shutil, subprocess, tempfile\n"
             "from pathlib import Path\nfrom typing import Sequence, Tuple\n" + "\n\n".join(segs), ns)
        verify_c99_fenced = ns["verify_c99_fenced"]
    except Exception as exc:  # noqa: BLE001
        print("could not AST-extract verify_c99_fenced:", exc)
        return 3

    tmp_root = Path(tempfile.mkdtemp(prefix="cc_graph_fresh_refcheck_"))
    rows = []
    t0 = time.time()
    try:
        for i, e in enumerate(entries, 1):
            tid = e["task_id"]
            t = otasks[tid]
            ref = tasks_by_id[tid]["reference_solution_c"]
            accepted, aerr = verify_c99_fenced(ref, tasks_by_id[tid]["harness_c"])
            cases_text = sfv0.cases_to_text(t.cases)
            code = sfv0.candidate_code(ref)
            rec = sfv1.evaluate_code(t, code, "reference",
                                     "cc_graph_fresh task reference_solution_c",
                                     modes, tmp_root, args.oracle_timeout, cases_text)
            rows.append({"task_id": tid, "issue_id": e["issue_id"], "rung": e["rung"],
                         "oracle_kind": e["oracle_kind"], "variant": e["variant"],
                         "verify_c99_fenced_accepted": bool(accepted),
                         "verify_error": ("" if accepted else clip(str(aerr), 200)),
                         "verdict": rec["verdict"], "n_cases": rec["n_cases"],
                         "value_fail_count": rec.get("value_fail_count", 0),
                         "compiled_modes": rec.get("compiled_modes", []),
                         "sanitizer_covered": rec.get("sanitizer_covered")})
            print(f"[refcheck {i:2d}/{len(entries)}] {tid:<18} {e['oracle_kind']:<22} "
                  f"accept={bool(accepted)} {rec['verdict']} cases={rec['n_cases']}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    counts = dict(Counter(r["verdict"] for r in rows))
    out = {
        "schema": "soma.capability_compiler.graph_fresh.reference_check/1",
        "created_utc": utcnow(),
        "n_tasks": len(rows), "verdict_counts": counts,
        "all_clean": counts.get("CLEAN", 0) == len(rows),
        "all_accepted": all(r["verify_c99_fenced_accepted"] for r in rows),
        "seconds": round(time.time() - t0, 2),
        "modes": [m.name for m in modes],
        "rows": rows,
        "note": "CPU-only oracle check of the fresh task reference_solution_c (not a candidate "
                "run; no model was called).",
    }
    p = paths["out"].with_name(paths["out"].stem + ".reference_check.json")
    atomic_write_json(p, out)
    print(f"[CC-GRAPH-FRESH] reference check: {counts} all_clean={out['all_clean']} "
          f"all_accepted={out['all_accepted']} -> {p}")
    return 0 if (out["all_clean"] and out["all_accepted"]) else 2


# --------------------------------------------------------------------------- #
# Benchmark import (GPU run only)
# --------------------------------------------------------------------------- #
def import_benchmark(benchmark_path: Path, engine_path: Path):
    for d in (str(engine_path.parent), str(benchmark_path.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "cc_graph_fresh_wave338_corrected_benchmark"
    spec = importlib.util.spec_from_file_location(name, str(benchmark_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import benchmark from {benchmark_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    eng = sys.modules.get("soma_v2_engine")
    if eng is None:
        raise ImportError("benchmark did not import soma_v2_engine")
    return mod, eng


# --------------------------------------------------------------------------- #
# Statistics + gate scoring
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def paired_table(base: Sequence[int], other: Sequence[int]) -> Dict[str, Any]:
    both = sum(1 for a, b in zip(base, other) if a and b)
    both_fail = sum(1 for a, b in zip(base, other) if (not a) and (not b))
    base_only = sum(1 for a, b in zip(base, other) if a and (not b))
    other_only = sum(1 for a, b in zip(base, other) if (not a) and b)
    n = len(base)
    return {
        "n": n, "both_pass": both, "both_fail": both_fail,
        "base_pass_other_fail": base_only, "base_fail_other_pass": other_only,
        "n_discordant": base_only + other_only,
        "delta_other_minus_base": round((sum(other) - sum(base)) / n, 6) if n else None,
        "exact_mcnemar_two_sided_p": round(exact_mcnemar_two_sided(base_only, other_only), 6),
    }


def build_scoring(entries: Sequence[dict], attempts: Dict[str, Dict[str, dict]],
                  oracle_verdicts: Dict[Tuple[str, str], dict]) -> Dict[str, Any]:
    """Per-arm summaries, paired tables and the pre-registered fresh gate verdict."""
    tids = [e["task_id"] for e in entries]
    per_arm: Dict[str, Any] = {}
    clean_vec: Dict[str, List[int]] = {}
    false_vec: Dict[str, List[int]] = {}
    for arm in ARM_ORDER:
        solve, accepted_ids, false_ids = [], [], []
        verdicts = Counter()
        for tid in tids:
            a = attempts[arm][tid]
            accepted = bool(a["accepted"])
            if accepted:
                accepted_ids.append(tid)
                v = (oracle_verdicts.get((arm, tid)) or {}).get("verdict", "NOT_AUDITED")
                verdicts[v] += 1
                if v == "CLEAN":
                    solve.append(tid)
                else:
                    false_ids.append(tid)
            else:
                verdicts["NOT_ACCEPTED"] += 1
        per_arm[arm] = {
            "accepted": len(accepted_ids), "oracle_clean_solves": len(solve),
            "false_accepts": len(false_ids), "oracle_verdicts": dict(verdicts),
            "accepted_task_ids": accepted_ids, "clean_solve_task_ids": solve,
            "false_accept_task_ids": false_ids,
        }
        clean_vec[arm] = [1 if tid in solve else 0 for tid in tids]
        false_vec[arm] = [1 if tid in false_ids else 0 for tid in tids]

    paired: Dict[str, Any] = {}
    for ref in ("B0_baseline", "C0_prompt_neutral"):
        for arm in ARM_ORDER:
            if arm == ref:
                continue
            tbl = paired_table(clean_vec[ref], clean_vec[arm])
            tbl["losses_other_vs_base"] = tbl["base_pass_other_fail"]
            tbl["wins_other_vs_base"] = tbl["base_fail_other_pass"]
            tbl["new_false_accepts_other_vs_base"] = sorted(
                t for t in tids if (t in per_arm[arm]["false_accept_task_ids"]
                                    and t not in per_arm[ref]["false_accept_task_ids"]))
            paired[f"{arm}__vs__{ref}"] = tbl

    b0 = per_arm["B0_baseline"]
    i1 = per_arm["I1_boundary_checklist"]
    c0 = per_arm["C0_prompt_neutral"]
    i3 = per_arm["I3_alt_arm"]
    t_b0 = paired["I1_boundary_checklist__vs__B0_baseline"]
    t_c0 = paired["I1_boundary_checklist__vs__C0_prompt_neutral"]
    t_i3 = paired["I3_alt_arm__vs__B0_baseline"]

    cond = {
        "beats_baseline_clean_solves": bool(i1["oracle_clean_solves"] > b0["oracle_clean_solves"]),
        "zero_losses_vs_baseline": bool(t_b0["losses_other_vs_base"] == 0),
        "no_new_false_accepts_vs_baseline": bool(len(t_b0["new_false_accepts_other_vs_base"]) == 0),
    }
    primary_pass = all(cond.values())
    s1_cond = dict(cond)
    s1_cond["beats_neutral_control_clean_solves"] = bool(
        i1["oracle_clean_solves"] > c0["oracle_clean_solves"])
    s1_pass = primary_pass and s1_cond["beats_neutral_control_clean_solves"]
    s2_cond = {"beats_baseline_clean_solves": cond["beats_baseline_clean_solves"],
               "zero_losses_vs_baseline": cond["zero_losses_vs_baseline"]}
    s2_pass = all(s2_cond.values())
    i3_cond = {
        "beats_baseline_clean_solves": bool(i3["oracle_clean_solves"] > b0["oracle_clean_solves"]),
        "zero_losses_vs_baseline": bool(t_i3["losses_other_vs_base"] == 0),
        "no_new_false_accepts_vs_baseline": bool(len(t_i3["new_false_accepts_other_vs_base"]) == 0),
    }
    i3_pass = all(i3_cond.values())
    verdict = GATE_CRITERIA["pass_verdict"] if primary_pass else GATE_CRITERIA["null_verdict"]
    return {
        "per_arm": per_arm,
        "paired": paired,
        "gate": {
            "criteria": GATE_CRITERIA,
            "primary_intervention": PRIMARY_INTERVENTION,
            "primary_conditions": cond,
            "primary_pass": bool(primary_pass),
            "primary_verdict": verdict,
            "selected_intervention": PRIMARY_INTERVENTION if primary_pass else None,
            "losses_vs_baseline": t_b0["losses_other_vs_base"],
            "new_false_accepts_vs_baseline": t_b0["new_false_accepts_other_vs_base"],
            "mcnemar_p_vs_baseline": t_b0["exact_mcnemar_two_sided_p"],
            "mcnemar_p_vs_control": t_c0["exact_mcnemar_two_sided_p"],
            "secondary": {
                "S1_prompt_attribution": {
                    "conditions": s1_cond, "pass": bool(s1_pass),
                    "note": "pre-declared stricter reading; reported, not binding",
                },
                "S2_oracle_gate_applied": {
                    "conditions": s2_cond, "pass": bool(s2_pass),
                    "verdict": ("S2_PASS" if s2_pass else "S2_FAIL"),
                    "false_accepts_not_counted_as_solves": i1["false_accepts"],
                    "note": "pre-declared separate condition: with the oracle inside acceptance "
                            "a non-CLEAN accepted answer is not a solve; does NOT override the "
                            "primary verdict",
                },
                "I3_descriptive": {
                    "conditions": i3_cond, "pass": bool(i3_pass),
                    "oracle_clean_solves": i3["oracle_clean_solves"],
                    "note": "descriptive alt-cartridge arm; not part of the primary gate",
                },
            },
            "statistics": {
                "wilson_95_clean": {a: wilson_interval(per_arm[a]["oracle_clean_solves"], len(tids))
                                    for a in ARM_ORDER},
                "wilson_95_accepted": {a: wilson_interval(per_arm[a]["accepted"], len(tids))
                                       for a in ARM_ORDER},
            },
        },
    }


# --------------------------------------------------------------------------- #
# Pure-CPU selftest (gate logic only; no model, no compiler run needed)
# --------------------------------------------------------------------------- #
def run_selftests() -> int:
    checks = []

    def chk(cond, msg):
        checks.append((bool(cond), msg))

    tids = ["T%02d" % i for i in range(40)]
    entries = [{"task_id": t} for t in tids]

    def scenario(clean_by_arm, false_by_arm):
        attempts = {}
        verdicts = {}
        for arm in ARM_ORDER:
            attempts[arm] = {}
            for tid in tids:
                acc = tid in clean_by_arm.get(arm, ()) or tid in false_by_arm.get(arm, ())
                attempts[arm][tid] = {"accepted": acc}
            for tid in clean_by_arm.get(arm, ()):
                verdicts[(arm, tid)] = {"verdict": "CLEAN"}
            for tid in false_by_arm.get(arm, ()):
                verdicts[(arm, tid)] = {"verdict": "VALUE_WRONG"}
        return build_scoring(entries, attempts, verdicts)

    # 1) tie -> NO_GO
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T00"}}, {})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_NO_GO", "tie -> NO_GO")
    # 2) I1 2 vs B0 1, no false accept -> PASS
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T00", "T01"}}, {})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_PASS", "improve, no FA -> PASS")
    chk(s["gate"]["secondary"]["S1_prompt_attribution"]["pass"], "S1 pass when also beats C0")
    chk(s["gate"]["secondary"]["S2_oracle_gate_applied"]["pass"], "S2 pass")
    # 3) I1 2 vs B0 1 but one new false accept -> primary NO_GO, S2 PASS
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T00", "T01"}},
                 {"I1_boundary_checklist": {"T05"}})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_NO_GO", "new FA -> primary NO_GO")
    chk(not s["gate"]["primary_conditions"]["no_new_false_accepts_vs_baseline"], "FA flag")
    chk(s["gate"]["secondary"]["S2_oracle_gate_applied"]["pass"],
        "oracle-gate-applied S2 passes when only FA blocks primary")
    # 4) improvement but one loss -> NO_GO
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T01", "T02"}}, {})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_NO_GO", "loss -> NO_GO")
    # 5) one loss even if net positive and no FA -> NO_GO
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T01"}}, {})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_NO_GO", "1 win 1 loss -> NO_GO")
    # 6) C0 high: primary PASS still (C0 not binding); S1 fails
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T00", "T01"},
                  "C0_prompt_neutral": {"T02", "T03", "T04"}}, {})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_PASS",
        "C0 not binding for the primary gate")
    chk(not s["gate"]["secondary"]["S1_prompt_attribution"]["pass"], "S1 fails vs C0")
    # 7) same false accept already under B0 is not NEW
    s = scenario({"B0_baseline": {"T00"}, "I1_boundary_checklist": {"T00", "T01"}},
                 {"B0_baseline": {"T07"}, "I1_boundary_checklist": {"T07"}})
    chk(s["gate"]["primary_verdict"] == "FRESH_GATE_PASS",
        "an existing B0 false accept is not a NEW false accept")
    # 8) frozen suffix identities
    chk(sha256_text(CHECKLIST_SUFFIX) == CHECKLIST_SUFFIX_SHA256, "I1 suffix sha")
    chk(sha256_text(NEUTRAL_SUFFIX) == NEUTRAL_SUFFIX_SHA256, "C0 suffix sha")
    chk(len(CHECKLIST_SUFFIX.split()) == 143, "I1 suffix words == 143 (v0)")
    chk(len(NEUTRAL_SUFFIX.split()) == 164, "C0 suffix words == 164 (v0)")
    chk("graph-contract checklist" in CHECKLIST_SUFFIX, "I1 suffix text is the v0 checklist")
    chk(len(ARM_ORDER) == 4 and PRIMARY_INTERVENTION in ARM_ORDER, "4 arms, I1 primary")

    fails = [m for ok, m in checks if not ok]
    for ok, m in checks:
        print(("PASS " if ok else "FAIL ") + m)
    print("runner selftests: %d/%d pass" % (len(checks) - len(fails), len(checks)))
    return 0 if not fails else 1


# --------------------------------------------------------------------------- #
# The one pre-registered GPU pass (NOT run in this delivery)
# --------------------------------------------------------------------------- #
def run_gpu(paths: Dict[str, Optional[Path]], args: argparse.Namespace,
            info: Dict[str, Any]) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[CC-GRAPH-FRESH] --yes-run-gpu needs a GPU torch environment, but importing torch "
            f"failed: {type(e).__name__}: {e}. Nothing was run.")
    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise SystemExit("[CC-GRAPH-FRESH] --yes-run-gpu given but CUDA is unavailable; "
                         "refusing to run the model pass on CPU. Nothing was run.")

    out_path = paths["out"]
    prereg_path = paths["preregistration"]
    checkpoint_path = paths["checkpoint"]
    for p in (out_path, prereg_path, checkpoint_path):
        if p.exists():
            raise SystemExit(f"[CC-GRAPH-FRESH] refusing to run: {p} already exists. This is "
                             "ONE pre-registered pass; do not re-roll or overwrite it.")
    t_all = time.time()
    manifest = _read_json(paths["manifest"])
    commitment = _read_json(paths["commitment"])
    validation = _read_json(paths["validation"])
    problems = check_manifest(manifest, commitment, validation)
    if problems:
        raise SystemExit("[CC-GRAPH-FRESH] manifest problems: " + "; ".join(problems))
    entries = build_entries(manifest)
    tids = [e["task_id"] for e in entries]
    tasks_by_id = {t["task_id"]: t for t in manifest["tasks"]}

    for key, sha in (("benchmark", info["inputs"]["benchmark_sha256"]),
                     ("engine", info["inputs"]["engine_sha256"]),
                     ("manifest", info["inputs"]["manifest_sha256"]),
                     ("oracle_fresh", info["inputs"]["oracle_fresh_sha256"]),
                     ("oracle_v0", info["inputs"]["oracle_v0_sha256"]),
                     ("oracle_v01", info["inputs"]["oracle_v01_sha256"])):
        if sha and sha256_file(paths[key]) != sha:
            raise SystemExit(f"[CC-GRAPH-FRESH] {key} sha changed between preflight and import")
    B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    verify_c99_fenced = eng.verify_c99_fenced
    if len(B.ARMS) != 44 or B.ARMS[32] != FROZEN_ROUTE or ALT_ARM not in B.ARMS:
        raise SystemExit("[CC-GRAPH-FRESH] expected arms missing from B.ARMS")

    sfv0, sfv1, fresh = load_oracle_modules(paths)
    oracle_tasks, oracle_cache = build_oracle_tasks(entries, tasks_by_id, fresh, sfv1,
                                                    args.oracle_n_random)
    modes = discover_audit_modes(sfv0)
    if not any(not m.sanitizer for m in modes) or not any(m.sanitizer for m in modes):
        raise SystemExit("[CC-GRAPH-FRESH] need value and sanitizer compiler modes")

    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    arm_texts = arm_texts_for(entries, tasks_by_id, fmt)
    prompt_tokens = {}
    for arm in ARM_ORDER:
        toks = [len(tok(txt, add_special_tokens=False)["input_ids"]) for txt in arm_texts[arm]]
        prompt_tokens[arm] = {"min": min(toks), "max": max(toks),
                              "mean": round(sum(toks) / len(toks), 2), "total": sum(toks),
                              "per_task": toks}
    c0m = prompt_tokens["C0_prompt_neutral"]["mean"]
    i1m = prompt_tokens["I1_boundary_checklist"]["mean"]
    if i1m > 0 and abs(c0m - i1m) / i1m > 0.15:
        raise SystemExit(f"[CC-GRAPH-FRESH] C0 prompt-token mean {c0m} is not within 15% of I1 {i1m}")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

    run_id = "cc-graph-fresh-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    script_sha = sha256_file(Path(__file__).resolve())
    registered = utcnow()
    prereg: Dict[str, Any] = {
        "schema": PREREG_SCHEMA, "experiment": EXPERIMENT, "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id, "registered_utc": registered,
        "generalisation_claim": False,
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "panel": {"status": "FRESH", "n_tasks": len(entries), "n_issues": N_ISSUES_EXPECTED,
                  "rung_counts": dict(Counter(e["rung"] for e in entries)),
                  "panel_sha256": panel_sha256(entries), "task_ids": tids,
                  "manifest_sha256": info["manifest_sha256"],
                  "seed_sha256": info["seed_sha256"]},
        "inputs": info["inputs"],
        "policy": {"policy_id": "v412-stage1-greedy-graph", "host": HOST_1P5B,
                   "cart_default": FROZEN_ROUTE, "route_fixed": True, "router_refit": False,
                   "phase": "Stage-1 greedy only (no retry, no Stage-2)",
                   "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "arms": [
            {"arm": a, "kind": ARM_SPECS[a]["kind"], "cart": ARM_SPECS[a]["cart"],
             "prompt_mode": ARM_SPECS[a]["prompt"], "suffix": ARM_SPECS[a]["suffix"],
             "suffix_sha256": (sha256_text(ARM_SPECS[a]["suffix"])
                               if ARM_SPECS[a]["suffix"] else None),
             "description": ARM_SPECS[a]["description"]}
            for a in ARM_ORDER
        ],
        "prompt_token_counts": prompt_tokens,
        "prompt_suffix_stats": suffix_stats(),
        "oracle": {
            "fresh_module": "cc_graph_fresh_oracle.py",
            "seed": ORACLE_SEED, "n_random": args.oracle_n_random,
            "n_corpora": len(oracle_cache),
            "cases_distinct": sum(len(v) for v in oracle_cache.values()),
            "cases_per_arm": sum(len(oracle_tasks[t].cases) for t in tids),
            "kinds": list(FRESH_ORACLE_KINDS),
            "verdict_rule": "same ordering as SomaFuzz v0.1: CLEAN iff no VALUE_WRONG/TIMEOUT/"
                            "CRASH_OR_INCOMPLETE/SANITIZER_ONLY/COMPILE_FAIL/"
                            "DRIVER_TOKEN_MISMATCH",
            "modes": [m.name for m in modes],
            "modes_info": compiler_info(modes),
            "audit_scope": "harness-accepted answers only" if not args.audit_all
                           else "all answers (diagnostic)",
        },
        "gate": GATE_CRITERIA,
        "scoring": {
            "primary": "oracle-clean solves out of 40 (verify_c99_fenced accepted AND fresh "
                       "oracle CLEAN)",
            "false_accept": "accepted AND oracle NOT CLEAN",
            "primary_comparator": PRIMARY_COMPARATOR,
            "reported_comparators": ["C0_prompt_neutral", "I3_alt_arm"],
            "secondary_predeclared": GATE_CRITERIA["secondary_predeclared_not_binding"],
        },
        "environment": {"python": sys.version.split()[0], "platform": sys.platform,
                        "torch": getattr(torch, "__version__", None), "cuda_device": hw,
                        "dtype": str(dtype),
                        "compile_environment": compiler_info(modes),
                        "registered_utc": registered},
        "note": "Written BEFORE the first token. One pass only; no re-roll. Fresh panel only.",
    }
    atomic_write_json(prereg_path, prereg)
    log(f"pre-registered {prereg_path} run_id={run_id}")

    log(f"GPU={hw} torch={torch.__version__}; loading Stage-1 1.5B host ...")
    m15 = B.AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128,
                                              enabled=(i not in full15))

    recovery_dir = (Path(args.recovery_dir).expanduser().resolve() if args.recovery_dir
                    else Path(tempfile.mkdtemp(prefix="cc-graph-fresh-recovery-")))
    staging_dir = (Path(args.staging_dir).expanduser().resolve() if args.staging_dir
                   else Path(tempfile.mkdtemp(prefix="cc-graph-fresh-staging-")))
    recovery_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    log(f"prepare_cascade(recovery_dir={recovery_dir}, staging_dir={staging_dir}) ...")
    p15_map, _p3_map, fp16_arms_prep, prepared_bundle_mb, prepared_bundle_sha = \
        B.prepare_cascade(recovery_dir, staging_dir)
    bundle_path = recovery_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
    if sha256_file(bundle_path) != prepared_bundle_sha:
        raise SystemExit("[CC-GRAPH-FRESH] prepare_cascade bundle sha mismatch")
    log(f"bundle sha={prepared_bundle_sha[:12]} mb={prepared_bundle_mb}")

    carts15 = {
        arm: (B.load_soma_cart(p, device)[0] if arm in fp16_arms_prep
              else B.pack_ternary_bytes(B.load_soma_cart(p, device)[0],
                                        tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1])
        for arm, p in p15_map.items()
    }
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15 = {}
    for arm in B.ARMS:
        a_scale = B.ALPHA_15_MAP.get(arm, 1.0)
        B.apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {
            k: (rn15[k] * F.normalize(
                bw15[k].float() + a_scale * (
                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
                    - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
            for k in keys15
        }
    log(f"Stage-1 carts loaded for {len(carts15)} arms; dora_w15 for {len(dora_w15)} arms")

    attempts: Dict[str, Dict[str, dict]] = {a: {} for a in ARM_ORDER}
    arm_seconds: Dict[str, float] = {}
    arm_tokens: Dict[str, int] = {}
    with torch.no_grad():
        for arm in ARM_ORDER:
            t_arm = time.time()
            cart = ARM_SPECS[arm]["cart"]
            for k, w in dora_w15[cart].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            enc = tok(arm_texts[arm], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            t_gen = time.time()
            out = m15.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            dt = time.time() - t_gen
            for row_i, tid in enumerate(tids):
                raw = tok.decode(out[row_i][in_len:], skip_special_tokens=True)
                task = tasks_by_id[tid]
                tv = time.time()
                try:
                    ok, err = verify_c99_fenced(raw, task["harness_c"])
                except Exception as exc:  # noqa: BLE001
                    ok, err = False, f"VERIFY_EXCEPTION {type(exc).__name__}: {exc}"
                vdt = time.time() - tv
                attempts[arm][tid] = {
                    "accepted": bool(ok),
                    "verify_error_class": classify_verify_error("" if ok else str(err)),
                    "verify_error": clip("" if ok else err, 300),
                    "raw": raw, "raw_sha256": sha256_text(raw),
                    "ntok": int(out.shape[1]) - in_len,
                    "seconds": round(dt / len(tids) + vdt, 3),
                }
            arm_seconds[arm] = round(time.time() - t_arm, 2)
            arm_tokens[arm] = int(out.shape[1] - in_len) * len(tids)
            nacc = sum(1 for t in tids if attempts[arm][t]["accepted"])
            log(f"[arm {arm}] generated {len(tids)} in {dt:.1f}s, accepted={nacc}/{len(tids)}")
            atomic_write_json(checkpoint_path, {
                "schema": "soma.capability_compiler.graph_fresh.checkpoint/1",
                "run_id": run_id, "arms_done": list(ARM_ORDER[:ARM_ORDER.index(arm) + 1]),
                "written_utc": utcnow(),
                "attempts": {a: attempts[a] for a in ARM_ORDER if attempts[a]},
            })

    # ---- oracle audit of harness-accepted answers -------------------------
    tmp_root = Path(tempfile.mkdtemp(prefix="cc_graph_fresh_oracle_"))
    oracle_audits: Dict[Tuple[str, str], dict] = {}
    audit_rows: List[dict] = []
    t_aud = time.time()
    try:
        for arm in ARM_ORDER:
            for tid in tids:
                a = attempts[arm][tid]
                if not a["accepted"] and not args.audit_all:
                    continue
                tsk = oracle_tasks[tid]
                cases_text = sfv0.cases_to_text(tsk.cases)
                try:
                    rec = sfv1.evaluate_code(tsk, sfv0.candidate_code(a["raw"]), "candidate",
                                             f"{arm}:{tid}", modes, tmp_root,
                                             args.oracle_timeout, cases_text)
                    verdict = rec["verdict"]
                    oracle_audits[(arm, tid)] = {"verdict": verdict, "n_cases": rec["n_cases"],
                                                 "value_fail_count": rec.get("value_fail_count", 0)}
                    audit_rows.append({
                        "arm": arm, "task_id": tid, "issue_id": tsk.issue_id, "rung": tsk.rung,
                        "kind": tsk.kind, "variant": tsk.variant, "verdict": verdict,
                        "n_cases": rec["n_cases"],
                        "value_wrong": rec.get("value_wrong"),
                        "value_fail_count": rec.get("value_fail_count", 0),
                        "value_failure_examples": rec.get("value_failure_examples", [])[:3],
                        "timeouts": rec.get("timeouts", [])[:3],
                        "crashes": rec.get("crashes", [])[:3],
                        "sanitizer_hits": rec.get("sanitizer_hits", [])[:3],
                        "compiled_modes": rec.get("compiled_modes", []),
                        "sanitizer_covered": rec.get("sanitizer_covered"),
                        "oracle_errors": rec.get("oracle_errors", [])[:2],
                    })
                except Exception as exc:  # noqa: BLE001
                    oracle_audits[(arm, tid)] = {"verdict": "AUDIT_EXCEPTION", "error": repr(exc)}
                    audit_rows.append({"arm": arm, "task_id": tid,
                                       "verdict": "AUDIT_EXCEPTION", "error": repr(exc)})
        log(f"oracle audit done: {len(audit_rows)} answer(s) in {time.time() - t_aud:.1f}s")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    scoring = build_scoring(entries, attempts, oracle_audits)
    gate = scoring["gate"]

    ledger_rows = []
    for arm in ARM_ORDER:
        for e in entries:
            tid = e["task_id"]
            a = attempts[arm][tid]
            ov = oracle_audits.get((arm, tid)) or {}
            ledger_rows.append({
                "schema": LEDGER_SCHEMA, "arm": arm, "task_id": tid,
                "issue_id": e["issue_id"], "rung": e["rung"], "oracle_kind": e["oracle_kind"],
                "variant": e["variant"], "accepted": bool(a["accepted"]),
                "oracle_verdict": ov.get("verdict", "NOT_AUDITED"),
                "oracle_clean_solve": bool(a["accepted"] and ov.get("verdict") == "CLEAN"),
                "false_accept": bool(a["accepted"] and ov.get("verdict") not in (None, "CLEAN")),
                "raw_sha256": a["raw_sha256"], "ntok": a["ntok"],
            })
    atomic_write_jsonl(paths["ledger"], ledger_rows)

    per_task = {}
    for e in entries:
        tid = e["task_id"]
        rec = {"issue_id": e["issue_id"], "rung": e["rung"], "oracle_kind": e["oracle_kind"],
               "variant": e["variant"], "arms": {}}
        for arm in ARM_ORDER:
            a = attempts[arm][tid]
            ov = oracle_audits.get((arm, tid)) or {}
            rec["arms"][arm] = {
                "accepted": bool(a["accepted"]),
                "verify_error_class": a["verify_error_class"],
                "verify_error": a["verify_error"],
                "oracle_verdict": ov.get("verdict", "NOT_ACCEPTED"),
                "oracle_clean_solve": bool(a["accepted"] and ov.get("verdict") == "CLEAN"),
                "false_accept": bool(a["accepted"] and ov.get("verdict") not in (None, "CLEAN")),
                "ntok": a["ntok"], "raw_sha256": a["raw_sha256"],
            }
        per_task[tid] = rec

    result: Dict[str, Any] = {
        "schema": SCHEMA, "experiment": EXPERIMENT, "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id, "created_utc": utcnow(),
        "generalisation_claim": False,
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "preregistration": {"path": str(prereg_path), "sha256": sha256_file(prereg_path),
                            "registered_utc": registered},
        "panel": prereg["panel"], "arms": prereg["arms"],
        "prompt_token_counts": prompt_tokens,
        "oracle": prereg["oracle"],
        "summary": scoring["per_arm"],
        "paired": scoring["paired"],
        "gate": gate,
        "per_task": per_task,
        "oracle_audits": audit_rows,
        "run": {"gpu": hw, "torch": torch.__version__, "seconds_total": round(time.time() - t_all, 1),
                "seconds_by_arm": arm_seconds, "tokens_by_arm": arm_tokens,
                "audit_seconds": round(time.time() - t_aud, 1)},
        "artifacts": {"ledger": str(paths["ledger"]),
                      "ledger_sha256": sha256_file(paths["ledger"]),
                      "checkpoint": str(paths["checkpoint"])},
        "limitations": LIMITATIONS,
        "note": "Fresh SXG-01..SXG-10 panel only. One pre-registered pass; no re-roll. The "
                "consumed v0 dev result was never used for scoring.",
    }
    atomic_write_json(out_path, result)
    log(f"wrote result {out_path}")
    log(f"GATE VERDICT: {gate['primary_verdict']} selected={gate['selected_intervention']} "
        f"after {time.time() - t_all:.1f}s")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return run_selftests()
    paths = resolve_paths(args)

    if args.reference_check:
        return do_reference_check(paths, args)

    info, problems = preflight(paths, args)
    if args.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        print_dry_run_report(info, problems, args)
    if problems:
        print("PREFLIGHT PROBLEMS → refusing to continue", file=sys.stderr)
        return 2

    if args.write_protocol:
        write_protocol(Path(args.write_protocol), info, args)

    if args.yes_run_gpu:
        return run_gpu(paths, args, info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""experiment_capability_compiler_graph_v0.py -- Capability Compiler v0, graph probe.

Design: docs/soma-journal/CAPABILITY_COMPILER_GRAPH_V0_DESIGN_2026-12-21.md

One narrow, eval-first capability-specialization probe.  It is NOT a training
run, NOT a new benchmark, NOT a capability claim.

  panel    all 40 graph_bfs_c99 tasks of Succession v0.1 (5 issues) and v0.2
           (5 issues), 4 rungs each.  Both panels are CONSUMED (already used
           for evaluation), so this is an exploratory development pilot only.
  base     frozen v4.12 Stage-1 1.5B greedy state on the frozen routed arm
           graph_bfs_c99 (Qwen2.5-Coder-1.5B-Instruct; quantize_spine_asym_4bit,
           O1MaskWrapper sink=4 win=128 on non-full layers, SVD-orthogonal DoRA
           cart, do_sample=False, max_new_tokens=220).  No response sampling,
           no feedback retry, no Stage-2.  All 40 tasks had
           routed_arm_stage1 == graph_bfs_c99 in both consumed ledgers, so the
           route is held fixed and the router is not refitted.
  arms     B0 baseline | C0 prompt-neutral length control | I1 boundary
           checklist prompt | I2 self-plan prompt | I3 route to the adjacent
           dsu_graph_c99 arm.  All arms use the same 220-token greedy budget.
  grader   oracle-clean solve = soma_v2_engine.verify_c99_fenced accepts AND
           the SomaFuzz v0.1 graph oracle finds the answer CLEAN; false accept =
           harness accepts AND oracle says NOT CLEAN.  Oracles/generators/corpora
           are the SomaFuzz v0.1 graph code with DEFAULT_SEED=20261221 and
           n_random=80 (identical to the v0.1/v0.2 graph audits).
  gate     pre-registered; see GATE_CRITERIA below.  A PASS unlocks only a
           required FRESH replication (new, re-minted graph panel).  It does
           not license a generalisation or capability claim.

Usage
-----
  python3 experiment_capability_compiler_graph_v0.py --selftest       # CPU logic
  python3 experiment_capability_compiler_graph_v0.py --dry-run        # CPU preflight
  python3 experiment_capability_compiler_graph_v0.py --reference-check  # CPU only
  python3 experiment_capability_compiler_graph_v0.py --write-protocol PATH
  python3 experiment_capability_compiler_graph_v0.py --yes-run-gpu   # the one pass

Without --yes-run-gpu the script never imports torch and never loads a model.
--yes-run-gpu refuses to overwrite an existing result/pre-registration file.
All inputs are read-only and are resolved as flat siblings of this script
(the T4 staging pattern).  No existing file is modified by this script.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import io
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
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Identity / schema
# --------------------------------------------------------------------------- #
EXPERIMENT = "capability-compiler-graph-v0"
EVALUATOR_VERSION = "capability-compiler-graph-v0/1.0.0"
SCHEMA = "soma.capability_compiler.graph.v0.result/1"
PREREG_SCHEMA = "soma.capability_compiler.graph.v0.prereg/1"
PROTOCOL_SCHEMA = "soma.capability_compiler.graph.v0.protocol/1"
LEDGER_SCHEMA = "soma.capability_compiler.graph.v0.ledger/1"

EXPLORATORY_ONLY = True
GENERALISATION_CLAIM = False

FAMILY = "graph_bfs_c99"
RUNG_ORDER = ("base", "invariant", "coverage", "silent_change")
N_TASKS_EXPECTED = 40
N_ISSUES_EXPECTED = 10
N_RUNG_EXPECTED = {"base": 10, "invariant": 10, "coverage": 10, "silent_change": 10}
N_VERSION_EXPECTED = {"v01": 20, "v02": 20}
N_CORPORA_EXPECTED = 20
N_ORACLE_CASES_PER_ARM_EXPECTED = 5768

# Frozen identities (sha256) of the read-only inputs, taken from the frozen
# Succession v0.1/v0.2 evaluators and the SomaFuzz audit scripts.
V01_TASKS_FILE_SHA256 = "1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a"
V01_TASKS_CANONICAL_SHA256 = "997c66b6a894a5dbd7d6d5c96a60fb1500ec5a7e4f9b5f6de0c609f1c73f116d"
V02_TASKS_FILE_SHA256 = "f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393"
V02_TASKS_CANONICAL_SHA256 = "e3280d398a92383fe0618bbeec42c04aa0a81ee23fcc7ebf5f840acdb536a267"
BENCHMARK_SHA256 = "450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa"
ENGINE_SHA256 = "d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5"
ENGINE_SHA_PREFIX = "d89ac6e6"
V47_BUNDLE_SHA256 = "99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79"
SFV0_SHA256 = "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab"
SFV1_SHA256 = "cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e"
TEACHER_CART_SHA256 = {
    "rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart":
        "748e66ef8007246deeed26cda8e2af664d3cceaae60a8ba30529927ae5373c28",
    "rsi-rlec99-14bteacher-1p5b-gen1-r4.soma_cart":
        "b975cbfe7c6c6853021e9af16704c30ab45f11c11c97b0e462e90589dc6f7130",
    "rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart":
        "7ca3e9165ea0fccb20aa463371a54df523d153e175f971515b5f23bf6a4cdbac",
}
FP16_ARMS_EXPECTED = {
    "repo_edit", "bit_c99", "ringbuf_c99", "str_c99", "sort_c99", "toml_py",
    "math_int_c99", "graph_bfs_c99", "parse_lex_c99", "physics_sim_c99",
    "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99",
    "img_conv_c99",
}

# The 10 graph_bfs issues and their prompt-spec oracle kinds.  The graph oracle
# code lives in experiment_somafuzz_v01_audit.py (all five kinds), so no new
# oracle is invented here.  The rung selects normal vs silent semantics.
GRAPH_ISSUE_KIND = {
    "SX1-04": "has_cycle", "SX1-05": "count_reachable", "SX1-06": "flood_fill",
    "SX1-13": "bfs_farthest", "SX1-17": "count_components",
    "SX2-08": "bfs_farthest", "SX2-11": "count_reachable", "SX2-28": "flood_fill",
    "SX2-31": "count_components", "SX2-34": "has_cycle",
}
GRAPH_ISSUES_BY_VERSION = {
    "v01": ("SX1-04", "SX1-05", "SX1-06", "SX1-13", "SX1-17"),
    "v02": ("SX2-08", "SX2-11", "SX2-28", "SX2-31", "SX2-34"),
}
TEMPLATE_KIND = {
    "graph_has_cycle_directed": "has_cycle",
    "graph_count_reachable": "count_reachable",
    "graph_flood_fill_area_u8": "flood_fill",
    "graph_bfs_farthest_vertex": "bfs_farthest",
    "graph_count_components_undirected": "count_components",
}

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_NEW_TOKENS = 220
FROZEN_ROUTE = "graph_bfs_c99"
ALT_ARM = "dsu_graph_c99"
ORACLE_SEED = 20261221       # SomaFuzz v0.1/v0.2 DEFAULT_SEED
ORACLE_N_RANDOM = 80         # SomaFuzz v0.1/v0.2 default
ORACLE_TIMEOUT_S = 10.0      # SomaFuzz v0.1/v0.2 default

# --------------------------------------------------------------------------- #
# Arms and prompt appendices (frozen BEFORE any model call)
# --------------------------------------------------------------------------- #
# B0 = original prompt (baseline).
# C0 = prompt-neutral control: same generation budget, appendix of comparable
#      length that adds NO graph-specific information.
# I1 = boundary / contract checklist derived from the graph prompts and from
#      the SomaFuzz graph audits (n==0, self-loop, row-major direction, tie
#      rules, flood-fill start, silent-change variants).
# I2 = pre-answer self-plan: enumerate contract, boundaries, traversal.
# I3 = route all graph tasks to the adjacent dsu_graph_c99 cartridge, original
#      prompt (same greedy budget; no prompt change, so its matched reference
#      is B0 itself).
CHECKLIST_SUFFIX = """Before answering, apply this graph-contract checklist to THIS prompt:
1. Use the exact required function name and parameter names; do not rename or borrow names from another problem.
2. The adjacency matrix is row-major: adj[u*n + v] is the edge u -> v. Do not transpose it; treat it as undirected only when the prompt says so.
3. Handle every boundary the prompt states: n == 0, src included, self-loops count, unreachable vertices ignored, flood-fill start out of bounds or blocked returns 0.
4. If the prompt deliberately changes a default (acyclic instead of cycle, exclude src, largest tie, 8-connected, count only components with at least two vertices), obey the prompt.
5. Use arrays sized at most 32; initialize dist/visited for all vertices; return an int on every path.
Output exactly one fenced C99 code block with the complete function and no prose."""

PLAN_SUFFIX = """Before writing the function, reason through this plan in at most three short lines: the exact function name and return contract stated in the prompt; the boundary cases and tie rules that the prompt names; and how your BFS or DFS will mark vertices visited and stop. Then implement the plan. If the prompt changes a default (acyclic, exclude src, largest tie, 8-connected, count components with at least two vertices), follow the prompt. Use fixed 32-element arrays and initialize them. Output exactly one fenced C99 code block with the complete function and no extra prose. Do not rely on code from another problem. Read every sentence of the prompt once more before finishing, and make sure every requested return value is covered. Keep the answer compact so the whole function fits the token budget. State the plan first, then the code. Keep the answer focused on the requested function, avoid unrelated explanation, and make sure every statement is complete and syntactically valid."""

NEUTRAL_SUFFIX = """General answer-format guidance for this problem: read the task statement carefully, use the exact required function name and signature, include every declaration you need, and check that the code is complete before answering. Do not include a main function or anything outside the answer. Output exactly one fenced C99 code block. Follow the prompt's stated requirements exactly. This note adds no new information about the task; it only restates the expected answer format and the instruction to check your work. The checker compiles your answer with a C99 compiler and runs it against tests derived from the prompt. Make sure the answer is self-contained. Re-read the task once before responding. Keep the answer concise and make sure it is complete. No part of this note gives problem-specific hints. If anything is unclear, follow the wording of the task statement rather than this note. Keep the answer focused on the requested function, avoid unrelated explanation, and make sure every statement is complete and syntactically valid."""

ARM_ORDER = (
    "B0_baseline",
    "C0_prompt_neutral",
    "I1_boundary_checklist",
    "I2_self_plan",
    "I3_alt_arm",
)
ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "B0_baseline": {
        "kind": "baseline", "prompt": "original", "cart": FROZEN_ROUTE,
        "suffix": None,
        "description": "frozen v4.12 Stage-1 1.5B greedy, graph_bfs_c99 cart, original prompt",
    },
    "C0_prompt_neutral": {
        "kind": "prompt_control", "prompt": "neutral", "cart": FROZEN_ROUTE,
        "suffix": NEUTRAL_SUFFIX,
        "description": "original prompt + length-matched neutral appendix (no graph hints)",
    },
    "I1_boundary_checklist": {
        "kind": "intervention", "prompt": "checklist", "cart": FROZEN_ROUTE,
        "suffix": CHECKLIST_SUFFIX,
        "description": "original prompt + graph boundary/contract checklist appendix",
    },
    "I2_self_plan": {
        "kind": "intervention", "prompt": "plan", "cart": FROZEN_ROUTE,
        "suffix": PLAN_SUFFIX,
        "description": "original prompt + pre-answer self-plan appendix",
    },
    "I3_alt_arm": {
        "kind": "intervention", "prompt": "original", "cart": ALT_ARM,
        "suffix": None,
        "description": "no prompt change; all 40 tasks use the adjacent dsu_graph_c99 cartridge",
    },
}
PROMPT_INTERVENTIONS = ("I1_boundary_checklist", "I2_self_plan")
ROUTING_INTERVENTION = "I3_alt_arm"
PROMOTION_PRIORITY = ("I1_boundary_checklist", "I2_self_plan", "I3_alt_arm")

# --------------------------------------------------------------------------- #
# Pre-registered gate (frozen; do NOT edit after a run)
# --------------------------------------------------------------------------- #
GATE_CRITERIA = {
    "name": "CAPABILITY-COMPILER-GRAPH-V0-DEV-GATE",
    "unit": "per-task oracle-clean solve: harness accepted AND SomaFuzz graph oracle CLEAN",
    "comparators": ["B0_baseline", "C0_prompt_neutral"],
    "pass_condition": (
        "There exists one pre-registered intervention I such that ALL hold: "
        "(1) oracle_clean_solves(I) > oracle_clean_solves(B0_baseline); "
        "(2) zero losses: no task where B0_baseline is oracle-clean-solved but I is not; "
        "(3) no new false accepts vs B0_baseline (false accept = harness accepted AND oracle NOT CLEAN); "
        "(4) for a prompt intervention (I1, I2), oracle_clean_solves(I) > "
        "oracle_clean_solves(C0_prompt_neutral), the length-matched neutral prompt control "
        "(for the routing intervention I3 the matched reference is B0_baseline and the C0 "
        "comparison is descriptive)."
    ),
    "promotion_priority": list(PROMOTION_PRIORITY),
    "pass_unlocks": "a required fresh replication on re-minted graph_bfs tasks (not run here)",
    "pass_does_not_unlock": "any capability/generalisation/deployment claim; any training; any reuse of v0.1/v0.2 as a test set",
    "null_verdict": "NO_GO_DEV",
    "pass_verdict": "PASS_UNLOCKS_FRESH_REPLICATION_ONLY",
    "statistics": (
        "Reported but not gate-binding: Wilson 95% intervals, two-sided exact McNemar on "
        "oracle-clean-solve pairs, and the full 2x2 paired table for every intervention vs "
        "B0 and vs C0.  n=40 is 10 issues x 4 correlated rungs; it is not 40 independent "
        "issues and the screen has low power."
    ),
    "exploratory_only": True,
    "generalisation_claim": False,
}

# Limitation text stored with every result/protocol.
LIMITATIONS = [
    "Panel is consumed: all 40 tasks were already used by Succession v0.1/v0.2. "
    "This is an exploratory development pilot; no generalisation or capability claim is possible.",
    "Same 10 issues x 4 rungs = 40 tasks; rungs are correlated copies, so n is not 40 independent issues.",
    "Single greedy sample per task per arm; no retry, no Stage-2, no sampling. This is the "
    "frozen v4.12 Stage-1 1.5B state only (not the full cascade).",
    "Harness acceptance is the canonical soma_v2_engine.verify_c99_fenced result; only "
    "harness-accepted answers are oracle-audited (audit-all is a diagnostic option).",
    "Oracle-clean is finite-corpus CLEAN (no value mismatch / timeout / crash / sanitizer "
    "report) on the SomaFuzz v0.1 graph corpora; it is not a proof of correctness.",
    "SomaFuzz graph oracles and cases are reused (seed 20261221, n_random=80), not fresh "
    "and not independent of the consumed audits.",
    "C0 is word-count matched to I1 within ~10% (same max_new_tokens); exact Qwen prompt "
    "token counts are recorded in the pre-registration/results.",
    "Prompt interventions add an appendix to the user message; routing I3 changes only the "
    "cartridge. The frozen router is not refitted and the route is held at the value all "
    "40 tasks received in the consumed ledgers (graph_bfs_c99).",
    "Compiler versions on the T4 host may differ from the v0.1/v0.2 audit host (clang "
    "and/or gcc-15 availability); actual paths/versions are recorded. A verdict is "
    "CLEAN only under the modes actually available and recorded.",
    "If a prompt intervention passes the dev gate, that only authorises a FRESH "
    "replication on newly minted graph tasks. No capability claim is made before that.",
]

# --------------------------------------------------------------------------- #
# Small stdlib helpers
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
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
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + "...[clipped]"


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def log(msg: str) -> None:
    print(f"[CC-GRAPH-V0] {msg}", flush=True)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# CLI / path resolution
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true",
                   help="run pure-CPU logic/gate selftests and exit")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU preflight only (default when --yes-run-gpu is absent)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load the 1.5B model and perform the one pass")
    p.add_argument("--out", type=Path, default=here / "capability_compiler_graph_v0_results.json",
                   help="result JSON path (refuses to overwrite on GPU run)")
    p.add_argument("--prereg", type=Path, default=None,
                   help="pre-registration JSON path (default: beside --out)")
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="flat sibling directory holding benchmark/engine/oracle modules (default: script dir)")
    p.add_argument("--benchmark", type=Path, default=None)
    p.add_argument("--engine", type=Path, default=None)
    p.add_argument("--tasks-v01", type=Path, default=None)
    p.add_argument("--tasks-v02", type=Path, default=None)
    p.add_argument("--oracle-v0", type=Path, default=None)
    p.add_argument("--oracle-v01", type=Path, default=None)
    p.add_argument("--oracle-n-random", type=int, default=ORACLE_N_RANDOM)
    p.add_argument("--oracle-timeout", type=float, default=ORACLE_TIMEOUT_S)
    p.add_argument("--recovery-dir", type=Path, default=None)
    p.add_argument("--staging-dir", type=Path, default=None)
    p.add_argument("--write-protocol", type=Path, default=None,
                   help="dry-run: write the frozen protocol JSON to this path")
    p.add_argument("--reference-check", action="store_true",
                   help="CPU: run all 40 task references through the graph oracle in the audit modes")
    p.add_argument("--audit-all", action="store_true",
                   help="GPU run: also oracle-audit harness-rejected answers (diagnostic; slower)")
    p.add_argument("--no-prior-check", action="store_true",
                   help="skip the optional read of consumed result ledgers")
    p.add_argument("--prior-ledger-dir", type=Path, default=None,
                   help="directory with succession_v0{1,2}_results.ledger.jsonl (optional)")
    p.add_argument("--json", action="store_true", help="dry-run: machine-readable output")
    return p.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> Dict[str, Optional[Path]]:
    here = Path(__file__).resolve().parent
    flat = (Path(args.flat_dir).expanduser().resolve() if args.flat_dir else here)
    tasks_v01 = (Path(args.tasks_v01).expanduser().resolve()
                 if args.tasks_v01 else flat / "succession_v01_tasks.json")
    tasks_v02 = (Path(args.tasks_v02).expanduser().resolve()
                 if args.tasks_v02 else flat / "succession_v02_tasks.json")
    benchmark = (Path(args.benchmark).expanduser().resolve()
                 if args.benchmark else flat / "experiment_wave338_soma_v412_corrected_benchmark.py")
    engine = (Path(args.engine).expanduser().resolve() if args.engine else flat / "soma_v2_engine.py")
    oracle_v0 = (Path(args.oracle_v0).expanduser().resolve()
                 if args.oracle_v0 else flat / "experiment_somafuzz_v0.py")
    oracle_v01 = (Path(args.oracle_v01).expanduser().resolve()
                  if args.oracle_v01 else flat / "experiment_somafuzz_v01_audit.py")
    out = Path(args.out).expanduser().resolve()
    prereg = (Path(args.prereg).expanduser().resolve() if args.prereg
              else out.with_name(out.stem + ".preregistration.json"))
    if args.prior_ledger_dir:
        prior_dir = Path(args.prior_ledger_dir).expanduser().resolve()
    else:
        prior_dir = flat.parent.parent / ".soma-colab-runtime" / "wave338-recovery"
    return {
        "flat_dir": flat, "tasks_v01": tasks_v01, "tasks_v02": tasks_v02,
        "benchmark": benchmark, "engine": engine,
        "oracle_v0": oracle_v0, "oracle_v01": oracle_v01,
        "v47_bundle": benchmark.parent / "soma_v47_ternary_44skill.soma_cascade",
        "teacher_carts": benchmark.parent / "teacher_carts",
        "out": out, "preregistration": prereg,
        "ledger": out.with_name(out.stem + ".ledger.jsonl"),
        "checkpoint": out.with_name(out.stem + ".checkpoint.json"),
        "prior_ledger_dir": prior_dir,
    }


# --------------------------------------------------------------------------- #
# Panel and prompt construction
# --------------------------------------------------------------------------- #
def build_panel(doc_v01: dict, doc_v02: dict) -> Tuple[List[dict], Dict[str, dict], List[str]]:
    """Validate the 40-task graph panel and return (panel entries, docs, problems)."""
    problems: List[str] = []
    docs = {"v01": doc_v01, "v02": doc_v02}
    entries: List[dict] = []
    for ver, doc in (("v01", doc_v01), ("v02", doc_v02)):
        g = [t for t in doc.get("tasks", []) if t.get("family") == FAMILY]
        if len(g) != N_VERSION_EXPECTED[ver]:
            problems.append(f"{ver}: {len(g)} {FAMILY} tasks, expected {N_VERSION_EXPECTED[ver]}")
        issue_ids = sorted({t["issue_id"] for t in g})
        if tuple(issue_ids) != GRAPH_ISSUES_BY_VERSION[ver]:
            problems.append(f"{ver}: graph issue ids {issue_ids} != {list(GRAPH_ISSUES_BY_VERSION[ver])}")
        for t in g:
            tid = t["task_id"]
            kind = GRAPH_ISSUE_KIND.get(t["issue_id"])
            if kind is None:
                problems.append(f"{tid}: no graph oracle kind")
            expected_tpl = TEMPLATE_KIND.get(t.get("template_id"))
            if expected_tpl != kind:
                problems.append(f"{tid}: template_id {t.get('template_id')!r} -> "
                                f"{expected_tpl!r} != oracle kind {kind!r}")
            if t.get("verifier", {}).get("kind") != "c99_fenced_harness":
                problems.append(f"{tid}: verifier kind != c99_fenced_harness")
            if int(t.get("max_new_tokens", -1)) != MAX_NEW_TOKENS:
                problems.append(f"{tid}: max_new_tokens {t.get('max_new_tokens')} != {MAX_NEW_TOKENS}")
            if t.get("system_prompt_id") != "GRAPH_SYS":
                problems.append(f"{tid}: system_prompt_id {t.get('system_prompt_id')!r} != GRAPH_SYS")
            if sha256_text(t.get("prompt", "")) != t.get("prompt_sha256"):
                problems.append(f"{tid}: prompt_sha256 mismatch")
            entries.append({
                "task_id": tid, "version": ver, "issue_id": t["issue_id"],
                "rung": t["rung"], "entry_function": t["entry_function"],
                "signature": t["signature"], "template_id": t.get("template_id"),
                "oracle_kind": kind,
                "variant": "silent" if t["rung"] == "silent_change" else "normal",
                "prompt_sha256": t.get("prompt_sha256"),
            })
    entries.sort(key=lambda e: (0 if e["version"] == "v01" else 1, e["issue_id"],
                                RUNG_ORDER.index(e["rung"])))
    if len(entries) != N_TASKS_EXPECTED:
        problems.append(f"panel has {len(entries)} tasks, expected {N_TASKS_EXPECTED}")
    if len({e["task_id"] for e in entries}) != len(entries):
        problems.append("duplicate task ids in panel")
    rung_counts = Counter(e["rung"] for e in entries)
    if dict(rung_counts) != N_RUNG_EXPECTED:
        problems.append(f"rung counts {dict(rung_counts)} != {N_RUNG_EXPECTED}")
    if len({e["issue_id"] for e in entries}) != N_ISSUES_EXPECTED:
        problems.append(f"panel has {len({e['issue_id'] for e in entries})} issues, expected {N_ISSUES_EXPECTED}")
    # one task metadata table, shared by clients
    return entries, docs, problems


def panel_sha256(entries: Sequence[dict]) -> str:
    return canonical_json_sha256([
        {k: e[k] for k in ("task_id", "version", "issue_id", "rung", "oracle_kind",
                           "variant", "prompt_sha256")}
        for e in entries
    ])


def prompt_suffix_for(arm: str) -> Optional[str]:
    return ARM_SPECS[arm]["suffix"]


def user_prompt_for(arm: str, task: dict) -> str:
    suffix = prompt_suffix_for(arm)
    if not suffix:
        return task["prompt"]
    return task["prompt"] + "\n\n" + suffix


def arm_texts_for(entries: Sequence[dict], docs: Dict[str, dict], fmt) -> Dict[str, List[str]]:
    """Formatted chat texts for every arm x panel task, in panel order."""
    by_id = {}
    for doc in docs.values():
        for t in doc["tasks"]:
            if t.get("family") == FAMILY:
                by_id[t["task_id"]] = t
    out: Dict[str, List[str]] = {}
    for arm in ARM_ORDER:
        texts = []
        for e in entries:
            t = by_id[e["task_id"]]
            texts.append(fmt(t["system_prompt"], user_prompt_for(arm, t)))
        out[arm] = texts
    return out


def suffix_stats() -> Dict[str, Any]:
    out = {}
    for arm in ARM_ORDER:
        s = prompt_suffix_for(arm)
        if s is None:
            out[arm] = {"present": False, "chars": 0, "words": 0, "sha256": None}
        else:
            out[arm] = {
                "present": True, "chars": len(s), "words": len(s.split()),
                "sha256": sha256_text(s),
                "proxy_tokens": len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)),
            }
    return out


# --------------------------------------------------------------------------- #
# Oracle module loading + corpus construction (CPU; no torch)
# --------------------------------------------------------------------------- #
def load_oracle_modules(paths: Dict[str, Optional[Path]]):
    """Load sfv0 + sfv1 exactly as the SomaFuzz audits do (stdlib only)."""
    flat = str(paths["oracle_v0"].parent)
    if flat not in sys.path:
        sys.path.insert(0, flat)
    for name, path in (("experiment_somafuzz_v0", paths["oracle_v0"]),
                       ("experiment_somafuzz_v01_audit", paths["oracle_v01"])):
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {name} from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    sfv0 = sys.modules["experiment_somafuzz_v0"]
    sfv1 = sys.modules["experiment_somafuzz_v01_audit"]
    return sfv0, sfv1


def build_oracle_tasks(entries: Sequence[dict], docs: Dict[str, dict], sfv1,
                       n_random: int) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], list]]:
    """Build the 40 SomaFuzz AuditTask entries, reusing the v0.1 graph generators.

    Seed formula is exactly the SomaFuzz v0.1/v0.2 build_tasks formula:
        "%d:%s:%s" % (DEFAULT_SEED, issue_id, variant)
    so the corpora are the same used by the consumed v0.1/v0.2 graph audits.
    """
    by_id = {}
    for doc in docs.values():
        for t in doc["tasks"]:
            if t.get("family") == FAMILY:
                by_id[t["task_id"]] = t
    cache: Dict[Tuple[str, str], list] = {}
    out: Dict[str, Any] = {}
    for e in entries:
        t = by_id[e["task_id"]]
        tid = e["task_id"]
        kind = e["oracle_kind"]
        variant = e["variant"]
        ck = (e["issue_id"], variant)
        if ck not in cache:
            rng = random.Random("%d:%s:%s" % (sfv1.DEFAULT_SEED, e["issue_id"], variant))
            cases = sfv1.make_cases(kind, variant, rng, n_random)
            for args, _tag in cases:
                sfv1.oracle(kind, variant, args)  # oracle must accept every generated case
            cache[ck] = cases
        out[tid] = sfv1.AuditTask(
            task_id=tid, family=FAMILY, issue_id=e["issue_id"], rung=e["rung"],
            entry_function=t["entry_function"], signature=t["signature"],
            kind=kind, variant=variant, cases=cache[ck],
            proto=t["signature"] + ";",
            body=sfv1.driver_body(kind, t["entry_function"]),
        )
    return out, cache


def oracle_corpus_summary(cache: Dict[Tuple[str, str], list]) -> Dict[str, Any]:
    rows = []
    for (issue_id, variant), cases in sorted(cache.items()):
        rows.append({
            "issue_id": issue_id, "variant": variant,
            "n_cases": len(cases),
            "n_boundary": sum(1 for _a, tag in cases if tag != "rand"),
            "n_random": sum(1 for _a, tag in cases if tag == "rand"),
            "first_tags": [tag for _a, tag in cases[:3]],
        })
    return {
        "seed": ORACLE_SEED, "n_random": ORACLE_N_RANDOM,
        "n_corpora": len(rows), "distinct_cases": sum(r["n_cases"] for r in rows),
        "per_arm_cases": N_ORACLE_CASES_PER_ARM_EXPECTED,
        "corpora": rows,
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
                                    "-fno-sanitize-recover=all", "-Wno-implicit-function-declaration"],
                                   sanitizer=True))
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


# --------------------------------------------------------------------------- #
# Verify error classifier (same coarse classes as the Succession evaluators)
# --------------------------------------------------------------------------- #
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
# CPU preflight
# --------------------------------------------------------------------------- #
THIRD_PARTY_IMPORTS = {"numpy", "torch", "sklearn", "transformers", "datasets"}


def local_import_closure(benchmark_path: Path, flat_dir: Path) -> Tuple[List[Path], List[str]]:
    """Transitively walk absolute imports among flat-sibling .py files."""
    seen: Dict[str, Path] = {}
    missing: List[str] = []
    todo: List[Path] = [benchmark_path]
    while todo:
        p = todo.pop()
        if not p.exists():
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            missing.append(f"cannot parse {p.name}: {type(e).__name__}: {e}")
            continue
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in seen:
                    continue
                if m in sys.stdlib_module_names or m in THIRD_PARTY_IMPORTS or m == "__future__":
                    continue
                cand = flat_dir / (m + ".py")
                if cand.exists():
                    seen[m] = cand
                    todo.append(cand)
                else:
                    missing.append(f"{p.name}: missing local module {m}.py (looked in {flat_dir})")
    return sorted(seen.values()), sorted(set(missing))


def _prior_evidence(paths: Dict[str, Optional[Path]], entries: Sequence[dict]) -> Dict[str, Any]:
    """Optional read-only look at the consumed ledgers (not needed for the run)."""
    d = paths.get("prior_ledger_dir")
    out: Dict[str, Any] = {"available": False}
    if d is None or not Path(d).is_dir():
        return out
    found = {}
    for ver, fn in (("v01", "succession_v01_results.ledger.jsonl"),
                    ("v02", "succession_v02_results.ledger.jsonl")):
        p = Path(d) / fn
        if not p.is_file():
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        g = [r for r in rows if r.get("family") == FAMILY]
        if not g:
            continue
        found[ver] = {
            "path": str(p), "sha256": sha256_file(p), "n_graph_tasks": len(g),
            "final_pass": sum(1 for r in g if r.get("pass")),
            "stage1_pass": sum(1 for r in g if r.get("stage1_pass")),
            "stage1_pass_task_ids": [r["task_id"] for r in g if r.get("stage1_pass")],
            "routed_arm_stage1_values": sorted({r.get("routed_arm_stage1") for r in g}),
            "final_pass_by_rung": dict(Counter(r["rung"] for r in g if r.get("pass"))),
        }
    if found:
        out = {"available": True, "versions": found,
               "note": "read-only context; these consumed results are NOT used as the baseline score of this run"}
    return out


def preflight(paths: Dict[str, Optional[Path]], args: argparse.Namespace) -> Tuple[Dict[str, Any], List[str]]:
    """File/hash/schema/oracle checks.  Never imports torch and never loads a model."""
    info: Dict[str, Any] = {}
    problems: List[str] = []
    flat = paths["flat_dir"]
    if flat is None or not flat.is_dir():
        return info, [f"flat sibling directory not found: {flat}"]
    for key in ("tasks_v01", "tasks_v02", "benchmark", "engine", "v47_bundle",
                "oracle_v0", "oracle_v01"):
        p = paths[key]
        if p is None or not p.is_file():
            problems.append(f"missing {key}: {p}")
    tc = paths["teacher_carts"]
    if tc is None or not tc.is_dir():
        problems.append(f"missing teacher_carts dir: {tc}")
    else:
        for fn in TEACHER_CART_SHA256:
            if not (tc / fn).is_file():
                problems.append(f"missing teacher cart: {tc / fn}")
    if problems:
        return info, problems

    # --- manifest identities and graph-panel validation ---------------------
    try:
        doc_v01 = _read_json(paths["tasks_v01"])
        doc_v02 = _read_json(paths["tasks_v02"])
    except Exception as e:  # noqa: BLE001
        return info, [f"cannot parse tasks JSON: {type(e).__name__}: {e}"]
    info["v01_tasks_file_sha256"] = sha256_file(paths["tasks_v01"])
    info["v02_tasks_file_sha256"] = sha256_file(paths["tasks_v02"])
    info["v01_tasks_canonical_sha256"] = canonical_json_sha256(doc_v01)
    info["v02_tasks_canonical_sha256"] = canonical_json_sha256(doc_v02)
    if info["v01_tasks_file_sha256"] != V01_TASKS_FILE_SHA256:
        problems.append(f"v01 tasks file sha != {V01_TASKS_FILE_SHA256}")
    if info["v02_tasks_file_sha256"] != V02_TASKS_FILE_SHA256:
        problems.append(f"v02 tasks file sha != {V02_TASKS_FILE_SHA256}")
    if info["v01_tasks_canonical_sha256"] != V01_TASKS_CANONICAL_SHA256:
        problems.append("v01 tasks canonical sha mismatch")
    if info["v02_tasks_canonical_sha256"] != V02_TASKS_CANONICAL_SHA256:
        problems.append("v02 tasks canonical sha mismatch")
    entries, docs, pproblems = build_panel(doc_v01, doc_v02)
    problems.extend("panel: " + x for x in pproblems)
    info["panel"] = {
        "n_tasks": len(entries), "n_issues": len({e["issue_id"] for e in entries}),
        "n_versions": dict(Counter(e["version"] for e in entries)),
        "rung_counts": dict(Counter(e["rung"] for e in entries)),
        "issue_ids": sorted({e["issue_id"] for e in entries}),
        "panel_sha256": panel_sha256(entries),
        "task_ids": [e["task_id"] for e in entries],
    }

    # --- benchmark/engine/bundle/teacher identities -------------------------
    for key, fn, expected in (
        ("benchmark", "benchmark_sha256", BENCHMARK_SHA256),
        ("engine", "engine_sha256", ENGINE_SHA256),
        ("v47_bundle", "v47_bundle_sha256", V47_BUNDLE_SHA256),
    ):
        got = sha256_file(paths[key])
        info[fn] = got
        if got != expected:
            problems.append(f"{key} sha256 {got} != {expected}")
    if not info["engine_sha256"].startswith(ENGINE_SHA_PREFIX):
        problems.append(f"engine sha does not start with {ENGINE_SHA_PREFIX}")

    tc_info = {}
    for fn, exp in TEACHER_CART_SHA256.items():
        got = sha256_file(paths["teacher_carts"] / fn)
        tc_info[fn] = got
        if got != exp:
            problems.append(f"teacher cart sha mismatch {fn}: {got} != {exp}")
    info["teacher_cart_sha256"] = tc_info

    # --- SomaFuzz oracle module identities ---------------------------------
    for key, expected in (("oracle_v0", SFV0_SHA256), ("oracle_v01", SFV1_SHA256)):
        got = sha256_file(paths[key])
        info[key + "_sha256"] = got
        if got != expected:
            problems.append(f"{key} sha256 {got} != {expected}")

    # --- flat-sibling import closure of the benchmark ----------------------
    closure, dmissing = local_import_closure(paths["benchmark"], flat)
    info["local_dependency_count"] = len(closure)
    info["local_dependency_missing"] = dmissing
    problems.extend("dependency: " + x for x in dmissing)

    # --- oracle modules load; selftests; graph corpora ---------------------
    try:
        sfv0, sfv1 = load_oracle_modules(paths)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = sfv1.run_selftests()
        selftest_line = (buf.getvalue().strip().splitlines() or [""])[-1]
        info["oracle_selftest"] = {"rc": int(rc), "last_line": selftest_line}
        if rc != 0:
            problems.append("SomaFuzz v0.1 oracle selftests did not pass")
        otasks, ocache = build_oracle_tasks(entries, docs, sfv1, args.oracle_n_random)
        info["oracle"] = oracle_corpus_summary(ocache)
        total_cases = sum(len(v) for v in ocache.values())
        if len(ocache) != N_CORPORA_EXPECTED:
            problems.append(f"oracle corpora {len(ocache)} != {N_CORPORA_EXPECTED}")
        if total_cases <= 0:
            problems.append("oracle corpus is empty")
        if args.oracle_n_random == ORACLE_N_RANDOM and int(info["oracle"]["per_arm_cases"]) != N_ORACLE_CASES_PER_ARM_EXPECTED:
            problems.append("unexpected per-arm oracle case count")
        info["oracle"]["n_task_oracles"] = len(otasks)
        info["oracle"]["selftest_last_line"] = selftest_line
    except Exception as e:  # noqa: BLE001
        problems.append(f"oracle build failed: {type(e).__name__}: {e}")
        sfv0 = sfv1 = None

    # --- prompt appendix metadata (no tokenizer loaded) --------------------
    info["prompt_suffix_stats"] = suffix_stats()
    info["arms"] = [{"arm": a, "kind": ARM_SPECS[a]["kind"], "cart": ARM_SPECS[a]["cart"],
                     "prompt": ARM_SPECS[a]["prompt"], "description": ARM_SPECS[a]["description"]}
                    for a in ARM_ORDER]
    info["gate"] = GATE_CRITERIA

    # --- compilers ----------------------------------------------------------
    info["gcc"] = shutil.which("gcc") or shutil.which("cc")
    info["clang"] = shutil.which("clang") or shutil.which("cc")
    info["gcc15"] = shutil.which("gcc-15") or (
        "/opt/homebrew/bin/gcc-15" if Path("/opt/homebrew/bin/gcc-15").exists() else None)
    if not info["gcc"]:
        problems.append("no gcc/cc on PATH (verify_c99_fenced needs a C compiler)")
    if not info["clang"]:
        problems.append("no clang on PATH (oracle audit sanitizer build needs clang)")
    if sfv0 is not None:
        modes = discover_audit_modes(sfv0)
        info["audit_modes"] = [m.name for m in modes]
        info["audit_modes_info"] = compiler_info(modes)
        if not any(not m.sanitizer for m in modes):
            problems.append("no value compiler mode available for the oracle audit")
        if not any(m.sanitizer for m in modes):
            problems.append("no sanitizer compiler mode available for the oracle audit")

    # --- optional consumed-ledger context ----------------------------------
    if not args.no_prior_check:
        info["prior_evidence"] = _prior_evidence(paths, entries)

    return info, problems


# --------------------------------------------------------------------------- #
# Dry-run report / protocol
# --------------------------------------------------------------------------- #
def print_dry_run_report(info: Dict[str, Any], problems: Sequence[str], args) -> None:
    print("=" * 92)
    print("CAPABILITY COMPILER v0 (graph_bfs_c99) -- CPU DRY RUN / PREFLIGHT")
    print("no torch import, no model load, no token generated, no GPU")
    print("=" * 92)
    print(f"panel: {info.get('panel', {}).get('n_tasks')} tasks, "
          f"{info.get('panel', {}).get('n_issues')} issues, "
          f"rungs={info.get('panel', {}).get('rung_counts')}")
    print(f"panel sha256: {info.get('panel', {}).get('panel_sha256')}")
    print(f"tasks v01 sha: {info.get('v01_tasks_file_sha256')}")
    print(f"tasks v02 sha: {info.get('v02_tasks_file_sha256')}")
    print(f"benchmark sha: {info.get('benchmark_sha256')}")
    print(f"engine sha:    {info.get('engine_sha256')}")
    print(f"v47 bundle sha:{info.get('v47_bundle_sha256')}")
    print(f"oracle v0 sha: {info.get('oracle_v0_sha256')} | oracle v01 sha: {info.get('oracle_v01_sha256')}")
    o = info.get("oracle") or {}
    print(f"oracle: {o.get('n_corpora')} corpora, {o.get('distinct_cases')} distinct cases, "
          f"per-arm task-corpus total {o.get('per_arm_cases')}, seed={o.get('seed')}, "
          f"n_random={o.get('n_random')}")
    print(f"oracle selftest: {info.get('oracle_selftest')}")
    print(f"gcc={info.get('gcc')} clang={info.get('clang')} gcc15={info.get('gcc15')}")
    print(f"audit modes: {info.get('audit_modes')}")
    for m in info.get("audit_modes_info", []):
        print(f"  {m['mode']}: {m['cc']} | {m['version']}")
    print("arms:")
    for a in info.get("arms", []):
        print(f"  {a['arm']:<24} cart={a['cart']:<16} prompt={a['prompt']:<10} {a['description']}")
    print("prompt appendix word counts (control is length-matched to the prompt interventions):")
    for arm, st in (info.get("prompt_suffix_stats") or {}).items():
        print(f"  {arm:<24} words={st['words']:<4} chars={st['chars']:<4} sha={str(st['sha256'])[:12]}")
    pe = info.get("prior_evidence") or {}
    if pe.get("available"):
        for ver, v in pe["versions"].items():
            print(f"prior consumed {ver}: graph n={v['n_graph_tasks']} final_pass={v['final_pass']} "
                  f"stage1_pass={v['stage1_pass']} routes={v['routed_arm_stage1_values']}")
    else:
        print("prior consumed ledgers not present (optional); prior numbers are pinned in the design note.")
    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for p in problems:
            print("  - " + p)
    else:
        print("\nPREFLIGHT OK: no problems.")
    print("next (after review): --yes-run-gpu  (one pre-registered pass; refuses to overwrite)\n")


def build_protocol(info: Dict[str, Any], args) -> Dict[str, Any]:
    return {
        "schema": PROTOCOL_SCHEMA, "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION, "written_utc": utcnow(),
        "status": "DESIGN_ONLY_CPU_PREFLIGHT_NO_GPU_RUN",
        "exploratory_only": EXPLORATORY_ONLY, "generalisation_claim": GENERALISATION_CLAIM,
        "panel": info.get("panel"),
        "baseline_policy": {
            "policy_id": "v412-stage1-greedy-graph",
            "host": HOST_1P5B, "cart": FROZEN_ROUTE, "route": FROZEN_ROUTE,
            "routing_fixed": True,
            "router_refit": False,
            "why_fixed_route": "all 40 graph tasks had routed_arm_stage1 == graph_bfs_c99 in the "
                               "consumed v0.1/v0.2 ledgers; the probe does not refit the 44-arm router",
            "greedy": True, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
            "retry": None, "stage2": None,
            "stage1_state": "frozen v4.12 1.5B: quantize_spine_asym_4bit_inplace(64); "
                            "O1MaskWrapper(sink=4, win=128, non-full layers "
                            "{0,4,8,12,16,20,24,n_layers-1}); SVD-orthogonal DoRA cart; fp16 arms raw",
            "prior_context_only": (
                "consumed ledger: v0.1 stage1 greedy pass 1/20 (SX1-05/invariant); "
                "v0.2 stage1 greedy pass 0/20; full v4.12 cascade accepted 12/40 graph tasks, "
                "and SomaFuzz found all 12 accepted graph answers oracle-clean (6/6 + 6/6). "
                "These are context, NOT the baseline score of this run."
            ),
        },
        "arms": [
            {"arm": a, "kind": ARM_SPECS[a]["kind"], "cart": ARM_SPECS[a]["cart"],
             "prompt_mode": ARM_SPECS[a]["prompt"],
             "suffix": ARM_SPECS[a]["suffix"],
             "suffix_sha256": (sha256_text(ARM_SPECS[a]["suffix"])
                               if ARM_SPECS[a]["suffix"] else None),
             "description": ARM_SPECS[a]["description"]}
            for a in ARM_ORDER
        ],
        "prompt_suffix_stats": info.get("prompt_suffix_stats"),
        "oracle": info.get("oracle"),
        "oracle_inputs": {
            "module_v0_sha256": SFV0_SHA256, "module_v01_sha256": SFV1_SHA256,
            "seed": ORACLE_SEED, "n_random": ORACLE_N_RANDOM,
            "note": "SomaFuzz v0.1 graph oracle/generators; same DEFAULT_SEED and n_random "
                    "as the v0.1/v0.2 graph audits. Prompt-spec oracle, never harness_c.",
            "verdict": "CLEAN iff no value mismatch/timeout/crash/sanitizer report in "
                       "clang_O2, gcc*_O2 and clang_san modes (same as SomaFuzz v0.1).",
        },
        "gate": GATE_CRITERIA,
        "expected_compute": {
            "gpu": "5 arms x 40 tasks = 200 greedy sequences, max 220 new tokens each, "
                   "Qwen2.5-Coder-1.5B T4: expected ~4-8 min wall including model load and "
                   "prepare_cascade (~0.15-0.35 Colab compute units); budget ceiling <0.5 CU",
            "cpu": "preflight seconds-minutes; oracle audit only harness-accepted answers "
                   "(baseline 1 expected; hard ceiling 200), each 3 compiler modes x <=225 cases "
                   "per task corpus; budget ~<10 min CPU",
            "no_gpu_run_in_this_deliverable": True,
        },
        "fresh_replication_required": (
            "A PASS is only a dev-screen gate. A capability claim requires a FRESH, newly minted "
            "graph_bfs panel (new seed; not v0.1/v0.2 task or prompt copies), pre-registered and "
            "evaluated by the same gate before any claim."
        ),
        "limitations": LIMITATIONS,
        "inputs": {
            "v01_tasks_sha256": V01_TASKS_FILE_SHA256, "v02_tasks_sha256": V02_TASKS_FILE_SHA256,
            "benchmark_sha256": BENCHMARK_SHA256, "engine_sha256": ENGINE_SHA256,
            "v47_bundle_sha256": V47_BUNDLE_SHA256,
            "teacher_cart_sha256": TEACHER_CART_SHA256,
        },
    }


def write_protocol(path: Path, info: Dict[str, Any], args) -> None:
    proto = build_protocol(info, args)
    atomic_write_json(path, proto)
    print(f"[CC-GRAPH-V0] protocol written: {path} sha256={sha256_file(path)}")


# --------------------------------------------------------------------------- #
# Optional CPU reference check (all 40 references -> oracle in audit modes)
# --------------------------------------------------------------------------- #
def do_reference_check(paths, args) -> int:
    doc1 = _read_json(paths["tasks_v01"])
    doc2 = _read_json(paths["tasks_v02"])
    entries, docs, problems = build_panel(doc1, doc2)
    if problems:
        for p in problems:
            print("PANEL PROBLEM:", p)
        return 1
    sfv0, sfv1 = load_oracle_modules(paths)
    otasks, ocache = build_oracle_tasks(entries, docs, sfv1, args.oracle_n_random)
    modes = discover_audit_modes(sfv0)
    by_id = {}
    for doc in docs.values():
        for t in doc["tasks"]:
            if t.get("family") == FAMILY:
                by_id[t["task_id"]] = t
    tmp_root = Path(tempfile.mkdtemp(prefix="cc_graph_v0_refcheck_"))
    rows = []
    t0 = time.time()
    try:
        for i, e in enumerate(entries, 1):
            tid = e["task_id"]
            t = otasks[tid]
            cases_text = sfv0.cases_to_text(t.cases)
            code = sfv0.candidate_code(by_id[tid]["reference_solution_c"])
            rec = sfv1.evaluate_code(t, code, "reference", "succession task reference_solution_c",
                                     modes, tmp_root, args.oracle_timeout, cases_text)
            rows.append({"task_id": tid, "issue_id": e["issue_id"], "rung": e["rung"],
                         "verdict": rec["verdict"], "n_cases": rec["n_cases"],
                         "value_fail_count": rec.get("value_fail_count", 0),
                         "compiled_modes": rec.get("compiled_modes", []),
                         "sanitizer_covered": rec.get("sanitizer_covered")})
            print(f"[refcheck {i:2d}/{len(entries)}] {tid:<16} {e['oracle_kind']:<16} "
                  f"{rec['verdict']} cases={rec['n_cases']}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    counts = dict(Counter(r["verdict"] for r in rows))
    out = {
        "schema": "soma.capability_compiler.graph.v0.reference_check/1",
        "created_utc": utcnow(), "exploratory_only": True,
        "n_tasks": len(rows), "verdict_counts": counts,
        "all_clean": counts.get("CLEAN", 0) == len(rows),
        "seconds": round(time.time() - t0, 2),
        "modes": [m.name for m in modes],
        "rows": rows,
        "note": "CPU-only oracle check of the task reference_solution_c (not a candidate run).",
    }
    p = paths["out"].with_name(paths["out"].stem + ".reference_check.json")
    atomic_write_json(p, out)
    print(f"[CC-GRAPH-V0] reference check: {counts} all_clean={out['all_clean']} -> {p}")
    return 0 if out["all_clean"] else 2


# --------------------------------------------------------------------------- #
# Benchmark import (GPU run only)
# --------------------------------------------------------------------------- #
def import_benchmark(benchmark_path: Path, engine_path: Path):
    for d in (str(engine_path.parent), str(benchmark_path.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "cc_graph_v0_wave338_corrected_benchmark"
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
# Statistics used by the gate (copied shapes from the Succession evaluator)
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


# --------------------------------------------------------------------------- #
# Scoring + gate
# --------------------------------------------------------------------------- #
def build_scoring(entries: Sequence[dict], attempts: Dict[str, Dict[str, dict]],
                  oracle_verdicts: Dict[Tuple[str, str], dict]) -> Dict[str, Any]:
    """Build per-arm summaries, paired tables and the pre-registered gate verdict."""
    tids = [e["task_id"] for e in entries]
    per_arm: Dict[str, Any] = {}
    clean_vec: Dict[str, List[int]] = {}
    false_vec: Dict[str, List[int]] = {}
    for arm in ARM_ORDER:
        solve = []
        accepted_ids = []
        false_ids = []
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
            "accepted": len(accepted_ids),
            "oracle_clean_solves": len(solve),
            "false_accepts": len(false_ids),
            "oracle_verdicts": dict(verdicts),
            "accepted_task_ids": accepted_ids,
            "clean_solve_task_ids": solve,
            "false_accept_task_ids": false_ids,
        }
        clean_vec[arm] = [1 if tid in solve else 0 for tid in tids]
        false_vec[arm] = [1 if tid in false_ids else 0 for tid in tids]

    paired = {}
    for ref in ("B0_baseline", "C0_prompt_neutral"):
        for arm in ARM_ORDER:
            if arm == ref:
                continue
            key = f"{arm}__vs__{ref}"
            tbl = paired_table(clean_vec[ref], clean_vec[arm])
            tbl["losses_other_vs_base"] = tbl["base_pass_other_fail"]
            tbl["wins_other_vs_base"] = tbl["base_fail_other_pass"]
            tbl["new_false_accepts_other_vs_base"] = sorted(
                t for t in tids if (t in per_arm[arm]["false_accept_task_ids"]
                                    and t not in per_arm[ref]["false_accept_task_ids"]))
            paired[key] = tbl

    gate_checks = {}
    for arm in PROMOTION_PRIORITY:
        s = per_arm[arm]
        tbl = paired[f"{arm}__vs__B0_baseline"]
        tbl_c = paired[f"{arm}__vs__C0_prompt_neutral"]
        is_prompt = arm in PROMPT_INTERVENTIONS
        beats_b0 = s["oracle_clean_solves"] > per_arm["B0_baseline"]["oracle_clean_solves"]
        zero_losses = tbl["losses_other_vs_base"] == 0
        no_new_fa = len(tbl["new_false_accepts_other_vs_base"]) == 0
        beats_c0 = s["oracle_clean_solves"] > per_arm["C0_prompt_neutral"]["oracle_clean_solves"]
        cond = {"beats_baseline_clean_solves": bool(beats_b0),
                "zero_losses_vs_baseline": bool(zero_losses),
                "no_new_false_accepts_vs_baseline": bool(no_new_fa),
                "prompt_intervention": bool(is_prompt)}
        if is_prompt:
            cond["beats_neutral_control_clean_solves"] = bool(beats_c0)
        passed = bool(beats_b0 and zero_losses and no_new_fa and ((not is_prompt) or beats_c0))
        gate_checks[arm] = {"conditions": cond, "passes_dev_gate": passed,
                            "oracle_clean_solves": s["oracle_clean_solves"],
                            "baseline_clean_solves": per_arm["B0_baseline"]["oracle_clean_solves"],
                            "control_clean_solves": per_arm["C0_prompt_neutral"]["oracle_clean_solves"],
                            "losses_vs_baseline": tbl["losses_other_vs_base"],
                            "new_false_accepts_vs_baseline": tbl["new_false_accepts_other_vs_base"],
                            "mcnemar_p_vs_baseline": tbl["exact_mcnemar_two_sided_p"],
                            "mcnemar_p_vs_control": tbl_c["exact_mcnemar_two_sided_p"]}

    qualifying = [a for a in PROMOTION_PRIORITY if gate_checks[a]["passes_dev_gate"]]
    selected = qualifying[0] if qualifying else None
    verdict = (GATE_CRITERIA["pass_verdict"] if selected
               else GATE_CRITERIA["null_verdict"])
    return {
        "per_arm": per_arm,
        "paired": paired,
        "gate": {
            "criteria": GATE_CRITERIA,
            "per_intervention": gate_checks,
            "qualifying_interventions": qualifying,
            "selected_intervention": selected,
            "verdict": verdict,
            "fresh_replication_required": True,
            "claim_scope": ("EXPLORATORY DEV ONLY: PASS only unlocks a fresh replication; "
                            "no capability/generalisation claim is licensed by this screen."),
        },
        "wilson_95": {arm: wilson_interval(per_arm[arm]["oracle_clean_solves"], len(tids))
                      for arm in ARM_ORDER},
    }


# --------------------------------------------------------------------------- #
# Pure-CPU selftest of the gate / prompt / panel logic
# --------------------------------------------------------------------------- #
def run_selftests() -> int:
    ok = 0
    total = 0

    def chk(cond, name):
        nonlocal ok, total
        total += 1
        if cond:
            ok += 1
        else:
            print("SELFTEST FAIL:", name)

    # gate logic on synthetic per-task vectors
    def mk(entries, clean_by_arm, acc_by_arm=None):
        attempts = {a: {e["task_id"]: {"accepted": bool(clean_by_arm[a][i]),
                                      "tokens": 0, "seconds": 0.0} for i, e in enumerate(entries)}
                    for a in ARM_ORDER}
        if acc_by_arm:
            for a in ARM_ORDER:
                for i, e in enumerate(entries):
                    attempts[a][e["task_id"]]["accepted"] = bool(acc_by_arm[a][i])
        tids = [e["task_id"] for e in entries]
        ov = {}
        for a in ARM_ORDER:
            for i, tid in enumerate(tids):
                if acc_by_arm is not None and not acc_by_arm[a][i]:
                    continue
                ov[(a, tid)] = {"verdict": "CLEAN" if clean_by_arm[a][i] else "VALUE_WRONG"}
        return attempts, ov

    E = [{"task_id": f"T{i}", "version": "v01", "issue_id": f"I{i}", "rung": "base",
          "oracle_kind": "has_cycle", "variant": "normal", "prompt_sha256": ""} for i in range(6)]
    zero = [0, 0, 0, 0, 0, 0]
    one = [1, 0, 0, 0, 0, 0]
    two = [1, 1, 0, 0, 0, 0]
    # no intervention beats baseline -> NO_GO
    att, ov = mk(E, {"B0_baseline": one, "C0_prompt_neutral": zero,
                     "I1_boundary_checklist": one, "I2_self_plan": zero, "I3_alt_arm": zero})
    sc = build_scoring(E, att, ov)
    chk(sc["gate"]["verdict"] == GATE_CRITERIA["null_verdict"], "tie -> NO_GO")
    # I1 gains one with zero losses and beats control -> PASS
    att, ov = mk(E, {"B0_baseline": one, "C0_prompt_neutral": one,
                     "I1_boundary_checklist": two, "I2_self_plan": zero, "I3_alt_arm": zero})
    sc = build_scoring(E, att, ov)
    chk(sc["gate"]["selected_intervention"] == "I1_boundary_checklist", "I1 pass")
    chk(sc["gate"]["verdict"] == GATE_CRITERIA["pass_verdict"], "PASS verdict")
    # one loss -> fail
    a = [0, 0, 1, 1, 0, 0]
    b = [1, 0, 1, 1, 0, 0]
    att, ov = mk(E, {"B0_baseline": b, "C0_prompt_neutral": zero,
                     "I1_boundary_checklist": a, "I2_self_plan": zero, "I3_alt_arm": zero})
    sc = build_scoring(E, att, ov)
    chk(not sc["gate"]["per_intervention"]["I1_boundary_checklist"]["passes_dev_gate"], "loss blocks")
    # beats baseline but not control -> prompt intervention blocked; routing can pass on baseline
    att, ov = mk(E, {"B0_baseline": one, "C0_prompt_neutral": two,
                     "I1_boundary_checklist": two, "I2_self_plan": zero, "I3_alt_arm": zero})
    sc = build_scoring(E, att, ov)
    chk(not sc["gate"]["per_intervention"]["I1_boundary_checklist"]["passes_dev_gate"],
        "prompt needs to beat control")
    # new false accept blocks
    att, ov = mk(E, {"B0_baseline": one, "C0_prompt_neutral": zero,
                     "I1_boundary_checklist": two, "I2_self_plan": zero, "I3_alt_arm": zero})
    # mark a third task accepted-but-wrong for I1 => false accept
    att["I1_boundary_checklist"]["T5"]["accepted"] = True
    ov[("I1_boundary_checklist", "T5")] = {"verdict": "VALUE_WRONG"}
    sc = build_scoring(E, att, ov)
    chk(not sc["gate"]["per_intervention"]["I1_boundary_checklist"]["passes_dev_gate"],
        "new false accept blocks")
    # prompt suffix word counts are close (control length-matched)
    ws = {a: len(prompt_suffix_for(a).split()) for a in ARM_ORDER if prompt_suffix_for(a)}
    chk(max(ws.values()) - min(ws.values()) <= max(ws.values()) * 0.15, "suffix word counts near-matched")
    chk(suffix_stats()["I1_boundary_checklist"]["sha256"] == sha256_text(CHECKLIST_SUFFIX), "suffix hash")
    chk(len(ARM_ORDER) == 5 and set(ARM_ORDER) == set(ARM_SPECS), "five arms")
    # required gate semantics present
    chk("zero losses" in GATE_CRITERIA["pass_condition"], "gate text")
    print(f"Capability Compiler graph v0 selftests: {ok}/{total} passed")
    return 0 if ok == total else 1


# --------------------------------------------------------------------------- #
# The single GPU pass
# --------------------------------------------------------------------------- #
def run_gpu(paths: Dict[str, Optional[Path]], args: argparse.Namespace,
            info: Dict[str, Any]) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[CC-GRAPH-V0] --yes-run-gpu needs a GPU torch environment, but importing torch "
            f"failed: {type(e).__name__}: {e}. Nothing was run.")
    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise SystemExit("[CC-GRAPH-V0] --yes-run-gpu given but CUDA is unavailable; refusing "
                         "to run the model pass on CPU. Nothing was run.")

    out_path = paths["out"]
    prereg_path = paths["preregistration"]
    checkpoint_path = paths["checkpoint"]
    for p in (out_path, prereg_path, checkpoint_path):
        if p.exists():
            raise SystemExit(
                f"[CC-GRAPH-V0] refusing to run: {p} already exists. This is ONE "
                "pre-registered pass; do not re-roll or overwrite it.")
    t_all = time.time()
    doc_v01 = _read_json(paths["tasks_v01"])
    doc_v02 = _read_json(paths["tasks_v02"])
    entries, docs, pproblems = build_panel(doc_v01, doc_v02)
    if pproblems:
        raise SystemExit("[CC-GRAPH-V0] panel problems: " + "; ".join(pproblems))
    tids = [e["task_id"] for e in entries]
    by_id = {t["task_id"]: t for d in docs.values() for t in d["tasks"]
             if t.get("family") == FAMILY}

    # re-verify identities between preflight and import
    for key, sha in (("benchmark", info["benchmark_sha256"]), ("engine", info["engine_sha256"])):
        if sha256_file(paths[key]) != sha:
            raise SystemExit(f"[CC-GRAPH-V0] {key} sha changed between preflight and import")
    B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    if getattr(B, "verify_c99_fenced", None) is not getattr(eng, "verify_c99_fenced", None):
        raise SystemExit("[CC-GRAPH-V0] B.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")
    verify_c99_fenced = eng.verify_c99_fenced
    if len(B.ARMS) != 44:
        raise SystemExit(f"[CC-GRAPH-V0] B.ARMS has {len(B.ARMS)} arms, expected 44")
    if B.ARMS[32] != FROZEN_ROUTE or ALT_ARM not in B.ARMS:
        raise SystemExit("[CC-GRAPH-V0] expected arm names are not in B.ARMS")
    if not ({FROZEN_ROUTE, ALT_ARM} <= set(FP16_ARMS_EXPECTED)):
        raise SystemExit("[CC-GRAPH-V0] expected fp16 arms changed")

    # oracle module identity + corpora (before any token is generated)
    if sha256_file(paths["oracle_v0"]) != SFV0_SHA256 or sha256_file(paths["oracle_v01"]) != SFV1_SHA256:
        raise SystemExit("[CC-GRAPH-V0] oracle module sha changed since preflight")
    sfv0, sfv1 = load_oracle_modules(paths)
    oracle_tasks, oracle_cache = build_oracle_tasks(entries, docs, sfv1, args.oracle_n_random)
    modes = discover_audit_modes(sfv0)
    if not any(not m.sanitizer for m in modes) or not any(m.sanitizer for m in modes):
        raise SystemExit("[CC-GRAPH-V0] need value and sanitizer compiler modes for the oracle audit")

    # ---- tokenizer, prompt texts, token counts ---------------------------
    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    arm_texts = arm_texts_for(entries, docs, fmt)
    prompt_tokens = {}
    for arm in ARM_ORDER:
        toks = [len(tok(txt, add_special_tokens=False)["input_ids"]) for txt in arm_texts[arm]]
        prompt_tokens[arm] = {"min": min(toks), "max": max(toks),
                              "mean": round(sum(toks) / len(toks), 2), "total": sum(toks),
                              "per_task": toks}
    # guard: prompt-neutral control must be close in token count to I1 (design pre-registration)
    c0m = prompt_tokens["C0_prompt_neutral"]["mean"]
    i1m = prompt_tokens["I1_boundary_checklist"]["mean"]
    if i1m > 0 and abs(c0m - i1m) / i1m > 0.15:
        raise SystemExit(f"[CC-GRAPH-V0] C0 prompt-token mean {c0m} is not within 15% of I1 {i1m}; "
                         "the pre-registered length control is not matched")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

    # ---- pre-registration BEFORE first token -----------------------------
    run_id = "cc-graph-v0-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    script_sha = sha256_file(Path(__file__).resolve())
    registered = utcnow()
    prereg: Dict[str, Any] = {
        "schema": PREREG_SCHEMA, "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION, "run_id": run_id,
        "registered_utc": registered, "exploratory_only": True,
        "generalisation_claim": False,
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "panel": {"n_tasks": len(entries), "n_issues": N_ISSUES_EXPECTED,
                  "rung_counts": dict(Counter(e["rung"] for e in entries)),
                  "panel_sha256": panel_sha256(entries), "task_ids": tids},
        "inputs": {
            "v01_tasks_sha256": info["v01_tasks_file_sha256"],
            "v02_tasks_sha256": info["v02_tasks_file_sha256"],
            "benchmark_sha256": info["benchmark_sha256"], "engine_sha256": info["engine_sha256"],
            "v47_bundle_sha256": info["v47_bundle_sha256"],
            "oracle_v0_sha256": info["oracle_v0_sha256"],
            "oracle_v01_sha256": info["oracle_v01_sha256"],
            "teacher_cart_sha256": info["teacher_cart_sha256"],
        },
        "policy": {
            "policy_id": "v412-stage1-greedy-graph",
            "host": HOST_1P5B, "cart_default": FROZEN_ROUTE, "route_fixed": True,
            "router_refit": False,
            "phase": "Stage-1 greedy only (no retry, no Stage-2)",
            "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
            "state": info.get("policy_state_note", "frozen v4.12 1.5B state (see design note)"),
            "fixed_route_evidence": "all 40 graph tasks routed_arm_stage1 == graph_bfs_c99 in "
                                    "both consumed v0.1/v0.2 ledgers",
        },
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
            "source": "SomaFuzz v0.1 graph oracle/generators (read-only reuse)",
            "seed": ORACLE_SEED, "n_random": args.oracle_n_random,
            "n_corpora": len(oracle_cache),
            "cases_distinct": sum(len(v) for v in oracle_cache.values()),
            "cases_per_arm": sum(len(oracle_tasks[t].cases) for t in tids),
            "verdict_rule": "same as SomaFuzz v0.1: CLEAN iff no VALUE_WRONG/TIMEOUT/CRASH/"
                            "SANITIZER_ONLY/COMPILE_FAIL/DRIVER_TOKEN_MISMATCH in the audit modes",
            "modes": [m.name for m in modes],
            "modes_info": compiler_info(modes),
            "audit_scope": "harness-accepted answers only" if not args.audit_all else "all answers (diagnostic)",
        },
        "gate": GATE_CRITERIA,
        "scoring": {
            "primary": "oracle-clean solves out of 40 (harness accepted AND oracle CLEAN)",
            "false_accept": "harness accepted AND oracle NOT CLEAN",
            "comparators": ["B0_baseline", "C0_prompt_neutral"],
            "paired_tests": "two-sided exact McNemar on clean-solve indicators (descriptive)",
        },
        "environment": {
            "python": sys.version.split()[0], "platform": sys.platform,
            "torch": getattr(torch, "__version__", None), "cuda_device": hw,
            "dtype": str(dtype), "compile_environment": compiler_info(modes),
            "registered_utc": registered,
        },
        "note": "Written BEFORE the first token. One pass only; no re-roll.",
    }
    atomic_write_json(prereg_path, prereg)
    log(f"pre-registered {prereg_path} run_id={run_id} script_sha={script_sha[:12]}")

    # ---- Stage-1 1.5B host (same construction as the frozen evaluator) ----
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

    # ---- exact v4.12 reconstructed bundle state --------------------------
    recovery_dir = (Path(args.recovery_dir).expanduser().resolve() if args.recovery_dir
                    else Path(tempfile.mkdtemp(prefix="cc-graph-v0-recovery-")))
    staging_dir = (Path(args.staging_dir).expanduser().resolve() if args.staging_dir
                   else Path(tempfile.mkdtemp(prefix="cc-graph-v0-staging-")))
    recovery_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    log(f"prepare_cascade(recovery_dir={recovery_dir}, staging_dir={staging_dir}) ...")
    t_prep = time.time()
    p15_map, _p3_map, fp16_arms_prep, prepared_bundle_mb, prepared_bundle_sha = \
        B.prepare_cascade(recovery_dir, staging_dir)
    bundle_path = recovery_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
    if sha256_file(bundle_path) != prepared_bundle_sha:
        raise SystemExit("[CC-GRAPH-V0] prepare_cascade bundle sha mismatch")
    if set(fp16_arms_prep) != FP16_ARMS_EXPECTED:
        raise SystemExit("[CC-GRAPH-V0] prepare_cascade fp16 arms differ from the frozen set")
    log(f"bundle sha={prepared_bundle_sha[:12]} mb={prepared_bundle_mb} "
        f"prep={time.time() - t_prep:.1f}s")

    # ---- load the 44 Stage-1 carts and build the frozen SVD-orthogonal DoRA maps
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
    arm_raws: Dict[str, List[str]] = {}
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
            raws = []
            for row_i, tid in enumerate(tids):
                raw = tok.decode(out[row_i][in_len:], skip_special_tokens=True)
                raws.append(raw)
                task = by_id[tid]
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
                    "raw": raw,
                    "raw_sha256": sha256_text(raw),
                    "ntok": int(out.shape[1]) - in_len,
                    "seconds": round(dt / len(tids) + vdt, 3),
                }
            arm_seconds[arm] = round(time.time() - t_arm, 2)
            arm_tokens[arm] = int(out.shape[1] - in_len) * len(tids)
            arm_raws[arm] = raws
            nacc = sum(1 for t in tids if attempts[arm][t]["accepted"])
            log(f"[arm {arm}] generated {len(tids)} in {dt:.1f}s, accepted={nacc}/{len(tids)}")
            # per-arm checkpoint (not a result; allows inspection if the session dies)
            atomic_write_json(checkpoint_path, {
                "schema": "soma.capability_compiler.graph.v0.checkpoint/1",
                "run_id": run_id, "arms_done": list(ARM_ORDER[:ARM_ORDER.index(arm) + 1]),
                "written_utc": utcnow(),
                "attempts": {a: attempts[a] for a in ARM_ORDER if attempts[a]},
            })

    # ---- oracle audit of harness-accepted answers ------------------------
    tmp_root = Path(tempfile.mkdtemp(prefix="cc_graph_v0_oracle_"))
    oracle_audits: Dict[Tuple[str, str], dict] = {}
    audit_rows: List[dict] = []
    t_aud = time.time()
    try:
        for arm in ARM_ORDER:
            for tid in tids:
                a = attempts[arm][tid]
                if not a["accepted"] and not args.audit_all:
                    continue
                t = oracle_tasks[tid]
                cases_text = sfv0.cases_to_text(t.cases)
                try:
                    rec = sfv1.evaluate_code(t, sfv0.candidate_code(a["raw"]), "candidate",
                                             f"{arm}:{tid}", modes, tmp_root,
                                             args.oracle_timeout, cases_text)
                    verdict = rec["verdict"]
                    oracle_audits[(arm, tid)] = {"verdict": verdict, "n_cases": rec["n_cases"],
                                                 "value_fail_count": rec.get("value_fail_count", 0)}
                    audit_rows.append({
                        "arm": arm, "task_id": tid, "issue_id": t.issue_id, "rung": t.rung,
                        "kind": t.kind, "variant": t.variant, "verdict": verdict,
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
                    audit_rows.append({"arm": arm, "task_id": tid, "verdict": "AUDIT_EXCEPTION",
                                       "error": repr(exc)})
        log(f"oracle audit done: {len(audit_rows)} answer(s) in {time.time() - t_aud:.1f}s")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # ---- score + pre-registered gate -------------------------------------
    scoring = build_scoring(entries, attempts, oracle_audits)
    gate = scoring["gate"]

    # ---- ledger (one row per arm x task) and result ----------------------
    ledger_rows = []
    for arm in ARM_ORDER:
        for e in entries:
            tid = e["task_id"]
            a = attempts[arm][tid]
            ov = oracle_audits.get((arm, tid)) or {}
            ledger_rows.append({
                "schema": LEDGER_SCHEMA, "arm": arm, "task_id": tid,
                "version": e["version"], "issue_id": e["issue_id"], "rung": e["rung"],
                "entry_function": e["entry_function"], "cart": ARM_SPECS[arm]["cart"],
                "prompt_mode": ARM_SPECS[arm]["prompt"],
                "accepted": a["accepted"],
                "verify_error_class": a["verify_error_class"],
                "verify_error": a["verify_error"],
                "oracle_verdict": ov.get("verdict", "NOT_AUDITED"),
                "oracle_clean_solve": bool(a["accepted"] and ov.get("verdict") == "CLEAN"),
                "false_accept": bool(a["accepted"] and ov.get("verdict") not in (None, "CLEAN")),
                "raw": a["raw"], "raw_sha256": a["raw_sha256"],
                "tokens": a["ntok"], "seconds": a["seconds"],
            })
    atomic_write_jsonl(paths["ledger"], ledger_rows)

    per_task = {tid: {arm: {
        "accepted": attempts[arm][tid]["accepted"],
        "oracle_verdict": (oracle_audits.get((arm, tid)) or {}).get("verdict", "NOT_ACCEPTED"),
        "clean_solve": bool((oracle_audits.get((arm, tid)) or {}).get("verdict") == "CLEAN"
                            and attempts[arm][tid]["accepted"]),
        "false_accept": bool(attempts[arm][tid]["accepted"]
                             and (oracle_audits.get((arm, tid)) or {}).get("verdict") not in (None, "CLEAN")),
    } for arm in ARM_ORDER} for tid in tids}

    result: Dict[str, Any] = {
        "schema": SCHEMA, "experiment": EXPERIMENT, "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id, "created_utc": utcnow(),
        "exploratory_only": True, "generalisation_claim": False,
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "preregistration": {"path": str(prereg_path), "sha256": sha256_file(prereg_path),
                            "registered_utc": registered},
        "panel": {"n_tasks": len(entries), "n_issues": N_ISSUES_EXPECTED,
                  "rung_counts": dict(Counter(e["rung"] for e in entries)),
                  "panel_sha256": panel_sha256(entries), "task_ids": tids},
        "arms": {a: {"kind": ARM_SPECS[a]["kind"], "cart": ARM_SPECS[a]["cart"],
                     "prompt_mode": ARM_SPECS[a]["prompt"],
                     "suffix_sha256": (sha256_text(ARM_SPECS[a]["suffix"])
                                       if ARM_SPECS[a]["suffix"] else None),
                     "description": ARM_SPECS[a]["description"]} for a in ARM_ORDER},
        "prompt_token_counts": prompt_tokens,
        "oracle": {
            "seed": ORACLE_SEED, "n_random": args.oracle_n_random,
            "n_corpora": len(oracle_cache),
            "cases_distinct": sum(len(v) for v in oracle_cache.values()),
            "cases_per_arm": sum(len(oracle_tasks[t].cases) for t in tids),
            "modes": [m.name for m in modes], "modes_info": compiler_info(modes),
            "audited_answer_count": len(audit_rows),
            "audit_scope": "harness-accepted only" if not args.audit_all else "all answers (diagnostic)",
        },
        "summary": scoring["per_arm"],
        "wilson_95": scoring["wilson_95"],
        "paired": scoring["paired"],
        "gate": gate,
        "per_task": per_task,
        "oracle_audits": audit_rows,
        "run": {
            "gpu": hw, "torch": getattr(torch, "__version__", None),
            "seconds_total": round(time.time() - t_all, 1),
            "seconds_by_arm": arm_seconds,
            "tokens_by_arm": arm_tokens,
            "audit_seconds": round(time.time() - t_aud, 1),
            "bundle_sha256": prepared_bundle_sha, "bundle_mb": prepared_bundle_mb,
        },
        "artifacts": {"ledger": str(paths["ledger"]), "ledger_sha256": sha256_file(paths["ledger"]),
                      "checkpoint": str(checkpoint_path)},
        "limitations": LIMITATIONS,
        "note": ("EXPLORATORY DEV ONLY on consumed Succession v0.1/v0.2 graph tasks. "
                 "A PASS only unlocks a fresh replication; it is not a capability claim."),
    }
    atomic_write_json(out_path, result)
    log(f"results written: {out_path}")
    print("[CC-GRAPH-V0] SUMMARY")
    for arm in ARM_ORDER:
        s = scoring["per_arm"][arm]
        print(f"  {arm:<24} accepted={s['accepted']:2d} oracle_clean_solves="
              f"{s['oracle_clean_solves']:2d} false_accepts={s['false_accepts']:2d} "
              f"verdicts={s['oracle_verdicts']}")
    print(f"[CC-GRAPH-V0] GATE VERDICT: {gate['verdict']} "
          f"(selected={gate['selected_intervention']})")
    print(f"[CC-GRAPH-V0] seconds_total={result['run']['seconds_total']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return run_selftests()
    paths = resolve_paths(args)
    if args.yes_run_gpu:
        info, problems = preflight(paths, args)
        if problems:
            print_dry_run_report(info, problems, args)
            print(f"[CC-GRAPH-V0] preflight failed with {len(problems)} problem(s); nothing was run.")
            return 1
        return run_gpu(paths, args, info)

    info, problems = preflight(paths, args)
    if args.write_protocol:
        if problems:
            print("[CC-GRAPH-V0] not writing protocol: preflight has problems.")
        else:
            write_protocol(args.write_protocol, info, args)
    if args.reference_check and not problems:
        return do_reference_check(paths, args)
    if args.json:
        print(json.dumps({"info": info, "problems": problems}, ensure_ascii=False, indent=1))
    else:
        print_dry_run_report(info, problems, args)
    if problems:
        return 1
    if not args.json:
        print("[CC-GRAPH-V0] dry run complete: no model was loaded and no results were written. "
              "Use --yes-run-gpu for the single pre-registered pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

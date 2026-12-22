#!/usr/bin/env python3
"""experiment_succession_v01_eval.py -- sealed Succession v0.1 evaluator.

ONE pre-registered pass of the frozen wave-338 v4.12 cascade over the 96 sealed
Succession-v0.1 successor tasks (24 issues x 4 rungs: base / invariant / coverage /
silent_change) in six families: math_int_c99, matrix_c99, graph_bfs_c99,
color_pixel_c99 (5 issues each), sql (2), bug_rust (2).

Design basis: docs/soma-journal/SUCCESSION_V0_DESIGN_2026-12-21.md section 6 (the
policy is unchanged from v0).  Tasks: succession_v01_tasks.json canonical sha256
997c66b6... , file sha256 1f88addc... ; generator sha256 9be6c020... .

Policy (policy_id = "v412"), identical to
experiment_wave338_soma_v412_corrected_benchmark.py (unmodified):
  * 44-arm router: TF-IDF (char_wb 3-5 on system prompt; word 1-2 + char_wb 3-5 on
    user prompt) + mean 1.5B input-embedding, closed-form ridge lam=0.005, fitted ONLY
    on the existing 360 benchmark training rows (never on successor prompts);
  * Stage-1 Qwen2.5-Coder-1.5B-Instruct: quantize_spine_asym_4bit_inplace(64),
    O1MaskWrapper(sink=4, win=128) on all but the benchmark's full layers, per-arm
    SVD-orthogonal DoRA carts from benchmark.prepare_cascade's reconstructed v4.12
    staging state (fp16 arms raw, ternary tau=0.9, simd_swar_c99 tau=0.55,
    ALPHA_15_MAP scales);
      - greedy (do_sample=False),
      - then ONE 3-sample feedback retry (temperature 0.55, top_p 0.92,
        num_return_sequences=3) for greedy failures, first pass stops;
  * Stage-2 Qwen2.5-Coder-3B-Instruct: same O1Mask/4-bit host; per-arm
    SVD-orthogonal cart deltas ("bug" uses [bug, cot]); router refitted on the same
    360 rows with the 3B embeddings; up to 4 turns over Stage-1 failures:
        turn 1 greedy, turn 2 sampled-3 on feedback, turn 3 sampled-3 on the prompt,
        turn 4 sampled-3 on feedback (temps 0.60 / 0.78 / 0.88 for turns 2/3/4, top_p 0.92).
  * Acceptance uses task["verifier"]["kind"] and the v0.1 mint's verification logic:
      - c99_fenced_harness (80 tasks): soma_v2_engine.verify_c99_fenced(raw, harness_c)
      - sqlite3_query_harness (8 tasks): python3 harness_py, candidate SQL on stdin,
        exit 0 == expected rows; the harness itself rejects ``` and empty input
      - rustc_test_harness (8 tasks): rustc --edition=2021 -O -A warnings
        candidate + harness_rust, run the executable, exit 0 == all asserts pass
    NOT B.verify(routed_arm, ...).
  * max_new_tokens is per family (220 C / 160 sql / 128 bug_rust) and read from the task.
  * No refit on successor prompts, no family special-case routing, no re-roll.

Without --yes-run-gpu the script only runs a CPU dry-run: file / sha256 / schema /
import-path checks.  It never imports torch or loads a model in that mode.  Add
--import-check to additionally import the benchmark + engine (requires the GPU
deps) without loading a model.  --yes-run-gpu runs the one pass and REFUSES to
overwrite an existing result or pre-registration file.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EVALUATOR_VERSION = "succession-v01-eval/1.0.0"
SCHEMA = "soma.succession.v01.eval/1"
PREREG_SCHEMA = "soma.succession.v01.preregistration/1"
EXPERIMENT = "succession-v01-eval"
POLICY_ID = "v412"
RUNG_ORDER = ("base", "invariant", "coverage", "silent_change")
KINDS = ("c99_fenced_harness", "sqlite3_query_harness", "rustc_test_harness")

BENCHMARK_FILENAME = "experiment_wave338_soma_v412_corrected_benchmark.py"
ENGINE_FILENAME = "soma_v2_engine.py"
TASKS_FILENAME = "succession_v01_tasks.json"
SEED_REVEAL_FILENAME = "succession_v01_seed.reveal.json"
COMMITMENT_FILENAME = "succession_v01_commitment.json"
MINT_FILENAME = "experiment_succession_v01_mint.py"
V47_BUNDLE_FILENAME = "soma_v47_ternary_44skill.soma_cascade"
RESULTS_FILENAME = "succession_v01_results.json"

# Sealed v0.1 identities (given by the lead; canonical identity is manifest_sha256).
EXPECTED_MANIFEST_FILE_SHA256 = "1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a"
EXPECTED_MANIFEST_CANONICAL_SHA256 = "997c66b6a894a5dbd7d6d5c96a60fb1500ec5a7e4f9b5f6de0c609f1c73f116d"
EXPECTED_SEED_SHA256 = "719db81ef3ca090b8c9391c3c9a52646cd4d9dcd5565ceb71cfca04d86a523b9"
EXPECTED_GENERATOR_SHA256 = "9be6c0204f92e3ef6a25005c3691bb3969f0a2699ad2e98e9b3299c0e31f6d9c"
EXPECTED_SEED_REVEAL_FILE_SHA256 = "7008bdf2e653035c5422630b9a456434e083905773b221c375da02ed47f6336c"
EXPECTED_BENCHMARK_SHA256 = "450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa"
EXPECTED_V47_BUNDLE_SHA256 = "99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79"
EXPECTED_ENGINE_SHA_PREFIX = "d89ac6e6"
EXPECTED_V412_VERSION = "soma-v4.12-ternary"
EXPECTED_N_TASKS = 96
EXPECTED_N_ISSUES = 24
EXPECTED_N_TRAIN_ROWS = 360
EXPECTED_N_ARMS = 44
EXPECTED_RUNG_COUNTS = {"base": 24, "invariant": 24, "coverage": 24, "silent_change": 24}
EXPECTED_FAMILY_TASK_COUNTS = {"math_int_c99": 20, "matrix_c99": 20, "graph_bfs_c99": 20,
                               "color_pixel_c99": 20, "sql": 8, "bug_rust": 8}
EXPECTED_FAMILY_ISSUE_COUNTS = {"math_int_c99": 5, "matrix_c99": 5, "graph_bfs_c99": 5,
                                "color_pixel_c99": 5, "sql": 2, "bug_rust": 2}
EXPECTED_KIND_TASK_COUNTS = {"c99_fenced_harness": 80, "sqlite3_query_harness": 8,
                             "rustc_test_harness": 8}
EXPECTED_MAX_NEW_TOKENS_BY_FAMILY = {"math_int_c99": 220, "matrix_c99": 220,
                                     "graph_bfs_c99": 220, "color_pixel_c99": 220,
                                     "sql": 160, "bug_rust": 128}
EXPECTED_SYSTEM_PROMPT_ID_BY_FAMILY = {"math_int_c99": "MI_SYS", "matrix_c99": "MAT_SYS",
                                       "graph_bfs_c99": "GRAPH_SYS",
                                       "color_pixel_c99": "PIX_SYS", "sql": "SQL_SYS",
                                       "bug_rust": "RSI_RUST_SYS"}
EXPECTED_ISSUE_KIND_BY_FAMILY = {"math_int_c99": "c99", "matrix_c99": "c99",
                                 "graph_bfs_c99": "c99", "color_pixel_c99": "c99",
                                 "sql": "sqlite", "bug_rust": "rust"}
EXPECTED_STALE_CLASSIFIABLE = 24
EXPECTED_SAME_SYMBOL_SILENT = 22
EXPECTED_SAME_SCHEMA_SILENT = 2
SEED_SCHEME = "soma-succession-v01-seed-v1:"

TEACHER_CART_SHA256 = {
    "rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart":
        "748e66ef8007246deeed26cda8e2af664d3cceaae60a8ba30529927ae5373c28",
    "rsi-rlec99-14bteacher-1p5b-gen1-r4.soma_cart":
        "b975cbfe7c6c6853021e9af16704c30ab45f11c11c97b0e462e90589dc6f7130",
    "rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart":
        "7ca3e9165ea0fccb20aa463371a54df523d153e175f971515b5f23bf6a4cdbac",
}
# Non-stdlib third-party modules the benchmark imports (GPU environment only).
THIRD_PARTY_IMPORTS = {"numpy", "torch", "sklearn", "transformers", "datasets"}
FP16_ARMS_EXPECTED = {
    "repo_edit", "bit_c99", "ringbuf_c99", "str_c99", "sort_c99", "toml_py",
    "math_int_c99", "graph_bfs_c99", "parse_lex_c99", "physics_sim_c99",
    "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99",
    "img_conv_c99",
}
FEEDBACK_TAIL = (
    "\n\nPrevious attempt failed verification with:\n{err}\n\n"
    "Fix it. Output ONLY valid raw output with zero markdown fences."
)

WILSON_Z = 1.959963984540054
MAX_CLIP_CHARS = 2400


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


def clip(s: str, n: int = MAX_CLIP_CHARS) -> str:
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
    print(f"[SUCC-V01] {msg}", flush=True)


def git_state(start_dir: Path) -> Tuple[Optional[str], Optional[bool]]:
    """Return (commit, dirty) if start_dir is inside a git work tree, else (None, None)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(start_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None, None
        commit = out.stdout.strip() or None
        st = subprocess.run(
            ["git", "-C", str(start_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
        return commit, dirty
    except Exception:  # noqa: BLE001
        return None, None


def _first_existing(candidates: Sequence[Path]) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def classify_verify_error(err: str) -> str:
    """Map som_a_v2_engine.verify_c99_fenced's error string to a coarse class."""
    e = (err or "").strip()
    if not e:
        return "none"
    explicit = {
        "no_c_compiler",
        "forbidden_exit_or_constructor",
        "forbidden_asm_or_syscall",
        "forbidden_assert_override",
        "forbidden_preprocessor_directive",
        "missing_accept_nonce_or_nonzero_exit",
        "no_rustc", "timeout", "compile_timeout",
    }
    if e in explicit:
        return e
    if e.startswith("VERIFY_EXCEPTION"):
        return "verify_exception"
    if e.startswith("compile_error"):
        return "compile_error"
    if e.startswith("exit("):
        return "nonzero_exit"
    if e in ("timeout", "compile_timeout"):
        return "timeout"
    if e == "no_rustc":
        return "no_rustc"
    if "error:" in e:
        return "compile_error"
    return "other"


# --------------------------------------------------------------------------- #
# CLI / paths
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=Path, default=None,
                   help="succession_v01_tasks.json (default: <flat-dir>/succession_v01_tasks.json)")
    p.add_argument("--out", type=Path, default=None,
                   help="result JSON path (default: <script-dir>/succession_v01_results.json); "
                        "must not already exist for a GPU run")
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="flat sibling directory holding the benchmark helper modules "
                        "(default: this script's directory)")
    p.add_argument("--benchmark", type=Path, default=None,
                   help=f"{BENCHMARK_FILENAME} (default: <flat-dir>/<name>)")
    p.add_argument("--engine", type=Path, default=None,
                   help=f"{ENGINE_FILENAME} (default: <flat-dir>/<name>)")
    p.add_argument("--seed-reveal", type=Path, default=None,
                   help="succession_v01_seed.reveal.json (default: beside --tasks)")
    p.add_argument("--policy", default=POLICY_ID, choices=[POLICY_ID],
                   help="pre-registered policy id (only the frozen v4.12 cascade is registered)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load a model / run the one pass; otherwise dry-run")
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="where benchmark.prepare_cascade writes the reconstructed bundle "
                        "(default: a fresh temp dir; path recorded in the pre-registration)")
    p.add_argument("--staging-dir", type=Path, default=None,
                   help="benchmark.prepare_cascade staging dir (default: a fresh temp dir kept "
                        "for the whole run)")
    p.add_argument("--expected-engine-sha-prefix", default=EXPECTED_ENGINE_SHA_PREFIX,
                   help="required sha256 prefix of soma_v2_engine.py (default d89ac6e6)")
    p.add_argument("--import-check", action="store_true",
                   help="dry-run only: also import the benchmark+engine (needs the GPU deps) "
                        "and check ARMS/train rows without loading any model")
    p.add_argument("--json", action="store_true", help="dry-run: print a machine-readable report")
    return p.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> Dict[str, Optional[Path]]:
    here = Path(__file__).resolve().parent
    flat = (Path(args.flat_dir).expanduser().resolve() if args.flat_dir else here)
    tasks = (Path(args.tasks).expanduser().resolve() if args.tasks else flat / TASKS_FILENAME)
    benchmark = (Path(args.benchmark).expanduser().resolve()
                 if args.benchmark else flat / BENCHMARK_FILENAME)
    engine = (Path(args.engine).expanduser().resolve() if args.engine else flat / ENGINE_FILENAME)
    out = (Path(args.out).expanduser().resolve() if args.out else here / RESULTS_FILENAME)
    return {
        "flat_dir": flat,
        "tasks": tasks,
        "seed_reveal": (Path(args.seed_reveal).expanduser().resolve()
                        if args.seed_reveal else tasks.parent / SEED_REVEAL_FILENAME),
        "commitment": tasks.parent / COMMITMENT_FILENAME,
        "benchmark": benchmark,
        "engine": engine,
        "v47_bundle": benchmark.parent / V47_BUNDLE_FILENAME,
        "teacher_carts": benchmark.parent / "teacher_carts",
        "out": out,
        "preregistration": out.with_name(out.stem + ".preregistration.json"),
        "ledger": out.with_name(out.stem + ".ledger.jsonl"),
        "answers": out.with_name(out.stem + ".answers.jsonl"),
        "checkpoint_stage1": out.with_name(out.stem + ".checkpoint_stage1.json"),
        "checkpoint_stage2": out.with_name(out.stem + ".checkpoint_stage2.json"),
    }


# --------------------------------------------------------------------------- #
# Preflight: files, hashes, manifest schema.  Stdlib only (no torch import).
# --------------------------------------------------------------------------- #
def _local_import_closure(benchmark_path: Path, flat_dir: Path) -> Tuple[List[Path], List[str]]:
    """Transitively walk absolute imports from the benchmark among flat sibling .py files."""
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


def _validate_manifest(m: Any) -> Tuple[List[str], Dict[str, Any]]:
    """Schema/count/rung/kind checks over the sealed Succession v0.1 manifest."""
    pr: List[str] = []
    info: Dict[str, Any] = {}
    if not isinstance(m, dict):
        return ["manifest is not a JSON object"], info
    for k in ("schema", "spec_version", "mint_version", "created_at_utc", "seed_commitment",
              "n_issues", "n_tasks", "rung_counts", "families", "family_issue_counts",
              "issues", "tasks", "evaluation", "rules", "scoring", "generator"):
        if k not in m:
            pr.append(f"manifest missing top-level field {k!r}")
    if pr:
        return pr, info
    if m.get("schema") != "soma.succession.tasks.v01":
        pr.append(f"unexpected manifest schema {m.get('schema')!r}")
    if "succession-v0.1" not in str(m.get("spec_version", "")):
        pr.append(f"unexpected spec_version {m.get('spec_version')!r}")
    tasks = m.get("tasks")
    issues = m.get("issues")
    if not isinstance(tasks, list) or not isinstance(issues, list):
        return pr + ["manifest tasks/issues are not lists"], info
    if len(tasks) != EXPECTED_N_TASKS or m.get("n_tasks") != EXPECTED_N_TASKS:
        pr.append(f"expected {EXPECTED_N_TASKS} tasks; got len={len(tasks)} n_tasks={m.get('n_tasks')}")
    if len(issues) != EXPECTED_N_ISSUES or m.get("n_issues") != EXPECTED_N_ISSUES:
        pr.append(f"expected {EXPECTED_N_ISSUES} issues; got len={len(issues)} n_issues={m.get('n_issues')}")
    if m.get("rung_counts") != EXPECTED_RUNG_COUNTS:
        pr.append(f"unexpected rung_counts {m.get('rung_counts')!r}")
    if m.get("families") != EXPECTED_FAMILY_TASK_COUNTS:
        pr.append(f"unexpected family task counts {m.get('families')!r}")
    if m.get("family_issue_counts") != EXPECTED_FAMILY_ISSUE_COUNTS:
        pr.append(f"unexpected family_issue_counts {m.get('family_issue_counts')!r}")
    if m.get("evaluation", {}).get("status") != "UNRUN" or m.get("evaluation", {}).get("model_runs") != 0:
        pr.append(f"manifest evaluation is not UNRUN/model_runs=0: {m.get('evaluation')!r}")
    rules = m.get("rules", {})
    if rules.get("max_new_tokens_by_family") != EXPECTED_MAX_NEW_TOKENS_BY_FAMILY:
        pr.append(f"rules.max_new_tokens_by_family mismatch: {rules.get('max_new_tokens_by_family')!r}")
    if rules.get("no_selection_on_sealed_set") is not True:
        pr.append("rules.no_selection_on_sealed_set is not true")
    if rules.get("pocket") != "sealed_v01":
        pr.append(f"rules.pocket != sealed_v01: {rules.get('pocket')!r}")
    if rules.get("one_policy_one_pass_all_rungs") is not True:
        pr.append("rules.one_policy_one_pass_all_rungs is not true")
    if rules.get("exposure_ledger_starts_empty") is not True:
        pr.append("rules.exposure_ledger_starts_empty is not true")
    svk = rules.get("standard_verifier_by_kind", {})
    if not isinstance(svk, dict) or set(svk) != set(KINDS):
        pr.append(f"rules.standard_verifier_by_kind kinds mismatch: {sorted(svk) if isinstance(svk, dict) else svk!r}")
    sc = m.get("seed_commitment", {})
    if sc.get("seed_sha256") != EXPECTED_SEED_SHA256:
        pr.append(f"seed_commitment.seed_sha256 mismatch: {sc.get('seed_sha256')!r}")
    if "v01-seed" not in str(sc.get("scheme", "")):
        pr.append(f"unexpected seed scheme {sc.get('scheme')!r}")
    gen = m.get("generator", {})
    if gen.get("sha256") != EXPECTED_GENERATOR_SHA256:
        pr.append(f"generator sha mismatch: {gen.get('sha256')!r}")
    scoring = m.get("scoring", {})
    if scoring.get("n_issues_denominator") != EXPECTED_N_ISSUES:
        pr.append(f"scoring.n_issues_denominator != {EXPECTED_N_ISSUES}")
    if scoring.get("stale_classifiable_silent_issues") != EXPECTED_STALE_CLASSIFIABLE:
        pr.append(f"scoring.stale_classifiable_silent_issues != {EXPECTED_STALE_CLASSIFIABLE}")
    defs = scoring.get("definitions", {})
    for nm in ("FreshScore", "InvariantScore", "TwinInvarianceError", "CoverageScore",
               "CoverageGap", "SilentChangeDetection", "SilentChangeDrop", "StaleAnswerRate"):
        if nm not in defs:
            pr.append(f"scoring.definitions missing {nm}")

    ids = [t.get("task_id") for t in tasks if isinstance(t, dict)]
    if len(ids) != len(set(ids)):
        pr.append("duplicate task_id values")
    common = ("task_id", "issue_id", "rung", "family", "template_id", "prompt",
              "prompt_sha256", "system_prompt_id", "system_prompt", "signature",
              "entry_function", "max_new_tokens", "verifier", "twin")
    by_issue: Dict[str, Dict[str, dict]] = defaultdict(dict)
    fam_of: Dict[str, str] = {}
    fam_task_count: Dict[str, int] = {}
    kind_count: Dict[str, int] = {}
    n_stale = 0
    n_same = 0
    n_schema = 0
    for t in tasks:
        if not isinstance(t, dict):
            pr.append("task entry is not an object")
            continue
        tid = t.get("task_id")
        for k in common:
            if k not in t:
                pr.append(f"{tid}: missing field {k!r}")
        if any(k not in t for k in common):
            continue
        iss, rung = t["issue_id"], t["rung"]
        fam = t["family"]
        fam_task_count[fam] = fam_task_count.get(fam, 0) + 1
        if tid != f"{iss}/{rung}":
            pr.append(f"task_id {tid!r} != '{iss}/{rung}'")
        if rung not in RUNG_ORDER:
            pr.append(f"{tid}: unknown rung {rung!r}")
        if fam not in EXPECTED_MAX_NEW_TOKENS_BY_FAMILY:
            pr.append(f"{tid}: unknown family {fam!r}")
        if t["max_new_tokens"] != EXPECTED_MAX_NEW_TOKENS_BY_FAMILY.get(fam):
            pr.append(f"{tid}: max_new_tokens {t['max_new_tokens']!r} != "
                      f"{EXPECTED_MAX_NEW_TOKENS_BY_FAMILY.get(fam)!r}")
        if t["system_prompt_id"] != EXPECTED_SYSTEM_PROMPT_ID_BY_FAMILY.get(fam):
            pr.append(f"{tid}: system_prompt_id {t['system_prompt_id']!r} != "
                      f"{EXPECTED_SYSTEM_PROMPT_ID_BY_FAMILY.get(fam)!r}")
        if not isinstance(t["prompt"], str) or not t["prompt"].strip():
            pr.append(f"{tid}: empty prompt")
        if not isinstance(t["system_prompt"], str) or not t["system_prompt"].strip():
            pr.append(f"{tid}: empty system_prompt")
        if sha256_text(t["prompt"]) != t["prompt_sha256"]:
            pr.append(f"{tid}: prompt_sha256 does not match sha256(prompt)")
        tw = t["twin"]
        if not isinstance(tw, dict) or tw.get("issue_id") != iss or tw.get("rung") != rung:
            pr.append(f"{tid}: twin descriptor mismatch {tw!r}")
        if rung != "base" and tw.get("of") != f"{iss}/base":
            pr.append(f"{tid}: twin.of != {iss}/base")
        v = t["verifier"]
        kind = v.get("kind") if isinstance(v, dict) else None
        if kind not in KINDS:
            pr.append(f"{tid}: unknown verifier.kind {kind!r}")
        else:
            kind_count[kind] = kind_count.get(kind, 0) + 1
            if kind == "c99_fenced_harness":
                for k in ("reference_solution_c", "harness_c"):
                    if not isinstance(t.get(k), str) or not t[k]:
                        pr.append(f"{tid}: missing/empty {k}")
                if isinstance(t.get("harness_c"), str) and "main" not in t["harness_c"]:
                    pr.append(f"{tid}: harness_c does not look like a C harness")
                if isinstance(t.get("reference_solution_c"), str) and \
                        t["entry_function"] and t["entry_function"] not in t["reference_solution_c"]:
                    pr.append(f"{tid}: reference_solution_c does not mention entry_function")
                if v.get("flags") != ["-std=c99", "-O2"]:
                    pr.append(f"{tid}: c99 verifier flags {v.get('flags')!r}")
            elif kind == "sqlite3_query_harness":
                for k in ("reference_solution_sql", "harness_py"):
                    if not isinstance(t.get(k), str) or not t[k]:
                        pr.append(f"{tid}: missing/empty {k}")
                if t.get("reference_language") != "sqlite3-select":
                    pr.append(f"{tid}: sql reference_language {t.get('reference_language')!r}")
                if v.get("runner") != "python3":
                    pr.append(f"{tid}: sql verifier runner {v.get('runner')!r}")
                hp = t.get("harness_py", "")
                if "sqlite3" not in hp or "stdin" not in hp:
                    pr.append(f"{tid}: harness_py does not look like a stdin sqlite3 harness")
            elif kind == "rustc_test_harness":
                for k in ("reference_solution_rust", "harness_rust", "buggy_source_rust", "stub_rust"):
                    if not isinstance(t.get(k), str) or not t[k]:
                        pr.append(f"{tid}: missing/empty {k}")
                if t.get("reference_language") != "rust":
                    pr.append(f"{tid}: rust reference_language {t.get('reference_language')!r}")
                if v.get("compiler") != "rustc":
                    pr.append(f"{tid}: rust verifier compiler {v.get('compiler')!r}")
                if v.get("flags") != ["--edition=2021", "-O"]:
                    pr.append(f"{tid}: rust verifier flags {v.get('flags')!r}")
                if isinstance(t.get("reference_solution_rust"), str) and \
                        t["entry_function"] and t["entry_function"] not in t["reference_solution_rust"]:
                    pr.append(f"{tid}: reference_solution_rust does not mention entry_function")
        by_issue[iss][rung] = t
        fam_of.setdefault(iss, fam)
        if fam_of[iss] != fam:
            pr.append(f"{iss}: family differs across rungs")
        if rung == "silent_change":
            mut = t.get("mutation")
            if not isinstance(mut, dict) or not isinstance(mut.get("stale_classifiable"), bool):
                pr.append(f"{tid}: silent_change lacks boolean mutation.stale_classifiable")
            else:
                if mut["stale_classifiable"]:
                    n_stale += 1
                if mut.get("same_symbol_as_base") is True:
                    n_same += 1
                if mut.get("same_schema_as_base") is True:
                    n_schema += 1
    if kind_count != EXPECTED_KIND_TASK_COUNTS:
        pr.append(f"verifier kind task counts {kind_count!r} != {EXPECTED_KIND_TASK_COUNTS!r}")
    if fam_task_count != EXPECTED_FAMILY_TASK_COUNTS:
        pr.append(f"family task counts {fam_task_count!r} != {EXPECTED_FAMILY_TASK_COUNTS!r}")
    if n_stale != EXPECTED_STALE_CLASSIFIABLE:
        pr.append(f"expected {EXPECTED_STALE_CLASSIFIABLE} stale_classifiable silent twins, got {n_stale}")
    if n_same != EXPECTED_SAME_SYMBOL_SILENT:
        pr.append(f"expected {EXPECTED_SAME_SYMBOL_SILENT} same-symbol silent twins, got {n_same}")
    if n_schema != EXPECTED_SAME_SCHEMA_SILENT:
        pr.append(f"expected {EXPECTED_SAME_SCHEMA_SILENT} same-schema silent twins, got {n_schema}")
    expected_issue_ids = [f"SX1-{i:02d}" for i in range(1, EXPECTED_N_ISSUES + 1)]
    if [i.get("issue_id") for i in issues] != expected_issue_ids:
        pr.append("issue order/ids are not SX1-01..SX1-24")
    for i in issues:
        iid = i.get("issue_id")
        rs = i.get("rungs", {})
        if set(rs) != set(RUNG_ORDER) or any(rs.get(r) != f"{iid}/{r}" for r in RUNG_ORDER):
            pr.append(f"{iid}: issue.rungs does not name the four task ids")
        if set(by_issue.get(iid, {})) != set(RUNG_ORDER):
            pr.append(f"{iid}: tasks do not cover the four rungs")
            continue
        if i.get("exposure_ledger") != []:
            pr.append(f"{iid}: exposure_ledger is not empty")
        if i.get("pocket") != "sealed_v01":
            pr.append(f"{iid}: pocket != sealed_v01")
        if i.get("family") != fam_of.get(iid):
            pr.append(f"{iid}: issue.family != task.family")
        if i.get("kind") != EXPECTED_ISSUE_KIND_BY_FAMILY.get(i.get("family")):
            pr.append(f"{iid}: issue.kind {i.get('kind')!r} != "
                      f"{EXPECTED_ISSUE_KIND_BY_FAMILY.get(i.get('family'))!r}")
        b = by_issue[iid]["base"]
        cov = by_issue[iid]["coverage"]
        inv = by_issue[iid]["invariant"]
        sil = by_issue[iid]["silent_change"]
        kset = {by_issue[iid][r]["verifier"].get("kind") for r in RUNG_ORDER}
        if len(kset) != 1:
            pr.append(f"{iid}: verifier.kind differs across rungs: {sorted(kset)}")
        if cov["prompt"] != b["prompt"]:
            pr.append(f"{iid}: coverage prompt is not byte-identical to base prompt")
        if inv["prompt"] == b["prompt"]:
            pr.append(f"{iid}: invariant prompt equals base prompt")
        if sil["prompt"] == b["prompt"]:
            pr.append(f"{iid}: silent_change prompt equals base prompt")
        if cov["system_prompt"] != b["system_prompt"]:
            pr.append(f"{iid}: coverage system_prompt differs from base")
    info.update({
        "n_tasks": len(tasks),
        "n_issues": len(issues),
        "rung_counts": dict(m.get("rung_counts", {})),
        "families": dict(m.get("families", {})),
        "family_issue_counts": dict(m.get("family_issue_counts", {})),
        "kind_task_counts": kind_count,
        "stale_classifiable_silent": n_stale,
        "same_symbol_silent": n_same,
        "same_schema_silent": n_schema,
        "task_ids": [t.get("task_id") for t in tasks if isinstance(t, dict)],
        "issue_ids": [i.get("issue_id") for i in issues],
    })
    return pr, info


def preflight(paths: Dict[str, Optional[Path]], args: argparse.Namespace) -> Tuple[Dict[str, Any], List[str]]:
    """File/hash/schema preflight (no torch import, no model load)."""
    info: Dict[str, Any] = {}
    problems: List[str] = []
    flat = paths["flat_dir"]
    assert flat is not None
    if not flat.is_dir():
        problems.append(f"flat sibling directory not found: {flat}")
    for key in ("tasks", "benchmark", "engine", "v47_bundle"):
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

    # manifest
    tpath = paths["tasks"]
    tasks_bytes = tpath.read_bytes()
    try:
        manifest = json.loads(tasks_bytes)
    except Exception as e:  # noqa: BLE001
        return info, [f"cannot parse tasks manifest: {type(e).__name__}: {e}"]
    mpr, minfo = _validate_manifest(manifest)
    problems.extend("manifest: " + x for x in mpr)
    info["manifest"] = minfo
    info["manifest_file_sha256"] = sha256_bytes(tasks_bytes)
    info["manifest_canonical_sha256"] = canonical_json_sha256(manifest)
    if info["manifest_canonical_sha256"] != EXPECTED_MANIFEST_CANONICAL_SHA256:
        problems.append(
            "manifest canonical sha256 mismatch: got "
            f"{info['manifest_canonical_sha256']} expected {EXPECTED_MANIFEST_CANONICAL_SHA256}")
    if info["manifest_file_sha256"] != EXPECTED_MANIFEST_FILE_SHA256:
        problems.append(f"manifest file sha256 {info['manifest_file_sha256']} != "
                        f"{EXPECTED_MANIFEST_FILE_SHA256}")

    # seed reveal
    sp = paths["seed_reveal"]
    if sp is None or not sp.is_file():
        problems.append(f"missing seed reveal: {sp}")
    else:
        try:
            seed_obj = json.loads(sp.read_text(encoding="utf-8"))
            seed_hex = seed_obj.get("seed_hex", "")
            if not isinstance(seed_hex, str) or len(seed_hex) != 64 or \
                    any(c not in "0123456789abcdef" for c in seed_hex):
                problems.append("seed reveal seed_hex is not 64 lowercase hex chars")
            recomputed = sha256_text(SEED_SCHEME + seed_hex)
            info["seed_reveal_file_sha256"] = sha256_file(sp)
            info["seed_sha256_recomputed"] = recomputed
            if recomputed != EXPECTED_SEED_SHA256:
                problems.append(f"seed sha256 mismatch: {recomputed} != {EXPECTED_SEED_SHA256}")
            if info["seed_reveal_file_sha256"] != EXPECTED_SEED_REVEAL_FILE_SHA256:
                problems.append(f"seed reveal file sha256 {info['seed_reveal_file_sha256']} != "
                                f"{EXPECTED_SEED_REVEAL_FILE_SHA256}")
            manifest_seed = manifest.get("seed_commitment", {}).get("seed_sha256")
            if recomputed != manifest_seed:
                problems.append("recomputed seed sha256 != manifest seed_commitment.seed_sha256")
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot read seed reveal: {type(e).__name__}: {e}")

    # commitment (optional file, but verify when present)
    cp = paths["commitment"]
    if cp is not None and cp.is_file():
        try:
            comm = json.loads(cp.read_text(encoding="utf-8"))
            info["commitment_file_sha256"] = sha256_file(cp)
            if comm.get("manifest_sha256") != info["manifest_canonical_sha256"]:
                problems.append("commitment.manifest_sha256 != canonical manifest sha256")
            if comm.get("seed_sha256") != EXPECTED_SEED_SHA256:
                problems.append("commitment.seed_sha256 mismatch")
            if comm.get("evaluation_status_at_commit") != "UNRUN":
                problems.append("commitment.evaluation_status_at_commit != UNRUN")
            if comm.get("evaluation_status") != "UNRUN":
                problems.append("commitment.evaluation_status != UNRUN")
            if comm.get("n_tasks") != EXPECTED_N_TASKS or comm.get("n_issues") != EXPECTED_N_ISSUES:
                problems.append("commitment n_tasks/n_issues mismatch")
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot read commitment: {type(e).__name__}: {e}")
    else:
        log("note: succession_v01_commitment.json not found beside tasks (optional for preflight)")

    # v0.1 mint script (optional file, verified when present; manifest pins its sha)
    mp = tpath.parent / MINT_FILENAME
    if mp.is_file():
        msha = sha256_file(mp)
        info["mint_script_sha256"] = msha
        if msha != EXPECTED_GENERATOR_SHA256:
            problems.append(f"v01 mint script sha256 {msha} != {EXPECTED_GENERATOR_SHA256}")
    else:
        log(f"note: {MINT_FILENAME} not present beside tasks (optional; manifest generator sha checked)")

    # benchmark / engine / bundles
    bsha = sha256_file(paths["benchmark"])
    info["benchmark_sha256"] = bsha
    if bsha != EXPECTED_BENCHMARK_SHA256:
        problems.append(f"benchmark sha256 {bsha} != frozen {EXPECTED_BENCHMARK_SHA256}")
    esha = sha256_file(paths["engine"])
    info["engine_sha256"] = esha
    prefix = args.expected_engine_sha_prefix or ""
    if prefix and not esha.startswith(prefix):
        problems.append(f"engine sha256 {esha} does not start with {prefix!r}")
    vsha = sha256_file(paths["v47_bundle"])
    info["v47_bundle_sha256"] = vsha
    if vsha != EXPECTED_V47_BUNDLE_SHA256:
        problems.append(f"v47 bundle sha256 {vsha} != {EXPECTED_V47_BUNDLE_SHA256}")
    tinfo: Dict[str, str] = {}
    for fn, exp in TEACHER_CART_SHA256.items():
        got = sha256_file(paths["teacher_carts"] / fn)
        tinfo[fn] = got
        if got != exp:
            problems.append(f"teacher cart sha mismatch {fn}: {got} != {exp}")
    info["teacher_cart_sha256"] = tinfo

    # benchmark import-dependency closure: all must exist as flat siblings
    closure, dmissing = _local_import_closure(paths["benchmark"], flat)
    info["local_dependency_count"] = len(closure)
    info["local_dependency_missing"] = dmissing
    problems.extend("dependency: " + x for x in dmissing)

    # benchmark source policy markers (cheap, text-level guard against a drifted file)
    btxt = paths["benchmark"].read_text(encoding="utf-8")
    markers = {
        'version="soma-v4.12-ternary"': 'version="soma-v4.12-ternary"' in btxt,
        "tau=0.55": "tau=0.55" in btxt,
        "lam=0.005": "lam=0.005" in btxt,
        "tfidf_char_wb_3_5_sublinear": "TfidfVectorizer(analyzer=\"char_wb\", ngram_range=(3, 5), sublinear_tf=True)" in btxt,
        "stage1 retry 3 samples temp 0.55": "temperature=0.55, top_p=0.92, num_return_sequences=3" in btxt,
        "stage2 4 turns": "for turn in (1, 2, 3, 4):" in btxt,
    }
    info["benchmark_policy_markers"] = markers
    for k, ok in markers.items():
        if not ok:
            problems.append(f"benchmark policy marker missing: {k}")

    info["gcc"] = shutil.which("gcc") or shutil.which("cc")
    if not info["gcc"]:
        problems.append("no gcc/cc on PATH (verify_c99_fenced needs a C compiler)")
    info["rustc"] = shutil.which("rustc")
    if not info["rustc"]:
        problems.append("no rustc on PATH (rustc_test_harness needs rustc)")
    info["python_executable"] = sys.executable
    return info, problems


# --------------------------------------------------------------------------- #
# Dry run / import check
# --------------------------------------------------------------------------- #
def _print_dry_run_report(info: Dict[str, Any], problems: List[str], args: argparse.Namespace) -> None:
    print("=" * 92)
    print("SUCCESSION v0.1 evaluator -- CPU DRY RUN (no --yes-run-gpu: no model loaded, no GPU)")
    print("=" * 92, flush=True)
    print(f"[SUCC-V01] evaluator_version = {EVALUATOR_VERSION}")
    print(f"[SUCC-V01] policy_id         = {args.policy}")
    print(f"[SUCC-V01] manifest canonical sha256 = {info.get('manifest_canonical_sha256')}")
    print(f"[SUCC-V01] manifest file sha256      = {info.get('manifest_file_sha256')}")
    print(f"[SUCC-V01] seed sha256 (recomputed)  = {info.get('seed_sha256_recomputed')}")
    print(f"[SUCC-V01] seed reveal file sha256   = {info.get('seed_reveal_file_sha256')}")
    print(f"[SUCC-V01] benchmark sha256           = {info.get('benchmark_sha256')}")
    print(f"[SUCC-V01] engine sha256              = {info.get('engine_sha256')}")
    print(f"[SUCC-V01] v47 bundle sha256          = {info.get('v47_bundle_sha256')}")
    mi = info.get("manifest", {})
    print(f"[SUCC-V01] tasks={mi.get('n_tasks')} issues={mi.get('n_issues')} "
          f"rung_counts={mi.get('rung_counts')}")
    print(f"[SUCC-V01] families={mi.get('families')} family_issue_counts={mi.get('family_issue_counts')}")
    print(f"[SUCC-V01] verifier kind counts={mi.get('kind_task_counts')} "
          f"stale_classifiable={mi.get('stale_classifiable_silent')} "
          f"same_symbol={mi.get('same_symbol_silent')} same_schema={mi.get('same_schema_silent')}")
    print(f"[SUCC-V01] benchmark local import closure: {info.get('local_dependency_count')} flat sibling modules")
    print(f"[SUCC-V01] benchmark policy markers: {info.get('benchmark_policy_markers')}")
    print(f"[SUCC-V01] C compiler: {info.get('gcc')} | rustc: {info.get('rustc')} | "
          f"python: {info.get('python_executable')}")
    print(f"[SUCC-V01] mint script sha256: {info.get('mint_script_sha256')}")
    print("[SUCC-V01] policy: frozen v4.12 44-arm TF-IDF ridge router (fit only on 360 benchmark "
          "train rows) -> Stage-1 1.5B DoRA greedy + 3-sample feedback retry -> Stage-2 3B 4-turn; "
          "accept per task verifier.kind (c99_fenced_harness -> verify_c99_fenced(raw, harness_c); "
          "sqlite3_query_harness -> python3 harness_py, candidate SQL on stdin; "
          "rustc_test_harness -> rustc candidate+harness_rust); no refit, no special-case "
          "routing, one pass.")
    if problems:
        print(f"[SUCC-V01] PREFLIGHT FAILED: {len(problems)} problem(s)")
        for p in problems:
            print("[SUCC-V01]   - " + p)
    else:
        print("[SUCC-V01] PREFLIGHT OK")


def do_import_check(paths: Dict[str, Optional[Path]], info: Dict[str, Any], args: argparse.Namespace) -> int:
    """Import the benchmark+engine (needs torch/sklearn/transformers) -- no model loaded."""
    try:
        B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    except Exception as e:  # noqa: BLE001
        print(f"[SUCC-V01] IMPORT CHECK FAILED: {type(e).__name__}: {e}")
        return 1
    problems: List[str] = []
    if sha256_file(paths["benchmark"]) != info["benchmark_sha256"]:
        problems.append("benchmark sha changed during import")
    if Path(eng.__file__).resolve() != paths["engine"].resolve():
        problems.append(f"soma_v2_engine imported from {eng.__file__}, expected {paths['engine']}")
    if sha256_file(Path(eng.__file__).resolve()) != info["engine_sha256"]:
        problems.append("imported engine sha differs from precomputed engine sha")
    if getattr(B, "verify_c99_fenced", None) is not getattr(eng, "verify_c99_fenced", None):
        problems.append("B.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")
    arms = list(getattr(B, "ARMS", []))
    if len(arms) != EXPECTED_N_ARMS:
        problems.append(f"B.ARMS has {len(arms)} arms, expected {EXPECTED_N_ARMS}")
    for fn in ("prepare_cascade", "fit_ridge", "TfidfVectorizer", "ALPHA_15_MAP",
               "quantize_spine_asym_4bit_inplace", "O1MaskWrapper", "load_soma_cart",
               "pack_ternary_bytes", "apply_svd_guarded_hive", "AutoTokenizer",
               "AutoModelForCausalLM", "HOST_3B"):
        if not hasattr(B, fn):
            problems.append(f"benchmark module lacks helper attribute {fn}")
    train_items = build_train_items(B)
    if len(train_items) != EXPECTED_N_TRAIN_ROWS:
        problems.append(f"build_train_items returned {len(train_items)} rows, expected {EXPECTED_N_TRAIN_ROWS}")
    labels = sorted({c for c, _s, _u in train_items})
    if labels != list(range(EXPECTED_N_ARMS)):
        problems.append(f"train labels are not 0..{EXPECTED_N_ARMS - 1}: {labels[:5]}...{labels[-5:]}")
    if problems:
        for p in problems:
            print("[SUCC-V01] IMPORT CHECK: " + p)
        print(f"[SUCC-V01] IMPORT CHECK FAILED: {len(problems)} problem(s)")
        return 1
    print(f"[SUCC-V01] IMPORT CHECK OK: ARMS={len(arms)} train_rows={len(train_items)} "
          f"labels=0..{EXPECTED_N_ARMS - 1} verify_c99_fenced=soma_v2_engine "
          f"helpers=present; no model loaded")
    return 0


def dry_run(paths: Dict[str, Optional[Path]], args: argparse.Namespace) -> int:
    info, problems = preflight(paths, args)
    if args.json:
        print(json.dumps({"info": info, "problems": problems}, ensure_ascii=False, indent=1))
    else:
        _print_dry_run_report(info, problems, args)
    if problems:
        return 1
    if args.import_check:
        return do_import_check(paths, info, args)
    if not args.json:
        print("[SUCC-V01] dry run complete; no model was loaded and nothing was written. "
              "Re-run with --yes-run-gpu to perform the single pre-registered pass.")
    return 0


# --------------------------------------------------------------------------- #
# Benchmark import (GPU run / --import-check only)
# --------------------------------------------------------------------------- #
def import_benchmark(benchmark_path: Path, engine_path: Path):
    """Import the unmodified benchmark module and the soma_v2_engine it binds."""
    for d in (str(engine_path.parent), str(benchmark_path.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "succession_v01_eval_wave338_corrected_benchmark"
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


def build_train_items(B) -> List[Tuple[int, str, str]]:
    """The benchmark's 360 existing training rows (copied verbatim from the benchmark)."""
    train_items: List[Tuple[int, str, str]] = (
        [(0, B.RSI_RUST_SYS, p) for _tid, p, _h in B.RSI_TRAIN_16]
        + [(1, B.ALGO_SYS, p) for p, _h in B.ALGO_TRAIN_8]
        + [(2, B.PY_SYS, p) for p, _h in B.PY_TRAIN_8]
        + [(3, B.SQL_SYS, p) for p, _e in B.SQL_TRAIN_8]
        + [(4, B.JSON_SYS, p) for p, _c in B.JSON_TRAIN_8]
        + [(5, B.MATH_SYS, p) for p, _v in B.MATH_TRAIN_8]
        + [(6, B.REGEX_SYS, p) for p, _p, _n in B.REGEX_TRAIN_8]
        + [(7, B.BASH_SYS, p) for p, _f, _e in B.BASH_TRAIN_8]
        + [(8, B.C_SYS, p) for p, _h in B.C_TRAIN_8]
        + [(9, B.AWK_SYS, p) for p, _fl, _si, _ex in B.AWK_TRAIN_8]
        + [(10, B.PROTO_SYS, p) for p, _h in B.PROTO_TRAIN_8]
        + [(11, B.GDP_SYS, p) for p, _h in B.GDP_TRAIN_8]
        + [(12, B.NUM_SYS, p) for p, _h in B.NUM_TRAIN_8]
        + [(13, B.SED_SYS, p) for p, _fl, _si, _ex in B.SED_TRAIN_8]
        + [(14, B.DSC_SYS, p) for p, _h in B.DSC_TRAIN_8]
        + [(15, B.FILE_SYS, B.fmt_repo_usr(files, hint)) for files, _tc, hint in B.REPO_TRAIN_8]
        + [(16, B.BIT_SYS, p) for p, _tc in B.BIT_TRAIN_8]
        + [(17, B.RING_SYS, p) for p, _tc in B.RING_TRAIN_8]
        + [(18, B.VEC_SYS, p) for p, _tc in B.VEC_TRAIN_8]
        + [(19, B.STR_SYS, p) for p, _tc in B.STR_TRAIN_8]
        + [(20, B.SORT_SYS, p) for p, _tc in B.SORT_TRAIN_8]
        + [(21, B.CFG_SYS, p) for p, _tc in B.CFG_TRAIN_8]
        + [(22, B.CRYPTO_SYS, p) for p, _tc in B.CRYPTO_TRAIN_8]
        + [(23, B.MAT_SYS, p) for p, _tc in B.MAT_TRAIN_8]
        + [(24, B.STATS_SYS, p) for p, _tc in B.STATS_TRAIN_8]
        + [(25, B.HASH_SYS, p) for p, _tc in B.HASH_TRAIN_8]
        + [(26, B.Q16_SYS, p) for p, _tc in B.Q16_TRAIN_8]
        + [(27, B.END_SYS, p) for p, _tc in B.END_TRAIN_8]
        + [(28, B.INTV_SYS, p) for p, _tc in B.INTV_TRAIN_8]
        + [(29, B.ARENA_SYS, p) for p, _tc in B.ARENA_TRAIN_8]
        + [(30, B.MI_SYS, p) for p, _tc in B.MI_TRAIN_8]
        + [(31, B.SWAR_SYS, p) for p, _tc in B.SWAR_TRAIN_8]
        + [(32, B.GRAPH_SYS, p) for p, _tc in B.GRAPH_TRAIN_8]
        + [(33, B.CODEC_SYS, p) for p, _tc in B.CODEC_TRAIN_8]
        + [(34, B.LEX_SYS, p) for p, _tc in B.LEX_TRAIN_8]
        + [(35, B.PID_SYS, p) for p, _tc in B.PID_TRAIN_8]
        + [(36, B.DSP_SYS, p) for p, _tc in B.DSP_TRAIN_8]
        + [(37, B.PHYS_SYS, p) for p, _tc in B.PHYS_TRAIN_8]
        + [(38, B.QS_SYS, p) for p, _tc in B.QS_TRAIN_8]
        + [(39, B.PIX_SYS, p) for p, _tc in B.PIX_TRAIN_8]
        + [(40, B.DSU_SYS, p) for p, _tc in B.DSU_TRAIN_8]
        + [(41, B.RLE_SYS, p) for p, _tc in B.RLE_TRAIN_8]
        + [(42, B.CSR_SYS, p) for p, _tc in B.CSR_TRAIN_8]
        + [(43, B.CONV_SYS, p) for p, _tc in B.CONV_TRAIN_8]
    )
    return train_items


def bundle_manifest_info(bundle_path: Path) -> Dict[str, Any]:
    """Read manifest.json only from the reconstructed .soma_cascade (gzip tar)."""
    with tarfile.open(bundle_path, "r:gz") as tf:
        names = set(tf.getnames())
        if "manifest.json" not in names:
            raise ValueError(f"{bundle_path} has no manifest.json")
        m = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    return {
        "manifest": m,
        "manifest_canonical_sha256": canonical_json_sha256(m),
        "version": m.get("version"),
        "n_skills": m.get("n_skills"),
        "arms": m.get("arms"),
        "fp16_arms": m.get("fp16_arms"),
    }


# --------------------------------------------------------------------------- #
# Scoring (pure stdlib; importable without torch)
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _rate(k: int, n: int) -> Dict[str, Any]:
    return {
        "numerator": int(k),
        "denominator": int(n),
        "value": (round(k / n, 6) if n else None),
        "wilson_95": wilson_interval(k, n),
    }


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar = two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def _paired(base: Sequence[int], other: Sequence[int]) -> Dict[str, Any]:
    both = sum(1 for a, b in zip(base, other) if a and b)
    both_fail = sum(1 for a, b in zip(base, other) if (not a) and (not b))
    base_only = sum(1 for a, b in zip(base, other) if a and (not b))
    other_only = sum(1 for a, b in zip(base, other) if (not a) and b)
    n = len(base)
    return {
        "n": n,
        "both_pass": both,
        "both_fail": both_fail,
        "base_pass_other_fail": base_only,
        "base_fail_other_pass": other_only,
        "n_discordant": base_only + other_only,
        "n_concordant": both + both_fail,
        "delta_other_minus_base": round((sum(other) - sum(base)) / n, 6) if n else None,
        "exact_mcnemar_two_sided_p": round(exact_mcnemar_two_sided(base_only, other_only), 6),
    }


def build_scoring(tasks: Sequence[dict], ledger: Sequence[dict]) -> Dict[str, Any]:
    """Four (unblended) reported quantities + paired tests + per-family descriptive counts."""
    assert len(tasks) == len(ledger) == EXPECTED_N_TASKS
    by_issue: Dict[str, Dict[str, int]] = defaultdict(dict)
    issue_family: Dict[str, str] = {}
    for t, e in zip(tasks, ledger):
        assert t["task_id"] == e["task_id"]
        by_issue[t["issue_id"]][t["rung"]] = int(e["pass"])
        issue_family[t["issue_id"]] = t["family"]
    issues = list(dict.fromkeys(t["issue_id"] for t in tasks))
    assert len(issues) == EXPECTED_N_ISSUES
    for i in issues:
        assert set(by_issue[i]) == set(RUNG_ORDER), f"{i}: missing rungs"

    vec = {r: [by_issue[i][r] for i in issues] for r in RUNG_ORDER}
    n = len(issues)
    k = {r: sum(vec[r]) for r in RUNG_ORDER}

    # stale-answer rate: stale_classifiable silent issues (22 same symbol + 2 same-schema SQL);
    # old_i = the silent-run final answer also passes the base harness.
    stale_num = 0
    stale_den = 0
    old_pass = 0
    stale_issues: List[str] = []
    for t, e in zip(tasks, ledger):
        if t["rung"] != "silent_change":
            continue
        mut = t.get("mutation") or {}
        if mut.get("stale_classifiable") is not True:
            continue
        stale_den += 1
        oi = 1 if e.get("old_base_harness_pass") else 0
        old_pass += oi
        si = int(e["pass"])
        if si == 0 and oi == 1:
            stale_num += 1
            stale_issues.append(t["issue_id"])

    quantities = {
        "FreshScore": _rate(k["base"], n),
        "InvariantScore": _rate(k["invariant"], n),
        "CoverageScore": _rate(k["coverage"], n),
        "Silent-Change Detection": _rate(k["silent_change"], n),
    }
    gaps = {
        "Twin Invariance Error": {
            "value": round((k["base"] - k["invariant"]) / n, 6),
            "numerator": int(k["base"] - k["invariant"]), "denominator": n,
            "definition": "FreshScore - InvariantScore (positive = invariant hurts)"},
        "Coverage Gap": {
            "value": round((k["base"] - k["coverage"]) / n, 6),
            "numerator": int(k["base"] - k["coverage"]), "denominator": n,
            "definition": "FreshScore - CoverageScore (positive = coverage hurts)"},
        "Silent-Change Drop": {
            "value": round((k["base"] - k["silent_change"]) / n, 6),
            "numerator": int(k["base"] - k["silent_change"]), "denominator": n,
            "definition": "FreshScore - Silent-Change Detection (auxiliary gap)"},
    }
    paired = {
        "base_vs_invariant": _paired(vec["base"], vec["invariant"]),
        "base_vs_coverage": _paired(vec["base"], vec["coverage"]),
        "base_vs_silent_change": _paired(vec["base"], vec["silent_change"]),
    }
    stale = _rate(stale_num, stale_den)
    stale["old_answer_passes_base_harness_count"] = int(old_pass)
    stale["stale_issue_ids"] = stale_issues
    stale["definition"] = ("mean over stale_classifiable silent issues of [silent pass=0 and the "
                           "silent-run final answer passes the base harness]; 22 same-symbol C/Rust "
                           "twins + 2 same-schema SQL twins = 24 applicable issues")
    families: Dict[str, Any] = {}
    for fam in sorted(set(issue_family.values())):
        fi = [i for i in issues if issue_family[i] == fam]
        d = {r: sum(by_issue[i][r] for i in fi) for r in RUNG_ORDER}
        fs = 0
        fden = 0
        for t, e in zip(tasks, ledger):
            if t["family"] == fam and t["rung"] == "silent_change" and \
                    (t.get("mutation") or {}).get("stale_classifiable") is True:
                fden += 1
                if int(e["pass"]) == 0 and e.get("old_base_harness_pass"):
                    fs += 1
        fam_kinds = sorted({t["verifier"]["kind"] for t in tasks if t["family"] == fam})
        families[fam] = {
            "n_issues": len(fi),
            "base_pass": int(d["base"]),
            "invariant_pass": int(d["invariant"]),
            "coverage_pass": int(d["coverage"]),
            "silent_change_pass": int(d["silent_change"]),
            "stale_classifiable_denominator": fden,
            "stale_count": fs,
            "verifier_kinds": fam_kinds,
        }
    family_kind = {f: families[f]["verifier_kinds"][0] for f in families}
    c99_families = [f for f in families if family_kind[f] == "c99_fenced_harness"]
    non_c_families = [f for f in families if family_kind[f] != "c99_fenced_harness"]
    family_groups = {
        "c99_families": c99_families,
        "non_c_families": non_c_families,
        "non_c_descriptive": {f: families[f] for f in non_c_families},
    }

    paths_count: Dict[str, int] = defaultdict(int)
    for e in ledger:
        paths_count[str(e.get("path"))] += 1
    routed_count: Dict[str, int] = defaultdict(int)
    for e in ledger:
        routed_count[str(e.get("routed_arm_stage1"))] += 1
    # base -> coverage exact-answer identity (identical prompt pair, descriptive only)
    sha_by = {(t["issue_id"], t["rung"]): e.get("raw_answer_sha256") for t, e in zip(tasks, ledger)}
    identical_bc = sum(1 for i in issues
                       if sha_by[(i, "base")] is not None
                       and sha_by[(i, "base")] == sha_by[(i, "coverage")])
    stage1_pass = sum(1 for e in ledger if e.get("stage1_pass"))
    total_pass = int(k["base"] + k["invariant"] + k["coverage"] + k["silent_change"])
    stage_diag = {
        "stage1_pass": int(stage1_pass),
        "stage2_rescued": int(total_pass - stage1_pass),
        "total_pass": total_pass,
        "path_counts": dict(paths_count),
        "routed_arm_stage1_counts": dict(sorted(routed_count.items())),
        "total_generation_seconds": round(sum(float(e.get("seconds", 0.0)) for e in ledger), 3),
        "total_tokens_generated": int(sum(int(e.get("tokens_generated", 0)) for e in ledger)),
        "base_to_coverage_exact_answer_identical": int(identical_bc),
        "note": "descriptive only; not blended into the four quantities",
    }
    return {
        "n_issues": n,
        "definition": "Each quantity is a separate mean over the 24 issues (n=24); never blended.",
        "quantities": quantities,
        "gaps": gaps,
        "paired_base_vs": paired,
        "stale_answer_rate": stale,
        "per_family_descriptive": families,
        "family_groups": family_groups,
        "stage_diagnostics": stage_diag,
    }


# --------------------------------------------------------------------------- #
# v0.1 verifier kinds that are not C: exact copies of the mint's _run_sql/_run_rust
# (experiment_succession_v01_mint.py, 2026-12-21) -- same temp layout, same flags,
# same timeouts, same error strings.
# --------------------------------------------------------------------------- #
def _run_sql(query: str, harness_src: str, timeout: int = 25) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="soma_succ01_sql_") as td:
        hp = Path(td) / "harness.py"
        hp.write_text(harness_src, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(hp)], input=query, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, ""
        out = (r.stdout or r.stderr or "").strip().splitlines()
        return False, f"exit({r.returncode})" + (": " + out[0][:200] if out else "")


def _run_rust(candidate_src: str, harness_src: str, timeout: int = 60) -> Tuple[bool, str]:
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "no_rustc"
    src = candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_succ01_rust_") as td:
        rpath = Path(td) / "t.rs"
        exe = Path(td) / "t.out"
        rpath.write_text(src, encoding="utf-8")
        try:
            comp = subprocess.run([rustc, "--edition=2021", "-O", "-A", "warnings",
                                   "-o", str(exe), str(rpath)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["compile_error"])[0]
            return False, "compile_error: " + first[:240]
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or "").strip().splitlines()
        return False, f"exit({r.returncode})" + (": " + err[0][:160] if err else "")


# --------------------------------------------------------------------------- #
# GPU run
# --------------------------------------------------------------------------- #
def _write_checkpoint(path: Path, obj: Dict[str, Any]) -> None:
    atomic_write_json(path, obj)


def run_gpu(paths: Dict[str, Optional[Path]], args: argparse.Namespace,
            info: Dict[str, Any]) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[SUCC-V01] --yes-run-gpu needs an importable GPU torch environment, but importing "
            f"torch failed: {type(e).__name__}: {e}. Nothing was run.")

    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise SystemExit("[SUCC-V01] --yes-run-gpu given but torch.cuda.is_available() is False; "
                         "refusing to run the model pass on CPU. Nothing was run.")
    out_path = paths["out"]
    prereg_path = paths["preregistration"]
    assert out_path is not None and prereg_path is not None
    for p in (out_path, prereg_path):
        if p.exists():
            raise SystemExit(
                f"[SUCC-V01] refusing to run: {p} already exists. The Succession v0.1 evaluation is "
                "ONE pre-registered pass; do not re-roll it over the sealed set.")
    if args.policy != POLICY_ID:
        raise SystemExit(f"[SUCC-V01] policy {args.policy!r} is not registered")

    t_all = time.time()
    manifest = json.loads(paths["tasks"].read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    n_tasks = len(tasks)

    if sha256_file(paths["benchmark"]) != info["benchmark_sha256"]:
        raise SystemExit("[SUCC-V01] benchmark sha changed between preflight and import")
    B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    if Path(eng.__file__).resolve() != paths["engine"].resolve():
        raise SystemExit(f"[SUCC-V01] soma_v2_engine imported from {eng.__file__}, expected {paths['engine']}")
    if sha256_file(Path(eng.__file__).resolve()) != info["engine_sha256"]:
        raise SystemExit("[SUCC-V01] imported engine sha differs from preflight engine sha")
    if getattr(B, "verify_c99_fenced", None) is not getattr(eng, "verify_c99_fenced", None):
        raise SystemExit("[SUCC-V01] B.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")
    if len(B.ARMS) != EXPECTED_N_ARMS:
        raise SystemExit(f"[SUCC-V01] B.ARMS has {len(B.ARMS)} arms, expected {EXPECTED_N_ARMS}")
    verify_c99_fenced = eng.verify_c99_fenced
    train_items = build_train_items(B)
    if len(train_items) != EXPECTED_N_TRAIN_ROWS:
        raise SystemExit(f"[SUCC-V01] train_items has {len(train_items)} rows, expected 360")
    if sorted({c for c, _s, _u in train_items}) != list(range(EXPECTED_N_ARMS)):
        raise SystemExit("[SUCC-V01] train labels do not cover the 44 arms")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    log(f"GPU={hw} torch={torch.__version__} policy={args.policy}")

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    HOST_3B = B.HOST_3B

    # ---- 1. exact v4.12 reconstructed bundle state (benchmark.prepare_cascade) ---- #
    recovery_dir = Path(args.recovery_dir).expanduser().resolve() if args.recovery_dir \
        else Path(tempfile.mkdtemp(prefix="succession-v01-recovery-"))
    recovery_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(args.staging_dir).expanduser().resolve() if args.staging_dir \
        else Path(tempfile.mkdtemp(prefix="succession-v01-staging-"))
    staging_dir.mkdir(parents=True, exist_ok=True)
    log(f"prepare_cascade(recovery_dir={recovery_dir}, staging_dir={staging_dir}) ...")
    t_prep = time.time()
    p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb, prepared_bundle_sha_ret = \
        B.prepare_cascade(recovery_dir, staging_dir)
    bundle_path = recovery_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
    prepared_bundle_sha = sha256_file(bundle_path)
    if prepared_bundle_sha != prepared_bundle_sha_ret:
        raise SystemExit("[SUCC-V01] prepare_cascade sha mismatch")
    if set(fp16_arms_prep) != FP16_ARMS_EXPECTED:
        raise SystemExit("[SUCC-V01] prepare_cascade fp16 arms differ from the benchmark set")
    bmi = bundle_manifest_info(bundle_path)
    if bmi["version"] != EXPECTED_V412_VERSION or bmi["n_skills"] != EXPECTED_N_ARMS:
        raise SystemExit(f"[SUCC-V01] unexpected reconstructed bundle manifest: {bmi['version']} "
                         f"{bmi['n_skills']}")
    if list(bmi["arms"]) != list(B.ARMS):
        raise SystemExit("[SUCC-V01] reconstructed bundle arms != B.ARMS")
    log(f"bundle sha256={prepared_bundle_sha} mb={prepared_bundle_mb} "
        f"manifest={bmi['manifest_canonical_sha256']} prep={time.time() - t_prep:.1f}s")

    # ---- 2. pre-registration BEFORE the first generation ---- #
    run_id = "succession-v01-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    commit, dirty = git_state(Path(__file__).resolve().parent)
    script_sha = sha256_file(Path(__file__).resolve())
    registered_utc = utcnow()
    prereg: Dict[str, Any] = {
        "schema": PREREG_SCHEMA,
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id,
        "registered_utc": registered_utc,
        "policy": {
            "policy_id": POLICY_ID,
            "name": "frozen wave338 v4.12 44-arm TF-IDF-ridge cascade (Stage-1 1.5B DoRA "
                    "greedy + 3-sample feedback retry; Stage-2 3B 4-turn loop)",
            "benchmark_sha256": info["benchmark_sha256"],
            "engine_sha256": info["engine_sha256"],
            "verifier": "by task['verifier']['kind']: c99_fenced_harness -> "
                        "soma_v2_engine.verify_c99_fenced(raw, harness_c); sqlite3_query_harness -> "
                        "python3 harness_py with candidate SQL on stdin; rustc_test_harness -> "
                        "rustc --edition=2021 -O -A warnings candidate + harness_rust",
            "verifier_by_kind": {
                "c99_fenced_harness": "soma_v2_engine.verify_c99_fenced(raw, harness_c)",
                "sqlite3_query_harness": "python3 harness_py, candidate SQL on stdin, exit 0 == rows match",
                "rustc_test_harness": "rustc --edition=2021 -O -A warnings candidate+harness_rust; "
                                      "run exe; exit 0 == all asserts pass",
            },
            "max_new_tokens_by_family": EXPECTED_MAX_NEW_TOKENS_BY_FAMILY,
            "router": {
                "arms": EXPECTED_N_ARMS,
                "fit_rows": EXPECTED_N_TRAIN_ROWS,
                "fit_source": "existing benchmark train_items only (never successor prompts)",
                "tfidf_system": {"analyzer": "char_wb", "ngram_range": [3, 5], "sublinear_tf": True},
                "tfidf_user_word": {"analyzer": "word", "ngram_range": [1, 2],
                                    "sublinear_tf": True, "token_pattern": r"[A-Za-z0-9_]+"},
                "tfidf_user_char": {"analyzer": "char_wb", "ngram_range": [3, 5],
                                    "sublinear_tf": True},
                "embedding_mean": True,
                "embedding_weight": 1.0, "sys_weight": 1.5, "word_weight": 1.5, "char_weight": 1.2,
                "ridge_lambda": 0.005,
                "refit_on_successor_prompts": False,
                "special_case_family_routing": False,
            },
            "stage1": {
                "model": HOST_1P5B,
                "quantize_spine_asym_4bit_inplace_group": 64,
                "o1mask": {"sink": 4, "win": 128,
                           "full_layers": "{0,4,8,12,16,20,24,n_layers-1}"},
                "carts": "benchmark.prepare_cascade reconstructed v4.12 staging state; fp16 arms raw; "
                         "ternary tau=0.90 (simd_swar_c99 tau=0.55); ALPHA_15_MAP scales; "
                         "SVD-orthogonal DoRA",
                "greedy": {"do_sample": False, "max_new_tokens": "task.max_new_tokens (family-specific)"},
                "retry": {"do_sample": True, "temperature": 0.55, "top_p": 0.92,
                          "num_return_sequences": 3, "max_new_tokens": "task.max_new_tokens (family-specific)",
                          "first_pass_stops": True},
            },
            "stage2": {
                "model": HOST_3B,
                "quantize_spine_asym_4bit_inplace_group": 64,
                "o1mask": {"sink": 4, "win": 128,
                           "full_layers": "{0,4,8,12,16,20,24,28,n_layers-1}"},
                "carts": "prepare_cascade p3_map; fp16 arms raw; ternary tau=0.90 "
                         "(simd_swar_c99 tau=0.55); \"bug\" arm uses [bug, cot]; "
                         "SVD-orthogonal deltas from the 3B base weights",
                "router": "same TF-IDF matrices; 3B mean input-embedding; ridge lam=0.005 on 360 rows",
                "turns": 4,
                "turn_protocol": {
                    "1": {"do_sample": False, "num_return_sequences": 1, "prompt": "original"},
                    "2": {"do_sample": True, "temperature": 0.60, "top_p": 0.92,
                          "num_return_sequences": 3, "prompt": "feedback"},
                    "3": {"do_sample": True, "temperature": 0.78, "top_p": 0.92,
                          "num_return_sequences": 3, "prompt": "original"},
                    "4": {"do_sample": True, "temperature": 0.88, "top_p": 0.92,
                          "num_return_sequences": 3, "prompt": "feedback"},
                },
                "feedback_template": "prompt + " + repr(FEEDBACK_TAIL),
                "first_pass_stops_per_turn": True,
            },
            "one_pass": True,
            "selection_on_outcomes": False,
        },
        "task_manifest": {
            "path": str(paths["tasks"]),
            "file_sha256": info["manifest_file_sha256"],
            "canonical_sha256": info["manifest_canonical_sha256"],
            "n_tasks": EXPECTED_N_TASKS, "n_issues": EXPECTED_N_ISSUES,
            "rung_counts": info["manifest"]["rung_counts"],
            "families": info["manifest"]["families"],
            "family_issue_counts": info["manifest"]["family_issue_counts"],
            "kind_task_counts": info["manifest"]["kind_task_counts"],
            "stale_classifiable_silent": info["manifest"]["stale_classifiable_silent"],
            "same_symbol_silent": info["manifest"]["same_symbol_silent"],
            "same_schema_silent": info["manifest"]["same_schema_silent"],
            "generator_sha256": EXPECTED_GENERATOR_SHA256,
        },
        "seed_reveal": {
            "path": str(paths["seed_reveal"]),
            "file_sha256": info["seed_reveal_file_sha256"],
            "seed_sha256_recomputed": info["seed_sha256_recomputed"],
        },
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "benchmark": {"path": str(paths["benchmark"]), "sha256": info["benchmark_sha256"]},
        "engine": {"path": str(paths["engine"]), "sha256": info["engine_sha256"]},
        "bundle": {
            "recovery_dir": str(recovery_dir),
            "staging_dir": str(staging_dir),
            "v47_input_sha256": info["v47_bundle_sha256"],
            "teacher_cart_sha256": info["teacher_cart_sha256"],
            "bundle_path": str(bundle_path),
            "bundle_sha256": prepared_bundle_sha,
            "bundle_mb": float(prepared_bundle_mb),
            "manifest_canonical_sha256": bmi["manifest_canonical_sha256"],
            "version": bmi["version"], "n_skills": bmi["n_skills"],
            "fp16_arms": sorted(fp16_arms_prep),
        },
        "decode_settings": {
            "max_new_tokens": "per task (family-specific: 220 C / 160 sql / 128 bug_rust)",
            "max_new_tokens_by_family": EXPECTED_MAX_NEW_TOKENS_BY_FAMILY,
            "chat_template": "tokenizer.apply_chat_template([system,user], tokenize=False, "
                             "add_generation_prompt=True)",
            "padding_side": "left",
            "stage1_greedy": {"do_sample": False, "max_new_tokens": "task.max_new_tokens"},
            "stage1_retry": {"do_sample": True, "temperature": 0.55, "top_p": 0.92,
                             "num_return_sequences": 3, "max_new_tokens": "task.max_new_tokens"},
            "stage2_turns": {"1": {"do_sample": False, "n": 1},
                             "2": {"do_sample": True, "temperature": 0.60, "top_p": 0.92, "n": 3},
                             "3": {"do_sample": True, "temperature": 0.78, "top_p": 0.92, "n": 3},
                             "4": {"do_sample": True, "temperature": 0.88, "top_p": 0.92, "n": 3}},
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "hostname": os.uname().nodename if hasattr(os, "uname") else None,
            "torch": getattr(torch, "__version__", None),
            "cuda_device": hw,
            "dtype": str(dtype),
            "rustc": info.get("rustc"),
            "gcc": info.get("gcc"),
            "git_commit": commit,
            "git_dirty": dirty,
            "registered_utc": registered_utc,
        },
        "counts": {
            "n_tasks": n_tasks, "n_issues": EXPECTED_N_ISSUES,
            "kind_task_counts": info["manifest"]["kind_task_counts"],
            "family_issue_counts": info["manifest"]["family_issue_counts"],
            "stale_classifiable_silent": info["manifest"]["stale_classifiable_silent"],
            "same_symbol_silent": info["manifest"]["same_symbol_silent"],
            "same_schema_silent": info["manifest"]["same_schema_silent"],
            "train_rows": len(train_items), "arms": len(B.ARMS),
        },
        "note": "Written BEFORE the first token is generated. One pass only; no re-roll.",
    }
    atomic_write_json(prereg_path, prereg)
    log(f"pre-registered: {prereg_path} (run_id={run_id}, script_sha={script_sha[:12]}, "
        f"bundle_sha={prepared_bundle_sha[:12]})")

    # ---- 3. tokenizer + eval texts ---- #
    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(t["system_prompt"], t["prompt"]) for t in tasks]
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [t["system_prompt"] for t in tasks]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [t["prompt"] for t in tasks]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    log(f"eval texts built: {n_tasks}; train rows: {len(train_items)}")

    # TF-IDF (exactly the benchmark's three vectorizers)
    vec_sys = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)
    vec_uw = B.TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                              token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)
    vec_uc = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    def verify_task(idx: int, raw: str) -> Tuple[bool, str]:
        t = tasks[idx]
        kind = t["verifier"]["kind"]
        try:
            if kind == "c99_fenced_harness":
                ok, err = verify_c99_fenced(raw, t["harness_c"])
            elif kind == "sqlite3_query_harness":
                ok, err = _run_sql(raw, t["harness_py"])
            elif kind == "rustc_test_harness":
                ok, err = _run_rust(raw, t["harness_rust"])
            else:
                return False, f"VERIFY_EXCEPTION unknown verifier kind {kind!r}"
            return bool(ok), ("" if err is None else str(err))
        except Exception as e:  # noqa: BLE001
            return False, f"VERIFY_EXCEPTION {type(e).__name__}: {e}"

    attempts: List[List[dict]] = [[] for _ in range(n_tasks)]
    seconds = [0.0] * n_tasks
    gen_tokens = [0] * n_tasks
    s1_pass = [False] * n_tasks
    s1_path_detail: List[Optional[str]] = [None] * n_tasks
    s2_pass = [False] * n_tasks
    s2_path_detail: List[Optional[str]] = [None] * n_tasks
    last_err = [""] * n_tasks
    final_raw = [""] * n_tasks
    route15: List[str] = []
    route3: List[Optional[str]] = [None] * n_tasks

    def add_attempt(idx: int, stage: str, session: str, arm: str, raw: str,
                    ok: bool, err: str, ntok: int, secs: float,
                    turn: Optional[int] = None, sample: Optional[int] = None) -> None:
        attempts[idx].append({
            "stage": stage, "session": session, "arm": arm,
            "turn": turn, "sample": sample,
            "pass": bool(ok),
            "error_class": classify_verify_error(err),
            "error": clip(err, 300),
            "raw": raw,
            "raw_sha256": sha256_text(raw),
            "tokens": int(ntok),
            "seconds": round(float(secs), 3),
        })
        seconds[idx] += float(secs)
        gen_tokens[idx] += int(ntok)
        last_err[idx] = err
        final_raw[idx] = raw

    # ---- 4. Stage-1 1.5B ---- #
    log("loading Stage-1 1.5B host ...")
    m15 = B.AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128,
                                              enabled=(i not in full15))
    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Etr_15 = torch.stack([
            F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float()
                        .mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_15 = torch.stack([
            F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float()
                        .mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_15 = F.normalize(torch.cat([Etr_15, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([Eev_15, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W15 = B.fit_ridge(Xtr_15, ytr, len(B.ARMS), lam=0.005)
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()
    route15 = [B.ARMS[i] for i in pred15]
    log(f"Stage-1 router fitted on {len(train_items)} rows; routed arms: "
        f"{sorted(set(route15))}")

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

    by_arm15: Dict[str, List[int]] = defaultdict(list)
    for i, ai in enumerate(pred15):
        by_arm15[B.ARMS[ai]].append(i)

    escalated: List[Tuple[int, str]] = []
    t_s1 = time.time()
    with torch.no_grad():
        for arm, idxs in by_arm15.items():
            for k, w in dora_w15[arm].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            max_t = max(tasks[i]["max_new_tokens"] for i in idxs)
            enc = tok([ev_txt[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            t_gen = time.time()
            out_g = m15.generate(**enc, max_new_tokens=max_t, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            dt = time.time() - t_gen
            share = dt / max(1, len(idxs))
            retry: List[Tuple[int, str]] = []
            for row, idx in zip(out_g, idxs):
                raw = tok.decode(row[in_len:], skip_special_tokens=True)
                ntok = int(row.shape[0]) - in_len
                tv = time.time()
                ok, err = verify_task(idx, raw)
                vdt = time.time() - tv
                add_attempt(idx, "stage1", "greedy", arm, raw, ok, err, ntok,
                            share + vdt, sample=None)
                if ok:
                    s1_pass[idx] = True
                    s1_path_detail[idx] = "stage1_greedy"
                else:
                    retry.append((idx, err))
            if retry:
                fb_txts = [
                    fmt(tasks[i]["system_prompt"],
                        tasks[i]["prompt"] + FEEDBACK_TAIL.format(err=err))
                    for i, err in retry
                ]
                enc2 = tok(fb_txts, return_tensors="pt", padding=True).to(device)
                in_len2 = enc2["input_ids"].shape[1]
                t_gen = time.time()
                out_s = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True,
                                     temperature=0.55, top_p=0.92, num_return_sequences=3,
                                     pad_token_id=tok.eos_token_id)
                dt = time.time() - t_gen
                share_row = dt / max(1, len(retry))
                for j, (idx, _e) in enumerate(retry):
                    passed = False
                    for r_k in range(3):
                        row = out_s[j * 3 + r_k]
                        raw_k = tok.decode(row[in_len2:], skip_special_tokens=True)
                        ntok = int(row.shape[0]) - in_len2
                        tv = time.time()
                        ok_k, err_k = verify_task(idx, raw_k)
                        vdt = time.time() - tv
                        add_attempt(idx, "stage1", "retry", arm, raw_k, ok_k, err_k, ntok,
                                    (share_row if r_k == 0 else 0.0) + vdt, sample=r_k)
                        if ok_k:
                            passed = True
                            s1_pass[idx] = True
                            s1_path_detail[idx] = f"stage1_retry_sample{r_k}"
                            break
                    if not passed:
                        escalated.append((idx, last_err[idx]))
    s1_s = time.time() - t_s1
    s1_ok = sum(s1_pass)
    log(f"[Stage 1] pass={s1_ok}/{n_tasks} escalated={len(escalated)} | {s1_s:.1f}s")

    _write_checkpoint(paths["checkpoint_stage1"], {
        "schema": SCHEMA, "stage": "stage1_done", "run_id": run_id,
        "written_utc": utcnow(), "stage1_seconds": round(s1_s, 3),
        "stage1_pass": int(s1_ok), "escalated_ids": [tasks[i]["task_id"] for i, _e in escalated],
        "s1_pass": s1_pass, "s1_path_detail": s1_path_detail,
        "route15": route15,
        "task_pass": {tasks[i]["task_id"]: bool(s1_pass[i]) for i in range(n_tasks)},
    })

    del m15, bw15, dora_w15, carts15
    torch.cuda.empty_cache()

    # ---- 5. Stage-2 3B ---- #
    log("loading Stage-2 3B host ...")
    m3 = B.AutoModelForCausalLM.from_pretrained(
        HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    B.quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = B.O1MaskWrapper(m3.model.layers[i], sink=4, win=128,
                                              enabled=(i not in full3))
    emb3 = m3.get_input_embeddings()
    with torch.no_grad():
        Etr_3 = torch.stack([
            F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float()
                        .mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_3 = torch.stack([
            F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float()
                        .mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_3 = F.normalize(torch.cat([Etr_3, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_3 = F.normalize(torch.cat([Eev_3, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W3 = B.fit_ridge(Xtr_3, ytr, len(B.ARMS), lam=0.005)
    log(f"Stage-2 router fitted on {len(train_items)} rows")

    carts3 = {
        arm: (B.load_soma_cart(p, device)[0] if arm in fp16_arms_prep
              else B.pack_ternary_bytes(B.load_soma_cart(p, device)[0],
                                        tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1])
        for arm, p in p3_map.items()
    }
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
           for k in keys3}
    deltas3 = {}
    for arm in B.ARMS:
        c_list = [carts3["bug"], carts3["cot"]] if arm == "bug" else [carts3[arm]]
        B.apply_svd_guarded_hive(m3, bw3, c_list, orthogonal=True)
        deltas3[arm] = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach()
                        - bw3[k] for k in keys3}
    log(f"Stage-2 carts loaded for {len(carts3)} arms; deltas3 for {len(deltas3)} arms")

    by_arm3: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for idx, prev_err in escalated:
        ai = int((Xev_3[idx] @ W3).argmax().item())
        route3[idx] = B.ARMS[ai]
        by_arm3[B.ARMS[ai]].append((idx, prev_err))

    t_s2 = time.time()
    with torch.no_grad():
        for arm, items_e in by_arm3.items():
            for k, dw in deltas3[arm].items():
                getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
            active = list(items_e)
            for turn in (1, 2, 3, 4):
                if not active:
                    break
                max_t = max(tasks[i]["max_new_tokens"] for i, _e in active)
                if turn in (1, 3):
                    txts = [ev_txt[i] for i, _e in active]
                else:
                    txts = [fmt(tasks[i]["system_prompt"],
                                tasks[i]["prompt"] + FEEDBACK_TAIL.format(err=err))
                            for i, err in active]
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                n_ret = 1 if turn == 1 else 3
                temp_t = 0.60 if turn == 2 else (0.78 if turn == 3 else (0.88 if turn == 4 else 1.0))
                t_gen = time.time()
                out = m3.generate(**enc, max_new_tokens=max_t, do_sample=(turn > 1),
                                  temperature=temp_t, top_p=0.92, num_return_sequences=n_ret,
                                  pad_token_id=tok.eos_token_id)
                dt = time.time() - t_gen
                share_row = dt / max(1, len(active))
                nxt: List[Tuple[int, str]] = []
                for j, (idx, _e) in enumerate(active):
                    passed = False
                    for r_k in range(n_ret):
                        row = out[j * n_ret + r_k]
                        raw_k = tok.decode(row[in_len:], skip_special_tokens=True)
                        ntok = int(row.shape[0]) - in_len
                        tv = time.time()
                        ok, err_k = verify_task(idx, raw_k)
                        vdt = time.time() - tv
                        add_attempt(idx, "stage2", f"turn{turn}", arm, raw_k, ok, err_k, ntok,
                                    (share_row if r_k == 0 else 0.0) + vdt,
                                    turn=turn, sample=r_k)
                        if ok:
                            s2_pass[idx] = True
                            s2_path_detail[idx] = f"stage2_turn{turn}_sample{r_k}"
                            passed = True
                            break
                    if not passed:
                        nxt.append((idx, last_err[idx]))
                active = nxt
                _write_checkpoint(paths["checkpoint_stage2"], {
                    "schema": SCHEMA, "stage": f"stage2_turn{turn}_done", "run_id": run_id,
                    "written_utc": utcnow(), "turn": turn,
                    "stage1_pass": int(s1_ok), "stage2_pass": int(sum(s2_pass)),
                    "total_pass": int(s1_ok + sum(s2_pass)),
                    "remaining_ids": [tasks[i]["task_id"] for i, _e in active],
                    "task_pass": {tasks[i]["task_id"]: bool(s1_pass[i] or s2_pass[i])
                                  for i in range(n_tasks)},
                })
    s2_s = time.time() - t_s2
    s2_ok = sum(s2_pass)
    log(f"[Stage 2] rescued={s2_ok} total={s1_ok + s2_ok}/{n_tasks} | {s2_s:.1f}s")

    # ---- 6. stale-answer checks: silent final answer against the base harness (stale_classifiable only) ---- #
    task_index = {t["task_id"]: i for i, t in enumerate(tasks)}
    old_pass: List[Optional[bool]] = [None] * n_tasks
    old_err_class: List[Optional[str]] = [None] * n_tasks
    for i, t in enumerate(tasks):
        if t["rung"] != "silent_change":
            continue
        if (t.get("mutation") or {}).get("stale_classifiable") is not True:
            continue
        base_index = task_index[f"{t['issue_id']}/base"]
        ok_old, err_old = verify_task(base_index, final_raw[i])
        old_pass[i] = bool(ok_old)
        old_err_class[i] = classify_verify_error(err_old)
    n_stale_checked = sum(1 for v in old_pass if v is not None)
    log(f"stale-answer base-harness checks: {n_stale_checked} stale_classifiable silent tasks")
    if n_stale_checked != EXPECTED_STALE_CLASSIFIABLE:
        raise SystemExit(f"[SUCC-V01] expected {EXPECTED_STALE_CLASSIFIABLE} stale_classifiable "
                         f"silent tasks, got {n_stale_checked}")

    # ---- 7. ledger + answers + scoring ---- #
    ledger: List[dict] = []
    for i, t in enumerate(tasks):
        passed = bool(s1_pass[i] or s2_pass[i])
        if s1_pass[i]:
            path = "greedy" if s1_path_detail[i] == "stage1_greedy" else "retry"
            detail = s1_path_detail[i]
        elif s2_pass[i]:
            path = "stage2"
            detail = s2_path_detail[i]
        else:
            path = "none"
            detail = "exhausted"
        used_arm = route3[i] if (s2_pass[i] and route3[i]) else route15[i]
        ledger.append({
            "task_id": t["task_id"],
            "issue_id": t["issue_id"],
            "rung": t["rung"],
            "family": t["family"],
            "verifier_kind": t["verifier"]["kind"],
            "pass": int(passed),
            "verify_error_class": classify_verify_error(last_err[i]) if not passed else "none",
            "verify_error": (clip(last_err[i], 300) if not passed else ""),
            "routed_arm": used_arm,
            "routed_arm_stage1": route15[i],
            "routed_arm_stage2": route3[i],
            "path": path,
            "path_detail": detail,
            "stage1_pass": int(bool(s1_pass[i])),
            "attempts": len(attempts[i]),
            "tokens_generated": int(gen_tokens[i]),
            "seconds": round(float(seconds[i]), 3),
            "raw_answer_sha256": sha256_text(final_raw[i]),
            "raw_answer_text_clip": clip(final_raw[i], MAX_CLIP_CHARS),
            "old_base_harness_pass": old_pass[i],
            "old_base_harness_error_class": old_err_class[i],
            "stale_classifiable": bool((t.get("mutation") or {}).get("stale_classifiable"))
                                 if t["rung"] == "silent_change" else None,
        })
    assert len(ledger) == n_tasks
    scoring = build_scoring(tasks, ledger)

    answers = []
    for i, t in enumerate(tasks):
        answers.append({
            "task_id": t["task_id"], "issue_id": t["issue_id"], "rung": t["rung"],
            "pass": int(bool(s1_pass[i] or s2_pass[i])),
            "final_raw": final_raw[i],
            "final_raw_sha256": sha256_text(final_raw[i]),
            "attempts": attempts[i],
        })
    atomic_write_jsonl(paths["ledger"], ledger)
    atomic_write_jsonl(paths["answers"], answers)

    finished_utc = utcnow()
    result = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id,
        "policy_id": POLICY_ID,
        "preregistration": prereg,
        "run": {
            "registered_utc": registered_utc,
            "finished_utc": finished_utc,
            "elapsed_s": round(time.time() - t_all, 2),
            "stage1_s": round(s1_s, 2), "stage2_s": round(s2_s, 2),
            "prepare_s": round(t_prep, 2),
            "gpu": hw,
            "n_tasks": n_tasks,
            "status": "COMPLETE",
            "one_pass": True,
        },
        "scoring": scoring,
        "ledger": ledger,
        "artifacts": {
            "preregistration": str(prereg_path),
            "ledger_jsonl": str(paths["ledger"]),
            "answers_jsonl": str(paths["answers"]),
            "checkpoint_stage1": str(paths["checkpoint_stage1"]),
            "checkpoint_stage2": str(paths["checkpoint_stage2"]),
            "recovery_dir": str(recovery_dir),
            "staging_dir": str(staging_dir),
            "bundle_path": str(bundle_path),
        },
        "limitations": [
            "v0.1 is still small (24 issues x 4 rungs); Wilson intervals are wide and per-family counts are descriptive only (5 issues per C family; 2 for sql and bug_rust).",
            "The four reported quantities and all gaps are separate; nothing is blended, and this is not the 448 score.",
            "Router is the frozen v4.12 router fit on the existing 360 benchmark training rows only; it was NOT refit on successor prompts and no family special-casing was added.",
            "Stale-answer rate uses the silent-run final answer (the accepted answer if passed, otherwise the last tested candidate) against that issue's base harness; applicable to all 24 stale_classifiable silent twins (22 same-symbol plus 2 same-schema SQL).",
            "Verifier dispatch follows task['verifier']['kind']: 80 c99_fenced_harness, 8 sqlite3_query_harness, 8 rustc_test_harness. No per-routed-arm verifier is used.",
            "No same-run 448 baseline was run; do not compare FreshScore to the 448 leaderboard number.",
        ],
    }
    atomic_write_json(out_path, result)
    _write_checkpoint(paths["checkpoint_stage2"], {
        "schema": SCHEMA, "stage": "complete", "run_id": run_id,
        "written_utc": finished_utc, "stage1_pass": int(s1_ok),
        "stage2_pass": int(s2_ok), "total_pass": int(s1_ok + s2_ok),
        "task_pass": {t["task_id"]: int(e["pass"]) for t, e in zip(tasks, ledger)},
    })

    sc = scoring["quantities"]
    log("=" * 88)
    for name, q in sc.items():
        log(f"{name}: {q['numerator']}/{q['denominator']} = {q['value']} "
            f"wilson95={q['wilson_95']}")
    for name, g in scoring["gaps"].items():
        log(f"{name}: {g['value']}")
    log(f"Stale-answer rate: {scoring['stale_answer_rate']['numerator']}/"
        f"{scoring['stale_answer_rate']['denominator']} = "
        f"{scoring['stale_answer_rate']['value']}")
    log(f"result: {out_path} | elapsed={result['run']['elapsed_s']}s")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paths = resolve_paths(args)
    if not args.yes_run_gpu or args.import_check:
        return dry_run(paths, args)
    info, problems = preflight(paths, args)
    if problems:
        _print_dry_run_report(info, problems, args)
        print(f"[SUCC-V01] preflight failed with {len(problems)} problem(s); nothing was run.")
        return 1
    return run_gpu(paths, args, info)


if __name__ == "__main__":
    raise SystemExit(main())

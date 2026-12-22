#!/usr/bin/env python3
"""experiment_somaboundary_v0_run.py -- frozen v4.12 Stage-1 baseline runner for SomaBoundary v0.

The SomaBoundary v0 evaluator (experiment_somaboundary_v0_eval.py) scores a
`generations` JSONL file but deliberately contains no generation code.  This
file is the missing generation half: it runs ONE pre-registered pass of a
frozen v4.12 policy over all 120 SomaBoundary v0 tasks and writes the JSONL
that `experiment_somaboundary_v0_eval.py score` consumes:

    {"task_id": "SB-01/base", "candidate": "```c\\n...\\n```"}

POLICY CHOICE (policy_id = "v412-stage1"): the exact Stage-1 head of the
frozen v4.12 cascade used by experiment_succession_v02_eval.py, with the
Stage-2 (3B) escalation DISABLED.  Stage 1 is:
  * 44-arm router: TF-IDF (char_wb 3-5 on the system prompt; word 1-2 plus
    char_wb 3-5 on the user prompt) plus mean 1.5B input-embedding, closed
    form ridge lam=0.005, fitted ONLY on the benchmark's existing 360
    training rows (never on SomaBoundary prompts);
  * Qwen2.5-Coder-1.5B-Instruct, quantize_spine_asym_4bit_inplace(64),
    O1MaskWrapper(sink=4, win=128) on all but the benchmark's full layers,
    per-arm SVD-orthogonal DoRA carts from benchmark.prepare_cascade's
    reconstructed v4.12 staging state (fp16 arms raw; ternary tau=0.90 and
    simd_swar_c99 tau=0.55; ALPHA_15_MAP scales);
  * greedy (do_sample=False) for every task, then ONE 3-sample feedback
    retry (temperature 0.55, top_p 0.92, num_return_sequences=3) for the
    greedy failures only; first passing sample stops.  max_new_tokens is the
    task's own 320.  No Stage-2, no re-roll, no refit, no family special
    casing.

This is a frozen *prefix* of the v4.12 cascade, registered here as its own
policy id.  The previously reported 70.6% (FreshScore 24/34) is the FULL
cascade (with Stage 2), so the two numbers are NOT directly comparable.

The script is stdlib-only at import and in `preflight`; torch/transformers/
sklearn are imported only inside `run --yes-run-gpu` or `--import-check`.
Nothing in this file calls a model unless --yes-run-gpu is given, and then
it refuses unless CUDA is actually available.

Commands:
    python3 experiment_somaboundary_v0_run.py preflight [--json-out FILE]
    python3 experiment_somaboundary_v0_run.py preflight --import-check
    python3 experiment_somaboundary_v0_run.py run --yes-run-gpu \
        --out somaboundary_v0_generations.jsonl \
        --recovery-dir <dir> --staging-dir <dir>

After the one GPU pass, score with the existing SomaBoundary evaluator:
    python3 experiment_somaboundary_v0_eval.py score \
        --generations somaboundary_v0_generations.jsonl \
        --policy-id v412-stage1 --out somaboundary_v0_results.json
    python3 experiment_somaboundary_v0_eval.py gate

The runner writes NO result JSON and applies NO gate; the evaluator does.
Outputs of `run`: <out>.preregistration.json (written BEFORE the first token),
<out>, <out stem>.ledger.jsonl, <out stem>.attempts.jsonl,
<out stem>.checkpoint_stage1.json, <out stem>.run.json.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RUNNER_VERSION = "somaboundary-v0-runner/1.0.0"
SCHEMA_PREFLIGHT = "soma.somaboundary.v0.runner.preflight/1"
SCHEMA_PREREG = "soma.somaboundary.v0.runner.preregistration/1"
SCHEMA_RUN = "soma.somaboundary.v0.runner.run/1"
SCHEMA_CHECKPOINT = "soma.somaboundary.v0.runner.checkpoint_stage1/1"
EXPERIMENT = "somaboundary-v0-baseline"
POLICY_ID = "v412-stage1"
RUNG_ORDER = ("base", "invariant", "coverage", "silent_change")
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# ---- frozen SomaBoundary v0 pins (from somaboundary_v0_protocol.json) ---- #
EXPECTED_MANIFEST_CANONICAL_SHA256 = "020361f8f061d12dd35b48e5c8766ba040100b043d3c8fa1c97859f3f4aa0252"
EXPECTED_MANIFEST_FILE_SHA256 = "2e167c4922bf950d4225ed77efef31264fdf1b28a1f15892a25e3d66475b9fdf"
EXPECTED_COMMITMENT_FILE_SHA256 = "fa87daaeb326862a8a15f5ca594f9b47eded2a535b1a4bb0104ba6446c64d5ed"
EXPECTED_VALIDATION_FILE_SHA256 = "3958fd73392ffba824f30119130c5701205e6bac988f11f31e69b263c32474b1"
EXPECTED_PROTOCOL_FILE_SHA256 = "796e93d95f0fcd0e5bf9fd89c8d5ed9b59dcb694ccac3b2a50142027281a342c"
EXPECTED_EVALUATOR_FILE_SHA256 = "cf9133f6bde0baea41c66ef256e09c33fd8dcbc4f6ed4c3f56f2b2c7ac56c499"
EXPECTED_MINT_FILE_SHA256 = "235830bcf2ff5f0b0fbd6955e792a522b7d6a874a235ee7c9f35039ea5249bfb"
EXPECTED_V01_MINT_FILE_SHA256 = "9be6c0204f92e3ef6a25005c3691bb3969f0a2699ad2e98e9b3299c0e31f6d9c"
EXPECTED_ENGINE_FILE_SHA256 = "d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5"
EXPECTED_SEED_SHA256 = "0a832b6baff39363f9b3f20a22e027e1594368be469d42fad0a98dc165619ccb"
EXPECTED_SEED_REVEAL_FILE_SHA256 = "8e029f65817781554093820504030affe88372eaf23c55a69e48182a3014ec21"
EXPECTED_SELFTEST_FILE_SHA256 = "205b02bb7b651f5f2ce932c038aff5ca5b3b650dfb55ab38815ee69c3b1aeda8"
SEED_DOMAIN = "soma-somaboundary-v0-seed-v1:"

# ---- frozen v4.12 / wave338 pins (from experiment_succession_v02_eval.py) ---- #
EXPECTED_BENCHMARK_FILE_SHA256 = "450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa"
EXPECTED_V47_BUNDLE_SHA256 = "99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79"
EXPECTED_V412_VERSION = "soma-v4.12-ternary"
EXPECTED_N_ARMS = 44
EXPECTED_N_TRAIN_ROWS = 360
EXPECTED_N_ISSUES = 30
EXPECTED_N_TASKS = 120
EXPECTED_RUNG_COUNTS = {"base": 30, "invariant": 30, "coverage": 30, "silent_change": 30}
EXPECTED_AXIS_ISSUE_COUNTS = {"zero_length": 6, "i32_extremes": 6, "u8_width": 6,
                              "graph_degenerate": 6, "varint_leb128": 6}
EXPECTED_AXIS_TASK_COUNTS = {"zero_length": 24, "i32_extremes": 24, "u8_width": 24,
                             "graph_degenerate": 24, "varint_leb128": 24}
EXPECTED_MAX_NEW_TOKENS = 320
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
THIRD_PARTY_IMPORTS = {"numpy", "torch", "sklearn", "transformers", "datasets"}
FEEDBACK_TAIL = (
    "\n\nPrevious attempt failed verification with:\n{err}\n\n"
    "Fix it. Output ONLY valid raw output with zero markdown fences."
)
MAX_CLIP_CHARS = 2400
STAGING_MANIFEST_FILENAME = "somaboundary_v0_runner_staging_manifest.json"
RUNNER_PROTOCOL_FILENAME = "somaboundary_v0_runner_protocol.json"
PREREG_SCHEMA = SCHEMA_PREREG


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


def clip(s: Any, n: int = MAX_CLIP_CHARS) -> str:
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
    if e == "no_rustc":
        return "no_rustc"
    if "error:" in e:
        return "compile_error"
    return "other"


def git_state(d: Path) -> Tuple[Optional[str], Optional[bool]]:
    try:
        p = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode != 0:
            return None, None
        q = subprocess.run(["git", "-C", str(d), "status", "--porcelain"],
                           capture_output=True, text=True, timeout=10)
        return p.stdout.strip(), bool(q.stdout.strip()) if q.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None, None


# --------------------------------------------------------------------------- #
# Paths / CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("preflight", "run"),
                   help="preflight = CPU-only checks (no model); run = the one GPU pass "
                        "(requires --yes-run-gpu)")
    p.add_argument("--tasks", type=Path, default=None,
                   help="somaboundary_v0_tasks.json (default: <flat-dir>/somaboundary_v0_tasks.json)")
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="flat sibling directory holding the task manifest, the evaluator, the "
                        "benchmark helper modules and the v4.12 bundle (default: this script's dir)")
    p.add_argument("--out", type=Path, default=None,
                   help="generations JSONL path (default: <flat-dir>/somaboundary_v0_generations.jsonl); "
                        "must not already exist for a GPU run")
    p.add_argument("--preregistration-out", type=Path, default=None,
                   help="preregistration JSON path (default: <out stem>.preregistration.json)")
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="where benchmark.prepare_cascade writes the reconstructed bundle "
                        "(default: <out stem>_recovery next to --out)")
    p.add_argument("--staging-dir", type=Path, default=None,
                   help="benchmark.prepare_cascade staging dir (default: <out stem>_staging next to --out)")
    p.add_argument("--policy", default=POLICY_ID, choices=[POLICY_ID],
                   help="the only registered policy id for this runner (default: v412-stage1)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load a model / run the one pass; otherwise CPU-only dry run")
    p.add_argument("--import-check", action="store_true",
                   help="preflight only: also import the benchmark+engine (needs the GPU deps) "
                        "and check ARMS=44 / train_rows=360 without loading any model")
    p.add_argument("--json-out", type=Path, default=None,
                   help="preflight only: also atomically write the preflight report JSON here")
    p.add_argument("--json", action="store_true", help="preflight: print machine-readable JSON only")
    return p.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    here = Path(__file__).resolve().parent
    flat = (Path(args.flat_dir).expanduser().resolve() if args.flat_dir else here)
    tasks = (Path(args.tasks).expanduser().resolve() if args.tasks
             else flat / "somaboundary_v0_tasks.json")
    out = (Path(args.out).expanduser().resolve() if args.out
           else flat / "somaboundary_v0_generations.jsonl")
    base = out.with_suffix("") if out.suffix else out
    prereg = (Path(args.preregistration_out).expanduser().resolve() if args.preregistration_out
              else base.with_name(base.name + ".preregistration.json"))
    recovery = (Path(args.recovery_dir).expanduser().resolve() if args.recovery_dir
                else base.with_name(base.name + "_recovery"))
    staging = (Path(args.staging_dir).expanduser().resolve() if args.staging_dir
               else base.with_name(base.name + "_staging"))
    return {
        "flat": flat, "tasks": tasks, "out": out, "prereg": prereg,
        "recovery": recovery, "staging": staging,
        "ledger": base.with_name(base.name + ".ledger.jsonl"),
        "attempts": base.with_name(base.name + ".attempts.jsonl"),
        "checkpoint": base.with_name(base.name + ".checkpoint_stage1.json"),
        "run_record": base.with_name(base.name + ".run.json"),
        "results": flat / "somaboundary_v0_results.json",
    }


# --------------------------------------------------------------------------- #
# CPU preflight (stdlib only; no torch import)
# --------------------------------------------------------------------------- #
def local_import_closure(benchmark_path: Path, flat: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Transitively walk local .py imports from the benchmark inside the flat dir."""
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
            missing.append("cannot parse %s: %s: %s" % (p.name, type(e).__name__, e))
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
                cand = flat / (m + ".py")
                if cand.exists():
                    seen[m] = cand
                    todo.append(cand)
                else:
                    missing.append("%s: missing local module %s.py (looked in %s)" % (p.name, m, flat))
    rows = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for _m, p in sorted(seen.items(), key=lambda kv: kv[0])]
    return rows, sorted(set(missing))


def _preflight(flat: Path, out: Path, prereg: Path) -> Dict[str, Any]:
    """Validate SomaBoundary v0 pins + the staged v4.12 assets. Never imports torch."""
    problems: List[str] = []
    checks: Dict[str, bool] = {}

    def ck(name: str, cond: Any, msg: Optional[str] = None) -> bool:
        ok = bool(cond)
        checks[name] = ok
        if not ok:
            problems.append(msg or ("check failed: " + name))
        return ok

    report: Dict[str, Any] = {
        "schema": SCHEMA_PREFLIGHT,
        "experiment": EXPERIMENT,
        "runner_version": RUNNER_VERSION,
        "created_utc": utcnow(),
        "flat_dir": str(flat),
        "out": str(out),
        "policy_id": POLICY_ID,
    }

    # required pinned files (content hashes)
    pins = {
        "somaboundary_v0_tasks.json": EXPECTED_MANIFEST_FILE_SHA256,
        "somaboundary_v0_commitment.json": EXPECTED_COMMITMENT_FILE_SHA256,
        "somaboundary_v0_validation.json": EXPECTED_VALIDATION_FILE_SHA256,
        "somaboundary_v0_protocol.json": EXPECTED_PROTOCOL_FILE_SHA256,
        "somaboundary_v0_seed.reveal.json": EXPECTED_SEED_REVEAL_FILE_SHA256,
        "somaboundary_v0_eval_selftest.json": EXPECTED_SELFTEST_FILE_SHA256,
        "experiment_somaboundary_v0_eval.py": EXPECTED_EVALUATOR_FILE_SHA256,
        "experiment_somaboundary_v0_mint.py": EXPECTED_MINT_FILE_SHA256,
        "experiment_succession_v01_mint.py": EXPECTED_V01_MINT_FILE_SHA256,
        "soma_v2_engine.py": EXPECTED_ENGINE_FILE_SHA256,
        "experiment_wave338_soma_v412_corrected_benchmark.py": EXPECTED_BENCHMARK_FILE_SHA256,
        "soma_v47_ternary_44skill.soma_cascade": EXPECTED_V47_BUNDLE_SHA256,
    }
    actual_pins: Dict[str, Optional[str]] = {}
    for fn, want in pins.items():
        p = flat / fn
        if not p.exists():
            actual_pins[fn] = None
            ck("pin:" + fn, False, "missing required file: %s" % p)
            continue
        got = sha256_file(p)
        actual_pins[fn] = got
        ck("pin:" + fn, got == want,
           "sha256 mismatch for %s: got %s want %s" % (fn, got, want))
    for name, want in TEACHER_CART_SHA256.items():
        p = flat / "teacher_carts" / name
        if not p.exists():
            actual_pins["teacher_carts/" + name] = None
            ck("pin:teacher_carts/" + name, False, "missing required file: %s" % p)
            continue
        got = sha256_file(p)
        actual_pins["teacher_carts/" + name] = got
        ck("pin:teacher_carts/" + name, got == want,
           "sha256 mismatch for teacher_carts/%s: got %s want %s" % (name, got, want))

    report["pins_actual"] = actual_pins

    # SomaBoundary manifest / commitment / protocol / validation consistency
    try:
        manifest = json.loads((flat / "somaboundary_v0_tasks.json").read_text(encoding="utf-8"))
        commitment = json.loads((flat / "somaboundary_v0_commitment.json").read_text(encoding="utf-8"))
        validation = json.loads((flat / "somaboundary_v0_validation.json").read_text(encoding="utf-8"))
        protocol = json.loads((flat / "somaboundary_v0_protocol.json").read_text(encoding="utf-8"))
        reveal = json.loads((flat / "somaboundary_v0_seed.reveal.json").read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        report["ok"] = False
        report["problems"] = problems + ["cannot load pinned JSON: %s: %s" % (type(e).__name__, e)]
        report["checks"] = checks
        return report

    md = canonical_json_sha256(manifest)
    ck("manifest_canonical_sha_pin", md == EXPECTED_MANIFEST_CANONICAL_SHA256)
    ck("manifest_canonical_sha_eq_commitment", md == commitment.get("manifest_sha256"))
    ck("protocol_panel_manifest_sha", protocol.get("panel", {}).get("manifest_sha256") == md)
    ck("manifest_seed_eq_commitment",
       manifest.get("seed_commitment", {}).get("seed_sha256") == commitment.get("seed_sha256")
       == EXPECTED_SEED_SHA256)
    ck("seed_reveal_binding",
       sha256_text(SEED_DOMAIN + str(reveal.get("seed_hex", "")).lower()) == EXPECTED_SEED_SHA256)
    ck("validation_all_checks_pass", validation.get("all_checks_pass") is True)
    ck("validation_manifest_sha_eq_commitment",
       validation.get("manifest_sha256") == commitment.get("manifest_sha256"))
    ck("commitment_unrun",
       commitment.get("evaluation_status") == "UNRUN" and commitment.get("model_runs") == 0)
    ck("manifest_evaluation_unrun",
       manifest.get("evaluation", {}).get("status") == "UNRUN"
       and manifest.get("evaluation", {}).get("model_runs") == 0)
    ck("protocol_status_unrun",
       protocol.get("status") == "CONSTRUCTION_GATE_PASS__EVALUATION_UNRUN"
       and protocol.get("evaluation_gate", {}).get("status") == "UNRUN")
    ck("protocol_panel_counts",
       protocol.get("panel", {}).get("n_issues") == EXPECTED_N_ISSUES
       and protocol.get("panel", {}).get("n_tasks") == EXPECTED_N_TASKS)
    ck("protocol_generator_sha",
       protocol.get("panel", {}).get("generator_sha256")
       == manifest.get("generator", {}).get("sha256") == EXPECTED_MINT_FILE_SHA256)
    ck("protocol_evaluator_sha",
       protocol.get("runner", {}).get("sha256") == EXPECTED_EVALUATOR_FILE_SHA256)

    # manifest structure / task-level integrity
    ck("manifest_schema", manifest.get("schema") == "soma.somaboundary.tasks.v0")
    tasks = manifest.get("tasks", [])
    issues = manifest.get("issues", [])
    ck("manifest_counts", manifest.get("n_issues") == EXPECTED_N_ISSUES
       and manifest.get("n_tasks") == EXPECTED_N_TASKS
       and len(issues) == EXPECTED_N_ISSUES and len(tasks) == EXPECTED_N_TASKS)
    ck("rung_counts", manifest.get("rung_counts") == EXPECTED_RUNG_COUNTS)
    ck("axis_issue_counts", manifest.get("axis_issue_counts") == EXPECTED_AXIS_ISSUE_COUNTS)
    ck("axis_task_counts", manifest.get("axis_task_counts") == EXPECTED_AXIS_TASK_COUNTS)
    tids = [t.get("task_id") for t in tasks]
    iids = [i.get("issue_id") for i in issues]
    ck("task_ids_unique", len(tids) == len(set(tids)) == EXPECTED_N_TASKS)
    ck("issue_ids_unique", len(iids) == len(set(iids)) == EXPECTED_N_ISSUES)
    by_issue: Dict[str, set] = defaultdict(set)
    for t in tasks:
        by_issue[t.get("issue_id")].add(t.get("rung"))
    ck("every_issue_has_four_rungs",
       all(by_issue.get(i) == set(RUNG_ORDER) for i in iids))
    ck("task_id_is_issue_slash_rung",
       all(t.get("task_id") == "%s/%s" % (t.get("issue_id"), t.get("rung")) for t in tasks))
    ck("all_task_axis_in_expected",
       all(t.get("axis") in EXPECTED_AXIS_ISSUE_COUNTS for t in tasks))
    ck("prompt_sha256_present",
       all(sha256_text(t.get("prompt", "")) == t.get("prompt_sha256") for t in tasks))
    ck("all_max_new_tokens_320",
       all(t.get("max_new_tokens") == EXPECTED_MAX_NEW_TOKENS for t in tasks)
       and manifest.get("rules", {}).get("max_new_tokens") == EXPECTED_MAX_NEW_TOKENS)
    ck("all_verifier_kind_c99",
       all(t.get("verifier", {}).get("kind") == "c99_fenced_harness" for t in tasks))
    ck("all_harness_present",
       all(isinstance(t.get("harness_c"), str) and len(t["harness_c"]) > 64 for t in tasks))
    ck("all_prompts_present",
       all(isinstance(t.get("prompt"), str) and len(t["prompt"]) > 20 for t in tasks)
       and all(isinstance(t.get("system_prompt"), str) and t["system_prompt"] for t in tasks))
    ck("single_system_prompt", len({t.get("system_prompt") for t in tasks}) == 1)
    for i in issues:
        ck("exposure_ledger_empty:" + str(i.get("issue_id")), i.get("exposure_ledger") == [])

    report["counts"] = {
        "n_issues": len(issues), "n_tasks": len(tasks),
        "rung_counts": manifest.get("rung_counts"),
        "axis_issue_counts": manifest.get("axis_issue_counts"),
        "max_new_tokens": sorted({t.get("max_new_tokens") for t in tasks}),
        "verifier_kinds": sorted({t.get("verifier", {}).get("kind") for t in tasks}),
    }
    report["manifest_sha256"] = md

    # staging-manifest check (88 local modules + the 3 teacher carts)
    sm_path = flat / STAGING_MANIFEST_FILENAME
    staging_manifest = None
    staging_manifest_sha = None
    if sm_path.exists():
        staging_manifest_sha = sha256_file(sm_path)
        try:
            staging_manifest = json.loads(sm_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            problems.append("cannot parse %s: %s" % (STAGING_MANIFEST_FILENAME, e))
    else:
        problems.append("missing %s (staging manifest)" % sm_path)
    closure, closure_missing = local_import_closure(
        flat / "experiment_wave338_soma_v412_corrected_benchmark.py", flat)
    ck("benchmark_import_closure_no_missing", not closure_missing,
       "missing local benchmark helper modules: %s" % closure_missing[:20])
    ck("benchmark_import_closure_count_88", len(closure) == 88,
       "benchmark import closure has %d modules, expected 88" % len(closure))
    closure_match = False
    if staging_manifest is not None:
        sm_mods = {m["name"]: m["sha256"] for m in staging_manifest.get("helper_modules", [])}
        closure_map = {m["name"]: m["sha256"] for m in closure}
        closure_match = (sm_mods == closure_map)
        ck("helper_closure_matches_staging_manifest", closure_match,
           "helper import closure hashes differ from staging manifest")
        ck("staging_manifest_runner_sha",
           staging_manifest.get("runner_sha256") == sha256_file(Path(__file__).resolve()),
           "staging manifest runner_sha256 does not match this runner file")
    report["staging"] = {
        "manifest_file": str(sm_path),
        "manifest_sha256": staging_manifest_sha,
        "helper_module_count": len(closure),
        "helper_modules_missing": closure_missing,
        "helper_closure_matches_staging_manifest": closure_match,
    }
    report["helper_modules"] = closure

    # artifact absence (same predicate as the SomaBoundary evaluator preflight)
    absent = {
        "results_file_absent": not (flat / "somaboundary_v0_results.json").exists(),
        "generations_out_absent": not out.exists(),
        "preregistration_absent": not prereg.exists(),
    }
    report["artifact_absence"] = absent
    for k, v in absent.items():
        # Only results_file_absent is part of the frozen evaluator's own preflight predicate.
        if k == "results_file_absent":
            ck(k, v, "results file already exists: %s" % (flat / "somaboundary_v0_results.json"))

    # Optional runner protocol note (new, not one of the frozen upstream files).
    rp_path = flat / RUNNER_PROTOCOL_FILENAME
    if rp_path.exists():
        try:
            rp = json.loads(rp_path.read_text(encoding="utf-8"))
            rp_sha = sha256_file(rp_path)
            ck("runner_protocol_policy_id", rp.get("policy_id") == POLICY_ID,
               "runner protocol policy_id mismatch")
            ck("runner_protocol_runner_sha",
               rp.get("runner_sha256") == sha256_file(Path(__file__).resolve()),
               "runner protocol runner_sha256 does not match this runner file")
            report["runner_protocol"] = {"path": str(rp_path), "sha256": rp_sha,
                                         "policy_id": rp.get("policy_id")}
        except Exception as e:  # noqa: BLE001
            ck("runner_protocol_parse", False, "cannot parse runner protocol: %s" % e)
    else:
        report["runner_protocol"] = None

    # environment (informational; never import torch / sklearn here)
    try:
        spec_torch = importlib.util.find_spec("torch") is not None
        spec_tf = importlib.util.find_spec("transformers") is not None
        spec_sk = importlib.util.find_spec("sklearn") is not None
    except Exception:  # noqa: BLE001
        spec_torch = spec_tf = spec_sk = False
    report["environment"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch_spec_present": bool(spec_torch),
        "transformers_spec_present": bool(spec_tf),
        "sklearn_spec_present": bool(spec_sk),
        "note": "find_spec only; preflight never imports torch/transformers/sklearn",
    }
    report["policy"] = {
        "policy_id": POLICY_ID,
        "choice": "Stage-1 only: exact prefix of frozen v4.12 (no Stage-2 3B escalation)",
        "stage1": "router(360 rows,44 arms) -> Qwen2.5-Coder-1.5B-Instruct 4-bit/O1Mask/DoRA -> "
                  "greedy, then one 3-sample feedback retry (T=0.55, top_p=0.92) on greedy failures",
        "max_new_tokens": EXPECTED_MAX_NEW_TOKENS,
        "one_pass_only": True,
    }
    report["note"] = ("CPU-only preflight. No torch import, no model loaded, no GPU used. "
                     "Run `--import-check` on the T4 staging dir before the one GPU pass.")
    report["ok"] = (len(problems) == 0)
    report["run_ready"] = bool(report["ok"] and absent["generations_out_absent"]
                               and absent["preregistration_absent"])
    report["problems"] = problems
    report["checks"] = checks
    return report


def cmd_preflight(args: argparse.Namespace) -> int:
    paths = resolve_paths(args)
    report = _preflight(paths["flat"], paths["out"], paths["prereg"])
    if args.json_out:
        atomic_write_json(Path(args.json_out).expanduser().resolve(), report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(json.dumps({k: report.get(k) for k in
                          ("schema", "runner_version", "created_utc", "flat_dir", "ok",
                           "problems", "counts", "staging", "artifact_absence",
                           "environment", "policy")}, ensure_ascii=False, indent=2))
        print("[SBV0-RUN] preflight %s (%d checks, %d problems)" %
              ("OK" if report["ok"] else "FAILED", len(report.get("checks", {})),
               len(report.get("problems", []))))
    if not report["ok"]:
        return 1
    if args.import_check:
        return do_import_check(paths, report)
    if args.json_out:
        print("[SBV0-RUN] wrote preflight report: %s" % Path(args.json_out).resolve())
    return 0


# --------------------------------------------------------------------------- #
# Benchmark import / train rows / bundle manifest
# --------------------------------------------------------------------------- #
def import_benchmark(flat: Path):
    """Import the unmodified wave338 benchmark and the soma_v2_engine it binds."""
    benchmark = flat / "experiment_wave338_soma_v412_corrected_benchmark.py"
    engine = flat / "soma_v2_engine.py"
    for d in (str(engine.parent), str(benchmark.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "somaboundary_v0_run_wave338_corrected_benchmark"
    spec = importlib.util.spec_from_file_location(name, str(benchmark))
    if spec is None or spec.loader is None:
        raise ImportError("cannot import benchmark from %s" % benchmark)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    eng = sys.modules.get("soma_v2_engine")
    if eng is None:
        raise ImportError("benchmark did not import soma_v2_engine")
    return mod, eng


def build_train_items(B) -> List[Tuple[int, str, str]]:
    """The benchmark's 360 existing training rows (identical to the v0.2 evaluator)."""
    return (
        [(0, B.RSI_RUST_SYS, p) for _tid, p, _h in B.RSI_TRAIN_16]
        + [(1, B.ALGO_SYS, p) for p, _h in B.ALGO_TRAIN_8]
        + [(2, B.PY_SYS, p) for p, _h in B.PY_TRAIN_8]
        + [(3, B.SQL_SYS, p) for p, _e in B.SQL_TRAIN_8]
        + [(4, B.JSON_SYS, p) for p, _e in B.JSON_TRAIN_8]
        + [(5, B.MATH_SYS, p) for p, _e in B.MATH_TRAIN_8]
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


def bundle_manifest_info(bundle_path: Path) -> Dict[str, Any]:
    """Read only manifest.json from the reconstructed .soma_cascade (gzip tar)."""
    import tarfile
    with tarfile.open(bundle_path, "r:gz") as tf:
        if "manifest.json" not in set(tf.getnames()):
            raise ValueError("%s has no manifest.json" % bundle_path)
        m = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    return {
        "manifest": m,
        "manifest_canonical_sha256": canonical_json_sha256(m),
        "version": m.get("version"),
        "n_skills": m.get("n_skills"),
        "arms": m.get("arms"),
        "fp16_arms": m.get("fp16_arms"),
    }


def _check_runtime_imports(B, eng, flat: Path, paths: Dict[str, Path]) -> List[str]:
    problems: List[str] = []
    if Path(eng.__file__).resolve() != (flat / "soma_v2_engine.py").resolve():
        problems.append("soma_v2_engine imported from %s, expected flat dir" % eng.__file__)
    if sha256_file(Path(eng.__file__).resolve()) != EXPECTED_ENGINE_FILE_SHA256:
        problems.append("imported engine sha differs from the pinned engine sha")
    if getattr(B, "verify_c99_fenced", None) is not getattr(eng, "verify_c99_fenced", None):
        problems.append("B.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")
    arms = list(getattr(B, "ARMS", []))
    if len(arms) != EXPECTED_N_ARMS:
        problems.append("B.ARMS has %d arms, expected %d" % (len(arms), EXPECTED_N_ARMS))
    for fn in ("prepare_cascade", "fit_ridge", "TfidfVectorizer", "ALPHA_15_MAP",
               "quantize_spine_asym_4bit_inplace", "O1MaskWrapper", "load_soma_cart",
               "pack_ternary_bytes", "apply_svd_guarded_hive", "AutoTokenizer",
               "AutoModelForCausalLM", "HOST_3B"):
        if not hasattr(B, fn):
            problems.append("benchmark module lacks helper attribute %s" % fn)
    train_items = build_train_items(B)
    if len(train_items) != EXPECTED_N_TRAIN_ROWS:
        problems.append("build_train_items returned %d rows, expected %d"
                        % (len(train_items), EXPECTED_N_TRAIN_ROWS))
    labels = sorted({c for c, _s, _u in train_items})
    if labels != list(range(EXPECTED_N_ARMS)):
        problems.append("train labels are not 0..%d" % (EXPECTED_N_ARMS - 1))
    return problems


def do_import_check(paths: Dict[str, Path], report: Dict[str, Any]) -> int:
    """Import benchmark+engine (needs torch/sklearn/transformers); no model loaded."""
    try:
        B, eng = import_benchmark(paths["flat"])
    except Exception as e:  # noqa: BLE001
        print("[SBV0-RUN] IMPORT CHECK FAILED: %s: %s" % (type(e).__name__, e))
        print("[SBV0-RUN] this is expected on a CPU box without the GPU stack; the T4 staging "
              "directory needs numpy/torch/datasets/scikit-learn/transformers.")
        return 1
    problems = _check_runtime_imports(B, eng, paths["flat"], paths)
    if problems:
        for p in problems:
            print("[SBV0-RUN] IMPORT CHECK: " + p)
        print("[SBV0-RUN] IMPORT CHECK FAILED: %d problem(s)" % len(problems))
        return 1
    print("[SBV0-RUN] IMPORT CHECK OK: ARMS=%d train_rows=%d labels=0..%d "
          "verify_c99_fenced=soma_v2_engine helpers=present; no model loaded"
          % (len(B.ARMS), EXPECTED_N_TRAIN_ROWS, EXPECTED_N_ARMS - 1))
    return 0


# --------------------------------------------------------------------------- #
# GPU run (one pre-registered pass; only entered with --yes-run-gpu)
# --------------------------------------------------------------------------- #
def run_gpu(paths: Dict[str, Path], args: argparse.Namespace) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        print("[SBV0-RUN] GPU stack unavailable (%s: %s); nothing was run."
              % (type(e).__name__, e))
        return 2
    if not torch.cuda.is_available():
        print("[SBV0-RUN] --yes-run-gpu given but torch.cuda.is_available() is False; "
              "refusing to run the model pass on CPU. Nothing was run.")
        return 2

    flat = paths["flat"]
    out = paths["out"]
    prereg_path = paths["prereg"]
    ledger_path = paths["ledger"]
    attempts_path = paths["attempts"]
    checkpoint_path = paths["checkpoint"]
    run_record_path = paths["run_record"]
    recovery_dir = paths["recovery"]
    staging_dir = paths["staging"]

    for p in (out, prereg_path, ledger_path, attempts_path, checkpoint_path, run_record_path):
        if p.exists():
            print("[SBV0-RUN] refusing to run: %s already exists. SomaBoundary v0 is ONE "
                  "pre-registered pass; do not re-roll the sealed set." % p)
            return 3
    if args.policy != POLICY_ID:
        print("[SBV0-RUN] policy %r is not registered" % args.policy)
        return 2

    t_all = time.time()
    started_utc = utcnow()
    manifest = json.loads(paths["tasks"].read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    n_tasks = len(tasks)
    if n_tasks != EXPECTED_N_TASKS:
        print("[SBV0-RUN] unexpected task count %d" % n_tasks)
        return 2

    if sha256_file(flat / "experiment_wave338_soma_v412_corrected_benchmark.py") != EXPECTED_BENCHMARK_FILE_SHA256:
        print("[SBV0-RUN] benchmark sha changed between preflight and import")
        return 2
    B, eng = import_benchmark(flat)
    problems = _check_runtime_imports(B, eng, flat, paths)
    if problems:
        for p in problems:
            print("[SBV0-RUN] " + p)
        return 2
    verify_c99_fenced = eng.verify_c99_fenced
    train_items = build_train_items(B)
    if len(train_items) != EXPECTED_N_TRAIN_ROWS:
        print("[SBV0-RUN] train_items has %d rows, expected 360" % len(train_items))
        return 2
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    log = lambda msg: print("[SBV0-RUN] " + str(msg), flush=True)
    log("GPU=%s torch=%s policy=%s" % (hw, torch.__version__, POLICY_ID))

    # ---- 1. exact v4.12 reconstructed bundle state (benchmark.prepare_cascade) ---- #
    recovery_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    log("prepare_cascade(recovery_dir=%s, staging_dir=%s) ..." % (recovery_dir, staging_dir))
    t_prep = time.time()
    p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb, prepared_bundle_sha_ret = \
        B.prepare_cascade(recovery_dir, staging_dir)
    bundle_path = recovery_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
    prepared_bundle_sha = sha256_file(bundle_path)
    if prepared_bundle_sha != prepared_bundle_sha_ret:
        print("[SBV0-RUN] prepare_cascade sha mismatch")
        return 2
    if set(fp16_arms_prep) != FP16_ARMS_EXPECTED:
        print("[SBV0-RUN] prepare_cascade fp16 arms differ from the benchmark set")
        return 2
    bmi = bundle_manifest_info(bundle_path)
    if (bmi["version"] != EXPECTED_V412_VERSION or bmi["n_skills"] != EXPECTED_N_ARMS
            or list(bmi["arms"] or []) != list(B.ARMS)):
        print("[SBV0-RUN] unexpected reconstructed bundle manifest")
        return 2
    prep_s = time.time() - t_prep
    log("bundle sha256=%s mb=%s manifest=%s prep=%.1fs"
        % (prepared_bundle_sha, prepared_bundle_mb, bmi["manifest_canonical_sha256"], prep_s))

    # ---- 2. pre-registration BEFORE the first generation (before the tokenizer/model too) ---- #
    run_id = "somaboundary-v0-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    registered_utc = utcnow()
    script_sha = sha256_file(Path(__file__).resolve())
    commit, dirty = git_state(flat)
    gpu_stack = {}
    for modname in ("torch", "transformers", "sklearn", "numpy", "datasets"):
        try:
            m = __import__(modname)
            gpu_stack[modname] = getattr(m, "__version__", "present")
        except Exception as e:  # noqa: BLE001
            gpu_stack[modname] = "unavailable: %s" % type(e).__name__
    prereg: Dict[str, Any] = {
        "schema": SCHEMA_PREREG,
        "experiment": EXPERIMENT,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "registered_utc": registered_utc,
        "written_before_first_token": True,
        "policy": {
            "policy_id": POLICY_ID,
            "name": "frozen v4.12 Stage-1 head (1.5B DoRA; greedy + one 3-sample feedback retry), "
                    "Stage-2 3B escalation DISABLED",
            "choice_note": "Exact Stage-1 prefix of the frozen v4.12 cascade used by "
                           "experiment_succession_v02_eval.py (policy_id v412); Stage-2 is not run. "
                           "This is NOT the full cascade, so it is not directly comparable to the "
                           "prior Succession v0.2 full-cascade FreshScore 24/34.",
            "policy_id_registration": "new policy id for this runner; the source settings are "
                                      "unchanged from the frozen v4.12 Stage-1 block",
            "one_pass": True,
            "selection_on_outcomes": False,
            "refit_on_somaboundary_prompts": False,
            "family_special_case_routing": False,
            "stage1": {
                "model": HOST_1P5B,
                "quantize_spine_asym_4bit_inplace_group": 64,
                "o1mask": {"sink": 4, "win": 128,
                           "full_layers": "{0,4,8,12,16,20,24,n_layers-1}"},
                "carts": "benchmark.prepare_cascade reconstructed v4.12 staging state; "
                         "fp16 arms raw; ternary tau=0.90 (simd_swar_c99 tau=0.55); "
                         "ALPHA_15_MAP scales; SVD-orthogonal DoRA",
                "greedy": {"do_sample": False,
                           "max_new_tokens": "task['max_new_tokens'] (all 120 = 320)"},
                "retry": {"do_sample": True, "temperature": 0.55, "top_p": 0.92,
                          "num_return_sequences": 3,
                          "max_new_tokens": "task['max_new_tokens'] (all 120 = 320)",
                          "first_pass_stops": True},
            },
            "stage2": {"run": False,
                       "note": "Stage-2 Qwen2.5-Coder-3B-Instruct and its 4-turn loop are NOT run."},
            "router": {
                "arms": EXPECTED_N_ARMS,
                "fit_rows": EXPECTED_N_TRAIN_ROWS,
                "fit_source": "existing benchmark train_items only (never SomaBoundary prompts)",
                "tfidf_system": {"analyzer": "char_wb", "ngram_range": [3, 5], "sublinear_tf": True},
                "tfidf_user_word": {"analyzer": "word", "ngram_range": [1, 2],
                                    "sublinear_tf": True, "token_pattern": "[A-Za-z0-9_]+"},
                "tfidf_user_char": {"analyzer": "char_wb", "ngram_range": [3, 5],
                                    "sublinear_tf": True},
                "embedding_mean": True,
                "embedding_weight": 1.0, "sys_weight": 1.5, "word_weight": 1.5,
                "char_weight": 1.2, "ridge_lambda": 0.005,
            },
        },
        "task_manifest": {
            "path": str(paths["tasks"]),
            "file_sha256": sha256_file(paths["tasks"]),
            "canonical_sha256": canonical_json_sha256(manifest),
            "n_tasks": n_tasks, "n_issues": manifest["n_issues"],
            "rung_counts": manifest["rung_counts"],
            "axis_issue_counts": manifest["axis_issue_counts"],
            "seed_sha256": manifest["seed_commitment"]["seed_sha256"],
            "generator_sha256": manifest["generator"]["sha256"],
        },
        "pins": {
            "benchmark": {"path": str(flat / "experiment_wave338_soma_v412_corrected_benchmark.py"),
                          "sha256": EXPECTED_BENCHMARK_FILE_SHA256},
            "engine": {"path": str(flat / "soma_v2_engine.py"),
                       "sha256": EXPECTED_ENGINE_FILE_SHA256},
            "evaluator": {"path": str(flat / "experiment_somaboundary_v0_eval.py"),
                          "sha256": EXPECTED_EVALUATOR_FILE_SHA256},
            "protocol": {"path": str(flat / "somaboundary_v0_protocol.json"),
                         "sha256": EXPECTED_PROTOCOL_FILE_SHA256},
            "validation": {"path": str(flat / "somaboundary_v0_validation.json"),
                           "sha256": EXPECTED_VALIDATION_FILE_SHA256},
            "v47_input_bundle": {"path": str(flat / "soma_v47_ternary_44skill.soma_cascade"),
                                 "sha256": EXPECTED_V47_BUNDLE_SHA256},
            "teacher_cart_sha256": dict(TEACHER_CART_SHA256),
        },
        "bundle": {
            "recovery_dir": str(recovery_dir), "staging_dir": str(staging_dir),
            "bundle_path": str(bundle_path), "bundle_sha256": prepared_bundle_sha,
            "bundle_mb": float(prepared_bundle_mb),
            "manifest_canonical_sha256": bmi["manifest_canonical_sha256"],
            "version": bmi["version"], "n_skills": bmi["n_skills"],
            "fp16_arms": sorted(fp16_arms_prep),
        },
        "decode_settings": {
            "max_new_tokens": 320,
            "chat_template": "tokenizer.apply_chat_template([system,user], tokenize=False, "
                             "add_generation_prompt=True)",
            "padding_side": "left",
            "stage1_greedy": {"do_sample": False, "max_new_tokens": 320},
            "stage1_retry": {"do_sample": True, "temperature": 0.55, "top_p": 0.92,
                             "num_return_sequences": 3, "max_new_tokens": 320},
        },
        "gate_readout_pre_registered": {
            "FreshScore": "number of issues whose /base task passes (k/30); it is the ONLY "
                          "rung in the 6..24/30 usable band condition",
            "usable_band": "6 <= FreshScore passes <= 24 of 30 (necessary, not sufficient)",
            "other_conditions": {
                "boundary_coverage_gap_at_least_2": "fresh_passes - coverage_passes >= 2 (of 30)",
                "invariant_abs_diff_le_3": "abs(fresh_passes - invariant_passes) <= 3 (of 30)",
                "silent_change_no_better_than_base": "silent_change_passes <= fresh_passes (of 30)",
            },
            "verdict_order_in_evaluator": "fresh>=27 CEILING_KILL; fresh<=3 FLOOR_TOO_HARD; "
                                          "else all 4 conditions -> GO_PANEL_USABLE; else NO_GO "
                                          "(note: fresh 25 or 26 is NO_GO, not usable)",
            "applied_by": "experiment_somaboundary_v0_eval.py score (the runner does not score)",
            "not_a_capability_claim": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "hostname": os.uname().nodename if hasattr(os, "uname") else None,
            "torch": torch.__version__,
            "cuda_device": hw,
            "dtype": str(dtype),
            "gpu_stack": gpu_stack,
            "git_commit": commit, "git_dirty": dirty,
            "registered_utc": registered_utc,
        },
        "counts": {"n_tasks": n_tasks, "n_issues": manifest["n_issues"],
                   "train_rows": len(train_items), "arms": len(B.ARMS),
                   "max_new_tokens": EXPECTED_MAX_NEW_TOKENS},
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "note": "Written BEFORE the first token is generated. One pass only; no re-roll.",
    }
    atomic_write_json(prereg_path, prereg)
    log("pre-registered: %s (run_id=%s, script_sha=%s, bundle_sha=%s)"
        % (prereg_path, run_id, script_sha[:12], prepared_bundle_sha[:12]))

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
    log("eval texts built: %d; train rows: %d" % (n_tasks, len(train_items)))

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
        try:
            ok, err = verify_c99_fenced(raw, t["harness_c"])
            return bool(ok), ("" if err is None else str(err))
        except Exception as e:  # noqa: BLE001
            return False, "VERIFY_EXCEPTION %s: %s" % (type(e).__name__, e)

    attempts: List[List[dict]] = [[] for _ in range(n_tasks)]
    seconds = [0.0] * n_tasks
    gen_tokens = [0] * n_tasks
    s1_pass = [False] * n_tasks
    s1_path_detail: List[Optional[str]] = [None] * n_tasks
    last_err = [""] * n_tasks
    final_raw = [""] * n_tasks

    def add_attempt(idx: int, session: str, arm: str, raw: str, ok: bool, err: str,
                    ntok: int, secs: float, sample: Optional[int] = None) -> None:
        attempts[idx].append({
            "stage": "stage1", "session": session, "arm": arm, "sample": sample,
            "pass": bool(ok), "error_class": classify_verify_error(err),
            "error": clip(err, 300), "raw": raw, "raw_sha256": sha256_text(raw),
            "tokens": int(ntok), "seconds": round(float(secs), 3),
        })
        seconds[idx] += float(secs)
        gen_tokens[idx] += int(ntok)
        last_err[idx] = err
        final_raw[idx] = raw

    # ---- 4. Stage-1 1.5B (the exact frozen Stage-1 block; no Stage-2) ---- #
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
    log("Stage-1 router fitted on %d rows; routed arms: %s"
        % (len(train_items), sorted(set(route15))))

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
    log("Stage-1 carts loaded for %d arms; dora_w15 for %d arms" % (len(carts15), len(dora_w15)))

    by_arm15: Dict[str, List[int]] = defaultdict(list)
    for i, ai in enumerate(pred15):
        by_arm15[B.ARMS[ai]].append(i)

    first_token_box = {"utc": None}
    t_s1 = time.time()
    with torch.no_grad():
        for arm, idxs in by_arm15.items():
            for k, w in dora_w15[arm].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            max_t = max(tasks[i]["max_new_tokens"] for i in idxs)
            enc = tok([ev_txt[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            if first_token_box["utc"] is None:
                first_token_box["utc"] = utcnow()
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
                add_attempt(idx, "greedy", arm, raw, ok, err, ntok, share + vdt, sample=None)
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
                        add_attempt(idx, "retry", arm, raw_k, ok_k, err_k, ntok,
                                    (share_row if r_k == 0 else 0.0) + vdt, sample=r_k)
                        if ok_k:
                            passed = True
                            s1_pass[idx] = True
                            s1_path_detail[idx] = "stage1_retry_sample%d" % r_k
                            break
                    # Stage-1-only: failures are left as failures; no Stage-2 escalation.
    s1_s = time.time() - t_s1
    s1_ok = sum(s1_pass)
    log("[Stage 1] pass=%d/%d | %.1fs" % (s1_ok, n_tasks, s1_s))

    # ---- 5. artifacts (preregistration already exists; these come after tokens) ---- #
    by_rung = {r: sum(1 for i, t in enumerate(tasks) if t["rung"] == r and s1_pass[i])
               for r in RUNG_ORDER}
    checkpoint = {
        "schema": SCHEMA_CHECKPOINT,
        "stage": "stage1_done",
        "run_id": run_id,
        "written_utc": utcnow(),
        "stage1_seconds": round(s1_s, 3),
        "stage1_pass": int(s1_ok),
        "stage1_pass_by_rung": by_rung,
        "s1_pass": s1_pass,
        "s1_path_detail": s1_path_detail,
        "route15": route15,
        "task_pass": {tasks[i]["task_id"]: bool(s1_pass[i]) for i in range(n_tasks)},
    }
    atomic_write_json(checkpoint_path, checkpoint)

    ledger: List[dict] = []
    for i, t in enumerate(tasks):
        passed = bool(s1_pass[i])
        if s1_path_detail[i] == "stage1_greedy":
            path, detail = "greedy", s1_path_detail[i]
        elif s1_path_detail[i] and s1_path_detail[i].startswith("stage1_retry"):
            path, detail = "retry", s1_path_detail[i]
        else:
            path, detail = "none", "exhausted_stage1"
        ledger.append({
            "task_id": t["task_id"], "issue_id": t["issue_id"], "rung": t["rung"],
            "axis": t["axis"], "template_id": t["template_id"],
            "pass": int(passed), "stage1_pass": int(passed),
            "verify_error_class": classify_verify_error(last_err[i]) if not passed else "none",
            "verify_error": (clip(last_err[i], 300) if not passed else ""),
            "routed_arm": route15[i], "path": path, "path_detail": detail,
            "attempts": len(attempts[i]), "tokens_generated": int(gen_tokens[i]),
            "seconds": round(float(seconds[i]), 3),
            "final_raw_sha256": sha256_text(final_raw[i]),
            "final_raw_text_clip": clip(final_raw[i], MAX_CLIP_CHARS),
        })
    atomic_write_jsonl(ledger_path, ledger)

    attempt_rows: List[dict] = []
    for i, t in enumerate(tasks):
        for a in attempts[i]:
            row = dict(a)
            row["task_id"] = t["task_id"]
            attempt_rows.append(row)
    atomic_write_jsonl(attempts_path, attempt_rows)

    generations = [{"task_id": t["task_id"], "candidate": final_raw[i]}
                   for i, t in enumerate(tasks)]
    atomic_write_jsonl(out, generations)

    finished_utc = utcnow()
    run_doc = {
        "schema": SCHEMA_RUN,
        "experiment": EXPERIMENT,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "policy_id": POLICY_ID,
        "status": "COMPLETE",
        "timestamps": {"started_utc": started_utc, "registered_utc": registered_utc,
                       "first_token_utc": first_token_box["utc"], "finished_utc": finished_utc},
        "preregistration": {"path": str(prereg_path), "sha256": sha256_file(prereg_path)},
        "elapsed_s": round(time.time() - t_all, 2),
        "stage1_s": round(s1_s, 2),
        "prepare_s": round(prep_s, 2),
        "gpu": hw,
        "dtype": str(dtype),
        "counts": {
            "n_tasks": n_tasks, "n_stage1_pass": int(s1_ok),
            "stage1_pass_by_rung": by_rung,
            "n_greedy_path": sum(1 for x in s1_path_detail if x == "stage1_greedy"),
            "n_retry_path": sum(1 for x in s1_path_detail if x and x.startswith("stage1_retry")),
            "n_failed": sum(1 for i in range(n_tasks) if not s1_pass[i]),
            "tokens_generated": int(sum(gen_tokens)),
        },
        "generations": {"path": str(out), "sha256": sha256_file(out),
                        "n_rows": len(generations)},
        "ledger": {"path": str(ledger_path), "sha256": sha256_file(ledger_path)},
        "attempts": {"path": str(attempts_path), "sha256": sha256_file(attempts_path),
                     "n_rows": len(attempt_rows)},
        "checkpoint_stage1": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
        "next": [
            "python3 -B experiment_somaboundary_v0_eval.py score --generations %s "
            "--policy-id %s --out somaboundary_v0_results.json" % (out, POLICY_ID),
            "python3 -B experiment_somaboundary_v0_eval.py gate",
        ],
        "notes": [
            "Stage-1-only frozen v4.12 prefix (policy_id v412-stage1); Stage-2 3B escalation not run.",
            "This runner did not score; experiment_somaboundary_v0_eval.py score must be run once.",
            "Stage-1 pass counts are the runner's own verifier calls during generation; the "
            "evaluator recomputes all 120 harness checks and the oracle-clean battery.",
            "No RNG seed was set (same as the frozen protocol); retry sampling is stochastic.",
            "No auto-resume: a crash leaves the pre-registration and any checkpoints for audit.",
        ],
    }
    atomic_write_json(run_record_path, run_doc)
    log("generations: %s (%d rows, sha256=%s)" % (out, len(generations), run_doc["generations"]["sha256"]))
    log("next: score with experiment_somaboundary_v0_eval.py --policy-id %s" % POLICY_ID)
    log("elapsed %.1fs | stage1 %.1fs | pass %d/%d"
        % (run_doc["elapsed_s"], s1_s, s1_ok, n_tasks))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    paths = resolve_paths(args)
    if not args.yes_run_gpu:
        report = _preflight(paths["flat"], paths["out"], paths["prereg"])
        print(json.dumps({"dry_run": True, "ok": report["ok"],
                          "run_ready": report.get("run_ready"),
                          "problems": report["problems"],
                          "out": str(paths["out"]), "prereg": str(paths["prereg"])}, indent=2))
        print("[SBV0-RUN] dry run: no model was loaded, nothing was written. "
              "Re-run with --yes-run-gpu for the one pre-registered pass.")
        return 0 if report.get("run_ready") else 1
    report = _preflight(paths["flat"], paths["out"], paths["prereg"])
    if not report["ok"]:
        print("[SBV0-RUN] preflight failed with %d problem(s); nothing was run."
              % len(report["problems"]))
        for p in report["problems"]:
            print("[SBV0-RUN]   - " + p)
        return 1
    return run_gpu(paths, args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.yes_run_gpu:
        print("[SBV0-RUN] --yes-run-gpu is only valid with the `run` subcommand")
        return 2
    return cmd_preflight(args)


if __name__ == "__main__":
    raise SystemExit(main())

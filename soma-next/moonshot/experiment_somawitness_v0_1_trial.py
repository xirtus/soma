#!/usr/bin/env python3
"""SomaWitness v0.1 -- DEV-RETRY trial runner after inspecting the v0 failures.

This is a REPAIR iteration, not a new benchmark and not a gate.  It re-runs the
same 5 discharged-subset tasks (W01-W05) with the same model, greedy decode and
the same CBMC checker/splice, but with a repaired prompt + skeleton:

  * explicit FROZEN SLOT / BODY SLOT / loop-invariant placement syntax;
  * a tiny worked example (verified with CBMC) of a loop invariant;
  * a self-check list; and
  * per-task notes (e.g. "loop-free -> no loop annotations");
  * no change to the official contract (prefix/signature/requires/ensures),
    the official-contract splice or the CBMC parse/check.

The v0 trial (run_id swt_6240b60b97f2e21f) scored 1/5 accepted: W01/W03
ANNOTATION_INCOMPLETE, W02/W04 COMPILE_ERROR (misplaced loop annotations),
W05 accepted.  The v0 prompt was too weak about annotation placement.

Scope stays the 5-task discharged subset -> gate_claim_allowed=false; any
result is DESCRIPTIVE ONLY (accepted/5), no >=4/10 gate claim.  This is a dev
retry after error inspection: no fresh tasks, so no generalisation claim.

Modes (same shape as the v0 trial runner):
  python3 experiment_somawitness_v0_1_trial.py --dry-run --flat-dir .
  python3 experiment_somawitness_v0_1_trial.py --yes-run-gpu --out .../out.json
  python3 experiment_somawitness_v0_1_trial.py --score-only --generation ... --out .../out.json

The CBMC scoring code (contract splice, parse, accept iff VERIFICATION
SUCCESSFUL and 0 failed properties, timeout separate) is imported UNCHANGED
from experiment_somawitness_v0_trial.py (same flat directory) -- this file only
changes the prompt/skeleton/task JSON and the trial-level labels.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

TRIAL_VERSION = "somawitness-v0.1-dev-retry/1.0.0"
SCHEMA = "soma.somawitness.v0_1.trial/1"
PREREG_SCHEMA = "soma.somawitness.v0_1.trial.preregistration/1"
GENERATION_SCHEMA = "soma.somawitness.v0_1.trial.generation/1"
TASKS_SCHEMA = "soma.somawitness.v0_1.trial_tasks/1"

TASKS_FILENAME = "somawitness_v0_1_trial_tasks.json"
V0_TRIAL_FILENAME = "experiment_somawitness_v0_trial.py"
V0_MAIN_FILENAME = "experiment_somawitness_v0.py"
FAILURE_ANALYSIS_FILENAME = "somawitness_v0_1_failure_analysis.json"
TASKS_REQUIRED_IDS = ["W01", "W02", "W03", "W04", "W05"]
FULL_PANEL_N = 10
GATE_MIN_ACCEPTED = 4

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEED_DEFAULT = 20261222          # new seed for the v0.1 preregistration
MAX_NEW_TOKENS = 800             # same as v0 (only the prompt/skeleton changed)
DECODE = {"do_sample": False, "num_return_sequences": 1, "max_new_tokens": MAX_NEW_TOKENS,
          "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}
CBMC_TIMEOUT_S = 120
RETRY_OF_RUN_ID = "swt_6240b60b97f2e21f"
MARK = "__SOMAWITNESS_BODY__"


# --------------------------------------------------------------------------- #
# helpers (stdlib) + unchanged CBMC scorer imported from the v0 trial runner
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canonical_sha(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def atomic_write_json(path: Path, obj: Any, exclusive: bool = False) -> None:
    path = Path(path)
    if exclusive and path.exists():
        raise FileExistsError(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_v0(flat: Path):
    """Import the v0 trial runner: its scoring/splice/parse code is UNCHANGED."""
    p = Path(flat) / V0_TRIAL_FILENAME
    if not p.exists():
        raise SystemExit("v0 trial runner not found in flat dir: %s" % p)
    spec = importlib.util.spec_from_file_location("somawitness_v0_trial_unchanged", str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _tool_versions() -> dict:
    out = {}
    for tool in ("cbmc", "goto-cc", "goto-instrument"):
        path = shutil.which(tool)
        out[tool] = None if not path else path
    return out


def cbmc_ready() -> bool:
    return all(shutil.which(x) for x in ("cbmc", "goto-cc", "goto-instrument"))


# --------------------------------------------------------------------------- #
# v0.1 tasks
# --------------------------------------------------------------------------- #
def load_tasks(path: Path) -> Tuple[dict, List[str]]:
    problems: List[str] = []
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != TASKS_SCHEMA:
        problems.append("tasks schema mismatch: %r" % (d.get("schema"),))
    if d.get("trial_kind") != "dev_retry":
        problems.append("trial_kind must be dev_retry")
    if d.get("dev_retry_of") != RETRY_OF_RUN_ID:
        problems.append("dev_retry_of must be %s" % RETRY_OF_RUN_ID)
    tasks = d.get("tasks") or []
    ids = [t.get("task_id") for t in tasks]
    if ids != TASKS_REQUIRED_IDS:
        problems.append("task ids are %r, expected %r" % (ids, TASKS_REQUIRED_IDS))
    if d.get("scope") != "discharged_subset":
        problems.append("scope must be discharged_subset")
    if (d.get("gate") or {}).get("gate_claim_allowed") is not False:
        problems.append("gate_claim_allowed must be false for the 5-task dev retry")
    sp = d.get("system_prompt", "")
    if d.get("system_prompt_sha256") != sha256_text(sp):
        problems.append("system_prompt sha mismatch")
    for token in ("WORKED EXAMPLE", "SELF-CHECK LIST", "__CPROVER_loop_invariant"):
        if token not in sp:
            problems.append("system prompt lacks %r" % token)
    for t in tasks:
        for k in ("task_id", "name", "fn", "backend", "task_prompt", "skeleton",
                  "user_prompt", "prefix", "suffix", "reference_body", "task_hint",
                  "v0_verdict", "v0_failure_signature"):
            if k not in t:
                problems.append("%s missing field %s" % (t.get("task_id"), k))
        if t.get("user_prompt_sha256") != sha256_text(t.get("user_prompt", "")):
            problems.append("%s user_prompt sha mismatch" % t.get("task_id"))
        if MARK not in t.get("skeleton", ""):
            problems.append("%s skeleton lacks the body marker" % t.get("task_id"))
        if t.get("skeleton") not in t.get("user_prompt", ""):
            problems.append("%s user_prompt does not embed the skeleton" % t.get("task_id"))
        # the frozen prefix (through the opening brace) must be unchanged from v0
        if "__CPROVER_loop_invariant" in t.get("prefix", ""):
            problems.append("%s prefix contains a loop annotation" % t.get("task_id"))
    return d, problems


def _check_reference_sources(flat_dir: Path, tasks_doc: dict, timeout: int) -> dict:
    """--check-references: re-discharge the 5 v0 reference annotations (unchanged)."""
    p = flat_dir / V0_MAIN_FILENAME
    if not p.exists():
        return {"ok": False, "detail": "missing %s in flat dir" % p}
    spec = importlib.util.spec_from_file_location("somawitness_v0_main", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src_by = {t["id"]: t for t in mod.TASKS}
    out = {}
    with tempfile.TemporaryDirectory(prefix="somawitness_v01_refcheck_") as td:
        for t in tasks_doc["tasks"]:
            src = src_by[t["task_id"]]["source"]
            rec = mod._flow(t["task_id"], "reference", src, t["fn"], t["backend"],
                            "contract", timeout, Path(td))
            out[t["task_id"]] = {"verdict": rec.get("verdict"),
                                 "properties_total": rec.get("properties_total"),
                                 "properties_failed": rec.get("properties_failed"),
                                 "cbmc_wall_seconds": rec.get("cbmc_wall_seconds")}
    return {"ok": all(v["verdict"] == "DISCHARGED" for v in out.values()), "results": out}


def dry_run(args: argparse.Namespace) -> int:
    flat = Path(args.flat_dir).expanduser().resolve() if args.flat_dir else Path(__file__).resolve().parent
    tasks_path = Path(args.tasks).expanduser().resolve() if args.tasks else flat / TASKS_FILENAME
    report: dict = {"schema": SCHEMA + ".dryrun", "created_utc": utcnow(),
                    "trial_version": TRIAL_VERSION, "trial_kind": "dev_retry",
                    "dev_retry_of": RETRY_OF_RUN_ID, "model_called": False,
                    "torch_imported": "torch" in sys.modules,
                    "flat_dir": str(flat), "tasks_path": str(tasks_path)}
    problems: List[str] = []
    tasks_doc = None
    if not tasks_path.exists():
        problems.append("tasks file not found: %s" % tasks_path)
    else:
        tasks_doc, problems = load_tasks(tasks_path)
        report["tasks_sha256"] = sha256_file(tasks_path)
        report["tasks_canonical_sha256"] = canonical_sha(tasks_doc)
        report["prompt_revision"] = tasks_doc.get("prompt_revision")
        report["scope"] = tasks_doc.get("scope")
        report["gate_claim_allowed"] = tasks_doc.get("gate", {}).get("gate_claim_allowed")
        report["task_ids"] = [t["task_id"] for t in tasks_doc["tasks"]]
        report["task_names"] = [t["name"] for t in tasks_doc["tasks"]]
        report["v0_verdicts"] = {t["task_id"]: t["v0_verdict"] for t in tasks_doc["tasks"]}
        report["system_prompt_sha256"] = tasks_doc.get("system_prompt_sha256")
    if tasks_doc is not None and not (flat / V0_TRIAL_FILENAME).exists():
        problems.append("missing v0 trial scoring module in flat dir: %s" % V0_TRIAL_FILENAME)
    report["tools"] = _tool_versions()
    report["cbmc_ready"] = cbmc_ready()
    report["model"] = MODEL_ID
    report["decode"] = DECODE
    report["seed_default"] = SEED_DEFAULT
    report["cbmc_timeout_s"] = CBMC_TIMEOUT_S
    report["staging_files"] = ["experiment_somawitness_v0_1_trial.py", TASKS_FILENAME,
                               V0_TRIAL_FILENAME, V0_MAIN_FILENAME,
                               "somawitness_v0_results.json", FAILURE_ANALYSIS_FILENAME]
    report["staging_note"] = ("copy all staging files flat into one directory (e.g. /content/somawitness_v01); "
                              "the v0 trial runner is imported UNCHANGED for scoring")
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
    print("[somawitness-v01-trial] DRY RUN (no model loaded, no GPU): %d problems" % len(problems))
    for k in ("tasks_sha256", "prompt_revision", "scope", "gate_claim_allowed",
              "cbmc_ready", "model"):
        print("  %s: %s" % (k, report.get(k)))
    for p in problems:
        print("  PROBLEM:", p)
    if args.json:
        print(json.dumps(report, indent=2))
    return 0 if not problems else 1


# --------------------------------------------------------------------------- #
# GPU pass: prereg before tokens, one greedy attempt per task, score with CBMC
# --------------------------------------------------------------------------- #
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
    tasks_doc, problems = load_tasks(tasks_path)
    if problems:
        raise SystemExit("tasks preflight failed: " + "; ".join(problems))
    v0 = _load_v0(flat)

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
        text, ntok = v0._chat_prompt(tok, tasks_doc, t)
        rendered.append({"task_id": t["task_id"], "chat_prompt_sha256": sha256_text(text),
                         "chat_prompt_chars": len(text), "chat_prompt_tokens": ntok,
                         "user_prompt_tokens": int(tok(t["user_prompt"], return_tensors="pt")["input_ids"].shape[1])})

    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "device_name": torch.cuda.get_device_name(0),
           "device_capability": list(torch.cuda.get_device_capability(0)),
           "dtype": "torch.bfloat16"}
    prereg = {
        "schema": PREREG_SCHEMA, "trial_version": TRIAL_VERSION,
        "trial_kind": "dev_retry", "dev_retry_of": RETRY_OF_RUN_ID,
        "prompt_revision": tasks_doc.get("prompt_revision"),
        "created_utc": utcnow(), "scope": tasks_doc["scope"],
        "scope_note": tasks_doc["scope_note"],
        "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "gate": tasks_doc["gate"],
        "tasks_file": str(tasks_path), "tasks_file_sha256": sha256_file(tasks_path),
        "tasks_canonical_sha256": canonical_sha(tasks_doc),
        "n_tasks": len(tasks_doc["tasks"]),
        "task_ids": [t["task_id"] for t in tasks_doc["tasks"]],
        "task_names": [t["name"] for t in tasks_doc["tasks"]],
        "v0_verdicts": {t["task_id"]: t["v0_verdict"] for t in tasks_doc["tasks"]},
        "model": {"id": MODEL_ID, "loader": "transformers.AutoModelForCausalLM.from_pretrained",
                  "dtype": "torch.bfloat16", "device_map": {"": 0}, "trust_remote_code": False},
        "decode": DECODE, "seed": args.seed,
        "seed_rule": "gseed = seed*1000003 + task_index*97; torch.manual_seed(gseed); torch.cuda.manual_seed_all(gseed)",
        "attempts_per_task": 1, "feedback": None,
        "prompts": {"system_prompt_sha256": tasks_doc["system_prompt_sha256"],
                    "per_task": rendered},
        "scoring": {
            "checker": "CBMC 6.11.0 (cbmc/goto-cc/goto-instrument on PATH)",
            "scoring_code": "imported UNCHANGED from experiment_somawitness_v0_trial.py",
            "pipeline": ["goto-cc", "goto-instrument --apply-loop-contracts (when a loop invariant is supplied)",
                         "goto-instrument --enforce-contract FN", "cbmc --function FN [--smt2]"],
            "accept": "VERIFICATION SUCCESSFUL and zero failed properties after official contract splice",
            "annotation_rule": "candidate body must contain >=1 __CPROVER_loop_invariant(...) for every loop it contains; otherwise ANNOTATION_INCOMPLETE",
            "contract_rule": "official prefix frozen in the task skeleton; candidate body spliced into official prefix when prefix is not verbatim",
            "verdicts": ["ACCEPTED", "REJECTED", "TIMEOUT", "ANNOTATION_INCOMPLETE",
                         "COMPILE_ERROR", "INSTRUMENT_ERROR", "PARSE_ERROR", "EMPTY_OUTPUT", "ERROR"],
            "timeout_s": args.timeout,
            "backend": {t["task_id"]: t["backend"] for t in tasks_doc["tasks"]},
        },
        "changes_from_v0": [
            "system prompt: explicit FROZEN SLOT / BODY SLOT / loop-invariant placement syntax",
            "system prompt: CBMC-verified worked example (sum_to) with loop invariants",
            "system prompt: self-check list",
            "per-task hint: loop-free tasks say no loop annotations; loop tasks name the invariant requirement",
            "skeleton: BODY SLOT comment and __SOMAWITNESS_BODY__ marker inside the function braces",
            "task prompt text and frozen contract unchanged (prefix/requires/ensures identical to v0)",
            "model, decode, attempts=1, seed rule, timeout, official-contract splice and CBMC parse/check unchanged",
        ],
        "environment": env,
        "command_line": {"argv": sys.argv, "out": str(out), "flat_dir": str(flat)},
    }
    prereg["run_id"] = "swt01_" + canonical_sha(prereg)[:16]
    atomic_write_json(prereg_path, prereg, exclusive=True)
    print("[somawitness-v01-trial] pre-registered %s (run_id=%s) BEFORE any token" % (
        prereg_path, prereg["run_id"]), flush=True)

    print("[somawitness-v01-trial] loading %s ..." % MODEL_ID, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0},
        low_cpu_mem_usage=True, trust_remote_code=False)
    model.eval()

    generations = []
    for i, t in enumerate(tasks_doc["tasks"]):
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
        generations.append({"task_id": t["task_id"], "index": 0, "generator_seed": gseed,
                            "tokens_generated": ntok, "seconds": round(secs, 3),
                            "raw_answer": raw, "raw_answer_sha256": sha256_text(raw),
                            "chat_prompt_sha256": rendered[i]["chat_prompt_sha256"]})
        print("[somawitness-v01-trial] gen %s: %d tokens, %.1fs" % (t["task_id"], ntok, secs), flush=True)

    generation = {"schema": GENERATION_SCHEMA, "run_id": prereg["run_id"],
                  "created_utc": utcnow(), "model": MODEL_ID, "decode": DECODE,
                  "seed": args.seed, "tasks_sha256": prereg["tasks_file_sha256"],
                  "preregistration_sha256": sha256_file(prereg_path),
                  "generations": generations}
    atomic_write_json(gen_path, generation)
    print("[somawitness-v01-trial] wrote generation %s" % gen_path, flush=True)

    del model
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    if not cbmc_ready():
        print("[somawitness-v01-trial] CBMC unavailable; scoring PENDING. "
              "Run --score-only on a CPU host with CBMC.", flush=True)
        return 3

    sg = v0.score_generation(generation, tasks_doc, args.timeout)
    result = {
        "schema": SCHEMA, "trial_version": TRIAL_VERSION, "trial_kind": "dev_retry",
        "dev_retry_of": RETRY_OF_RUN_ID, "created_utc": utcnow(),
        "run_id": prereg["run_id"], "model": MODEL_ID,
        "scope": tasks_doc["scope"],
        "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "tasks_sha256": prereg["tasks_file_sha256"],
        "preregistration_sha256": sha256_file(prereg_path),
        "generation_sha256": sha256_file(gen_path),
        "summary": sg["summary"], "records": sg["records"],
        "note": ("DEV RETRY on the same 5 discharged-subset tasks after inspecting v0 failures. "
                 "Descriptive only (accepted/5); no >=4/10 gate claim and no generalisation claim."),
    }
    atomic_write_json(out, result)
    print("[somawitness-v01-trial] DECISION %s accepted=%d/%d" % (
        sg["summary"]["decision"], sg["summary"]["accepted"], sg["summary"]["n_tasks"]), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# score-only (no model import)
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
    v0 = _load_v0(flat)
    sg = v0.score_generation(generation, tasks_doc, args.timeout)
    result = {
        "schema": SCHEMA, "trial_version": TRIAL_VERSION, "trial_kind": "dev_retry",
        "dev_retry_of": RETRY_OF_RUN_ID, "created_utc": utcnow(),
        "run_id": generation.get("run_id"), "model": generation.get("model", MODEL_ID),
        "scope": tasks_doc["scope"],
        "gate_claim_allowed": tasks_doc["gate"]["gate_claim_allowed"],
        "tasks_sha256": sha256_file(tasks_path), "generation_sha256": sha256_file(gen_path),
        "summary": sg["summary"], "records": sg["records"],
        "note": ("DEV RETRY on the same 5 discharged-subset tasks after inspecting v0 failures. "
                 "Descriptive only (accepted/5); no >=4/10 gate claim and no generalisation claim."),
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
    p.add_argument("--timeout", type=int, default=CBMC_TIMEOUT_S)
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

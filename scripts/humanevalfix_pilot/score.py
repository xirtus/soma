#!/usr/bin/env python3
"""Local CPU scorer for HumanEvalFix-Rust (HumanEvalPack).

Input: one prediction per task.  The canonical input is JSONL:

  {"task_id": "Rust/0", "generation": "<literal text produced after the prompt>"}

The generation is the model continuation only.  The default ("direct")
assembly is ``prompt_base + generation.rstrip() + test`` (plus the official
rust declaration backfill); it deliberately does NOT apply the upstream
``remove_last_block`` truncation, which drops helper functions that follow
the repaired function (Rust/137 and Rust/145).  ``--assembly upstream``
reproduces that upstream truncation for comparison only.  The official test
module is always appended unchanged.  Compile with rustc and run the libtest
binary; pass == compile ok AND test binary exit code 0.  A compile error,
non-zero test exit, crash or timeout is a fail.  No LLM judge is involved.

This is NOT a security sandbox.  It executes untrusted candidate code on the
host with the current user's permissions and only a wall-clock limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
FROZEN_DIR_DEFAULT = WS / "docs/soma-journal/humanevalfix_rust_2026-12-21"
RUSTC = shutil.which("rustc") or "rustc"
RUST_FLAGS = ["--edition=2021", "--test", "-O", "--color=never"]
EXTERN_CRATES = ("rand", "regex", "md5")
SCHEMA = "soma.humanevalfix_rust.score.v1"
ASSEMBLY_NOTE = {
    "direct": "prompt_base + generation.rstrip() + declaration backfill + test; no remove_last_block",
    "upstream": "official HumanEvalFixBase.postprocess_generation remove_last_block + declaration backfill + test",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_frozen(frozen_dir: Path) -> tuple[dict, dict]:
    """Return (id -> frozen prompt row, id -> doc) from the frozen files."""
    prompts = {r["task_id"]: r for r in load_jsonl(frozen_dir / "prompts_humanevalfixtests_rust.jsonl")}
    tests = {r["task_id"]: r for r in load_jsonl(frozen_dir / "tests_rust.jsonl")}
    sols = {r["task_id"]: r for r in load_jsonl(frozen_dir / "solutions_rust.jsonl")}
    if not (len(prompts) == len(tests) == len(sols) == 164):
        raise SystemExit("frozen files do not each contain 164 unique task_ids")
    docs = {}
    for tid in prompts:
        docs[tid] = {
            "task_id": tid,
            "prompt": prompts[tid]["prompt"],
            "test": tests[tid]["test"],
            "entry_point": sols[tid]["entry_point"],
            "declaration": sols[tid]["declaration"],
            "canonical_solution": sols[tid]["canonical_solution"],
            "buggy_solution": sols[tid]["buggy_solution"],
        }
    return prompts, docs


def prompt_base(doc: dict) -> str:
    """HumanEvalPack.get_prompt_base(doc) for rust, with_docs=False."""
    return "fn main(){}\n" + doc["declaration"]


def remove_last_block(code: str) -> str:
    """HumanEvalPackGenerative.remove_last_block for rust (verbatim logic)."""
    open_brackets = 1
    cut = False
    for i, c in enumerate(code):
        if c == "{":
            open_brackets += 1
        elif c == "}":
            open_brackets -= 1
        if open_brackets == 0:
            code = code[: i + 1]
            cut = True
            break
    if not cut and "}" in code:
        code = code[: code.rfind("}")] + "}"
    return code


def assemble_program(doc: dict, continuation: str, assembly: str = "direct") -> str:
    """Rust branch + test concatenation.

    continuation is the text generated after the frozen prompt.
    assembly="upstream" additionally applies upstream remove_last_block.
    """
    if assembly == "upstream":
        gen = remove_last_block(continuation.rstrip())
    elif assembly == "direct":
        gen = continuation.rstrip()
    else:
        raise ValueError(f"unknown assembly {assembly!r}")
    g = prompt_base(doc).rstrip() + gen

    # CUSTOM PROG LANGUAGE CHANGES -> elif language == "rust": (verbatim)
    decl = doc["declaration"]
    new_gen = ""
    if "fn main()" not in g:
        new_gen += "fn main(){}\n"
    for line in decl.split("\n"):
        if line.strip() not in g:
            if line.strip().startswith("fn") and (line.strip().split("(")[0]) in g:
                continue
            new_gen += line.strip() + "\n"
    g = "fn main()".join(g.split("fn main()")[0:2])
    new_gen += g

    # code_eval_octopack: test_program = candidate + "\n" + test_case,
    # where the harness' test_case reference is "\n" + doc["test"].
    return new_gen + "\n" + "\n" + doc["test"]


def find_rlibs(deps_dir: Path) -> dict[str, str]:
    out = {}
    for name in EXTERN_CRATES:
        cands = sorted(deps_dir.glob(f"lib{name}-*.rlib"))
        if len(cands) != 1:
            raise SystemExit(
                f"expected exactly one lib{name}-*.rlib in {deps_dir}, found {len(cands)}. "
                "Run scripts/humanevalfix_pilot/prepare_deps.sh first."
            )
        out[name] = str(cands[0])
    return out


@dataclass
class TaskResult:
    task_id: str
    passed: bool
    status: str
    compile_returncode: int | None
    run_returncode: int | None
    compile_seconds: float
    run_seconds: float
    error_excerpt: str


def score_one(
    task_id: str,
    doc: dict,
    continuation: str,
    rlibs: dict[str, str],
    deps_dir: Path,
    timeout_s: float,
    keep_workdir: Path | None = None,
    assembly: str = "direct",
) -> TaskResult:
    """Compile + run one assembled program.  timeout_s is the total per-task
    budget; we add 1s to mirror the official outer Process.join(timeout+1)."""
    start = time.monotonic()
    deadline = start + timeout_s + 1.0
    workdir = Path(tempfile.mkdtemp(prefix="soma_hep_")) if keep_workdir is None else keep_workdir
    src = workdir / "main.rs"
    exe = workdir / "test_bin"
    src.write_text(assemble_program(doc, continuation, assembly), encoding="utf-8")
    cmd = [
        RUSTC, *RUST_FLAGS,
        "--crate-name", "soma_hep_candidate",
        str(src), "-o", str(exe),
        "-L", f"dependency={deps_dir}",
    ]
    for name, path in rlibs.items():
        cmd += ["--extern", f"{name}={path}"]
    c_rc: int | None = None
    r_rc: int | None = None
    c_s = r_s = 0.0
    status = "compile_error"
    excerpt = ""
    try:
        t0 = time.monotonic()
        try:
            cp = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True,
                                timeout=max(0.05, deadline - time.monotonic()))
            c_rc = cp.returncode
            c_s = time.monotonic() - t0
            err = (cp.stderr or "") + (cp.stdout or "")
            if c_rc != 0:
                excerpt = err[-4000:]
            else:
                status = "test_failure"
                t1 = time.monotonic()
                try:
                    rp = subprocess.run([str(exe)], cwd=workdir, capture_output=True, text=True,
                                        timeout=max(0.05, deadline - time.monotonic()))
                    r_rc = rp.returncode
                    r_s = time.monotonic() - t1
                    out = (rp.stdout or "") + (rp.stderr or "")
                    if r_rc == 0:
                        status = "passed"
                    else:
                        excerpt = out[-4000:]
                except subprocess.TimeoutExpired:
                    status = "timeout"
                    r_s = time.monotonic() - t1
                    excerpt = "test execution exceeded the per-task timeout"
        except subprocess.TimeoutExpired:
            status = "timeout"
            c_s = time.monotonic() - t0
            excerpt = "compilation exceeded the per-task timeout"
    finally:
        if keep_workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)
    passed = status == "passed"
    return TaskResult(task_id, passed, status, c_rc, r_rc, round(c_s, 3), round(r_s, 3), excerpt)


def load_predictions(path: Path) -> dict[str, str]:
    """Accept JSONL ({task_id, generation}) or a JSON object {task_id: generation}."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl" or (not text.lstrip().startswith("{")):
        rows = [json.loads(x) for x in text.splitlines() if x.strip()]
        out: dict[str, str] = {}
        for r in rows:
            tid = r.get("task_id")
            if tid is None:
                raise SystemExit("prediction row lacks task_id")
            for key in ("generation", "completion", "code"):
                if key in r:
                    gen = r[key]
                    break
            else:
                raise SystemExit(f"{tid}: prediction row lacks generation/completion/code")
            if not isinstance(gen, str):
                raise SystemExit(f"{tid}: generation is not a string")
            if tid in out:
                raise SystemExit(f"duplicate prediction for {tid}")
            out[tid] = gen
        return out
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise SystemExit("JSON predictions must be an object mapping task_id -> generation")
    return {k: (v["generation"] if isinstance(v, dict) and "generation" in v else v)
            for k, v in obj.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="per-task results JSON")
    ap.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR_DEFAULT)
    ap.add_argument("--deps-dir", type=Path, default=HERE / "rust_deps/target/release/deps")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="per-task budget in seconds (official rust timeout is 300; +1s outer kill)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="do not require a generation for all 164 task_ids")
    ap.add_argument("--assembly", choices=sorted(ASSEMBLY_NOTE), default="direct",
                    help="direct (default; no truncation) or upstream remove_last_block")
    args = ap.parse_args()

    prompts, docs = load_frozen(args.frozen_dir.resolve())
    preds = load_predictions(args.predictions)
    bad = set(preds) - set(docs)
    if bad:
        raise SystemExit(f"unknown task_ids: {sorted(bad)[:5]}")
    missing = [t for t in docs if t not in preds]
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} task_ids lack a prediction (e.g. {missing[:3]}); "
                         "use --allow-partial to score anyway")
    deps_dir = args.deps_dir.resolve()
    rlibs = find_rlibs(deps_dir)

    results: list[TaskResult | None] = [None] * len(docs)
    tasks = list(docs.items())

    def run(i: int) -> None:
        tid, doc = tasks[i]
        if tid not in preds:
            results[i] = TaskResult(tid, False, "missing", None, None, 0.0, 0.0,
                                    "missing prediction")
        else:
            results[i] = score_one(tid, doc, preds[tid], rlibs, deps_dir, args.timeout,
                                   assembly=args.assembly)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        list(ex.map(run, range(len(tasks))))

    per_task = []
    for r in results:
        assert r is not None
        per_task.append({
            "task_id": r.task_id, "passed": r.passed, "status": r.status,
            "compile_returncode": r.compile_returncode, "run_returncode": r.run_returncode,
            "compile_seconds": r.compile_seconds, "run_seconds": r.run_seconds,
            "error_excerpt": r.error_excerpt,
        })
    n = len(per_task)
    passed = sum(1 for r in per_task if r["passed"])
    status_counts: dict[str, int] = {}
    for r in per_task:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    out = {
        "schema": SCHEMA,
        "scored_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "predictions_file": str(args.predictions),
        "predictions_sha256": sha256_bytes(args.predictions.read_bytes()),
        "n_tasks_scored": n,
        "summary": {"passed": passed, "failed": n - passed,
                    "pass_rate": (passed / n) if n else None,
                    "status_counts": status_counts},
        "rust_flags": RUST_FLAGS,
        "timeout_s": args.timeout,
        "assembly": args.assembly,
        "assembly_note": ASSEMBLY_NOTE[args.assembly],
        "per_task": per_task,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

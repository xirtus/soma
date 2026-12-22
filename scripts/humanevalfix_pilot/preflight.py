#!/usr/bin/env python3
"""CPU-only preflight for the HumanEvalFix-Rust frozen set.

For all 164 tasks, score (a) the official canonical_solution as the model
continuation and (b) the official buggy_solution.  Expected: canonical passes
164/164, buggy fails 164/164 (i.e. the frozen tests catch each seeded bug).

No model is called.  This only reads the frozen files and runs rustc/tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import score as scorer

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
FROZEN_DEFAULT = WS / "docs/soma-journal/humanevalfix_rust_2026-12-21"
OUT_DEFAULT = WS / "docs/soma-journal/HUMANEVALFIX_RUST_PILOT_PREFLIGHT_2026-12-21.json"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_set(docs: dict, key: str, rlibs: dict, deps_dir: Path, workers: int,
            timeout: float, assembly: str = "direct") -> list[scorer.TaskResult]:
    tasks = list(docs.items())
    results: list[scorer.TaskResult | None] = [None] * len(tasks)

    def run(i: int) -> None:
        tid, doc = tasks[i]
        results[i] = scorer.score_one(tid, doc, doc[key], rlibs, deps_dir, timeout,
                                      assembly=assembly)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, range(len(tasks))))
    assert all(r is not None for r in results)
    return results  # type: ignore[return-value]


def summarise(results: list[scorer.TaskResult]) -> dict:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    passed = sum(r.passed for r in results)
    return {
        "n": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results),
        "status_counts": counts,
        "seconds_compile_total": round(sum(r.compile_seconds for r in results), 2),
        "seconds_run_total": round(sum(r.run_seconds for r in results), 2),
        "per_task": [
            {"task_id": r.task_id, "passed": r.passed, "status": r.status,
             "compile_returncode": r.compile_returncode, "run_returncode": r.run_returncode,
             "compile_seconds": r.compile_seconds, "run_seconds": r.run_seconds,
             "error_excerpt": r.error_excerpt}
            for r in results
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-dir", type=Path, default=FROZEN_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=min(6, __import__("os").cpu_count() or 4))
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--assembly", choices=["direct", "upstream"], default="direct")
    ap.add_argument("--only", choices=["both", "canonical", "buggy"], default="both",
                    help="run only one half (for an oracle recheck without repeating the other half)")
    args = ap.parse_args()
    frozen = args.frozen_dir.resolve()
    manifest_path = frozen / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prompts, docs = scorer.load_frozen(frozen)

    # ---- static invariants on the frozen prompt/test fields -------------
    checks = {
        "row_count_164": len(docs) == 164,
        "task_ids_contiguous_Rust_0_to_163": list(docs) == [f"Rust/{i}" for i in range(164)],
        "prompt_file_sha256_matches_manifest":
            sha_file(frozen / "prompts_humanevalfixtests_rust.jsonl")
            == manifest["prompt_set"]["sha256"],
        "tests_file_sha256_matches_manifest":
            sha_file(frozen / "tests_rust.jsonl") == manifest["tests_file"]["sha256"],
        "solutions_file_sha256_matches_manifest":
            sha_file(frozen / "solutions_rust.jsonl") == manifest["solutions_file"]["sha256"],
        "parquet_sha256_matches_manifest":
            sha_file(frozen / "rust_test.parquet") == manifest["dataset"]["parquet_sha256"],
    }
    prompts_with_tests = sum("#[cfg(test)]" in d["prompt"] for d in docs.values())
    prompts_with_instruction = sum(
        ("Fix bugs in " + docs[t]["entry_point"] + ".") in docs[t]["prompt"] for t in docs
    )
    prompt_has_buggy = sum(docs[t]["buggy_solution"] in docs[t]["prompt"] for t in docs)
    tests_start_cfg = sum(d["test"].lstrip().startswith("#[cfg(test)]") for d in docs.values())
    tests_have_test_attr = sum("#[test]" in d["test"] for d in docs.values())
    checks.update({
        "all_164_prompts_include_official_test_module": prompts_with_tests == 164,
        "all_164_prompts_include_instruction": prompts_with_instruction == 164,
        "all_164_prompts_include_buggy_solution": prompt_has_buggy == 164,
        "all_164_test_fields_start_with_cfg_test": tests_start_cfg == 164,
        "all_164_test_fields_have_test_attribute": tests_have_test_attr == 164,
        "all_164_prompt_sha256_self_consistent": all(
            hashlib.sha256(prompts[t]["prompt"].encode()).hexdigest()
            == prompts[t]["prompt_sha256"] for t in prompts
        ),
    })

    deps_dir = (HERE / "rust_deps/target/release/deps").resolve()
    rlibs = scorer.find_rlibs(deps_dir)
    t0 = time.time()
    canon_s = buggy_s = None
    t1 = t2 = time.time()
    if args.only in ("both", "canonical"):
        canon = run_set(docs, "canonical_solution", rlibs, deps_dir, args.workers, args.timeout,
                        args.assembly)
        t1 = time.time()
        canon_s = summarise(canon)
        checks["canonical_all_pass"] = canon_s["passed"] == 164
    if args.only in ("both", "buggy"):
        buggy = run_set(docs, "buggy_solution", rlibs, deps_dir, args.workers, args.timeout,
                        args.assembly)
        t2 = time.time()
        buggy_s = summarise(buggy)
        checks["buggy_all_fail"] = buggy_s["passed"] == 0
    try:
        rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
    except Exception:
        rustc = None
    out = {
        "schema": "soma.humanevalfix_rust.preflight.v1",
        "at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "CPU preflight only; UNRUN on any LLM. No generation, no capability claim.",
        "frozen_dir": str(frozen.relative_to(WS)),
        "manifest_sha256": sha_file(manifest_path),
        "scorer_sha256": sha_file(HERE / "score.py"),
        "preflight_sha256_self": None,
        "rustc": rustc,
        "flags": scorer.RUST_FLAGS,
        "assembly": args.assembly,
        "assembly_note": scorer.ASSEMBLY_NOTE[args.assembly],
        "dependency_rlibs": {k: {"file": Path(v).name, "sha256": sha_file(Path(v))}
                             for k, v in rlibs.items()},
        "checks": checks,
        "only": args.only,
        "static_counts": {
            "prompts_with_test_module": prompts_with_tests,
            "prompts_with_instruction": prompts_with_instruction,
            "prompts_with_buggy_solution": prompt_has_buggy,
            "test_fields_start_cfg_test": tests_start_cfg,
            "test_fields_with_test_attribute": tests_have_test_attr,
        },
        "expected": {"canonical_passed": 164, "buggy_passed": 0},
        "observed": {"canonical_passed": canon_s["passed"] if canon_s else None,
                     "buggy_passed": buggy_s["passed"] if buggy_s else None},
        "wall_seconds": {"canonical": round(t1 - t0, 1) if canon_s else None,
                         "buggy": round(t2 - t1, 1) if buggy_s else None,
                         "total": round(time.time() - t0, 1)},
        "canonical": canon_s,
        "buggy": buggy_s,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "observed": out["observed"],
                      "wall_seconds": out["wall_seconds"],
                      "canonical_status_counts": canon_s["status_counts"] if canon_s else None,
                      "buggy_status_counts": buggy_s["status_counts"] if buggy_s else None},
                     indent=1))
    print("wrote", args.out)
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()

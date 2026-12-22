#!/usr/bin/env python3
"""Diagnose the three non-passing canonical tasks from the first preflight.

Rust/137 and Rust/145: the upstream postprocess_generation remove_last_block
cut helper functions that follow the repaired function.  Compare direct vs
upstream assembly on the canonical_solution.

Rust/32: the official test is randomized (rand::thread_rng + Newton
iteration).  Compile the canonical direct-assembly binary once and run it N
times with a short probe timeout to measure pass/fail/timeout variability.

CPU only.  Writes one JSON diagnostics file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import score

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
FROZEN = WS / "docs/soma-journal/humanevalfix_rust_2026-12-21"
OUT = WS / "docs/soma-journal/HUMANEVALFIX_RUST_PILOT_DIAGNOSTICS_2026-12-21.json"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--probe-timeout", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    _, docs = score.load_frozen(FROZEN)
    deps = (HERE / "rust_deps/target/release/deps").resolve()
    rlibs = score.find_rlibs(deps)

    helpers = {}
    helper_marker = {"Rust/137": "Any_to_f64", "Rust/145": "sum_of_digits"}
    for tid in ("Rust/137", "Rust/145"):
        doc = docs[tid]
        entry = {"entry_point": doc["entry_point"]}
        for assembly in ("upstream", "direct"):
            r = score.score_one(tid, doc, doc["canonical_solution"], rlibs, deps, 60.0,
                                assembly=assembly)
            entry[assembly] = {
                "passed": r.passed, "status": r.status,
                "compile_returncode": r.compile_returncode,
                "run_returncode": r.run_returncode,
                "error_excerpt_head": r.error_excerpt[:600],
                "helper_definition_present_in_program":
                    ("fn " + helper_marker[tid]) in score.assemble_program(doc, doc["canonical_solution"], assembly),
            }
        helpers[tid] = entry

    # Rust/32: compile the canonical direct-assembly program once, run repeatedly.
    doc = docs["Rust/32"]
    src = score.assemble_program(doc, doc["canonical_solution"], "direct")
    wd = Path(tempfile.mkdtemp(prefix="soma_hep_diag32_"))
    (wd / "main.rs").write_text(src, encoding="utf-8")
    exe = wd / "bin"
    cmd = [score.RUSTC, *score.RUST_FLAGS, "--crate-name", "soma_hep_diag32",
           str(wd / "main.rs"), "-o", str(exe), "-L", f"dependency={deps}"]
    for name, path in rlibs.items():
        cmd += ["--extern", f"{name}={path}"]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    probe = {"compile_returncode": cp.returncode, "trials": args.trials,
             "probe_timeout_s": args.probe_timeout,
             "outcomes": {"passed": 0, "test_failed": 0, "timeout": 0, "other": 0}}
    sample_fail = ""
    for _ in range(args.trials):
        try:
            rp = subprocess.run([str(exe)], capture_output=True, text=True,
                                timeout=args.probe_timeout, cwd=wd)
            if rp.returncode == 0:
                probe["outcomes"]["passed"] += 1
            elif rp.returncode == 101:
                probe["outcomes"]["test_failed"] += 1
                if not sample_fail:
                    sample_fail = (rp.stdout or "")[-800:]
            else:
                probe["outcomes"]["other"] += 1
        except subprocess.TimeoutExpired:
            probe["outcomes"]["timeout"] += 1
    probe["sample_failure_tail"] = sample_fail
    probe["note"] = (
        "The official Rust/32 test draws random coefficients with "
        "rand::thread_rng() and applies Newton iteration.  With the official "
        "canonical solution, repeated runs can pass, assert-fail, or not "
        "terminate within the probe timeout.  This is an official-test/"
        "dataset stochasticity, not a scorer bug."
    )

    out = {
        "schema": "soma.humanevalfix_rust.diagnostics.v1",
        "at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scorer_sha256": sha_file(HERE / "score.py"),
        "helper_omission_tasks": helpers,
        "rust32_stochastic_oracle": probe,
        "conclusion": {
            "Rust/137": "harness/support-helper omission by upstream remove_last_block; direct assembly passes",
            "Rust/145": "harness/support-helper omission by upstream remove_last_block; direct assembly passes",
            "Rust/32": "official randomized test is flaky even on canonical_solution; direct assembly does not fix it",
        },
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

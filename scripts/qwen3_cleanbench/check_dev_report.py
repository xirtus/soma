#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a Qwen3-1.7B clean-v1-dev dry-run report and write a DEV-ONLY receipt.

Reads report.json; never edits it.  Exit 1 means the run is not a valid
pre-registered harness dry run (wrong suite digest, wrong sandbox, endpoint or
infra failure, wrong served model, wrong sampling, ...).  Even a valid receipt
is NOT a capability claim.

    python check_dev_report.py --report report.json --receipt DEV_ONLY_RECEIPT.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen3_cleanbench_protocol as P  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args(argv)
    report_path = Path(args.report)
    receipt_path = Path(args.receipt)

    problems: list[str] = []
    checks: list[str] = []

    def need(ok: bool, label: str, detail: str = "") -> None:
        text = label + (f" [{detail}]" if detail else "")
        if ok:
            checks.append(text)
        else:
            problems.append(text)

    try:
        report = json.loads(report_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"REJECTED: cannot read report: {exc}", file=sys.stderr)
        return 1
    if not isinstance(report, dict):
        print("REJECTED: report is not a JSON object", file=sys.stderr)
        return 1

    suite = report.get("suite") or {}
    target = report.get("target") or {}
    sampling = target.get("sampling") or {}
    env = report.get("environment") or {}
    sandbox = env.get("sandbox") or {}
    ext = ((report.get("ext") or {}).get("soma_evals") or {})
    tasks = report.get("tasks") or []

    need(report.get("schema") == "soma.eval_report/0.1", "report schema 0.1")
    need(suite.get("id") == P.SUITE_ID, "suite.id is soma-coding (no --task/--smoke)",
         repr(suite.get("id")))
    need(suite.get("version") == P.SUITE_VERSION, "suite.version 0.1.0",
         repr(suite.get("version")))
    need(suite.get("hash") == P.SUITE_HASH, "suite hash matches clean-v1-dev 585e3c5",
         repr(suite.get("hash")))
    need(suite.get("tasks") == P.EXPECTED_TASKS, "suite has 32 tasks",
         repr(suite.get("tasks")))
    need(env.get("prompt_format") == "soma.eval.prompt/v1", "prompt format v1",
         repr(env.get("prompt_format")))
    need(env.get("runner") == "soma-evals 0.1.0", "runner 0.1.0",
         repr(env.get("runner")))
    need(target.get("model") == P.MODEL_ID, "target.model is the requested Qwen3 id",
         repr(target.get("model")))
    need(
        sampling == {
            "temperature": P.TEMPERATURE,
            "seed": P.SEED,
            "max_tokens": P.MAX_TOKENS,
            "samples": P.SAMPLES,
        },
        "sampling frozen (T=0.0, seed=0, max_tokens=2048, samples=1)",
        repr(sampling),
    )
    need(
        sandbox == {"kind": P.SANDBOX_KIND, "network": P.SANDBOX_NETWORK},
        "sandbox resolved to unshare-net+landlock, no network",
        repr(sandbox),
    )
    need(ext.get("sandbox_writes") == P.SANDBOX_WRITES,
         "sandbox_writes is workdir", repr(ext.get("sandbox_writes")))
    need(ext.get("served_model") == [P.SERVED_MODEL_ID],
         "served_model is the pinned Qwen3 revision + NF4 id",
         repr(ext.get("served_model")))
    need(ext.get("total") == P.EXPECTED_TASKS, "ext total is 32",
         repr(ext.get("total")))
    passed = ext.get("passed")
    need(isinstance(passed, int) and 0 <= passed <= P.EXPECTED_TASKS,
         "ext passed is an integer in [0, 32]", repr(passed))
    need(len(tasks) == P.EXPECTED_TASKS, "per-task rows present for all 32",
         str(len(tasks)))
    ids = [t.get("id") for t in tasks if isinstance(t, dict)]
    need(
        len(ids) == P.EXPECTED_TASKS
        and len(set(ids)) == P.EXPECTED_TASKS
        and all(isinstance(i, str) and i.startswith("cb1-dev-") for i in ids),
        "32 unique cb1-dev-* task rows",
    )
    failures = ext.get("failures") or {}
    bad_infra = {k: v for k, v in failures.items()
                 if k in ("endpoint_error", "infra_error") and v}
    need(not bad_infra, "no endpoint_error / infra_error task outcomes (0)",
         repr(bad_infra))

    if problems:
        print("REJECTED: not a valid pre-registered dev harness dry run:", file=sys.stderr)
        for problem in problems:
            print("  - " + problem, file=sys.stderr)
        return 1

    receipt = {
        "schema": "soma.cleanbench.dev_dryrun_receipt/0.1",
        "created_at_utc": now_utc(),
        "dev_only": True,
        "capability_claim": False,
        "statement": (
            "DEV-ONLY harness dry run on the clean-v1-dev split. Not a capability "
            "claim, not a public/hidden-split eval report, not comparable to one."
        ),
        "report": {
            "path": str(report_path),
            "sha256": sha256_file(report_path),
            "schema": report.get("schema"),
        },
        "suite": {
            "id": suite.get("id"),
            "version": suite.get("version"),
            "hash": suite.get("hash"),
            "tasks": suite.get("tasks"),
            "visibility_label_in_report": suite.get("visibility"),
            "visibility_note": (
                "The runner has only --split public|hidden. With --suite-dir it "
                "records visibility='public' by default. That label is wrong for "
                "this dev split and is not a publication or claim. The binding "
                "identities are the dev suite hash and this dev-only receipt."
            ),
        },
        "target": target,
        "served_model": ext.get("served_model"),
        "sandbox": sandbox,
        "sandbox_writes": ext.get("sandbox_writes"),
        "metrics": report.get("metrics"),
        "counts": {"passed": passed, "total": ext.get("total"), "failures": failures},
        "protocol": {
            "review_commit": P.REVIEW_COMMIT,
            "quantization": P.QUANTIZATION,
            "enable_thinking": P.ENABLE_THINKING,
            "runner_extra": {"jobs": P.JOBS, "request_timeout_s": P.REQUEST_TIMEOUT_S},
            "temperature": P.TEMPERATURE,
            "seed": P.SEED,
            "max_tokens": P.MAX_TOKENS,
            "samples": P.SAMPLES,
            "sandbox_preset": P.SANDBOX_PRESET,
        },
        "checks_passed": checks,
        "verdict": (
            "VALID DEV-ONLY HARNESS DRY RUN. Read pass_rate only as a diagnostic "
            "for this NF4 configuration; no gate, no capability claim."
        ),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"DEV-ONLY receipt written: {receipt_path}")
    print(f"report sha256: {receipt['report']['sha256']}")
    print(f"passed/total: {passed}/{ext.get('total')}; failures: {failures}")
    print("NOT A CAPABILITY CLAIM — dev-only harness dry run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

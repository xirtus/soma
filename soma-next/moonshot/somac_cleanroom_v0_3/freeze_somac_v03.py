#!/usr/bin/env python3
"""Seal all SomaCleanroom v0.3 authored artefacts before final validation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = [
    HERE / "somac_v03_tasks.json",
    HERE / "build_somac_v03.py",
    HERE / "validate_somac_v03.py",
    HERE / "SOMACLEANROOM_V03_PROTOCOL.md",
    HERE / "somac_v03_oracle_defect_log.md",
    HERE / "somac_v03_anchor_set.json",
    HERE / "build_anchor_set_v03.py",
    HERE / "validate_anchor_set_v03.py",
    HERE / "somac_v03_anchor_validation_results.json",
    HERE / "somac_v03_overlap_check.py",
    HERE / "somac_v03_overlap_check.json",
    HERE / "somac_v03_overlap_check.md",
    HERE / "freeze_somac_v03.py",
    HERE / "build_manifest_v03.py",
    ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_3_DESIGN_2026-12-21.md",
]


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main() -> None:
    document = json.loads((HERE / "somac_v03_tasks.json").read_text(encoding="utf-8"))
    files = {}
    for path in FILES:
        data = path.read_bytes()
        files[str(path.relative_to(ROOT))] = {
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
        }
    task_hashes = {}
    for task in document["tasks"]:
        digest = hashlib.sha256(canonical(task).encode("utf-8")).hexdigest()
        if digest != document["freeze"]["task_record_sha256"][task["id"]]:
            raise SystemExit(f"task record hash mismatch: {task['id']}")
        task_hashes[task["id"]] = digest
    freeze = {
        "schema": "somac-cleanroom-v0.3-freeze",
        "version": "0.3.0",
        "frozen_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "seed": document["seed"],
        "task_count": document["task_count"],
        "task_record_sha256": task_hashes,
        "files": files,
        "author": document["authoring"],
        "supersedes": {
            "version": "v0.2",
            "tasks_sha256": "2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957",
            "audit_verdict": "SEED_AUDIT_PASS_WITH_CAVEATS",
            "migration_rule": "v0/v0.1/v0.2 files were read only; v0.3 is new, separately hashed, and never edits them in place",
        },
        "fresh_seed": True,
        "freeze_rule": (
            "No authored prompt, reference, oracle, boundary vector, test, anchor, checklist, "
            "overlap report, protocol, or design edit may follow this seal for the recorded final "
            "validation run; an edit requires a new version and a new freeze. This seal precedes "
            "the final CPU-only reference/oracle validation (with UBSan)."
        ),
        "no_candidate_model_or_gpu_run": True,
        "g0_state": "STOP; no positive claim passes the frozen ledger",
        "claim": "none; seeded design only for the untested C-hygiene hypothesis H1",
    }
    out = HERE / "somac_v03_freeze.json"
    out.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"frozen_utc={freeze['frozen_utc']}")
    print(f"files={len(files)}")


if __name__ == "__main__":
    main()

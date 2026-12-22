#!/usr/bin/env python3
"""Seal all SomaCleanroom v0.2 authored artefacts before final validation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = [
    HERE / "somac_v02_tasks.json",
    HERE / "build_somac_v02.py",
    HERE / "validate_somac_v02.py",
    HERE / "SOMACLEANROOM_V02_PROTOCOL.md",
    HERE / "somac_v02_oracle_defect_log.md",
    HERE / "somac_v02_anchor_set.json",
    HERE / "build_anchor_set_v02.py",
    HERE / "somac_v02_anchor_validation_results.json",
    HERE / "somac_v02_overlap_check.py",
    HERE / "somac_v02_overlap_check.json",
    HERE / "somac_v02_overlap_check.md",
    ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_2_DESIGN_2026-12-21.md",
    ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_2_AUDIT_RESPONSE_2026-12-21.md",
]


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main() -> None:
    document = json.loads((HERE / "somac_v02_tasks.json").read_text(encoding="utf-8"))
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
        "schema": "somac-cleanroom-v0.2-freeze",
        "version": "0.2.0",
        "frozen_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "seed": document["seed"],
        "task_count": document["task_count"],
        "task_record_sha256": task_hashes,
        "files": files,
        "author": document["authoring"],
        "supersedes": document["supersedes"],
        "freeze_rule": (
            "No authored prompt, reference, oracle, boundary vector, test, "
            "anchor, overlap report, protocol, or design edit may follow this "
            "seal for the recorded final validation run; an edit requires a new "
            "version and a new freeze. This seal precedes the final CPU-only "
            "reference/oracle validation (with UBSan)."
        ),
        "no_candidate_model_or_gpu_run": True,
        "g0_state": "STOP; no positive claim passes the frozen ledger",
        "claim": "none; seed design only",
    }
    out = HERE / "somac_v02_freeze.json"
    out.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"frozen_utc={freeze['frozen_utc']}")
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()

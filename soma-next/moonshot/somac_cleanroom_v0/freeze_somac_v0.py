#!/usr/bin/env python3
"""Seal the authored SomaCleanroom v0 seed before the final validation run."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = [
    HERE / "somac_v0_tasks.json",
    HERE / "build_seed.py",
    HERE / "validate_somac_v0.py",
    HERE / "SOMACLEANROOM_V0_PROTOCOL.md",
    HERE / "somac_v0_oracle_defect_log.md",
    ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_DESIGN_2026-12-21.md",
]


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main() -> None:
    document = json.loads((HERE / "somac_v0_tasks.json").read_text(encoding="utf-8"))
    files = {}
    for path in FILES:
        data = path.read_bytes()
        files[str(path.relative_to(ROOT))] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    task_hashes = {}
    for task in document["tasks"]:
        digest = hashlib.sha256(canonical_json(task).encode("utf-8")).hexdigest()
        declared = document["freeze"]["task_record_sha256"][task["id"]]
        if digest != declared:
            raise SystemExit(f"task record hash mismatch: {task['id']}")
        task_hashes[task["id"]] = digest
    freeze = {
        "schema": "somac-cleanroom-v0-freeze",
        "frozen_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "seed": document["seed"],
        "task_count": document["task_count"],
        "task_record_sha256": task_hashes,
        "files": files,
        "author": document["authoring"],
        "freeze_rule": (
            "No authored prompt, reference, oracle, test, protocol, or design "
            "edit may follow this seal for the recorded validation run; any "
            "edit requires a new version and new freeze. This seal precedes "
            "the final CPU-only reference/oracle validation."
        ),
        "no_candidate_model_or_gpu_run": True,
        "claim": "none; seed design only; does not reopen measurement by itself",
    }
    destination = HERE / "somac_v0_freeze.json"
    destination.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"wrote {destination}")
    print(f"frozen_utc={freeze['frozen_utc']}")
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()

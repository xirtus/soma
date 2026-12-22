#!/usr/bin/env python3
"""Write the v0.3 manifest after freeze and the final validation run."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def main() -> None:
    tasks = json.loads((HERE / "somac_v03_tasks.json").read_text(encoding="utf-8"))
    validation = json.loads((HERE / "somac_v03_validation_results.json").read_text(encoding="utf-8"))
    overlap = json.loads((HERE / "somac_v03_overlap_check.json").read_text(encoding="utf-8"))
    freeze = json.loads((HERE / "somac_v03_freeze.json").read_text(encoding="utf-8"))
    rel = [
        "somac_v03_tasks.json", "somac_v03_freeze.json", "somac_v03_validation_results.json",
        "SOMACLEANROOM_V03_PROTOCOL.md", "somac_v03_oracle_defect_log.md",
        "somac_v03_anchor_set.json", "build_anchor_set_v03.py",
        "validate_anchor_set_v03.py", "somac_v03_anchor_validation_results.json",
        "somac_v03_overlap_check.py", "somac_v03_overlap_check.json",
        "somac_v03_overlap_check.md", "validate_somac_v03.py", "build_somac_v03.py",
        "freeze_somac_v03.py", "build_manifest_v03.py",
    ]
    files = {}
    for name in rel:
        path = HERE / name
        data = path.read_bytes()
        files[str(path.relative_to(ROOT))] = {
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
        }
    design = ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_3_DESIGN_2026-12-21.md"
    files[str(design.relative_to(ROOT))] = {
        "sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
        "bytes": len(design.read_bytes()),
    }
    manifest = {
        "schema": "somac-cleanroom-v0.3-manifest",
        "version": "0.3.0",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "status": "FROZEN v0.3 FRESH SEED; VALIDATION PASS (reference/oracle only; UBSan); NO CANDIDATE/MODEL/GPU RUN; NO CAPABILITY CLAIM; G0 STOP",
        "seed": tasks["seed"]["test_rng_seed_hex"],
        "authoring_nonce_hex": tasks["seed"]["authoring_nonce_hex"],
        "task_count": tasks["task_count"],
        "frozen_utc": freeze["frozen_utc"],
        "files": files,
        "validation": {
            "status": validation["status"], "totals": validation["totals"],
            "run_started_utc": validation["run_started_utc"],
            "run_finished_utc": validation["run_finished_utc"],
        },
        "overlap_check": {
            "hits": overlap["hits"], "records": overlap["old_total_records_scanned"],
            "distinct_prompts": overlap["distinct_prompts_scanned"],
            "old_records": overlap["old_records_scanned"],
            "prior_cleanroom_records": overlap["prior_cleanroom_records_scanned"],
        },
        "freeze_sha256": hashlib.sha256((HERE / "somac_v03_freeze.json").read_bytes()).hexdigest(),
        "g0_state": "STOP",
        "supersedes_v0_2_tasks_sha256": "2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957",
        "note": "fresh sc3_ seed; no prior task identity reused; H1 hygiene hypothesis is untested",
    }
    out = HERE / "somac_v03_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(files)} files)")


if __name__ == "__main__":
    main()

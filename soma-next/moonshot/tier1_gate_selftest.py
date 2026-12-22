#!/usr/bin/env python3
"""Produce the Tier-1 gate acceptance/rejection receipt against the live wiki."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from failure_wiki import (  # noqa: E402
    load_wiki,
    verify_proposal_citations,
    verify_wiki,
)
from shadow_gate import (  # noqa: E402
    FrontierTracker,
    GateConfig,
    compare_checksums,
    evaluate_canary,
    logits_checksum,
)

WIKI = ROOT / ".soma" / "failure_wiki"
OUT = ROOT / ".soma" / "tier1" / "gate_selftest_receipt.json"


def main() -> int:
    snap = load_wiki(WIKI)
    manifest = snap["manifest"]
    root = manifest["root"]
    cascade_patterns = sorted(
        p["pattern_id"] for p in snap["patterns"] if p["task_cluster"] == "cascade448"
    )
    base = {
        "wave": "gate-selftest",
        "task_cluster": "cascade448",
        "wiki_root": root,
        "cited_pattern_ids": cascade_patterns,
    }

    # (a) literal v4.16 retry in the same dead (mechanism, adapter_set, alpha_band)
    illegal_retry = dict(
        base,
        candidate="v4.16_retry_linear_alpha_sql_0.65",
        knob_fingerprint={
            "mechanism": "linear_alpha_merge_cascade",
            "adapter_set": ["sort_c99", "dsu_graph_c99", "rle_hist_c99", "matrix_c99", "sql"],
            "alpha_band": [0.65, 0.65],
        },
    )
    illegal_verdict = verify_proposal_citations(illegal_retry, WIKI)

    # (b) missing relevant citations
    uncited = dict(
        base,
        cited_pattern_ids=[],
        knob_fingerprint={
            "mechanism": "fp32_product_space_ties",
            "adapter_set": ["sql"],
            "alpha_band": [0.65, 0.65],
        },
    )
    uncited_verdict = verify_proposal_citations(uncited, WIKI)

    # (c) a new mechanism with all cascade citations passes
    allowed = dict(
        base,
        candidate="draft_moonshot4_product_space_ties_sql_v415",
        task_ids=[12, 45, 47, 176, 182, 211, 243, 336, 399],
        knob_fingerprint={
            "mechanism": "fp32_product_space_ties",
            "adapter_set": ["sort_c99", "dsu_graph_c99", "rle_hist_c99", "matrix_c99", "sql"],
            "alpha_band": [0.65, 0.65],
        },
    )
    allowed_verdict = verify_proposal_citations(allowed, WIKI)

    # Pure-math spot check of the two gate halves (no GPU needed).
    checksum = logits_checksum([[0.1, -0.2, 1.3], [0.5, 0.25, -0.75]], scale=1000)
    p0 = compare_checksums(checksum, checksum, expected_prompts=2)
    tracker = FrontierTracker(GateConfig())
    for i in range(4):
        tracker.add(f"loss{i}", True, False, -0.1)
    fs = tracker.summary()
    canary = evaluate_canary(
        [f"c{i}" for i in range(35)], lambda tid, attempt: True
    )

    receipt = {
        "schema": "soma.tier1.gate_selftest/0.1",
        "wiki_root": root,
        "wiki_epoch": manifest["epoch"],
        "wiki_integrity": verify_wiki(WIKI),
        "cascade_relevant_pattern_ids": cascade_patterns,
        "must_reject_v416_dead_region_retry": illegal_verdict,
        "must_reject_missing_citations": uncited_verdict,
        "must_allow_new_mechanism_with_citations": allowed_verdict,
        "phase0_checksum": checksum,
        "phase0_identity_check": p0,
        "phase2_early_abort_demo": fs,
        "phase1_canary_demo": {
            "canary_ok": canary["canary_ok"],
            "n_confirmed_regressions": canary["n_confirmed_regressions"],
            "canary_size": canary["canary_size"],
        },
        "assertions": {
            "reject_dead_region": (not illegal_verdict["ok"])
            and ("dead_mechanism_adapter_alpha_region" in illegal_verdict["reasons"]),
            "reject_missing_citations": (not uncited_verdict["ok"])
            and ("missing_relevant_pattern_citations" in uncited_verdict["reasons"]),
            "allow_new_mechanism": allowed_verdict["ok"],
            "phase0_ok": p0["ok"],
            "early_abort_savings_81": fs["early_abort_savings"]["frontier_tasks_skipped"] == 81,
            "canary_35_ok": canary["canary_ok"] and canary["canary_size"] == 35,
        },
    }
    receipt["ok"] = all(receipt["assertions"].values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("ok", "wiki_root", "assertions")}, indent=2))
    print("wrote", OUT)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

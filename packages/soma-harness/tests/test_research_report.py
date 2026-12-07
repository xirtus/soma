# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 19: ApexLM-Style Autonomous Research Paper & Lineage Report Generator."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.research_report import generate_research_report


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _populate_realistic_bundle(bundle_root: Path) -> None:
    # 1. rsi/ledger.jsonl: 6 iterations (2 accepted, 2 overfit, 1 error, 1 rejected)
    ledger_records = [
        {
            "iteration": 1,
            "domain": "rust_types",
            "hypothesis": "Add borrow-checker diagnostic examples to replay buffer",
            "status": "accepted",
            "predicted_dev_delta": 0.12,
            "actual_dev_delta": 0.05,
            "locked_delta": 0.04,
        },
        {
            "iteration": 2,
            "domain": "sql_planner",
            "hypothesis": "Over-parameterize join-order prompt template on dev queries",
            "status": "overfit_rejected",
            "predicted_dev_delta": 0.14,
            "actual_dev_delta": 0.08,
            "locked_delta": -0.03,
            "failure_mode": "overfit",
            "reason": "Dev gain +0.08 did not transfer to locked set (-0.03)",
        },
        {
            "iteration": 3,
            "domain": "sql_planner",
            "hypothesis": "Memorize dev schema aliases in few-shot prefix",
            "status": "rejected",
            "overfit": True,
            "predicted_dev_delta": 0.09,
            "actual_dev_delta": 0.06,
            "locked_delta": -0.02,
            "failure_mode": "overfit",
            "reason": "Blocked by locked-set overfit gate",
        },
        {
            "iteration": 4,
            "domain": "kernel_ebpf",
            "hypothesis": "Inject speculative verifier rewrite pass",
            "status": "error",
            "error": "VerifierSandboxTimeout: probe exceeded 30s budget",
            "failure_mode": "sandbox_timeout",
        },
        {
            "iteration": 5,
            "domain": "rust_types",
            "hypothesis": "Distill critic beam trajectories into fast LoRA adapter",
            "status": "accepted",
            "predicted_dev_delta": 0.10,
            "actual_dev_delta": 0.11,
            "locked_delta": 0.09,
        },
        {
            "iteration": 6,
            "domain": "python_async",
            "hypothesis": "Increase temperature during counterfactual sampling",
            "status": "rejected",
            "predicted_dev_delta": 0.03,
            "actual_dev_delta": 0.01,
            "locked_delta": 0.00,
            "failure_mode": "insufficient_gain",
            "reason": "Below minimum promotion threshold",
        },
    ]
    _write_jsonl(bundle_root / "rsi" / "ledger.jsonl", ledger_records)

    # 2. epigenetics/history.jsonl
    epigenetics_records = [
        {
            "timestamp": "2026-12-05T02:00:00Z",
            "epoch": 1,
            "genes": {
                "replay_ratio": 0.25,
                "surprise_threshold": 0.50,
                "counterfactual_ratio": 0.20,
                "best_of_n": 4,
                "lora_lr": 0.0001,
                "egm_steps": 32,
            },
            "delta_pass_rate": 0.04,
            "duration_min": 4.0,
            "passed_gate": True,
            "committed": True,
            "gain_per_minute": 0.01,
        },
        {
            "timestamp": "2026-12-06T02:00:00Z",
            "epoch": 2,
            "genes": {
                "replay_ratio": 0.35,
                "surprise_threshold": 0.42,
                "counterfactual_ratio": 0.25,
                "best_of_n": 6,
                "lora_lr": 0.00015,
                "egm_steps": 48,
            },
            "delta_pass_rate": 0.09,
            "duration_min": 3.0,
            "passed_gate": True,
            "committed": True,
            "gain_per_minute": 0.03,
        },
    ]
    _write_jsonl(bundle_root / "epigenetics" / "history.jsonl", epigenetics_records)

    # 3. plasticity/heartbeat_log.jsonl
    heartbeat_records = [
        {
            "ts": "2026-12-06T03:00:00Z",
            "status": "budget_exhausted",
            "homeostatic": False,
            "cycles_run": 3,
            "tension_before": 0.85,
            "tension_after": 0.35,
            "total_discoveries": 5,
            "resolved_targets": ["rust:E0308_type_mismatch", "sql:join_cardinality"],
        },
        {
            "ts": "2026-12-06T04:00:00Z",
            "status": "homeostatic",
            "homeostatic": True,
            "cycles_run": 2,
            "tension_before": 0.35,
            "tension_after": 0.05,
            "total_discoveries": 3,
            "resolved_targets": ["rust:E0308_type_mismatch", "kernel:pkru_fault"],
        },
    ]
    _write_jsonl(bundle_root / "plasticity" / "heartbeat_log.jsonl", heartbeat_records)

    # 4. epochs/journal.jsonl
    journal_records = [
        {"ts": "2026-12-05T00:00:00Z", "action": "init", "to": 0, "reason": "genesis"},
        {"ts": "2026-12-05T02:10:00Z", "action": "commit", "from": 0, "to": 1, "reason": "iter 1"},
        {"ts": "2026-12-05T12:00:00Z", "action": "commit", "from": 1, "to": 2, "reason": "iter 2 trial"},
        {"ts": "2026-12-05T12:05:00Z", "action": "rollback", "from": 2, "to": 1, "reason": "overfit detected"},
        {"ts": "2026-12-06T02:15:00Z", "action": "commit", "from": 1, "to": 3, "reason": "iter 5 breakthrough"},
    ]
    _write_jsonl(bundle_root / "epochs" / "journal.jsonl", journal_records)


def test_generate_research_report_full_campaign(tmp_path: Path) -> None:
    bundle_root = tmp_path / "soma-bundle"
    _populate_realistic_bundle(bundle_root)

    rsi_scores = {
        "composite": 0.8425,
        "generalization": 0.9100,
        "calibration": 0.7850,
    }
    result = generate_research_report(
        bundle_root,
        title="Soma Campaign Alpha Report",
        rsi_scores=rsi_scores,
    )

    report_path = result["report_path"]
    markdown = result["markdown"]
    stats = result["stats"]

    # File written atomically to default location
    assert report_path == bundle_root / "rsi" / "REPORT.md"
    assert report_path.exists()
    assert report_path.read_text(encoding="utf-8") == markdown

    # All 6 sections present
    assert "# Soma Campaign Alpha Report" in markdown
    assert "## 1. Abstract & Executive Scorecard" in markdown
    assert "## 2. What Worked (Accepted Breakthroughs)" in markdown
    assert "## 3. What Failed & Why (Rejected & Overfit Experiments)" in markdown
    assert "## 4. Orchestrator Scientific Calibration" in markdown
    assert "## 5. Epigenetic & Homeostatic Dynamics" in markdown
    assert "## 6. Recommended Next Hypotheses" in markdown

    # Exact campaign stats
    assert stats["iterations_run"] == 6
    assert stats["accepted_count"] == 2
    assert stats["overfit_blocked_count"] == 2
    assert stats["error_count"] == 1
    assert stats["plain_rejected_count"] == 1
    assert stats["rejected_count"] == 4
    assert stats["acceptance_rate"] == pytest.approx(2 / 6)
    assert stats["net_dev_delta"] == pytest.approx(0.16)
    assert stats["net_locked_delta"] == pytest.approx(0.13)
    assert stats["composite_rsi_index"] == pytest.approx(0.8425)

    # Scorecard numbers rendered in Markdown
    assert "| Iterations Run | 6 |" in markdown
    assert "| Accepted Breakthroughs | 2 |" in markdown
    assert "| Acceptance Rate | 33.3% |" in markdown
    assert "| Overfit Attempts Blocked | 2 |" in markdown
    assert "| Crashed / Errored Runs | 1 |" in markdown
    assert "| Net Dev Delta (Accepted) | +0.1600 |" in markdown
    assert "| Net Locked Delta (Accepted) | +0.1300 |" in markdown
    assert "| Composite RSI Index | 0.8425 |" in markdown
    assert "| Epoch Flips / Rollbacks | 3 / 1 |" in markdown

    # Section 2: Accepted breakthroughs ranked by locked-set gain (iter 5 (+0.09) before iter 1 (+0.04))
    idx_iter5 = markdown.index("Distill critic beam trajectories into fast LoRA adapter")
    idx_iter1 = markdown.index("Add borrow-checker diagnostic examples to replay buffer")
    assert idx_iter5 < idx_iter1

    # Section 3: Rejected, overfit, and errored experiments included
    assert "Over-parameterize join-order prompt template on dev queries" in markdown
    assert "Memorize dev schema aliases in few-shot prefix" in markdown
    assert "Inject speculative verifier rewrite pass" in markdown
    assert "VerifierSandboxTimeout: probe exceeded 30s budget" in markdown
    assert "Increase temperature during counterfactual sampling" in markdown

    # Section 4: Calibration stats
    # Measured errors: iter1 |0.05-0.12|=0.07, iter2 |0.08-0.14|=0.06, iter3 |0.06-0.09|=0.03,
    # iter5 |0.11-0.10|=0.01, iter6 |0.01-0.03|=0.02 -> MAE = 0.19 / 5 = 0.038
    cal = stats["calibration"]
    assert cal["samples"] == 5
    assert cal["mean_abs_error"] == pytest.approx(0.038)
    assert cal["early_mae"] == pytest.approx(0.065)
    assert cal["late_mae"] == pytest.approx(0.02)
    assert cal["trend"] == "improving"
    assert "0.0380" in markdown
    assert "`improving`" in markdown

    # Section 5: Epigenetics, Daemon, and Epochs
    assert stats["epigenetics"]["evaluations"] == 2
    assert stats["epigenetics"]["best_gain_per_minute"] == pytest.approx(0.03)
    assert stats["daemon"]["runs"] == 2
    assert stats["daemon"]["cycles_run"] == 5
    assert stats["daemon"]["total_discoveries"] == 8
    assert stats["epochs"]["flips"] == 3
    assert stats["epochs"]["rollbacks"] == 1
    assert stats["epochs"]["latest_epoch"] == 3
    assert "+0.0300" in markdown
    assert "rust:E0308_type_mismatch" in markdown
    assert "kernel:pkru_fault" in markdown

    # Section 6: Concrete next-hypothesis recommendations grounded in telemetry
    recs = stats["recommended_next_hypotheses"]
    assert len(recs) >= 3
    categories = {r["category"] for r in recs}
    assert "anti-overfit" in categories
    assert "calibration" in categories
    assert "compounding" in categories
    # Overfit occurred most in sql_planner
    overfit_rec = next(r for r in recs if r["category"] == "anti-overfit")
    assert overfit_rec["target"] == "sql_planner"
    assert "sql_planner" in markdown


def test_generate_research_report_empty_bundle_graceful(tmp_path: Path) -> None:
    empty_bundle = tmp_path / "brand-new-bundle"
    empty_bundle.mkdir(parents=True, exist_ok=True)

    custom_out = tmp_path / "custom" / "OUT_REPORT.md"
    result = generate_research_report(empty_bundle, out_path=custom_out)

    assert result["report_path"] == custom_out
    assert custom_out.exists()
    markdown = result["markdown"]
    stats = result["stats"]

    # All 6 sections still present cleanly
    assert "## 1. Abstract & Executive Scorecard" in markdown
    assert "## 2. What Worked (Accepted Breakthroughs)" in markdown
    assert "## 3. What Failed & Why (Rejected & Overfit Experiments)" in markdown
    assert "## 4. Orchestrator Scientific Calibration" in markdown
    assert "## 5. Epigenetic & Homeostatic Dynamics" in markdown
    assert "## 6. Recommended Next Hypotheses" in markdown

    # Zeroed stats without crashing
    assert stats["iterations_run"] == 0
    assert stats["accepted_count"] == 0
    assert stats["acceptance_rate"] == 0.0
    assert stats["net_dev_delta"] == 0.0
    assert stats["net_locked_delta"] == 0.0
    assert stats["calibration"]["samples"] == 0
    assert stats["calibration"]["mean_abs_error"] is None
    assert stats["calibration"]["trend"] == "insufficient_data"
    assert stats["epigenetics"]["evaluations"] == 0
    assert stats["daemon"]["runs"] == 0
    assert stats["epochs"]["events"] == 0
    assert len(stats["recommended_next_hypotheses"]) == 3

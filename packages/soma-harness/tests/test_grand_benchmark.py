# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 39 end-to-end test for the Live Grand 40-Wave Benchmark & Scorecard."""
from __future__ import annotations

import json
from pathlib import Path

from soma.grand_benchmark import format_grand_scorecard, run_grand_benchmark


def test_grand_benchmark_end_to_end(tmp_path: Path) -> None:
    report = run_grand_benchmark(tmp_path)

    assert report["all_passed"] is True, f"Failed checks: {report['checks']}"
    assert report["composite_rsi_index"] > 50.0
    assert report["holographic"]["compression_ratio"] > 50.0
    assert report["multihop"]["recall_3hop"] >= 0.95

    # Pareto archive must contain only the single measured holographic entry,
    # and curriculum must not report model-free verify_task scoring.
    assert report["pareto"]["total_inserted"] == 1
    assert report["pareto"]["front_size"] == 1
    assert report["pareto"]["budget_pick_id"] == "holographic-egm-organ"
    assert report["checks"]["dual_loop_no_collapse"] is True
    assert "verification_rate" not in report["curriculum"]
    assert "tasks_verified" not in report["curriculum"]
    assert report["curriculum"]["tasks_generated"] > 0
    assert (
        report["curriculum"]["tasks_well_formed"]
        == report["curriculum"]["tasks_generated"]
    )

    # Verify required top-level keys are present
    for key in (
        "composite_rsi_index",
        "holographic",
        "multihop",
        "symplectic",
        "metal_gpu",
        "dual_loop_rsi",
        "rsi_index",
        "elapsed_s",
        "all_passed",
    ):
        assert key in report, f"Missing key {key!r} in grand benchmark report"

    # Verify JSON and Markdown artifacts were written cleanly
    json_path = tmp_path / "grand_benchmark.json"
    md_path = tmp_path / "GRAND_SCORECARD.md"
    assert json_path.is_file()
    assert md_path.is_file()

    loaded = json.loads(json_path.read_text("utf-8"))
    assert loaded["all_passed"] is True
    assert loaded["composite_rsi_index"] == report["composite_rsi_index"]

    md_text = md_path.read_text("utf-8")
    assert "SOMA 40-Wave Grand Benchmark Scorecard" in md_text
    assert "Composite RSI Index" in md_text

    # Verify terminal formatter produces crisp non-empty scorecard
    formatted = format_grand_scorecard(report)
    assert "Holographic EGM Density" in formatted
    assert "Metal/MLX Parallel EGM" in formatted
    assert "Dual-Loop RSI Climb" in formatted

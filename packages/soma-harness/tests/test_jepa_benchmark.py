# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 45 tests: RSI-Anything + RS-JEPA end-to-end benchmark (fast CI & real Qwen3-0.6B)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.jepa_benchmark import run_jepa_rsi_benchmark

REAL_QWEN06B_PATH = Path(
    "/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords"
)


def _assert_core_benchmark_invariants(res: dict) -> None:
    assert res["execution_budget_saved_pct"] >= 70.0
    assert res["jepa_pass_rate"] > res["random_baseline_pass_rate"]
    assert res["predictor_craft_verified"] is True
    assert res["optimistic_drift_blocked"] is True
    assert res["stage1_filter_latency_ms"] >= 0.0
    assert res["stage1_rs_jepa"]["anti_collapse_verified"] is True
    assert res["stage1_rs_jepa"]["skipped_unexecuted"] > 0
    assert res["stage3_latent_planner"]["best_index"] == 0


def test_jepa_rsi_benchmark_fast_ci(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa_ci"
    res = run_jepa_rsi_benchmark(out_dir=out_dir)

    _assert_core_benchmark_invariants(res)
    assert res["used_real_mlx"] is False
    assert res["spine_probe"] is None

    json_path = out_dir / "JEPA_BENCHMARK.json"
    report_path = out_dir / "JEPA_REPORT.md"
    assert json_path.is_file()
    assert report_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["predictor_craft_verified"] is True
    assert loaded["optimistic_drift_blocked"] is True
    assert "RSI-JEPA + RSI-Anything Benchmark Report" in report_path.read_text(encoding="utf-8")


@pytest.mark.skipif(
    not REAL_QWEN06B_PATH.is_dir(),
    reason="Local Qwen3-0.6B-4bit-fnords weights not present",
)
def test_jepa_rsi_benchmark_real_qwen06b(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa_qwen06b"
    res = run_jepa_rsi_benchmark(REAL_QWEN06B_PATH, out_dir=out_dir)

    _assert_core_benchmark_invariants(res)
    assert res["used_real_mlx"] is True

    probe = res["spine_probe"]
    assert probe is not None
    assert probe["all_finite"] is True
    assert probe["delta_norm"] > 0.0
    assert probe["logits_delta_norm"] > 0.0
    assert len(probe["h_mid_shape"]) == 3
    assert (out_dir / "JEPA_BENCHMARK.json").is_file()
    assert (out_dir / "JEPA_REPORT.md").is_file()

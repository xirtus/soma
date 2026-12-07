# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 1D tests for unified real-weights autonomous RSI campaign runner."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.curriculum import ZpdCurriculumGenerator
from soma.real_campaign import CAMPAIGN_DOMAINS, run_real_campaign

REAL_MODEL_PATH = Path(
    "/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords"
)


def _make_deterministic_generate_fn():
    """Build a fast deterministic generator that improves when grounded or repaired."""
    zpd = ZpdCurriculumGenerator(initial_difficulty=2)
    oracle_by_prompt: dict[str, str] = {}
    for seed in (101, 909):
        for domain in CAMPAIGN_DOMAINS:
            for task in zpd.next_batch(domain, n=1, seed=seed):
                oracle_by_prompt[task.prompt.strip()] = json.dumps(
                    task.ground_truth, sort_keys=True
                )

    def _generate(prompt: str, turn: int = 1) -> str:
        # Solve on repair turns or once the RSI harness policy adds grounding directives
        grounded = (
            turn >= 2
            or "Respond with a compact JSON object" in prompt
            or "Return compact JSON" in prompt
            or "Output ONLY valid JSON" in prompt
        )
        if grounded:
            for base_prompt, answer_json in oracle_by_prompt.items():
                if base_prompt in prompt:
                    return answer_json
        return '{"status": "uncalibrated"}'

    return _generate


def test_run_real_campaign_deterministic(tmp_path: Path) -> None:
    out_dir = tmp_path / "det_campaign"
    res = run_real_campaign(
        tmp_path / "mock-spine-4bit",
        out_dir,
        max_iterations=2,
        max_tokens=32,
        generate_fn=_make_deterministic_generate_fn(),
    )

    assert res["passed"] is True
    assert res["used_real_mlx"] is False
    assert res["safety_audit"]["passed"] is True
    assert res["v1_schema_valid"] is True
    assert res["pareto_front_size"] >= 1
    assert res["v1_validated_counts"]["rsi_ledger"] >= 1
    assert res["v1_validated_counts"]["epigenetics"] == 1
    assert res["v1_validated_counts"]["lineage"] == 1

    # Self-play multi-turn repair and dual-split RSI improvement both exercised
    assert res["selfplay_summary"]["solved_count"] >= 1
    assert res["sim_summary"]["accepted_iterations"] >= 1
    assert res["sim_summary"]["final_locked"] > res["sim_summary"]["baseline_locked"]

    # Verify all required artifacts under <out_dir>/living.soma/rsi/
    rsi_dir = out_dir / "living.soma" / "rsi"
    rsi_index_path = rsi_dir / "rsi_index.json"
    pareto_path = rsi_dir / "pareto_archive.json"
    report_path = rsi_dir / "REPORT.md"

    assert rsi_index_path.is_file()
    assert pareto_path.is_file()
    assert report_path.is_file()
    assert Path(res["report_path"]) == report_path

    rsi_index_doc = json.loads(rsi_index_path.read_text(encoding="utf-8"))
    assert "composite_index" in rsi_index_doc
    assert "pillars" in rsi_index_doc

    pareto_doc = json.loads(pareto_path.read_text(encoding="utf-8"))
    assert len(pareto_doc["front"]) == res["pareto_front_size"]

    report_text = report_path.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 0
    assert "Soma" in report_text


@pytest.mark.skipif(
    not REAL_MODEL_PATH.is_dir(),
    reason=f"Local MLX model not found at {REAL_MODEL_PATH}",
)
def test_run_real_campaign_real_mlx_weights(tmp_path: Path) -> None:
    out_dir = tmp_path / "mlx_campaign"
    res = run_real_campaign(
        REAL_MODEL_PATH,
        out_dir,
        max_iterations=1,
        max_tokens=24,
    )

    assert res["passed"] is True
    assert res["used_real_mlx"] is True
    assert res["safety_audit"]["passed"] is True
    assert res["v1_schema_valid"] is True
    assert res["pareto_front_size"] >= 1
    assert res["mean_latency_ms"] > 0.0
    assert res["v1_validated_counts"]["rsi_ledger"] >= 1
    assert res["v1_validated_counts"]["epigenetics"] == 1
    assert res["v1_validated_counts"]["lineage"] == 1

    rsi_dir = out_dir / "living.soma" / "rsi"
    assert (rsi_dir / "rsi_index.json").is_file()
    assert (rsi_dir / "pareto_archive.json").is_file()
    assert (rsi_dir / "REPORT.md").is_file()
    assert Path(res["report_path"]) == rsi_dir / "REPORT.md"

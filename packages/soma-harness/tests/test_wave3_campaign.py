# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 3 end-to-end tests: real-weights Qwen3-1.7B autonomous campaign."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.curriculum import ZpdCurriculumGenerator
from soma.real_campaign import CAMPAIGN_DOMAINS
from soma.wave3_campaign import run_wave3_qwen17b_campaign

REAL_QWEN17B_PATH = Path(
    "/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-1.7B-4bit-fnords"
)


def _make_deterministic_generate_fn():
    """Fast deterministic generator that solves ZPD tasks once grounded or repaired."""
    zpd = ZpdCurriculumGenerator(initial_difficulty=2)
    oracle_by_prompt: dict[str, str] = {}
    for seed in (101, 909):
        for domain in CAMPAIGN_DOMAINS:
            for task in zpd.next_batch(domain, n=1, seed=seed):
                oracle_by_prompt[task.prompt.strip()] = json.dumps(
                    task.ground_truth, sort_keys=True
                )

    def _generate(prompt: str, turn: int = 1) -> str:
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


def test_wave3_campaign_deterministic_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "wave3_mock"
    res = run_wave3_qwen17b_campaign(
        tmp_path / "mock-qwen17b-4bit",
        out_dir,
        max_iterations=2,
        max_tokens=32,
        generate_fn=_make_deterministic_generate_fn(),
    )

    assert res["passed"] is True
    assert res["used_real_mlx"] is False
    assert res["v1_schema_valid"] is True
    assert res["safety_audit"]["passed"] is True
    assert res["pareto_front_size"] >= 1

    # Residual probe (synthetic MLX path in mock CI mode)
    probe = res["residual_probe"]
    assert probe["all_finite"] is True
    assert probe["delta_norm"] > 0.0
    assert probe["logits_delta_norm"] > 0.0
    assert probe["critic_latency_ms"] < 10.0
    assert len(probe["h_mid_shape"]) == 3

    # Wave 27 16 KB holographic codebase organ on crates/soma-core/src
    holo = res["holographic_codebase"]
    assert holo["n_files"] > 0
    assert holo["n_nodes"] > 0
    assert holo["n_triples"] > 0
    assert holo["memory_bytes"] == 16384
    assert holo["recall_sample"] > 0.5

    # Wave 28 + Wave 0 lineage provenance
    lin = res["lineage"]
    assert lin["valid"] is True
    assert lin["v1_schema_valid"] is True
    assert lin["merkle_root"].startswith("blake3:")
    assert lin["v1_merkle_root"].startswith("blake3:")
    assert Path(lin["provenance_path"]).is_file()

    # Artifacts
    summary_path = out_dir / "WAVE3_SUMMARY.json"
    report_path = out_dir / "WAVE3_REPORT.md"
    assert summary_path.is_file()
    assert report_path.is_file()
    assert Path(res["summary_path"]) == summary_path
    assert Path(res["report_path"]) == report_path

    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
    assert loaded["v1_schema_valid"] is True
    report_text = report_path.read_text(encoding="utf-8")
    assert "Soma Wave 3 Autonomous Campaign Report" in report_text
    assert "Holographic Codebase Memory" in report_text
    assert "Phylogenetic Lineage" in report_text


@pytest.mark.skipif(
    not REAL_QWEN17B_PATH.is_dir(),
    reason=f"Real MLX model not found at {REAL_QWEN17B_PATH}",
)
def test_wave3_campaign_real_qwen17b_weights(tmp_path: Path) -> None:
    out_dir = tmp_path / "wave3_qwen17b_real"
    res = run_wave3_qwen17b_campaign(
        REAL_QWEN17B_PATH,
        out_dir,
        max_iterations=1,
        max_tokens=24,
    )

    assert res["passed"] is True
    assert res["used_real_mlx"] is True
    assert res["v1_schema_valid"] is True
    assert res["safety_audit"]["passed"] is True
    assert res["pareto_front_size"] >= 1

    # Real Qwen3-1.7B-4bit-fnords ResidualStreamTap h_mid verification
    probe = res["residual_probe"]
    assert probe["mode"] == "real_mlx"
    assert probe["all_finite"] is True
    assert probe["critic_latency_ms"] < 10.0
    assert probe["delta_norm"] > 0.0
    assert probe["logits_delta_norm"] > 0.0
    assert len(probe["h_mid_shape"]) == 3
    assert probe["h_mid_shape"][0] == 1
    assert probe["h_mid_shape"][2] > 0

    # Wave 27 16 KB holographic codebase organ on crates/soma-core/src
    holo = res["holographic_codebase"]
    assert holo["n_files"] > 0
    assert holo["n_triples"] > 0
    assert holo["memory_bytes"] == 16384
    assert holo["recall_sample"] > 0.5

    # Wave 28 + Wave 0 lineage Merkle provenance
    lin = res["lineage"]
    assert lin["valid"] is True
    assert lin["v1_schema_valid"] is True
    assert lin["merkle_root"].startswith("blake3:")
    assert lin["v1_merkle_root"].startswith("blake3:")

    # Clean WAVE3_SUMMARY.json and WAVE3_REPORT.md artifacts
    summary_path = out_dir / "WAVE3_SUMMARY.json"
    report_path = out_dir / "WAVE3_REPORT.md"
    assert summary_path.is_file()
    assert report_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
    assert loaded["residual_probe"]["all_finite"] is True
    assert loaded["residual_probe"]["critic_latency_ms"] < 10.0

    report_text = report_path.read_text(encoding="utf-8")
    assert "Qwen3-1.7B-4bit-fnords" in report_text
    assert "PASS" in report_text

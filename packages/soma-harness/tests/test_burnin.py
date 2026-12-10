# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast deterministic unit tests for ``soma.burnin.run_mlx_burnin``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.burnin import BURNIN_PROMPTS, run_mlx_burnin


def _make_deterministic_generate_fn():
    """Return a fast deterministic ``generate_fn(prompt, temp, max_tokens)`` for testing.

    - At ``temp == 0.0`` (bare/wake pass), returns broken ABI answers so Tier 3 surprise
      plasticity is triggered naturally.
    - At ``temp > 0.0`` (Best-of-N sampling), alternates broken and clean ABI answers so
      Tier 1 ``WorldModelCritic`` reranking can pick the clean candidate.
    """
    calls = {"bon": 0}

    def _gen(prompt: str, temp: float, max_tokens: int) -> str:
        lower = prompt.lower()
        spec = BURNIN_PROMPTS[0]
        for candidate_spec in BURNIN_PROMPTS:
            if candidate_spec["prompt"].lower() in lower:
                spec = candidate_spec
                break

        if temp <= 0.0:
            return spec["broken_example"]

        idx = calls["bon"]
        calls["bon"] += 1
        # Emit clean answer on the second sample of each Best-of-N batch, broken otherwise.
        if idx % 3 == 1:
            return spec["clean_example"]
        return spec["broken_example"]

    return _gen


def test_burnin_full_pipeline_and_report_schema(tmp_path: Path):
    work_dir = tmp_path / "burnin-work"
    report = run_mlx_burnin(
        Path("/fake/local/Qwen3-0.6B-4bit-fnords"),
        work_dir=work_dir,
        n_prompts=4,
        best_of_n=3,
        max_tokens=64,
        generate_fn=_make_deterministic_generate_fn(),
    )

    assert report["schema"] == "soma.burnin/0.1"
    assert report["backend"] == "injected_generate_fn"
    assert report["model_name"] == "Qwen3-0.6B-4bit-fnords"
    assert report["epoch"] == 1
    assert report["passed"] is True

    # Report file written and matches returned dict (minus report_path helper key).
    report_path = work_dir / "burnin_report.json"
    assert report_path.is_file()
    on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert on_disk["schema"] == "soma.burnin/0.1"
    assert on_disk["passed"] is True

    # Latency & memory metrics present and non-negative.
    lat = report["latency_ms"]
    for key in ("model_load_ms", "single_pass_ms", "plasticity_adapt_ms", "critic_rerank_ms", "organ_settle_ms"):
        assert key in lat and lat[key] >= 0.0
    assert report["memory"]["peak_memory_bytes"] >= 0
    assert report["memory"]["peak_memory_mb"] >= 0.0

    # Tier 3 Plasticity & .handbook injection.
    plast = report["plasticity"]
    assert plast["handbook_injected"] is True
    assert plast["plasticity_injected"] is True
    assert plast["replay_entries"] >= 4
    assert plast["lessons_count"] >= 1
    assert plast["tension_nodes_count"] >= 1
    assert (work_dir / "burnin.soma" / "plasticity" / "surprise_replay.jsonl").is_file()

    # Tier 1 Critic calibration loss drop + Best-of-N reranking improves over bare.
    critic = report["critic"]
    assert critic["loss_after"] < critic["loss_before"]
    assert critic["loss_drop"] > 0.0
    assert critic["best_of_n_pass_rate"] > report["bare"]["pass_rate"]
    assert critic["best_of_n_pass_rate"] == 1.0
    for item in critic["results"]:
        assert item["n_candidates"] == 3
        assert item["top_pass_prob"] > item["bottom_pass_prob"]

    # Tier 2 EGM Organ .handbook-clamped settling.
    organ = report["organ"]
    assert organ["name"] == "struct-layout"
    assert organ["egm_clamp_accuracy"] == 1.0
    assert len(organ["cases"]) == 4
    for case in organ["cases"]:
        assert case["satisfied_clamps"] is True
        assert case["exact_match"] is True


def test_burnin_all_clean_still_records_plasticity_replay(tmp_path: Path):
    """Even when bare generation passes every prompt, Tier 3 replay & injection still execute."""

    def _always_clean(prompt: str, temp: float, max_tokens: int) -> str:
        lower = prompt.lower()
        for spec in BURNIN_PROMPTS:
            if spec["prompt"].lower() in lower:
                return spec["clean_example"]
        return BURNIN_PROMPTS[0]["clean_example"]

    report = run_mlx_burnin(
        Path("/fake/local/perfect-model"),
        work_dir=tmp_path / "clean-work",
        n_prompts=2,
        best_of_n=2,
        max_tokens=32,
        generate_fn=_always_clean,
    )

    assert report["passed"] is True
    assert report["bare"]["pass_rate"] == 1.0
    assert report["plasticity"]["replay_entries"] >= 1
    assert report["plasticity"]["handbook_injected"] is True
    assert report["plasticity"]["plasticity_injected"] is True
    assert report["critic"]["loss_drop"] > 0.0
    assert report["organ"]["egm_clamp_accuracy"] == 1.0


def test_burnin_validates_arguments(tmp_path: Path):
    gen = _make_deterministic_generate_fn()
    with pytest.raises(ValueError, match="n_prompts"):
        run_mlx_burnin(tmp_path, work_dir=tmp_path, n_prompts=0, generate_fn=gen)
    with pytest.raises(ValueError, match="best_of_n"):
        run_mlx_burnin(tmp_path, work_dir=tmp_path, best_of_n=0, generate_fn=gen)
    with pytest.raises(ValueError, match="max_tokens"):
        run_mlx_burnin(tmp_path, work_dir=tmp_path, max_tokens=0, generate_fn=gen)

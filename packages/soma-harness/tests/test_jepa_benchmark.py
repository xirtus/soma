# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 45 tests: RSI-Anything + RS-JEPA end-to-end benchmark (fast CI & real Qwen3-0.6B)."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import soma.jepa_benchmark as jepa_benchmark
from soma.jepa_benchmark import (
    _build_benchmark_tasks,
    _build_training_transitions,
    _make_hidden_feature_encoder,
    run_jepa_rsi_benchmark,
)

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


def test_training_and_benchmark_failure_templates_are_disjoint() -> None:
    train = _build_training_transitions()
    tasks = _build_benchmark_tasks()

    train_prompts = {str(rec["prompt"]) for rec in train}
    test_prompts = {str(task["prompt"]) for task in tasks}
    assert train_prompts.isdisjoint(test_prompts)

    train_bad_actions = {str(rec["action"]) for rec in train if not rec["passed"]}
    test_candidates = {
        str(candidate)
        for task in tasks
        for candidate in task["candidates"]
    }
    assert train_bad_actions.isdisjoint(test_candidates)

    old_test_templates = (
        "SyntaxError missing colon",
        "unimplemented stub",
        "undefined_symbol_xyz",
        "-999999",
        "pass  # TODO",
        "wrong_name_",
    )
    for action in train_bad_actions:
        for marker in old_test_templates:
            assert marker not in action


def test_make_hidden_feature_encoder_extracts_midlayer_hidden_states() -> None:
    class _Layer:
        def __call__(self, h: mx.array) -> mx.array:
            return h + 1.0

    class _Inner:
        def __init__(self) -> None:
            self.layers = [_Layer(), _Layer()]

    class _Model:
        def __init__(self) -> None:
            self.model = _Inner()

        def __call__(self, input_ids: mx.array) -> mx.array:
            batch, seq = input_ids.shape
            h = mx.zeros((batch, seq, 8), dtype=mx.float32)
            for layer in self.model.layers:
                h = layer(h)
            return h

    class _Tokenizer:
        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

    stats: dict[str, int] = {}
    encoder = _make_hidden_feature_encoder(
        _Model(),
        _Tokenizer(),
        feat_dim=4,
        seed=5,
        stats=stats,
    )
    v1 = encoder("first text")
    v2 = encoder("first text")
    v3 = encoder("second text")

    assert v1.shape == (4,)
    assert v3.shape == (4,)
    assert stats["hidden_encoder_calls"] == 3
    assert stats["hidden_encoder_unique_texts"] == 2
    assert v1 is v2


def test_jepa_rsi_benchmark_fast_ci(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa_ci"
    res = run_jepa_rsi_benchmark(out_dir=out_dir)

    _assert_core_benchmark_invariants(res)
    assert res["used_real_mlx"] is False
    assert res["candidate_source"] == "static_fixture"
    assert res["model_generated_candidates"] == 0
    assert res["hidden_state_features_used"] is False
    assert res["spine_probe"] is None
    assert res["hidden_encoder_calls"] == 0

    json_path = out_dir / "JEPA_BENCHMARK.json"
    report_path = out_dir / "JEPA_REPORT.md"
    assert json_path.is_file()
    assert report_path.is_file()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["predictor_craft_verified"] is True
    assert loaded["optimistic_drift_blocked"] is True
    assert "RSI-JEPA + RSI-Anything Benchmark Report" in report_path.read_text(encoding="utf-8")


def test_jepa_benchmark_real_backend_requires_generation_or_hidden_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _run_with_backend(*, count_generation: bool, count_hidden: bool) -> dict:
        stats = {
            "generation_calls": 0,
            "generated_candidates": 0,
            "hidden_encoder_calls": 0,
            "hidden_encoder_unique_texts": 0,
        }

        # Build valid candidates from the real benchmark task pool.
        pool = _build_benchmark_tasks()[0]["candidates"]

        def _generate(prompt: str, k: int) -> list[str]:
            if count_generation:
                stats["generation_calls"] += 1
                stats["generated_candidates"] += k
            return list(pool[:k])

        def _encode(text: str) -> np.ndarray:
            if count_hidden:
                stats["hidden_encoder_calls"] += 1
            return np.ones(256, dtype=np.float32)

        class _Backend:
            def __init__(self) -> None:
                self.stats = stats
                self.generate = _generate
                self.hidden_encoder = _encode

        backend = _Backend()
        monkeypatch.setattr(
            jepa_benchmark, "_build_real_mlx_backend", lambda *a, **k: backend
        )
        monkeypatch.setattr(
            jepa_benchmark,
            "run_live_residual_probe",
            lambda *a, **k: {"all_finite": True},
        )
        return run_jepa_rsi_benchmark(Path("/unused/fake-model"))

    # Loaded backend + residual probe alone, with neither generation nor hidden
    # states consumed by Stages 1-3, must not claim real MLX usage.
    disconnected = _run_with_backend(count_generation=False, count_hidden=False)
    assert disconnected["candidate_source"] == "real_mlx_model"
    assert disconnected["used_real_mlx"] is False
    assert disconnected["model_generated_candidates"] == 0
    assert disconnected["hidden_state_features_used"] is False

    generation_only = _run_with_backend(count_generation=True, count_hidden=False)
    assert generation_only["used_real_mlx"] is True
    assert generation_only["model_generated_candidates"] > 0

    connected = _run_with_backend(count_generation=True, count_hidden=True)
    assert connected["used_real_mlx"] is True
    assert connected["hidden_state_features_used"] is True
    assert connected["hidden_encoder_calls"] > 0


def test_jepa_benchmark_generate_fn_does_not_claim_real_mlx(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    def _generate(prompt: str, k: int) -> list[str]:
        seen_prompts.append(prompt)
        return [f"def fibonacci(n):\n    return {i}\n" for i in range(k)]

    res = run_jepa_rsi_benchmark(
        Path("/nonexistent/soma-model-not-loaded"),
        out_dir=tmp_path / "jepa_generate_fn",
        generate_fn=_generate,
    )

    assert seen_prompts
    assert res["used_real_mlx"] is False
    assert res["candidate_source"] == "generate_fn"
    assert res["model_generated_candidates"] == 0
    assert res["hidden_state_features_used"] is False
    assert res["spine_probe"] is None


@pytest.mark.skipif(
    not REAL_QWEN06B_PATH.is_dir(),
    reason="Local Qwen3-0.6B-4bit-fnords weights not present",
)
def test_jepa_rsi_benchmark_real_qwen06b(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa_qwen06b"
    res = run_jepa_rsi_benchmark(REAL_QWEN06B_PATH, out_dir=out_dir)

    _assert_core_benchmark_invariants(res)
    assert res["used_real_mlx"] is True
    assert res["candidate_source"] == "real_mlx_model"
    assert res["model_generated_candidates"] > 0
    assert res["hidden_state_features_used"] is True
    assert res["hidden_encoder_calls"] > 0

    probe = res["spine_probe"]
    assert probe is not None
    assert probe["all_finite"] is True
    assert probe["delta_norm"] > 0.0
    assert probe["logits_delta_norm"] > 0.0
    assert len(probe["h_mid_shape"]) == 3
    assert (out_dir / "JEPA_BENCHMARK.json").is_file()
    assert (out_dir / "JEPA_REPORT.md").is_file()

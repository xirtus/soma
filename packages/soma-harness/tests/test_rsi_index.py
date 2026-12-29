# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Vals-style Soma RSI Index & Judge-Harness Self-Optimization."""
from __future__ import annotations

import math

import numpy as np
import pytest

from soma.critic import WorldModelCritic
from soma.rsi_index import (
    DEFAULT_ANCHORS,
    PILLAR_NAMES,
    JudgeHarnessOptimizer,
    SomaRsiIndex,
    cohens_kappa,
    reference_anchored_log_score,
)


# ---------------------------------------------------------------------------
# reference_anchored_log_score
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baseline,reference,optimum",
    [
        (0.0, 0.25, 1.0),    # concave log curve (t_ref < 0.5)
        (0.0, 0.50, 1.0),    # linear limit (t_ref == 0.5)
        (0.0, 0.75, 1.0),    # convex log curve (t_ref > 0.5)
        (1.0, 4.0, 32.0),    # compression ratio scale
        (-0.2, 0.6, 0.95),   # signed kappa scale
    ],
)
def test_reference_anchored_log_score_exact_anchors_and_monotonicity(
    baseline: float,
    reference: float,
    optimum: float,
) -> None:
    assert reference_anchored_log_score(baseline, baseline=baseline, reference=reference, optimum=optimum) == 0.0
    assert reference_anchored_log_score(reference, baseline=baseline, reference=reference, optimum=optimum) == 50.0
    assert reference_anchored_log_score(optimum, baseline=baseline, reference=reference, optimum=optimum) == 100.0

    # Clamping beyond anchors
    span = optimum - baseline
    assert reference_anchored_log_score(baseline - 0.5 * span, baseline=baseline, reference=reference, optimum=optimum) == 0.0
    assert reference_anchored_log_score(optimum + 0.5 * span, baseline=baseline, reference=reference, optimum=optimum) == 100.0

    # Strict monotonicity across dense grid
    grid = np.linspace(baseline, optimum, 101)
    scores = [
        reference_anchored_log_score(float(x), baseline=baseline, reference=reference, optimum=optimum)
        for x in grid
    ]
    assert scores[0] == 0.0
    assert scores[-1] == 100.0
    for a, b in zip(scores, scores[1:]):
        assert b > a


def test_reference_anchored_log_score_lower_is_better() -> None:
    # Lower is better: baseline=1.0 (worst) -> 0.0, reference=0.2 -> 50.0, optimum=0.0 (best) -> 100.0
    assert reference_anchored_log_score(1.0, baseline=1.0, reference=0.2, optimum=0.0) == 0.0
    assert reference_anchored_log_score(1.5, baseline=1.0, reference=0.2, optimum=0.0) == 0.0
    assert reference_anchored_log_score(0.2, baseline=1.0, reference=0.2, optimum=0.0) == 50.0
    assert reference_anchored_log_score(0.0, baseline=1.0, reference=0.2, optimum=0.0) == 100.0
    assert reference_anchored_log_score(-0.1, baseline=1.0, reference=0.2, optimum=0.0) == 100.0

    # Strictly decreasing in raw value
    vals = [1.0, 0.8, 0.5, 0.2, 0.1, 0.05, 0.0]
    scores = [reference_anchored_log_score(v, baseline=1.0, reference=0.2, optimum=0.0) for v in vals]
    for a, b in zip(scores, scores[1:]):
        assert b > a


def test_reference_anchored_log_score_near_optimum_reference() -> None:
    # Stress t_ref -> 1 (c -> -1) where directly forming 1 + c underflows.
    for eps in (1e-9, 1e-12):
        reference = 1.0 - eps
        at_ref = reference_anchored_log_score(
            reference, baseline=0.0, reference=reference, optimum=1.0
        )
        below = reference_anchored_log_score(
            1.0 - 2.0 * eps, baseline=0.0, reference=reference, optimum=1.0
        )
        above = reference_anchored_log_score(
            1.0 - 0.5 * eps, baseline=0.0, reference=reference, optimum=1.0
        )
        assert at_ref == 50.0
        assert 0.0 < below < 50.0
        assert 50.0 < above < 100.0
        assert reference_anchored_log_score(1.0, baseline=0.0, reference=reference, optimum=1.0) == 100.0


def test_reference_anchored_log_score_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        reference_anchored_log_score(0.5, baseline=1.0, reference=1.0, optimum=1.0)
    with pytest.raises(ValueError):
        reference_anchored_log_score(0.5, baseline=0.0, reference=0.0, optimum=1.0)
    with pytest.raises(ValueError):
        reference_anchored_log_score(0.5, baseline=0.0, reference=1.2, optimum=1.0)
    with pytest.raises(ValueError):
        reference_anchored_log_score(float("nan"), baseline=0.0, reference=0.5, optimum=1.0)
    with pytest.raises(ValueError):
        reference_anchored_log_score(0.5, baseline=0.0, reference=0.5, optimum=float("inf"))


# ---------------------------------------------------------------------------
# SomaRsiIndex
# ---------------------------------------------------------------------------


def test_soma_rsi_index_four_pillars_and_composite() -> None:
    idx = SomaRsiIndex()

    # At exact reference for all 4 pillars -> 50.0 composite
    ref_measurements = {name: DEFAULT_ANCHORS[name]["reference"] for name in PILLAR_NAMES}
    ref_report = idx.score_all(ref_measurements)
    assert math.isclose(ref_report["composite_index"], 50.0, abs_tol=1e-9)
    assert set(ref_report["pillars"].keys()) == set(PILLAR_NAMES)
    for name in PILLAR_NAMES:
        p = ref_report["pillars"][name]
        assert p["raw"] == DEFAULT_ANCHORS[name]["reference"]
        assert p["index_score"] == 50.0
        assert p["baseline"] == DEFAULT_ANCHORS[name]["baseline"]
        assert p["reference"] == DEFAULT_ANCHORS[name]["reference"]
        assert p["optimum"] == DEFAULT_ANCHORS[name]["optimum"]

    # At baseline -> 0.0, at optimum -> 100.0
    base_report = idx.score_all({name: DEFAULT_ANCHORS[name]["baseline"] for name in PILLAR_NAMES})
    opt_report = idx.score_all({name: DEFAULT_ANCHORS[name]["optimum"] for name in PILLAR_NAMES})
    assert base_report["composite_index"] == 0.0
    assert opt_report["composite_index"] == 100.0

    # Mixed realistic measurements
    mixed = {
        "post_training_craft": 0.82,
        "judge_harness": 0.78,
        "holographic_compression": 10.0,
        "epistemic_autonomy": 0.85,
    }
    report = idx.score_all(mixed)
    expected_scores = [
        reference_anchored_log_score(
            mixed[name],
            baseline=DEFAULT_ANCHORS[name]["baseline"],
            reference=DEFAULT_ANCHORS[name]["reference"],
            optimum=DEFAULT_ANCHORS[name]["optimum"],
        )
        for name in PILLAR_NAMES
    ]
    assert math.isclose(report["composite_index"], sum(expected_scores) / 4.0, abs_tol=1e-9)
    assert 50.0 < report["composite_index"] < 100.0


def test_soma_rsi_index_rejects_empty_measurements_and_zero_total_weight() -> None:
    idx = SomaRsiIndex()
    with pytest.raises(ValueError):
        idx.score_all({})

    zero_weights = {name: 0.0 for name in PILLAR_NAMES}
    idx_zero = SomaRsiIndex(weights=zero_weights)
    with pytest.raises(ValueError):
        idx_zero.score_all(
            {name: DEFAULT_ANCHORS[name]["reference"] for name in PILLAR_NAMES}
        )

    idx_partial_zero = SomaRsiIndex(weights={"post_training_craft": 0.0})
    with pytest.raises(ValueError):
        idx_partial_zero.score_all({"post_training_craft": 0.5})


def test_soma_rsi_index_anchor_override_and_unknown_pillar() -> None:
    idx = SomaRsiIndex()
    custom_anchors = {
        "post_training_craft": {"baseline": 0.0, "reference": 0.5, "optimum": 1.0},
    }
    report = idx.score_all({"post_training_craft": 0.5}, anchors=custom_anchors)
    assert report["composite_index"] == 50.0
    assert report["pillars"]["post_training_craft"]["baseline"] == 0.0

    with pytest.raises(KeyError):
        idx.score_all({"nonexistent_pillar": 0.5})


# ---------------------------------------------------------------------------
# cohens_kappa
# ---------------------------------------------------------------------------


def test_cohens_kappa_exact_values() -> None:
    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohens_kappa([True, True, False, False], [False, False, True, True]) == -1.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohens_kappa([], []) == 0.0
    assert cohens_kappa([True, True, True], [True, True, True]) == 1.0

    # Hand-checked: tp=20, fp=5, fn=10, tn=15 (n=50)
    # po = 35/50 = 0.70
    # pe = (30*25 + 20*25) / 2500 = 1250 / 2500 = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    y_true = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    y_pred = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
    assert math.isclose(cohens_kappa(y_true, y_pred), 0.40, abs_tol=1e-12)

    with pytest.raises(ValueError):
        cohens_kappa([True, False], [True])


# ---------------------------------------------------------------------------
# JudgeHarnessOptimizer
# ---------------------------------------------------------------------------


def _make_dataset(n_per_class: int, offset: int = 0) -> list[dict]:
    """Generate clean passing vs broken failing Rust patch examples."""
    examples: list[dict] = []
    for i in range(n_per_class):
        k = i + offset
        # Passing candidate: well-formed Rust function with tests and safe error handling
        examples.append({
            "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
            "candidate": (
                f"pub fn func_{k}(input: &[u8]) -> Result<usize, &'static str> {{\n"
                f"    if input.is_empty() {{ return Err(\"empty\"); }}\n"
                f"    Ok(input.len() + {k % 7})\n"
                f"}}\n"
                f"#[test]\n"
                f"fn test_func_{k}() {{ assert_eq!(func_{k}(b\"abc\").ok(), Some({3 + (k % 7)})); }}\n"
            ),
            "ground_truth_passed": True,
            "passed": True,
            "failure_mode": "clean",
            "handbook_hits": 2,
        })
        # Failing candidate: unbalanced braces, todo!/unwrap/loop hazards
        examples.append({
            "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
            "candidate": (
                f"pub fn func_{k}(input: &[u8]) -> usize {{\n"
                f"    unsafe {{ loop {{ let _ = input.get(0).unwrap(); todo!() }}\n"
            ),
            "ground_truth_passed": False,
            "passed": False,
            "failure_mode": "compile_error",
            "handbook_hits": 0,
        })
    return examples


def test_judge_harness_optimizer_improves_dev_and_locked_kappa() -> None:
    critic = WorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=7)
    # Realistic class-imbalanced calibration (mostly passing trajectories, few epochs)
    # so the critic learns a valid ranking signal but its default (tau=0.5, lambda=0.25)
    # threshold is miscalibrated and over-accepts failing candidates.
    base_examples = _make_dataset(n_per_class=20, offset=0)
    pos_examples = [ex for ex in base_examples if ex["passed"]]
    neg_examples = [ex for ex in base_examples if not ex["passed"]][:1]
    critic.calibrate(pos_examples + neg_examples, epochs=4, lr=0.02, seed=7)

    dev_examples = _make_dataset(n_per_class=16, offset=100)
    locked_examples = _make_dataset(n_per_class=16, offset=200)

    optimizer = JudgeHarnessOptimizer()
    result = optimizer.optimize(critic, dev_examples, locked_examples)

    expected_keys = {
        "best_threshold",
        "best_surprise_weight",
        "dev_kappa_before",
        "dev_kappa_after",
        "locked_kappa_before",
        "locked_kappa_after",
        "improved_on_locked",
    }
    assert set(result.keys()) == expected_keys
    assert result["dev_kappa_after"] > result["dev_kappa_before"]
    assert result["locked_kappa_after"] > result["locked_kappa_before"]
    assert result["improved_on_locked"] is True
    assert result["locked_kappa_after"] >= 0.8

    # Verify predict_passed agrees with the returned parameters on locked examples
    preds = [
        JudgeHarnessOptimizer.predict_passed(
            critic,
            ex["prompt"],
            ex["candidate"],
            threshold=float(result["best_threshold"]),
            surprise_weight=float(result["best_surprise_weight"]),
            handbook_hits=ex["handbook_hits"],
        )
        for ex in locked_examples
    ]
    truths = [ex["ground_truth_passed"] for ex in locked_examples]
    assert math.isclose(cohens_kappa(truths, preds), float(result["locked_kappa_after"]), abs_tol=1e-12)


def test_judge_harness_optimizer_supports_tuple_examples() -> None:
    critic = WorldModelCritic(feat_dim=64, latent_dim=16, hidden_dim=32, seed=3)
    base_examples = _make_dataset(n_per_class=16, offset=0)
    # Skewed toward failures so default threshold under-accepts passing patches
    pos_examples = [ex for ex in base_examples if ex["passed"]][:1]
    neg_examples = [ex for ex in base_examples if not ex["passed"]]
    critic.calibrate(pos_examples + neg_examples, epochs=4, lr=0.02, seed=3)

    dev_tuples = [
        (ex["prompt"], ex["candidate"], ex["ground_truth_passed"])
        for ex in _make_dataset(n_per_class=10, offset=50)
    ]
    locked_tuples = [
        (ex["prompt"], ex["candidate"], ex["ground_truth_passed"])
        for ex in _make_dataset(n_per_class=10, offset=150)
    ]

    result = JudgeHarnessOptimizer().optimize(critic, dev_tuples, locked_tuples)
    assert result["dev_kappa_after"] > result["dev_kappa_before"]
    assert result["locked_kappa_after"] > result["locked_kappa_before"]
    assert result["improved_on_locked"] is True

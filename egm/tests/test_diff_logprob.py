# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for M2 diff-only contrastive logprob scoring."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jepa"))
import diff_logprob as dl  # noqa: E402


def test_diff_token_mask_exact_positions():
    seqs = [
        ["fn", "f", "(", ")", "{", "return", "a", ";", "}"],
        ["fn", "f", "(", ")", "{", "return", "b", ";", "}"],
        ["fn", "f", "(", ")", "{", "return", "a", ";", "}"],
    ]
    masks = dl.diff_token_mask(seqs)
    assert masks == [
        [False, False, False, False, False, False, True, False, False],
        [False, False, False, False, False, False, True, False, False],
        [False, False, False, False, False, False, True, False, False],
    ]


def test_diff_token_mask_autojunk_disabled_for_repeated_syntax():
    # Long repeated syntax prefix (>200 tokens) must still align without autojunk distortion.
    prefix = [";"] * 220
    seqs = [prefix + ["x"], prefix + ["y"]]
    masks = dl.diff_token_mask(seqs)
    assert sum(masks[0]) == 1 and masks[0][-1] is True
    assert sum(masks[1]) == 1 and masks[1][-1] is True


def test_diff_token_mask_identical_and_single():
    identical = [["a", "b", "c"], ["a", "b", "c"]]
    assert dl.diff_token_mask(identical) == [[False, False, False], [False, False, False]]
    assert dl.diff_token_mask([["a", "b"]]) == [[False, False]]
    assert dl.diff_token_mask([]) == []


def test_empty_sequences_and_edge_cases():
    assert dl.score_candidates_diff_logprob([], []) == {k: [] for k in dl.SCORE_NAMES}

    sc_empty = dl.score_candidates_diff_logprob([[], []], [[], []])
    for k in ("mean_logprob", "sum_logprob", "diff_mean_logprob", "diff_sum_logprob", "diff_vs_base_logprob"):
        assert sc_empty[k] == [0.0, 0.0]
    assert sc_empty["pairwise_diff_borda"] == [0.5, 0.5]

    sc_one = dl.score_candidates_diff_logprob([["x", "y"]], [[-0.2, -0.4]])
    assert math.isclose(sc_one["mean_logprob"][0], -0.3)
    assert math.isclose(sc_one["sum_logprob"][0], -0.6)
    assert math.isclose(sc_one["diff_mean_logprob"][0], -0.3)
    assert sc_one["diff_sum_logprob"] == [0.0]
    assert sc_one["pairwise_diff_borda"] == [0.5]

    sc_ident = dl.score_candidates_diff_logprob(
        [["a", "b"], ["a", "b"]],
        [[-0.1, -0.3], [-0.1, -0.3]],
    )
    assert sc_ident["diff_sum_logprob"] == [0.0, 0.0]
    assert sc_ident["diff_mean_logprob"][0] == sc_ident["diff_mean_logprob"][1]
    assert sc_ident["pairwise_diff_borda"] == [0.5, 0.5]


def test_pure_insertion_has_no_length_penalty_in_borda():
    tokens = [
        ["fn", "f", "{", "ok", "}"],
        ["fn", "f", "{", "if", "x", "ok", "}"],
    ]
    lps = [
        [-0.1, -0.1, -0.1, -0.1, -0.1],
        [-0.1, -0.1, -0.1, -0.05, -0.05, -0.1, -0.1],
    ]
    sc = dl.score_candidates_diff_logprob(tokens, lps)
    # Candidate 0 has no disagreeing tokens relative to candidate 1 (pure insertion).
    assert sc["pairwise_diff_borda"] == [0.5, 0.5]


def test_base_delta_subtraction_on_diff_tokens_only():
    tokens = [
        ["let", "x", "=", "good", ";"],
        ["let", "x", "=", "bad", ";"],
    ]
    # Boilerplate differs wildly in craft vs base, but must be ignored by diff_vs_base_logprob!
    craft = [[-5.0, -5.0, -5.0, -0.2, -5.0], [-0.01, -0.01, -0.01, -0.4, -0.01]]
    base = [[-0.01, -0.01, -0.01, -0.8, -0.01], [-5.0, -5.0, -5.0, -0.2, -5.0]]
    sc = dl.score_candidates_diff_logprob(tokens, craft, base)
    assert math.isclose(sc["diff_vs_base_logprob"][0], 0.6)
    assert math.isclose(sc["diff_vs_base_logprob"][1], -0.2)
    assert sc["diff_vs_base_logprob"][0] > sc["diff_vs_base_logprob"][1]
    assert sc["mean_logprob"][0] < sc["mean_logprob"][1]


def test_validation_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        dl.score_candidates_diff_logprob([["a"]], [[-0.1], [-0.2]])
    with pytest.raises(ValueError):
        dl.score_candidates_diff_logprob([["a", "b"]], [[-0.1]])
    with pytest.raises(ValueError):
        dl.score_candidates_diff_logprob([["a"]], [[-0.1]], base_logprobs_list=[[-0.1, -0.2]])


def test_pairwise_borda_antisymmetry_and_determinism():
    tokens = [
        ["p", "q", "a", "x"],
        ["p", "q", "b", "x"],
        ["p", "q", "a", "y"],
    ]
    lps = [
        [-0.5, -0.5, -0.1, -0.1],
        [-0.1, -0.1, -0.9, -0.9],
        [-0.2, -0.2, -0.1, -0.8],
    ]
    sc = dl.score_candidates_diff_logprob(tokens, lps)
    # Sum of Borda win rates over n candidates is always n / 2.
    assert math.isclose(sum(sc["pairwise_diff_borda"]), len(tokens) / 2.0, abs_tol=1e-12)
    # Exact pairwise diff between cand 0 and cand 2 only looks at index 3 (x vs y).
    assert sc["pairwise_diff_borda"][0] > sc["pairwise_diff_borda"][2] > sc["pairwise_diff_borda"][1]


def test_benchmark_deterministic_boilerplate_win_and_negative_control():
    r1 = dl.run_benchmark(n_tasks=300, k=4, seed=42)
    r2 = dl.run_benchmark(n_tasks=300, k=4, seed=42)
    assert r1["regimes"] == r2["regimes"]
    assert r1["kill_criterion"]["verdict"] == "KEEP"
    bp = r1["regimes"]["boilerplate_trap"]["scorers"]
    assert bp["diff_mean_logprob"]["delta_within_task_auc_vs_mean"] >= 0.05
    assert bp["pairwise_diff_borda"]["delta_within_task_auc_vs_mean"] >= 0.05
    assert bp["diff_mean_logprob"]["task_auc_sign_test_vs_mean"]["p"] < 0.05

    alb = r1["regimes"]["adversarial_length_bias"]["scorers"]
    assert alb["diff_mean_logprob"]["within_task_auc"] > alb["sum_logprob"]["within_task_auc"] + 0.3
    assert alb["pairwise_diff_borda"]["within_task_auc"] > alb["mean_logprob"]["within_task_auc"]

    nc = r1["regimes"]["uniform_noise_control"]["scorers"]
    for name in dl.SCORE_NAMES:
        assert abs(nc[name]["within_task_auc"] - 0.5) < 0.08
    assert r1["kill_criterion"]["negative_control_diff_mean_ok"] is True
    assert r1["kill_criterion"]["negative_control_borda_ok"] is True

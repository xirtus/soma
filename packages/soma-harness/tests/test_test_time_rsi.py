# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for TT-RSI (arXiv:2611.30965) and OpenRSI 4-operator dual-loop."""
from __future__ import annotations

import numpy as np
import pytest

from soma.test_time_rsi import (
    OPEN_RSI_OPERATORS,
    CandidateRecord,
    InContextRefiner,
    InWeightSelfDistiller,
    OpenRsiDualLoop,
    OpenRsiOperator,
    TestTimeRsiLoop,
)


# ---------------------------------------------------------------------------
# 1. InContextRefiner & Trap-Majority vs. Self-Consistency
# ---------------------------------------------------------------------------


def _make_trap_majority_generator(tasks: dict[str, dict[str, str]], seed: int = 7):
    """Build a generator where step-0 falls into a majority trap ~80% of the time,
    but sequential diagnostic auditing corrects it reliably.
    """
    rng = np.random.default_rng(seed)

    def generate_fn(prompt: str, prev_trace: str | None, diagnostic_feedback: str | None):
        spec = tasks[prompt]
        if prev_trace is None:
            # 80% trap answer at t=0 -> majority-vote Self-Consistency gets fooled.
            is_trap = float(rng.random()) < 0.80
            ans = spec["trap"] if is_trap else spec["truth"]
            conf = 0.62 if is_trap else 0.70
            return {
                "trace": f"Initial pass for {prompt}: candidate={ans}\nANSWER: {ans}",
                "answer": ans,
                "confidence": conf,
                "tokens": 18,
            }

        # Sequential step t >= 1 inspects prev_trace and diagnostic_feedback.
        if diagnostic_feedback and ("TRAP" in diagnostic_feedback or "Audit" in diagnostic_feedback):
            truth = spec["truth"]
            return {
                "trace": (
                    f"Audited prior trace ({prev_trace.splitlines()[-1]}) with feedback "
                    f"[{diagnostic_feedback}] -> corrected.\nANSWER: {truth}"
                ),
                "answer": truth,
                "confidence": 0.96,
                "tokens": 22,
            }
        return {
            "trace": prev_trace,
            "answer": spec["trap"],
            "confidence": 0.60,
            "tokens": 12,
        }

    return generate_fn


def test_in_context_refiner_beats_self_consistency_on_trap_majority():
    tasks = {
        f"Verify invariant #{i}": {
            "trap": f"trap_{i}",
            "truth": f"truth_{i}",
        }
        for i in range(10)
    }
    gen = _make_trap_majority_generator(tasks, seed=42)

    def verifier(prompt: str, trace: str) -> tuple[bool, str]:
        spec = tasks[prompt]
        if spec["truth"] in trace:
            return True, "verified"
        return False, "TRAP_DETECTED: initial heuristic violated boundary check"

    refiner = InContextRefiner(max_steps=4, token_budget=120, confidence_threshold=0.92)
    distiller = InWeightSelfDistiller(d_in=4, n_classes=10, rank=2, max_kl=0.2, seed=0)
    tt_loop = TestTimeRsiLoop(
        refiner,
        distiller,
        label_to_id={f"truth_{i}": i for i in range(10)},
        distill_confidence_threshold=0.8,
    )

    rng = np.random.default_rng(123)
    task_stream = [
        {
            "task_id": f"trap-{i}",
            "prompt": f"Verify invariant #{i}",
            "features": rng.normal(size=4),
            "oracle_answer": f"truth_{i}",
        }
        for i in range(10)
    ]

    comp = tt_loop.compare_against_self_consistency(
        task_stream,
        gen,
        sc_samples=7,
        verifier_fn=verifier,
    )

    assert comp.tt_rsi_accuracy == pytest.approx(1.0)
    assert comp.self_consistency_accuracy <= 0.2
    assert comp.accuracy_delta >= 0.8
    assert comp.tt_rsi_wins >= 8
    assert comp.tt_rsi_tokens < comp.self_consistency_tokens

    curve = tt_loop.token_accuracy_curve()
    assert len(curve) == 10
    assert all(acc == pytest.approx(1.0) for _, acc in curve)


def test_in_context_refiner_early_exit_and_token_budget():
    calls = 0

    def always_improving(prompt: str, prev_trace: str | None, diagnostic_feedback: str | None):
        nonlocal calls
        calls += 1
        return {
            "trace": f"step {calls}\nANSWER: ok",
            "answer": "ok",
            "confidence": 0.95 if calls >= 2 else 0.4,
            "tokens": 30,
        }

    refiner = InContextRefiner(max_steps=6, confidence_threshold=0.9)
    res = refiner.refine("check early exit", always_improving)
    assert res.steps_taken == 2
    assert res.converged is True
    assert res.early_exit_reason == "confidence_converged"
    assert res.tokens_used == 60

    # Budget cap halts after step budget is exhausted.
    calls = 0
    budget_refiner = InContextRefiner(max_steps=6, token_budget=25, confidence_threshold=0.99)
    res_budget = budget_refiner.refine("check budget", always_improving)
    assert res_budget.steps_taken == 1
    assert res_budget.tokens_used == 30
    assert res_budget.early_exit_reason == "token_budget_exhausted"


# ---------------------------------------------------------------------------
# 2. InWeightSelfDistiller (SDFT Gradient + Trust-Region Atomic Rollback)
# ---------------------------------------------------------------------------


def test_in_weight_self_distiller_improves_log_prob_within_kl_bound():
    rng = np.random.default_rng(11)
    d_in, n_classes = 6, 4
    distiller = InWeightSelfDistiller(
        d_in=d_in,
        n_classes=n_classes,
        rank=3,
        beta=0.15,
        max_kl=0.25,
        lr=0.1,
        seed=5,
    )

    x = rng.normal(size=(8, d_in))
    y_refined = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)

    receipt = distiller.distill(x, y_refined, steps=8)

    assert receipt.applied is True
    assert receipt.rolled_back is False
    assert receipt.reason == "accepted"
    assert receipt.steps_completed == 8
    assert receipt.kl_after <= distiller.max_kl
    assert receipt.target_log_prob_after > receipt.target_log_prob_before
    assert receipt.loss_after < receipt.loss_before
    assert len(receipt.receipt_hash) == 64


def test_in_weight_self_distiller_atomic_rollback_on_kl_violation():
    rng = np.random.default_rng(19)
    d_in, n_classes = 5, 3
    distiller = InWeightSelfDistiller(
        d_in=d_in,
        n_classes=n_classes,
        rank=2,
        beta=0.1,
        max_kl=0.02,
        lr=0.05,
        seed=9,
    )

    x = rng.normal(size=(4, d_in))
    y_refined = np.array([2, 1, 0, 2], dtype=np.int64)

    # Do one small valid step first so B is non-zero too, ensuring both A and B are non-trivial.
    valid_receipt = distiller.distill(x, y_refined, lr=0.02, steps=1)
    assert valid_receipt.applied is True
    assert valid_receipt.kl_after <= 0.02

    pre_a = distiller.A.copy()
    pre_b = distiller.B.copy()

    # Forced oversized LR triggers KL > max_kl and bit-exact atomic rollback.
    rollback_receipt = distiller.distill(x, y_refined, lr=50.0, steps=1)

    assert rollback_receipt.applied is False
    assert rollback_receipt.rolled_back is True
    assert rollback_receipt.reason == "kl_trust_region_exceeded"
    assert rollback_receipt.kl_attempted > 0.02
    assert rollback_receipt.kl_after <= 0.02
    assert np.array_equal(distiller.A, pre_a)
    assert np.array_equal(distiller.B, pre_b)


def test_in_weight_self_distiller_analytical_gradient_matches_finite_diff():
    rng = np.random.default_rng(77)
    distiller = InWeightSelfDistiller(d_in=4, n_classes=3, rank=2, beta=0.25, max_kl=10.0, lr=1e-4, seed=3)
    # Seed non-zero B so both A and B gradients are non-zero.
    distiller.B = rng.normal(0.0, 0.1, size=distiller.B.shape)

    x = rng.normal(size=(3, 4))
    y = np.array([1, 2, 0], dtype=np.int64)

    loss_0, _, _ = distiller.sdft_loss(x, y)
    eps = 1e-6

    # Check finite-difference gradient on one entry of B and verify update decreases loss.
    b_plus = distiller.B.copy()
    b_plus[0, 1] += eps
    b_minus = distiller.B.copy()
    b_minus[0, 1] -= eps

    snap = distiller.snapshot()
    distiller.B = b_plus
    loss_plus, _, _ = distiller.sdft_loss(x, y)
    distiller.B = b_minus
    loss_minus, _, _ = distiller.sdft_loss(x, y)
    distiller.restore(snap)

    fd_grad_b01 = (loss_plus - loss_minus) / (2.0 * eps)

    # Compare against actual step delta on B[0, 1]: -lr * grad_b[0, 1].
    receipt = distiller.distill(x, y, lr=1e-4, steps=1)
    assert receipt.applied is True
    implied_grad_b01 = (snap[1][0, 1] - distiller.B[0, 1]) / 1e-4
    assert implied_grad_b01 == pytest.approx(fd_grad_b01, rel=1e-4, abs=1e-6)
    assert receipt.loss_after <= loss_0


# ---------------------------------------------------------------------------
# 3. Alternating TT-RSI Loop (In-Context -> In-Weight Label-Free Transfer)
# ---------------------------------------------------------------------------


def test_test_time_rsi_loop_transfers_refinements_into_weights_label_free():
    # Two linearly separable prototypes in R^4 for classes 0 ("alpha") and 1 ("beta").
    x_alpha = np.array([2.0, 0.0, 0.0, 0.0])
    x_beta = np.array([0.0, 2.0, 0.0, 0.0])
    # Adversarial initial base head predicts the opposite class before distillation.
    w_bad = np.array([[-1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)

    distiller = InWeightSelfDistiller(
        d_in=4,
        n_classes=2,
        rank=2,
        beta=0.05,
        max_kl=5.0,
        lr=0.4,
        W_base=w_bad,
        seed=1,
    )
    assert int(distiller.predict(x_alpha)[0]) == 1
    assert int(distiller.predict(x_beta)[0]) == 0

    def gen_fn(prompt: str, prev_trace: str | None, feedback: str | None):
        if prev_trace is None:
            return {"trace": "draft\nANSWER: wrong", "answer": "wrong", "confidence": 0.4, "tokens": 10}
        ans = "alpha" if "A-task" in prompt else "beta"
        return {"trace": f"audited\nANSWER: {ans}", "answer": ans, "confidence": 0.95, "tokens": 12}

    refiner = InContextRefiner(max_steps=3, confidence_threshold=0.9)
    loop = TestTimeRsiLoop(
        refiner,
        distiller,
        label_to_id={"alpha": 0, "beta": 1},
        distill_confidence_threshold=0.8,
        distill_steps=3,
    )

    stream = [
        {"task_id": f"a-{i}", "prompt": f"A-task #{i}", "features": x_alpha, "oracle_answer": "alpha"}
        for i in range(4)
    ] + [
        {"task_id": f"b-{i}", "prompt": f"B-task #{i}", "features": x_beta, "oracle_answer": "beta"}
        for i in range(4)
    ]
    records = loop.run_stream(stream, gen_fn)

    assert all(r.distilled for r in records)
    assert int(distiller.predict(x_alpha)[0]) == 0
    assert int(distiller.predict(x_beta)[0]) == 1


# ---------------------------------------------------------------------------
# 4. OpenRsiDualLoop (4 Operators + Outer-Loop Weight Shifting & Receipts)
# ---------------------------------------------------------------------------


def _build_synthetic_openrsi_problem():
    """Synthetic harness optimization world where `debug` and `crossover`
    deliver large score jumps while `draft` and `improve` have low yield.
    """

    def verify_fn(code: str) -> tuple[bool, float, str]:
        score = 0.1
        missing: list[str] = []
        if "fix_guard" in code:
            score += 0.35
        else:
            missing.append("fix_guard")
        if "feat_alpha" in code:
            score += 0.25
        else:
            missing.append("feat_alpha")
        if "feat_beta" in code:
            score += 0.30
        else:
            missing.append("feat_beta")

        passed = score >= 0.70
        diag = "ok" if not missing else f"missing:{','.join(missing)}"
        return passed, round(score, 4), diag

    def operator_fn(op: OpenRsiOperator, parents: list[CandidateRecord], diagnostics: str) -> str:
        if op == "draft":
            # Low-yield fresh draft lacking features.
            return "def run(): return 'base'"
        if op == "improve":
            # Tiny cosmetic edit on parent (zero score gain).
            base = parents[0].code if parents else "def run(): return 'base'"
            return base + " # tuned"
        if op == "debug":
            # Repairs failing guard and injects feat_alpha when missing.
            base = parents[0].code if parents else "def run(): return 'base'"
            if "fix_guard" in diagnostics or "fix_guard" not in base:
                base = base + " | fix_guard"
            if "feat_alpha" in diagnostics or "feat_alpha" not in base:
                base = base + " | feat_alpha"
            return base
        # crossover: merges tokens from two parents, synthesizing feat_beta synergy.
        p1 = parents[0].code if parents else ""
        p2 = parents[1].code if len(parents) > 1 else ""
        tokens = set()
        for part in (p1 + " | " + p2).split("|"):
            tok = part.strip()
            if tok:
                tokens.add(tok)
        tokens.add("feat_beta")
        return " | ".join(sorted(tokens))

    return verify_fn, operator_fn


@pytest.mark.parametrize("strategy", ["multiplicative_weights", "ucb"])
def test_open_rsi_dual_loop_shifts_weights_toward_high_yield_operators(strategy: str):
    verify_fn, operator_fn = _build_synthetic_openrsi_problem()

    initial = [
        "def run(): return 'seed_a' | feat_alpha",
        "def run(): return 'seed_b' | feat_beta",
    ]
    loop = OpenRsiDualLoop(
        verify_fn=verify_fn,
        operator_fn=operator_fn,
        initial_candidates=initial,
        strategy=strategy,  # type: ignore[arg-type]
        eta=2.0,
        ucb_c=0.4,
        min_weight=0.03,
        seed=17,
    )

    initial_best = loop.state.best_score
    state = loop.run(generations=10, steps_per_generation=6)

    assert state.generation == 10
    assert len(state.receipts) == 10
    assert state.best_score > initial_best
    assert state.best_score == pytest.approx(1.0)

    # Outer loop shifts weights toward high-yield operators (debug / crossover).
    high_yield_mass = state.weights["debug"] + state.weights["crossover"]
    low_yield_mass = state.weights["draft"] + state.weights["improve"]
    assert high_yield_mass > 0.50
    assert high_yield_mass > low_yield_mass

    # Verify boundedness, normalization, and auditable receipts.
    for op in OPEN_RSI_OPERATORS:
        assert state.weights[op] >= 0.03 - 1e-9
    assert sum(state.weights.values()) == pytest.approx(1.0)

    for gen_idx, receipt in enumerate(state.receipts):
        assert receipt.generation == gen_idx
        assert len(receipt.receipt_hash) == 64
        assert receipt.best_score_after >= receipt.best_score_before

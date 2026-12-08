"""Tests for pure-MLX SLEEP context-to-weight distillation and frozen teacher anchor."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_recover.context_sleep_distill import (
    AnchorDriftError,
    ContextToWeightSleepDistiller,
    FrozenTeacherAnchor,
    LowRankCraftExpansion,
)
from mlx_recover.scratch_arch import PRESETS, SomaScratchModel


def _tiny_model(seed: int = 42) -> SomaScratchModel:
    mx.random.seed(seed)
    model = SomaScratchModel(PRESETS["soma-tiny-test"])
    mx.eval(model.parameters())
    return model


def test_frozen_teacher_anchor_immutable_and_fail_closed_on_mutation() -> None:
    model = _tiny_model(seed=11)
    anchor = FrozenTeacherAnchor(model)

    fp_init = anchor.fingerprint()
    assert len(fp_init) == 64
    anchor.assert_immutable()
    assert anchor.fingerprint() == fp_init

    ctx = mx.array([[1, 2, 3, 4]])
    qry = mx.array([[10, 11, 12]])
    logits = anchor.context_logits(ctx, qry)
    mx.eval(logits)
    assert logits.shape == (1, 3, PRESETS["soma-tiny-test"].vocab_size)

    # Mutate a single scalar weight on the teacher model -> must fail closed.
    w = model.layers[0].attn.q_proj.weight
    delta = mx.zeros_like(w)
    delta[0, 0] = 1e-4
    model.layers[0].attn.q_proj.weight = w + delta
    mx.eval(model.parameters())

    assert anchor.fingerprint() != fp_init
    with pytest.raises(AnchorDriftError):
        anchor.assert_immutable()
    with pytest.raises(AnchorDriftError):
        anchor.context_logits(ctx, qry)


def test_frozen_teacher_context_logits_match_sliced_full_and_stop_gradient() -> None:
    model = _tiny_model(seed=3)
    anchor = FrozenTeacherAnchor(model)
    ctx = mx.array([[5, 6, 7, 8, 9]])
    qry = mx.array([[20, 21, 22]])

    full_logits = model(mx.concatenate([ctx, qry], axis=1))[:, ctx.shape[1] :, :]
    replay_logits = anchor.context_logits(ctx, qry)
    mx.eval(full_logits, replay_logits)
    assert mx.allclose(full_logits, replay_logits, atol=1e-6, rtol=1e-6).item()

    # FrozenTeacherAnchor freezes all teacher parameters.
    from mlx.utils import tree_flatten

    assert tree_flatten(model.trainable_parameters()) == []

    # Even if parameters are temporarily unfrozen for tracing, stop_gradient blocks all gradients.
    model.unfreeze(recurse=True)
    _, grads = nn.value_and_grad(
        model, lambda m: mx.sum(anchor.context_logits(ctx, qry))
    )(model)
    flat_grads = tree_flatten(grads)
    assert len(flat_grads) > 0
    assert all(float(mx.max(mx.abs(g))) == 0.0 for _, g in flat_grads)


def test_low_rank_craft_expansion_zero_init_and_round_trip() -> None:
    mx.random.seed(7)
    craft = LowRankCraftExpansion(hidden_size=64, vocab_size=256, rank=8, scale=0.5)
    h = mx.random.normal((2, 5, 64))
    delta = craft(h)
    mx.eval(delta)
    assert delta.shape == (2, 5, 256)
    assert float(mx.max(mx.abs(delta))) == 0.0

    exported = craft.to_craft_weights()
    craft2 = LowRankCraftExpansion(hidden_size=64, vocab_size=256, rank=8, scale=0.5)
    craft2.load_craft_weights(exported)
    assert mx.allclose(craft.A, craft2.A).item()
    assert mx.allclose(craft.B, craft2.B).item()

    with pytest.raises(ValueError):
        craft2.load_craft_weights({"A": mx.zeros((32, 8)), "B": exported["B"]})


@pytest.mark.parametrize("kl_mode", ["reverse", "forward"])
def test_context_to_weight_sleep_distillation_reduces_kl_with_bounded_anchor(
    kl_mode: str,
) -> None:
    model = _tiny_model(seed=42)
    teacher = FrozenTeacherAnchor(model)
    spine_hash_before = teacher.fingerprint()

    distiller = ContextToWeightSleepDistiller(
        base_model=model,
        teacher=teacher,
        rank=16,
        craft_scale=1.0,
        anchor_beta=0.5,
        kl_mode=kl_mode,
    )

    context_tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    query_tokens = mx.array([[10, 11, 12, 13]])
    anchor_tokens = mx.array([[20, 21, 22, 23]])

    # Before consolidation, zero-context student matches frozen base spine identically.
    base_q_before = model(query_tokens)
    stud_q_before = distiller.student_logits(query_tokens)
    mx.eval(base_q_before, stud_q_before)
    assert mx.allclose(base_q_before, stud_q_before, atol=1e-6).item()

    result = distiller.consolidate_context(
        context_tokens,
        query_tokens,
        anchor_tokens=anchor_tokens,
        steps=10,
        lr=5e-2,
    )

    assert result["steps"] == 10
    assert result["teacher_hash_before"] == spine_hash_before
    assert result["teacher_hash_after"] == spine_hash_before
    assert result["teacher_hash_before"] == result["teacher_hash_after"]
    assert result["kl_after"] < result["kl_before"]
    assert result["kl_after"] < 0.75 * result["kl_before"]
    assert 0.0 <= result["anchor_kl"] < 0.05

    # Spine weights remained completely frozen; teacher check still passes.
    teacher.assert_immutable()

    # Post-consolidation student_logits (zero-context) reflects learned delta.
    stud_q_after = distiller.student_logits(query_tokens)
    mx.eval(stud_q_after)
    assert float(mx.max(mx.abs(stud_q_after - base_q_before))) > 1e-3


def test_consolidate_context_without_anchor_tokens() -> None:
    model = _tiny_model(seed=9)
    distiller = ContextToWeightSleepDistiller(base_model=model, rank=8, anchor_beta=0.5)

    context_tokens = mx.array([2, 4, 6, 8, 10])
    query_tokens = mx.array([15, 16, 17])
    result = distiller.consolidate_context(
        context_tokens,
        query_tokens,
        anchor_tokens=None,
        steps=10,
        lr=5e-2,
    )

    assert result["steps"] == 10
    assert result["anchor_kl"] == 0.0
    assert result["teacher_hash_before"] == result["teacher_hash_after"]
    assert result["kl_after"] < result["kl_before"]

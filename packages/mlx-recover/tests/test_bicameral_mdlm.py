"""Tests for Megawave XIX-2: BidirectionalDeltaNetWrapper & 70/30 MDLM distillation."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from mlx_recover.bicameral_mdlm import (
    MASK_ATOM_ID,
    BicameralMdlmTrainer,
    BidirectionalDeltaNetWrapper,
    apply_mdlm_mask,
    bicameral_70_30_loss,
)
from mlx_recover.soma_spine_config import (
    GatedDeltaNet2Block,
    SomaLt2EgmModel,
    count_parameters,
)


def test_mask_atom_id_and_tiny_vocab() -> None:
    model = SomaLt2EgmModel("soma-lt2-tiny")
    assert MASK_ATOM_ID == 255
    assert 0 <= MASK_ATOM_ID < model.config.vocab_size


def test_bidirectional_deltanet_wrapper_zero_params_and_backward_flow() -> None:
    mx.random.seed(11)
    block = GatedDeltaNet2Block(d_model=64, n_heads=4)
    wrapper = BidirectionalDeltaNetWrapper(block)
    mx.eval(block.parameters(), wrapper.parameters())

    # Zero extra parameters.
    assert count_parameters(wrapper) == count_parameters(block)

    x = mx.random.normal((2, 12, 64))
    y_block = block(x)
    y_wrap_default = wrapper(x)
    y_wrap_causal = wrapper(x, bidirectional=False)
    mx.eval(y_block, y_wrap_default, y_wrap_causal)

    # Bit-identical to block(x) when bidirectional=False.
    assert mx.array_equal(y_wrap_default, y_block).item()
    assert mx.array_equal(y_wrap_causal, y_block).item()

    # Perturb the final token.
    delta = mx.zeros_like(x)
    delta = delta.at[:, -1, :].add(5.0)
    x_perturbed = x + delta

    # Causal mode: token 0 cannot see the final token.
    causal_orig = wrapper(x, bidirectional=False)
    causal_pert = wrapper(x_perturbed, bidirectional=False)
    mx.eval(causal_orig, causal_pert)
    assert mx.array_equal(causal_orig[:, 0, :], causal_pert[:, 0, :]).item()

    # Bidirectional mode: final token propagates backward to token 0 in O(N).
    bi_orig = wrapper(x, bidirectional=True)
    bi_pert = wrapper(x_perturbed, bidirectional=True)
    mx.eval(bi_orig, bi_pert)
    diff_token0 = float(mx.max(mx.abs(bi_orig[:, 0, :] - bi_pert[:, 0, :])).item())
    assert diff_token0 > 1e-4, f"Expected backward propagation to token 0, got diff={diff_token0}"

    # Verify line-40 -> line-1 propagation with a retentive erase gate across 40 tokens.
    block.b_proj.bias = mx.full((64,), -3.0)
    mx.eval(block.parameters())
    x40 = mx.random.normal((2, 40, 64))
    x40_pert = x40.at[:, -1, :].add(5.0)
    bi40_orig = wrapper(x40, bidirectional=True)
    bi40_pert = wrapper(x40_pert, bidirectional=True)
    mx.eval(bi40_orig, bi40_pert)
    diff40_token0 = float(mx.max(mx.abs(bi40_orig[:, 0, :] - bi40_pert[:, 0, :])).item())
    assert diff40_token0 > 1e-3, f"Expected line-40 -> line-1 propagation, got diff={diff40_token0}"

    # Verify differentiability in bidirectional mode.
    def loss_fn(m: BidirectionalDeltaNetWrapper) -> mx.array:
        return mx.mean(m(x, bidirectional=True) ** 2)

    loss, grads = nn.value_and_grad(wrapper, loss_fn)(wrapper)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0


def test_apply_mdlm_mask_never_masks_boundary_lock() -> None:
    mx.random.seed(19)
    tokens = mx.arange(64, dtype=mx.int32).reshape(2, 32)
    boundary_lock = mx.zeros((2, 32), dtype=mx.bool_)
    # Lock prefix, middle, and suffix boundary tokens.
    boundary_lock = boundary_lock.at[:, :4].add(True)
    boundary_lock = boundary_lock.at[:, 15:18].add(True)
    boundary_lock = boundary_lock.at[:, -3:].add(True)

    for ratio in (0.0, 0.35, 0.75, 1.0):
        corrupted, mask_bool = apply_mdlm_mask(
            tokens,
            mask_ratio=ratio,
            mask_token_id=MASK_ATOM_ID,
            boundary_lock=boundary_lock,
        )
        mx.eval(corrupted, mask_bool)

        assert mask_bool.dtype == mx.bool_
        assert corrupted.shape == tokens.shape
        assert mask_bool.shape == tokens.shape

        # Locked positions must never be masked or modified.
        locked_masked = mx.any(mx.logical_and(mask_bool, boundary_lock)).item()
        assert not locked_masked
        locked_preserved = mx.array_equal(
            mx.where(boundary_lock, corrupted, 0),
            mx.where(boundary_lock, tokens, 0),
        ).item()
        assert locked_preserved

        # Masked positions must equal MASK_ATOM_ID; unmasked must match original.
        if mx.any(mask_bool).item():
            masked_vals = mx.where(mask_bool, corrupted, MASK_ATOM_ID)
            assert mx.array_equal(
                masked_vals, mx.full(tokens.shape, MASK_ATOM_ID, dtype=tokens.dtype)
            ).item()
        unmasked_preserved = mx.array_equal(
            mx.where(mask_bool, tokens, corrupted), tokens
        ).item()
        assert unmasked_preserved

        if ratio == 0.0:
            assert not mx.any(mask_bool).item()
        elif ratio == 1.0:
            assert mx.array_equal(mask_bool, mx.logical_not(boundary_lock)).item()

    # All-locked sequence masks zero tokens even when mask_ratio=1.0.
    all_locked = mx.ones((2, 16), dtype=mx.bool_)
    c_all, m_all = apply_mdlm_mask(
        tokens[:, :16], mask_ratio=1.0, mask_token_id=MASK_ATOM_ID, boundary_lock=all_locked
    )
    mx.eval(c_all, m_all)
    assert not mx.any(m_all).item()
    assert mx.array_equal(c_all, tokens[:, :16]).item()


def test_bicameral_70_30_loss_weighting() -> None:
    mx.random.seed(7)
    model = SomaLt2EgmModel("soma-lt2-tiny")
    mx.eval(model.parameters())
    tokens = mx.random.randint(1, 200, shape=(2, 16), dtype=mx.int32)

    total_loss, aux = bicameral_70_30_loss(
        model,
        tokens,
        mask_token_id=MASK_ATOM_ID,
        mask_ratio=0.35,
        causal_weight=0.70,
        mdlm_weight=0.30,
        num_loops=2,
    )
    mx.eval(total_loss, aux["l_causal"], aux["l_mdlm"])

    expected = 0.70 * float(aux["l_causal"].item()) + 0.30 * float(aux["l_mdlm"].item())
    assert abs(float(total_loss.item()) - expected) < 1e-5
    assert float(aux["l_causal"].item()) > 0.0
    assert float(aux["l_mdlm"].item()) > 0.0


def test_bicameral_mdlm_trainer_decreases_losses_over_6_steps() -> None:
    mx.random.seed(42)
    model = SomaLt2EgmModel("soma-lt2-tiny")
    mx.eval(model.parameters())

    pattern = mx.array(
        [10, 22, 34, 46, 58, 70, 82, 94, 106, 118, 130, 142, 154, 166, 178, 190],
        dtype=mx.int32,
    )
    tokens = mx.broadcast_to(pattern[None, :], (2, 16))

    trainer = BicameralMdlmTrainer(
        model=model,
        total_steps=6,
        peak_lr=5e-3,
        min_lr=1e-3,
        warmup_steps=0,
        decay_steps=2,
        mask_token_id=MASK_ATOM_ID,
        mask_ratio=0.35,
        causal_weight=0.70,
        mdlm_weight=0.30,
        num_loops=2,
        weight_decay=0.0,
    )

    history = trainer.train([tokens], num_steps=6)
    assert len(history) == 6
    assert [row["step"] for row in history] == list(range(6))

    for row in history:
        assert {"step", "total_loss", "l_causal", "l_mdlm"} <= set(row.keys())

    assert history[-1]["total_loss"] < history[0]["total_loss"], history
    assert history[-1]["l_causal"] < history[0]["l_causal"], history
    assert history[-1]["l_mdlm"] < history[0]["l_mdlm"], history

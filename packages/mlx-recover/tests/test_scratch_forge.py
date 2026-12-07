"""Tests for pure-MLX Muon+AdamW hybrid optimizer, WSD scheduler, and .soma scratch architecture."""

from __future__ import annotations

import math

import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402

from mlx_recover.mlx_muon import (  # noqa: E402
    MuonAdamWHybrid,
    WsdScheduler,
    is_muon_param,
    newton_schulz_5,
)
from mlx_recover.scratch_arch import (  # noqa: E402
    PRESETS,
    SomaScratchConfig,
    SomaScratchModel,
    estimate_config_params,
    estimate_memory_mb,
    param_count,
)


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (32, 32)])
def test_newton_schulz_5_orthogonalizes_wide_and_tall(shape):
    mx.random.seed(7)
    rows, cols = shape
    G = mx.random.normal(shape)
    U = newton_schulz_5(G, steps=5)
    mx.eval(U)

    assert U.shape == shape
    scale = math.sqrt(max(1.0, rows / cols))
    U_unit = U / scale

    if rows <= cols:
        gram = U_unit @ U_unit.T
        eye = mx.eye(rows)
    else:
        gram = U_unit.T @ U_unit
        eye = mx.eye(cols)

    rmse = mx.sqrt(mx.mean((gram - eye) ** 2)).item()
    assert rmse < 0.12

    # Singular values should cluster tightly around sqrt(max(1, rows / cols)).
    _, svals, _ = mx.linalg.svd(U, stream=mx.cpu)
    mx.eval(svals)
    s_min = mx.min(svals).item()
    s_max = mx.max(svals).item()
    s_mean = mx.mean(svals).item()
    assert s_min > 0.60 * scale
    assert s_max < 1.25 * scale
    assert abs(s_mean - scale) < 0.25 * scale


def test_newton_schulz_5_rejects_non_2d():
    with pytest.raises(ValueError):
        newton_schulz_5(mx.ones((8,)))


def test_wsd_scheduler_warmup_stable_decay():
    cos_sched = WsdScheduler(
        peak_lr=1e-2,
        total_steps=20,
        warmup_steps=4,
        decay_steps=6,
        min_lr=1e-4,
        decay_type="cosine",
    )

    # Warmup: linear ramp from 0 up to peak_lr.
    assert cos_sched.lr_at(0) == pytest.approx(0.0)
    assert cos_sched.lr_at(2) == pytest.approx(5e-3)
    assert cos_sched.phase_at(1) == "warmup"

    # Stable plateau: flat at peak_lr across [4, 14).
    for s in range(4, 14):
        assert cos_sched.lr_at(s) == pytest.approx(1e-2)
        assert cos_sched.phase_at(s) == "stable"

    # Cosine decay: strictly decreasing across [14, 20].
    decay_lrs = [cos_sched.lr_at(s) for s in range(14, 21)]
    assert cos_sched.phase_at(15) == "decay"
    assert decay_lrs[0] == pytest.approx(1e-2)
    assert decay_lrs[-1] == pytest.approx(1e-4)
    assert all(a > b for a, b in zip(decay_lrs, decay_lrs[1:]))

    # Linear decay variant.
    lin_sched = WsdScheduler(
        peak_lr=1e-2,
        total_steps=10,
        warmup_steps=2,
        decay_steps=4,
        min_lr=2e-3,
        decay_type="linear",
    )
    assert lin_sched.lr_at(6) == pytest.approx(1e-2)
    assert lin_sched.lr_at(8) == pytest.approx(6e-3)
    assert lin_sched.lr_at(10) == pytest.approx(2e-3)


@pytest.mark.parametrize("is_moe", [False, True])
def test_muon_adamw_partition_and_memory_savings(is_moe):
    cfg = (
        PRESETS["soma-tiny-test"]
        if is_moe
        else SomaScratchConfig.from_preset("soma-tiny-test", num_experts=0, num_shared_experts=0)
    )
    model = SomaScratchModel(cfg)
    opt = MuonAdamWHybrid(lr=1e-3)

    muon_params, adamw_params = opt.partition_params(model)
    muon_names = {name for name, _ in muon_params}
    adamw_names = {name for name, _ in adamw_params}

    # Embeddings, lm_head, 1D norms, and MoE routers must go to AdamW.
    assert "tok_embeddings.weight" in adamw_names
    assert "lm_head.weight" in adamw_names
    assert "norm.weight" in adamw_names
    assert "layers.0.attn_norm.weight" in adamw_names
    assert "layers.0.attn.q_norm.weight" in adamw_names
    if is_moe:
        assert "layers.0.mlp.router.weight" in adamw_names
        assert "layers.0.mlp.experts.0.gate_proj.weight" in muon_names
        assert "layers.0.mlp.shared_experts.0.up_proj.weight" in muon_names
    else:
        assert "layers.0.mlp.gate_proj.weight" in muon_names

    # Attention 2D projections must go to Muon.
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert f"layers.0.attn.{proj}.weight" in muon_names

    # Sanity check helper directly on SwiGLU gate_proj vs router.
    assert is_muon_param("layers.0.mlp.gate_proj.weight", mx.zeros((16, 16)))
    assert not is_muon_param("layers.0.mlp.router.weight", mx.zeros((4, 16)))

    stats = opt.memory_stats(model)
    assert stats["total_params"] == param_count(model)
    assert stats["muon_params"] + stats["adamw_params"] == stats["total_params"]
    assert stats["savings_pct"] > 25.0
    assert stats["hybrid_state_bytes"] < stats["pure_adamw_state_bytes"]


def test_presets_and_memory_estimates():
    expected = {"soma-tiny-test", "soma-nano-64M", "soma-moe-200M-A48M", "soma-1.7B"}
    assert expected.issubset(PRESETS.keys())

    # Analytical param count matches instantiated tiny-test model exactly (dense and MoE).
    for cfg in (
        PRESETS["soma-tiny-test"],
        SomaScratchConfig.from_preset("soma-tiny-test", num_experts=0, num_shared_experts=0),
    ):
        model = SomaScratchModel(cfg)
        total_est, active_est = estimate_config_params(cfg)
        assert total_est == param_count(model)
        if not cfg.is_moe:
            assert active_est == total_est
        else:
            assert active_est < total_est

    # Preset parameter scales match their design tiers.
    nano_total, _ = estimate_config_params(PRESETS["soma-nano-64M"])
    moe_total, moe_active = estimate_config_params(PRESETS["soma-moe-200M-A48M"])
    big_total, _ = estimate_config_params(PRESETS["soma-1.7B"])

    assert 55_000_000 < nano_total < 75_000_000
    assert 180_000_000 < moe_total < 220_000_000
    assert 40_000_000 < moe_active < 80_000_000
    assert 1_500_000_000 < big_total < 1_900_000_000

    assert (
        estimate_memory_mb(PRESETS["soma-tiny-test"])
        < estimate_memory_mb(PRESETS["soma-nano-64M"])
        < estimate_memory_mb(PRESETS["soma-moe-200M-A48M"])
        < estimate_memory_mb(PRESETS["soma-1.7B"])
    )


@pytest.mark.parametrize("is_moe", [False, True])
def test_scratch_model_forward_with_h_mid_and_8_step_training(is_moe):
    mx.random.seed(123)
    cfg = (
        PRESETS["soma-tiny-test"]
        if is_moe
        else SomaScratchConfig.from_preset("soma-tiny-test", num_experts=0, num_shared_experts=0)
    )
    model = SomaScratchModel(cfg)

    batch, seq_len = 4, 16
    # Deterministic synthetic repeating pattern so next-token CE strictly drops.
    base_pattern = mx.array([1, 7, 13, 29, 41, 53, 71, 89, 101, 113, 127, 139, 149, 163, 179, 193, 211])
    tokens = mx.broadcast_to(base_pattern[:-1][None, :], (batch, seq_len))
    targets = mx.broadcast_to(base_pattern[1:][None, :], (batch, seq_len))

    logits, h_mid = model.forward_with_h_mid(tokens)
    mx.eval(logits, h_mid)
    assert logits.shape == (batch, seq_len, cfg.vocab_size)
    assert h_mid.shape == (batch, seq_len, cfg.hidden_size)

    # Confirm h_mid reflects mid-layer representation rather than raw embeddings.
    raw_emb = model.tok_embeddings(tokens)
    mx.eval(raw_emb)
    assert not mx.allclose(h_mid, raw_emb).item()

    sched = WsdScheduler(
        peak_lr=1.5e-2,
        total_steps=8,
        warmup_steps=1,
        decay_steps=2,
        min_lr=3e-3,
        decay_type="cosine",
    )
    opt = MuonAdamWHybrid(scheduler=sched, muon_lr_scale=1.0, weight_decay=0.0)

    def loss_fn(m: SomaScratchModel, x: mx.array, y: mx.array) -> mx.array:
        pred_logits = m(x)
        return nn.losses.cross_entropy(pred_logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    losses: list[float] = []

    for step_idx in range(8):
        loss, grads = loss_and_grad(model, tokens, targets)
        opt.step(model, grads, step_idx)
        mx.eval(loss, model.parameters(), opt.state)
        losses.append(loss.item())

    # After warmup step 0 (lr=0), every active optimization step must strictly decrease loss.
    assert losses[-1] < losses[0]
    for prev_loss, next_loss in zip(losses[1:], losses[2:]):
        assert next_loss < prev_loss

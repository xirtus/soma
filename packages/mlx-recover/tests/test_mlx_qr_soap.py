"""Tests for One-Sided QR-SOAP + COSMOS hybrid optimizer."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from safetensors.numpy import load_file

from mlx_recover.mlx_muon import WsdScheduler, is_muon_param
from mlx_recover.mlx_qr_soap import (
    FactoredSecondMoment,
    OneSidedQrSoapCosmos,
    _modified_gram_schmidt_qr,
    sign_stabilized_qr_step,
)
from mlx_recover.scratch_arch import PRESETS, SomaScratchConfig, SomaScratchModel


def _col_cosines(a: mx.array, b: mx.array) -> mx.array:
    num = mx.sum(a * b, axis=0)
    denom = mx.sqrt(mx.sum(a * a, axis=0)) * mx.sqrt(mx.sum(b * b, axis=0)) + 1e-12
    return num / denom


def test_sign_stabilized_qr_tracks_anisotropic_psd_without_sign_flips():
    mx.random.seed(7)
    n, r = 24, 4
    u, _ = mx.linalg.qr(mx.random.normal((n, n)), stream=mx.cpu)
    true_eigs = mx.array([120.0, 45.0, 15.0, 4.0] + [0.05] * (n - 4), dtype=mx.float32)
    cov = (u * true_eigs[None, :]) @ u.T

    q, _ = mx.linalg.qr(mx.random.normal((n, r)), stream=mx.cpu)
    mx.eval(cov, q)

    for step in range(35):
        q_next, eigvals = sign_stabilized_qr_step(cov, q)
        mx.eval(q_next, eigvals)
        cos = _col_cosines(q, q_next)
        if step >= 20:
            assert mx.min(cos).item() > 0.99
        q = q_next

    # Recovered subspace spans top-r eigenvectors and eigenvalues match top-r spectrum.
    ortho_err = mx.max(mx.abs(mx.matmul(q.T, q, stream=mx.cpu) - mx.eye(r))).item()
    assert ortho_err < 1e-5
    subspace_overlap = mx.sum((q.T @ u[:, :r]) ** 2).item()
    assert subspace_overlap > 3.99
    assert np.allclose(np.array(eigvals), np.array(true_eigs[:r]), rtol=2e-2)


def test_sign_stabilized_qr_handles_zero_diag_and_mgs_fallback():
    cov = mx.zeros((6, 3), dtype=mx.float32)
    q_mgs, r_mgs = _modified_gram_schmidt_qr(cov)
    mx.eval(q_mgs, r_mgs)
    assert q_mgs.shape == (6, 3)
    assert r_mgs.shape == (3, 3)

    cov_zero = mx.zeros((6, 6), dtype=mx.float32)
    q_init = mx.eye(6, m=3, dtype=mx.float32)
    q_out, eig_out = sign_stabilized_qr_step(cov_zero, q_init)
    mx.eval(q_out, eig_out)
    assert mx.all(mx.isfinite(q_out)).item()
    assert mx.allclose(eig_out, mx.zeros((3,))).item()

    # Explicitly verify negative R diagonal cancels QR sign flips (Q = -I stays -I).
    diag_cov = mx.diag(mx.array([10.0, 5.0, 2.0, 1.0, 0.5, 0.2], dtype=mx.float32))
    q_neg = -mx.eye(6, m=3, dtype=mx.float32)
    q_stab, eig_stab = sign_stabilized_qr_step(diag_cov, q_neg)
    mx.eval(q_stab, eig_stab)
    assert mx.min(_col_cosines(q_neg, q_stab)).item() > 0.999
    assert np.allclose(np.array(eig_stab), np.array([10.0, 5.0, 2.0]), atol=1e-4)


def test_factored_second_moment_reconstruction_and_memory():
    m, r = 64, 16
    fsm = FactoredSecondMoment.zeros(m, r, beta2=0.9, eps=1e-8)
    assert fsm.nbytes == 4 * (m + r)
    assert fsm.nbytes < 0.2 * (4 * m * r)

    g_const = mx.full((m, r), 3.0, dtype=mx.float32)
    v_hat = fsm.update(g_const, step_idx=0)
    mx.eval(v_hat)
    assert v_hat.shape == (m, r)
    assert mx.allclose(v_hat, mx.full((m, r), 9.0), atol=1e-4).item()

    g_zero = mx.zeros((m, r), dtype=mx.float32)
    fsm_zero = FactoredSecondMoment.zeros(m, r)
    v_zero = fsm_zero.update(g_zero, step_idx=0)
    mx.eval(v_zero)
    assert mx.all(mx.isfinite(v_zero)).item()


def test_freeze_basis_vs_adaptive_on_stiff_anisotropic_regression():
    mx.random.seed(11)
    in_dim, out_dim, rank = 32, 16, 4

    # Construct a rotated stiff input covariance (misaligned with coordinate axes).
    u, _ = mx.linalg.qr(mx.random.normal((in_dim, in_dim)), stream=mx.cpu)
    scales = mx.array([25.0, 14.0, 9.0, 5.0] + [0.3] * (in_dim - rank), dtype=mx.float32)
    x_batch = mx.random.normal((128, in_dim)) @ (u * scales[None, :]).T
    w_star = mx.random.normal((out_dim, in_dim)) * 0.5
    y_target = x_batch @ w_star.T
    mx.eval(x_batch, y_target, w_star)

    def make_linear() -> nn.Linear:
        mx.random.seed(99)
        return nn.Linear(in_dim, out_dim, bias=False)

    def loss_fn(layer: nn.Linear, x: mx.array, y: mx.array) -> mx.array:
        diff = layer(x) - y
        return mx.mean(diff * diff)

    # 1. Frozen basis: Q must stay bit-identical while loss still decreases.
    lin_frozen = make_linear()
    opt_frozen = OneSidedQrSoapCosmos(
        lr=2e-2, rank=rank, qr_every=1, freeze_basis=True, weight_decay=0.0
    )
    vg_frozen = nn.value_and_grad(lin_frozen, loss_fn)
    frozen_losses: list[float] = []
    q_initial: mx.array | None = None

    for step in range(25):
        loss, grads = vg_frozen(lin_frozen, x_batch, y_target)
        info = opt_frozen.step(lin_frozen, grads, step)
        assert info["qr_updates"] == 0.0
        assert "L" not in opt_frozen.state["weight"]
        mx.eval(loss, lin_frozen.parameters(), opt_frozen.state)
        frozen_losses.append(loss.item())
        if q_initial is None:
            q_initial = mx.array(opt_frozen.state["weight"]["Q"])
        else:
            assert mx.array_equal(q_initial, opt_frozen.state["weight"]["Q"]).item()

    assert frozen_losses[-1] < frozen_losses[0]

    # 2. Adaptive basis: Q adapts to stiff rotated subspace and achieves lower loss faster.
    lin_adapt = make_linear()
    opt_adapt = OneSidedQrSoapCosmos(
        lr=2e-2, rank=rank, qr_every=1, freeze_basis=False, weight_decay=0.0
    )
    vg_adapt = nn.value_and_grad(lin_adapt, loss_fn)
    adapt_losses: list[float] = []

    for step in range(25):
        loss, grads = vg_adapt(lin_adapt, x_batch, y_target)
        info = opt_adapt.step(lin_adapt, grads, step)
        assert info["qr_updates"] == 1.0
        mx.eval(loss, lin_adapt.parameters(), opt_adapt.state)
        adapt_losses.append(loss.item())

    assert adapt_losses[-1] < adapt_losses[0]
    assert not mx.array_equal(q_initial, opt_adapt.state["weight"]["Q"]).item()
    assert adapt_losses[-1] < frozen_losses[-1]


@pytest.mark.parametrize("is_moe", [True, False])
def test_soma_tiny_6_step_training_memory_and_export(tmp_path: Path, is_moe: bool):
    mx.random.seed(123)
    cfg = (
        PRESETS["soma-tiny-test"]
        if is_moe
        else SomaScratchConfig.from_preset("soma-tiny-test", num_experts=0, num_shared_experts=0)
    )
    model = SomaScratchModel(cfg)

    batch, seq_len = 4, 16
    pattern = mx.array([1, 7, 13, 29, 41, 53, 71, 89, 101, 113, 127, 139, 149, 163, 179, 193, 211])
    tokens = mx.broadcast_to(pattern[:-1][None, :], (batch, seq_len))
    targets = mx.broadcast_to(pattern[1:][None, :], (batch, seq_len))

    sched = WsdScheduler(
        peak_lr=1.5e-2,
        total_steps=6,
        warmup_steps=0,
        decay_steps=2,
        min_lr=3e-3,
        decay_type="cosine",
    )
    opt = OneSidedQrSoapCosmos(
        scheduler=sched,
        rank=16,
        beta_cov=0.9,
        qr_every=2,
        freeze_basis=False,
        weight_decay=0.0,
    )

    stats = opt.memory_stats(model)
    assert stats["ratio_vs_two_sided_soap"] < 0.50
    assert stats["total_state_bytes"] < 0.50 * stats["two_sided_soap_state_bytes"]

    def loss_fn(m: SomaScratchModel, x: mx.array, y: mx.array) -> mx.array:
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    losses: list[float] = []

    for step_idx in range(6):
        loss, grads = loss_and_grad(model, tokens, targets)
        opt.step(model, grads, step_idx)
        mx.eval(loss, model.parameters(), opt.state)
        losses.append(loss.item())

    assert len(losses) == 6
    for prev_loss, next_loss in zip(losses, losses[1:]):
        assert next_loss < prev_loss

    # Verify parameter routing: excluded/1D tensors use AdamW ("m", "v"); 2D hidden use QR-SOAP.
    qr_params, adamw_params = opt.partition_params(model)
    assert qr_params and adamw_params
    for name, _ in adamw_params:
        assert "m" in opt.state[name] and "v" in opt.state[name]
        assert "Q" not in opt.state[name]
    for name, param in qr_params:
        assert is_muon_param(name, param)
        assert {"Q", "m_sub", "v_row", "v_col", "curvature_eigvals", "L"} <= set(opt.state[name])

    # Export curvature state and verify valid .safetensors payload.
    out_file = opt.export_curvature_state(tmp_path / f"curvature_{is_moe}.safetensors")
    assert out_file.is_file()
    loaded = load_file(str(out_file))
    assert len(loaded) == 4 * len(qr_params)
    for name, param in qr_params:
        rows, cols = param.shape
        r = min(cols, opt.rank)
        assert loaded[f"{name}.Q"].shape == (cols, r)
        assert loaded[f"{name}.v_row"].shape == (rows,)
        assert loaded[f"{name}.v_col"].shape == (r,)
        assert loaded[f"{name}.curvature_eigvals"].shape == (r,)
        for key in ("Q", "v_row", "v_col", "curvature_eigvals"):
            arr = loaded[f"{name}.{key}"]
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))

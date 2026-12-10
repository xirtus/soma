# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for soma.knowledge_geometry (UFO compressibility & Fisher nullspace)."""
from __future__ import annotations

import numpy as np
import pytest

from soma.knowledge_geometry import (
    FisherSensitivityMask,
    GeometryReport,
    UFOBottleneckAutoencoder,
    ufo_compressibility_score,
)


def test_ufo_factored_delta_outscores_entangled_gaussian() -> None:
    rng = np.random.default_rng(42)

    # Low-rank factored organ delta: rank 4 in 64x64 space.
    a = rng.normal(size=(64, 4))
    b = rng.normal(size=(64, 4))
    factored_delta = a @ b.T

    # Entangled full-rank Gaussian noise matrix.
    gaussian_noise = rng.normal(size=(64, 64))

    factored_report = ufo_compressibility_score(factored_delta, bottleneck_rank=8)
    noise_report = ufo_compressibility_score(gaussian_noise, bottleneck_rank=8)

    assert isinstance(factored_report, GeometryReport)
    assert isinstance(noise_report, GeometryReport)

    assert 0.0 <= factored_report.ufo_compressibility <= 1.0
    assert 0.0 <= factored_report.overall_score <= 1.0
    assert 0.0 <= noise_report.ufo_compressibility <= 1.0
    assert 0.0 <= noise_report.overall_score <= 1.0

    assert factored_report.ufo_compressibility > 0.85
    assert noise_report.ufo_compressibility < 0.35
    assert factored_report.ufo_compressibility - noise_report.ufo_compressibility > 0.50

    assert factored_report.overall_score > 0.70
    assert noise_report.overall_score < 0.35
    assert factored_report.overall_score - noise_report.overall_score > 0.40

    assert factored_report.effective_rank < 4.5
    assert noise_report.effective_rank > 40.0
    assert factored_report.spectral_concentration == pytest.approx(1.0, abs=1e-6)
    assert noise_report.spectral_concentration < 0.45


def test_ufo_sparse_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    sparse_factored = np.zeros((48, 48), dtype=np.float64)
    u = rng.normal(size=(12, 2))
    v = rng.normal(size=(12, 2))
    sparse_factored[:12, :12] = u @ v.T

    sparse_report = ufo_compressibility_score(sparse_factored, bottleneck_rank=6)
    assert sparse_report.sparsity_ratio > 0.90
    assert sparse_report.ufo_compressibility > 0.90
    assert sparse_report.overall_score > 0.90

    zero_report = ufo_compressibility_score(np.zeros((16, 16)), bottleneck_rank=4)
    assert zero_report.ufo_compressibility == 0.0
    assert zero_report.overall_score == 0.0
    assert zero_report.effective_rank == 0.0
    assert zero_report.sparsity_ratio == 1.0

    ae = UFOBottleneckAutoencoder(input_dim=48, bottleneck_dim=6).fit(sparse_factored)
    assert ae.reconstruction_fidelity(sparse_factored) > 0.95


def test_fisher_nullspace_projector_reduces_collateral_and_preserves_target() -> None:
    rng = np.random.default_rng(123)
    dim = 64
    n_samples = 96

    # Orthonormal basis: first 8 dims are protected reference space, next 4 are target space.
    q, _ = np.linalg.qr(rng.normal(size=(dim, 16)))
    prot_basis = q[:, :8]
    target_basis = q[:, 8:12]

    # Reference activations concentrated in prot_basis with tiny residual noise.
    coeffs = rng.normal(size=(n_samples, 8)) * np.linspace(3.0, 1.0, 8)
    h_prot = coeffs @ prot_basis.T + 0.02 * rng.normal(size=(n_samples, dim))

    mask = FisherSensitivityMask.from_activations(
        h_prot, top_k_protected=8, damping=1e-4
    )
    assert mask.U_prot.shape == (dim, 8)
    assert mask.fisher_diag.shape == (dim,)
    assert np.all(mask.fisher_diag > 0.0)

    # Proposed edit mixes a strong protected-space disturbance and an orthogonal target organ.
    delta_prot = rng.normal(size=(dim, 4)) @ prot_basis[:, :4].T
    delta_target = rng.normal(size=(dim, 4)) @ target_basis.T
    delta_mixed = delta_prot + delta_target

    collateral_before = mask.estimate_collateral_impact(delta_mixed)
    projected = mask.project_delta_to_nullspace(delta_mixed, strength=1.0)
    collateral_after = mask.estimate_collateral_impact(projected)

    assert collateral_before > 0.30
    reduction_fraction = (collateral_before - collateral_after) / collateral_before
    assert reduction_fraction > 0.90
    assert collateral_after < 0.05

    # Orthogonal target signal must be preserved by nullspace projection.
    proj_target_only = mask.project_delta_to_nullspace(delta_target, strength=1.0)
    cos_sim = float(
        np.sum(proj_target_only * delta_target)
        / (np.linalg.norm(proj_target_only) * np.linalg.norm(delta_target))
    )
    assert cos_sim > 0.99

    # Optional inverse Fisher scaling keeps orthogonality to U_prot while attenuating sensitive dims.
    scaled_proj = mask.project_delta_to_nullspace(
        delta_mixed, strength=1.0, use_fisher_scaling=True
    )
    assert mask.estimate_collateral_impact(scaled_proj) < 0.05


def test_gate_weight_edit_accepts_clean_and_rejects_entangled_or_high_collateral() -> None:
    rng = np.random.default_rng(999)
    dim = 64
    q, _ = np.linalg.qr(rng.normal(size=(dim, 20)))
    prot_basis = q[:, :12]
    target_basis = q[:, 12:16]

    h_prot = (rng.normal(size=(80, 12)) * 2.0) @ prot_basis.T
    mask = FisherSensitivityMask.from_activations(
        h_prot, top_k_protected=12, damping=1e-4
    )

    # 1. Clean projected low-rank edit in orthogonal target subspace -> accepted.
    clean_edit = rng.normal(size=(dim, 3)) @ target_basis[:, :3].T
    clean_verdict = mask.gate_weight_edit(
        clean_edit, max_collateral=0.15, min_ufo_score=0.5
    )
    assert clean_verdict["accepted"] is True
    assert clean_verdict["collateral_before"] < 1e-6
    assert clean_verdict["collateral_after"] < 1e-6
    assert clean_verdict["geometry"].overall_score >= 0.5
    assert clean_verdict["projected_delta"].shape == clean_edit.shape

    # 2. Entangled full-rank Gaussian edit -> rejected on UFO compressibility.
    entangled_edit = rng.normal(size=(dim, dim))
    entangled_verdict = mask.gate_weight_edit(
        entangled_edit, max_collateral=0.15, min_ufo_score=0.5
    )
    assert entangled_verdict["accepted"] is False
    assert entangled_verdict["collateral_before"] > 0.15
    assert entangled_verdict["geometry"].overall_score < 0.5

    # 3. High-collateral edit overlapping unmasked protected directions -> rejected.
    narrow_mask = FisherSensitivityMask.from_activations(
        h_prot, top_k_protected=2, damping=1e-4
    )
    high_collateral_edit = rng.normal(size=(dim, 4)) @ prot_basis[:, 2:6].T
    collateral_verdict = narrow_mask.gate_weight_edit(
        high_collateral_edit, max_collateral=0.15, min_ufo_score=0.5
    )
    assert collateral_verdict["accepted"] is False
    assert collateral_verdict["collateral_after"] > 0.15

    # 4. Purely protected edit collapses to zero in nullspace -> rejected.
    pure_prot_edit = rng.normal(size=(dim, 2)) @ prot_basis[:, :2].T
    collapsed_verdict = mask.gate_weight_edit(
        pure_prot_edit, max_collateral=0.15, min_ufo_score=0.5
    )
    assert collapsed_verdict["accepted"] is False

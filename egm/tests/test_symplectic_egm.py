"""Tests for Wave 28: Damped Symplectic / Hamiltonian EGM Settling."""
from __future__ import annotations

import math

import numpy as np
import pytest

from egm.symplectic_egm import (
    SymplecticSettler,
    benchmark_on_nonconvex_constraints,
    make_nonconvex_constraint_energy,
    settle_gd,
    settle_symplectic,
)


def test_nonconvex_constraint_energy_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(123)
    energy_and_grad = make_nonconvex_constraint_energy(12, rng)
    x = rng.normal(0.0, 0.8, size=12)

    e, grad = energy_and_grad(x)
    assert math.isfinite(e)
    assert grad.shape == x.shape
    assert np.all(np.isfinite(grad))

    eps = 1e-6
    grad_fd = np.zeros_like(x)
    for i in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        grad_fd[i] = (energy_and_grad(xp)[0] - energy_and_grad(xm)[0]) / (2.0 * eps)

    np.testing.assert_allclose(grad, grad_fd, rtol=1e-6, atol=1e-7)


def test_benchmark_symplectic_beats_gd_on_nonconvex_constraints() -> None:
    result = benchmark_on_nonconvex_constraints(n_vars=24, n_trials=20, steps=50, seed=0)

    required_keys = {
        "gd_mean_energy",
        "symplectic_mean_energy",
        "gd_steps_to_target",
        "symplectic_steps_to_target",
        "speedup_ratio",
    }
    assert required_keys.issubset(result.keys())

    for key in required_keys:
        assert math.isfinite(result[key]), f"{key} must be finite, got {result[key]}"

    assert result["all_finite"] is True
    assert result["symplectic_mean_energy"] < result["gd_mean_energy"]
    assert result["symplectic_steps_to_target"] < result["gd_steps_to_target"]
    assert result["speedup_ratio"] > 1.2


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_benchmark_consistent_across_seeds(seed: int) -> None:
    result = benchmark_on_nonconvex_constraints(n_vars=24, n_trials=12, steps=50, seed=seed)
    assert result["all_finite"] is True
    assert result["symplectic_mean_energy"] < result["gd_mean_energy"]
    assert result["symplectic_steps_to_target"] < result["gd_steps_to_target"]
    assert result["speedup_ratio"] > 1.0


def test_adaptive_restart_suppresses_oscillation() -> None:
    # Ill-conditioned quadratic bowl with light damping where momentum without
    # restart overshoots and oscillates.
    diag = np.array([1.0, 2.0, 4.0, 8.0, 12.0], dtype=np.float64)

    def quad_energy(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, diag * x)), diag * x

    x0 = np.ones(5, dtype=np.float64)
    res_restart = settle_symplectic(
        x0, quad_energy, steps=60, dt=0.15, gamma=0.1, adaptive_restart=True
    )
    res_no_restart = settle_symplectic(
        x0, quad_energy, steps=60, dt=0.15, gamma=0.1, adaptive_restart=False
    )

    assert res_restart["finite"] is True
    assert res_no_restart["finite"] is True
    assert res_restart["restarts"] > 0
    assert res_no_restart["restarts"] == 0
    assert res_restart["energy"] < res_no_restart["energy"]
    assert res_restart["energy"] < 1e-3


def test_undamped_leapfrog_preserves_hamiltonian_and_damped_dissipates() -> None:
    diag = np.array([1.0, 3.0, 6.0], dtype=np.float64)

    def quad_energy(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, diag * x)), diag * x

    x0 = np.array([1.0, -0.5, 0.8], dtype=np.float64)

    # Undamped (gamma=0, no restart): symplectic integrator keeps H bounded near H0.
    undamped = SymplecticSettler(dt=0.05, gamma=0.0, adaptive_restart=False).settle(
        x0, quad_energy, steps=200
    )
    hs = np.asarray(undamped["hamiltonians"], dtype=np.float64)
    assert undamped["finite"] is True
    assert np.all(np.isfinite(hs))
    rel_drift = float(np.max(np.abs(hs - hs[0])) / hs[0])
    assert rel_drift < 0.02

    # Damped (gamma>0): total Hamiltonian decreases substantially.
    damped = SymplecticSettler(dt=0.1, gamma=0.4, adaptive_restart=False).settle(
        x0, quad_energy, steps=120
    )
    assert damped["finite"] is True
    assert damped["hamiltonian"] < 0.05 * damped["hamiltonians"][0]


def test_numerical_stability_no_nans_or_infs_on_stress_trials() -> None:
    rng = np.random.default_rng(99)
    for _ in range(10):
        fn = make_nonconvex_constraint_energy(32, rng)
        x0 = rng.normal(0.0, 0.6, size=32)

        gd = settle_gd(x0, fn, steps=60, lr=0.05)
        sym = settle_symplectic(x0, fn, steps=60, dt=0.15, gamma=0.25, adaptive_restart=True)

        assert gd["finite"] is True
        assert sym["finite"] is True
        assert np.all(np.isfinite(gd["x"]))
        assert np.all(np.isfinite(sym["x"]))
        assert np.all(np.isfinite(sym["p"]))
        assert np.all(np.isfinite(gd["energies"]))
        assert np.all(np.isfinite(sym["energies"]))
        assert np.all(np.isfinite(sym["hamiltonians"]))


def test_validation_and_edge_cases() -> None:
    def simple(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(np.dot(x, x)), x.copy()

    x0 = np.array([1.0, -2.0])
    res0 = settle_symplectic(x0, simple, steps=0)
    assert res0["steps"] == 0
    assert res0["energy"] == pytest.approx(2.5)
    assert res0["finite"] is True

    gd0 = settle_gd(x0, simple, steps=0)
    assert gd0["steps"] == 0
    assert gd0["energy"] == pytest.approx(2.5)
    assert gd0["finite"] is True

    with pytest.raises(ValueError):
        SymplecticSettler(dt=0.0)
    with pytest.raises(ValueError):
        SymplecticSettler(gamma=-0.1)
    with pytest.raises(ValueError):
        settle_gd(x0, simple, lr=0.0)
    with pytest.raises(ValueError):
        settle_symplectic(x0, simple, steps=-1)

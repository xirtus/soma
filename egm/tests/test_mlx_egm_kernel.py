"""Tests for Wave 29: Native Metal/MLX Batched Parallel-Restart EGM Kernel."""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from egm.mlx_egm_kernel import (
    HAS_MLX,
    MlxParallelEgmKernel,
    benchmark_gpu_vs_cpu,
)


pytestmark = pytest.mark.skipif(not HAS_MLX, reason="mlx.core not available")


def _make_problem(n_vars: int = 32, seed: int = 42):
    rng = np.random.default_rng(seed)
    W_raw = rng.standard_normal((n_vars, n_vars)).astype(np.float32) / np.float32(
        math.sqrt(n_vars)
    )
    W = np.float32(0.5) * (W_raw + W_raw.T)
    b = rng.standard_normal(n_vars).astype(np.float32) * np.float32(0.3)

    clamp_mask = np.zeros(n_vars, dtype=np.float32)
    clamp_mask[: max(2, n_vars // 4)] = 1.0
    clamp_values = np.zeros(n_vars, dtype=np.float32)
    clamp_values[: max(2, n_vars // 4)] = np.linspace(
        -1.25, 1.25, max(2, n_vars // 4), dtype=np.float32
    )
    return W, b, clamp_mask, clamp_values


def _has_metal_gpu() -> bool:
    import mlx.core as mx  # type: ignore[import-not-found]

    return bool(mx.metal.is_available())


def _require_metal_gpu() -> bool:
    if os.environ.get("EGM_REQUIRE_METAL") == "1":
        return True
    if os.environ.get("EGM_MLX_DEVICE", "").strip().lower() == "cpu":
        return False
    return _has_metal_gpu()


def test_metal_gpu_device_active() -> None:
    if not _require_metal_gpu():
        pytest.skip("Metal GPU not requested/available on this runner")
    kernel = MlxParallelEgmKernel()
    assert "gpu" in str(kernel.device).lower()


def test_respects_egm_mlx_device_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx  # type: ignore[import-not-found]

    prev_device = mx.default_device()
    try:
        monkeypatch.setenv("EGM_MLX_DEVICE", "cpu")
        kernel = MlxParallelEgmKernel(prefer_gpu=True)
        assert "cpu" in str(kernel.device).lower()
    finally:
        mx.set_default_device(prev_device)


def test_hard_clamps_strictly_satisfied() -> None:
    kernel = MlxParallelEgmKernel()
    W, b, clamp_mask, clamp_values = _make_problem(n_vars=48, seed=7)

    for steps in (40, 80):
        res = kernel.relax_parallel(
            W,
            b,
            clamp_mask,
            clamp_values,
            n_restarts=128,
            steps=steps,
            dt=0.12,
            gamma=0.2,
            seed=11,
        )
        assert res["clamp_error"] < 1e-6
        clamped_idx = clamp_mask > 0.5
        np.testing.assert_allclose(
            res["best_state"][clamped_idx],
            clamp_values[clamped_idx],
            atol=1e-6,
        )


def test_relax_parallel_strictly_lowers_energy() -> None:
    kernel = MlxParallelEgmKernel()
    W, b, clamp_mask, clamp_values = _make_problem(n_vars=64, seed=19)

    init_res = kernel.relax_parallel(
        W,
        b,
        clamp_mask,
        clamp_values,
        n_restarts=128,
        steps=0,
        dt=0.12,
        gamma=0.2,
        seed=5,
    )
    relaxed_res = kernel.relax_parallel(
        W,
        b,
        clamp_mask,
        clamp_values,
        n_restarts=128,
        steps=40,
        dt=0.12,
        gamma=0.2,
        seed=5,
    )

    assert relaxed_res["best_energy"] < init_res["best_energy"]
    assert relaxed_res["all_energies_mean"] < init_res["all_energies_mean"]
    assert relaxed_res["clamp_error"] < 1e-6

    # Verify reported best_energy matches NumPy energy of best_state (within M5 Metal GEMM precision)
    ref_energy = float(kernel.compute_energy_np(relaxed_res["best_state"], W, b))
    assert relaxed_res["best_energy"] == pytest.approx(ref_energy, rel=5e-3, abs=1e-3)


def test_picks_true_minimum_across_restarts() -> None:
    """Multi-modal landscape: verify global min selection beats mean and single restart."""
    kernel = MlxParallelEgmKernel(l2_reg=0.0, l4_reg=0.25, init_scale=1.0)
    n_vars = 24
    # Double-well landscape: E(s) = sum_i (-0.5 * 2 * s_i^2 - b_i * s_i + 0.25 * s_i^4)
    # Free variables have two local minima near -sqrt(2) and +sqrt(2), with +sqrt(2)
    # strictly lower because b_i = +0.4 > 0.
    W = np.eye(n_vars, dtype=np.float32) * np.float32(2.0)
    b = np.full(n_vars, 0.4, dtype=np.float32)
    clamp_mask = np.zeros(n_vars, dtype=np.float32)
    clamp_mask[:4] = 1.0
    clamp_values = np.zeros(n_vars, dtype=np.float32)
    clamp_values[:4] = -1.0  # hard-clamp first 4 against the bias

    res = kernel.relax_parallel(
        W,
        b,
        clamp_mask,
        clamp_values,
        n_restarts=256,
        steps=40,
        dt=0.12,
        gamma=0.2,
        seed=3,
    )

    assert res["clamp_error"] < 1e-6
    assert res["best_energy"] == pytest.approx(res["all_energies_min"], abs=1e-5)
    assert res["best_energy"] <= res["all_energies_mean"]
    assert res["elapsed_ms"] > 0.0
    assert res["restarts_per_sec"] > 0.0

    # Compare against NumPy energy of the winning state (within M5 Metal GEMM precision)
    ref_best_e = float(kernel.compute_energy_np(res["best_state"], W, b))
    assert res["best_energy"] == pytest.approx(ref_best_e, rel=5e-3, abs=1e-3)

    # Free variables in the winning restart should overwhelmingly settle into the +basin
    free_state = res["best_state"][4:]
    assert float(np.mean(free_state > 0.5)) >= 0.85


def test_reproducibility_and_validation() -> None:
    kernel = MlxParallelEgmKernel()
    W, b, clamp_mask, clamp_values = _make_problem(n_vars=16, seed=99)

    r1 = kernel.relax_parallel(
        W, b, clamp_mask, clamp_values, n_restarts=64, steps=20, seed=123
    )
    r2 = kernel.relax_parallel(
        W, b, clamp_mask, clamp_values, n_restarts=64, steps=20, seed=123
    )
    np.testing.assert_allclose(r1["best_state"], r2["best_state"], atol=1e-6)
    assert r1["best_energy"] == pytest.approx(r2["best_energy"], abs=1e-6)

    with pytest.raises(ValueError):
        kernel.relax_parallel(W[:4, :3], b, clamp_mask, clamp_values)
    with pytest.raises(ValueError):
        kernel.relax_parallel(W, b, clamp_mask, clamp_values, n_restarts=0)


def test_benchmark_gpu_vs_cpu() -> None:
    require_gpu = _require_metal_gpu()
    bench_64 = benchmark_gpu_vs_cpu(n_vars=64, n_restarts=128, steps=40, seed=0)
    if require_gpu:
        assert "gpu" in bench_64["device"].lower()
    assert bench_64["n_vars"] == 64
    assert bench_64["n_restarts"] == 128
    assert bench_64["steps"] == 40
    assert bench_64["gpu_elapsed_ms"] > 0.0
    assert bench_64["cpu_elapsed_ms"] > 0.0
    assert bench_64["gpu_restarts_per_sec"] > 0.0
    assert bench_64["cpu_restarts_per_sec"] > 0.0
    assert bench_64["speedup"] > 0.0
    assert bench_64["gpu_clamp_error"] < 1e-6
    assert bench_64["cpu_clamp_error"] < 1e-6

    bench_256 = benchmark_gpu_vs_cpu(n_vars=256, n_restarts=256, steps=40, seed=0)
    assert bench_256["gpu_clamp_error"] < 1e-6
    if require_gpu:
        assert bench_256["speedup"] > 1.0

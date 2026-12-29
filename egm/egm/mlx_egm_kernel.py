"""Native Metal/MLX Batched Parallel-Restart EGM Kernel (Wave 29).

Runs ``B`` parallel random-restart factor-graph relaxations simultaneously on
Apple Silicon Metal GPU (``Device(gpu, 0)``) using ``mx.compile``-accelerated
conformal symplectic / momentum dynamics with exact ``.handbook`` hard-clamp
enforcement at every relaxation step and parallel lowest-energy winner
selection.

Energy model (continuous Hopfield / Ginzburg-Landau EGM potential):

    E(s) = -0.5 * s^T W_sym s - b^T s
           + 0.5 * l2_reg * ||s||_2^2
           + 0.25 * l4_reg * sum_i s_i^4

where ``W_sym = 0.5 * (W_coupling + W_coupling^T)``.  The quartic confining
term guarantees ``E(s)`` is strictly coercive and bounded below for arbitrary
symmetric couplings ``W_coupling`` and biases ``b_bias``.

At every step ``t``, conformal symplectic (damped semi-implicit Euler) updates
are projected onto the ``.handbook`` hard-clamp manifold:

    grad = (-(s @ W_sym + b) + l2_reg * s + l4_reg * s^3) * free_mask
    v    = (exp(-gamma * dt) * v - dt * grad) * free_mask
    s    = (s + dt * v) * free_mask + clamp_mask * clamp_values
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Callable

import numpy as np

try:
    import mlx.core as mx  # type: ignore[import-not-found]

    HAS_MLX = True
except Exception:  # pragma: no cover - non-MLX platforms
    mx = None
    HAS_MLX = False


_MAX_UNROLLED_STEPS = 64
_CHUNK_STEPS = 16


def _symmetrize_f32(W_coupling: Any) -> np.ndarray:
    W = np.asarray(W_coupling, dtype=np.float32)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"W_coupling must be a square 2D array, got shape {W.shape}")
    return (np.float32(0.5) * (W + W.T)).astype(np.float32, copy=False)


def _validate_inputs(
    W_coupling: Any,
    b_bias: Any,
    clamp_mask: Any,
    clamp_values: Any,
    *,
    n_restarts: int,
    steps: int,
    dt: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W_sym = _symmetrize_f32(W_coupling)
    n_vars = W_sym.shape[0]

    b = np.asarray(b_bias, dtype=np.float32)
    if b.shape != (n_vars,):
        raise ValueError(f"b_bias must have shape ({n_vars},), got {b.shape}")

    mask_raw = np.asarray(clamp_mask)
    if mask_raw.shape != (n_vars,):
        raise ValueError(f"clamp_mask must have shape ({n_vars},), got {mask_raw.shape}")
    mask = (mask_raw.astype(np.float32) > 0.5).astype(np.float32)

    cvals = np.asarray(clamp_values, dtype=np.float32)
    if cvals.shape != (n_vars,):
        raise ValueError(
            f"clamp_values must have shape ({n_vars},), got {cvals.shape}"
        )

    if n_restarts < 1:
        raise ValueError(f"n_restarts must be >= 1, got {n_restarts}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    return W_sym, b, mask, cvals


def _build_compiled_steps_fn(n_steps: int) -> Callable[..., tuple[Any, Any]]:
    """Build an ``mx.compile``-fused multi-step symplectic relaxation kernel."""
    if not HAS_MLX:  # pragma: no cover
        raise RuntimeError("mlx.core is required for MlxParallelEgmKernel")

    @mx.compile
    def _steps_fn(
        s: Any,
        v: Any,
        W: Any,
        b: Any,
        free_mask: Any,
        clamp_term: Any,
        dt: Any,
        damp: Any,
        l2: Any,
        l4: Any,
    ) -> tuple[Any, Any]:
        for _ in range(n_steps):
            grad = (-(s @ W + b) + l2 * s + l4 * (s * s * s)) * free_mask
            v = (damp * v - dt * grad) * free_mask
            s = (s + dt * v) * free_mask + clamp_term
        return s, v

    return _steps_fn


def _build_compiled_full_relax_fn(
    n_steps: int,
) -> Callable[..., tuple[Any, Any, Any, Any, Any]]:
    """Build a single ``mx.compile``-fused trajectory + winner-selection kernel."""
    if not HAS_MLX:  # pragma: no cover
        raise RuntimeError("mlx.core is required for MlxParallelEgmKernel")

    @mx.compile
    def _full_relax(
        s0: Any,
        W: Any,
        b: Any,
        free_mask: Any,
        clamp_term: Any,
        dt: Any,
        damp: Any,
        l2: Any,
        l4: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        s = s0 * free_mask + clamp_term
        v = mx.zeros_like(s)
        for _ in range(n_steps):
            grad = (-(s @ W + b) + l2 * s + l4 * (s * s * s)) * free_mask
            v = (damp * v - dt * grad) * free_mask
            s = (s + dt * v) * free_mask + clamp_term
        sW = s @ W
        s2 = s * s
        energies = mx.sum(
            -0.5 * sW * s - s * b + 0.5 * l2 * s2 + 0.25 * l4 * (s2 * s2),
            axis=-1,
        )
        best_idx = mx.argmin(energies)
        best_state = s[best_idx]
        best_energy = energies[best_idx]
        return best_state, best_energy, mx.min(energies), mx.mean(energies), energies

    return _full_relax


def _build_compiled_select_fn() -> Callable[..., tuple[Any, Any, Any, Any, Any]]:
    """Build an ``mx.compile``-fused energy evaluation + winner-selection kernel."""
    if not HAS_MLX:  # pragma: no cover
        raise RuntimeError("mlx.core is required for MlxParallelEgmKernel")

    @mx.compile
    def _select(
        s: Any,
        W: Any,
        b: Any,
        l2: Any,
        l4: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        sW = s @ W
        s2 = s * s
        energies = mx.sum(
            -0.5 * sW * s - s * b + 0.5 * l2 * s2 + 0.25 * l4 * (s2 * s2),
            axis=-1,
        )
        best_idx = mx.argmin(energies)
        best_state = s[best_idx]
        best_energy = energies[best_idx]
        return best_state, best_energy, mx.min(energies), mx.mean(energies), energies

    return _select


class MlxParallelEgmKernel:
    """Native Apple Silicon Metal/MLX batched parallel-restart EGM kernel.

    Runs ``B`` parallel random restarts (e.g. ``B=64..256``) simultaneously on
    Metal GPU (``Device(gpu, 0)``) using ``mx.compile``-accelerated conformal
    symplectic/momentum updates, enforcing ``.handbook`` hard clamps at every
    step and selecting the global lowest-energy equilibrium across all restarts.
    """

    def __init__(
        self,
        *,
        l2_reg: float = 0.5,
        l4_reg: float = 0.25,
        init_scale: float = 0.5,
        prefer_gpu: bool = True,
    ) -> None:
        if not HAS_MLX:
            if prefer_gpu:
                raise RuntimeError(
                    "MlxParallelEgmKernel requires Apple Silicon `mlx.core`, which is not installed."
                )
            if l2_reg < 0.0:
                raise ValueError(f"l2_reg must be >= 0, got {l2_reg}")
            if l4_reg < 0.0:
                raise ValueError(f"l4_reg must be >= 0, got {l4_reg}")
            if init_scale < 0.0:
                raise ValueError(f"init_scale must be >= 0, got {init_scale}")
            self.l2_reg = float(l2_reg)
            self.l4_reg = float(l4_reg)
            self.init_scale = float(init_scale)
            self.device = "cpu(numpy)"
            self._full_cache = {}
            self._chunk_cache = {}
            self._select_fn = None
            return
        if l2_reg < 0.0:
            raise ValueError(f"l2_reg must be >= 0, got {l2_reg}")
        if l4_reg < 0.0:
            raise ValueError(f"l4_reg must be >= 0, got {l4_reg}")
        if init_scale < 0.0:
            raise ValueError(f"init_scale must be >= 0, got {init_scale}")

        self.l2_reg = float(l2_reg)
        self.l4_reg = float(l4_reg)
        self.init_scale = float(init_scale)

        env_device = os.environ.get("EGM_MLX_DEVICE", "").strip().lower()
        if env_device:
            if env_device not in ("cpu", "gpu"):
                raise ValueError(
                    f"EGM_MLX_DEVICE must be 'cpu' or 'gpu', got {env_device!r}"
                )
            mx.set_default_device(mx.cpu if env_device == "cpu" else mx.gpu)
        elif prefer_gpu and mx.metal.is_available():
            mx.set_default_device(mx.gpu)
        self.device = mx.default_device()

        self._full_cache: dict[int, Callable[..., tuple[Any, Any, Any, Any, Any]]] = {}
        self._chunk_cache: dict[int, Callable[..., tuple[Any, Any]]] = {}
        self._select_fn = _build_compiled_select_fn()

    def _get_full_fn(self, steps: int) -> Callable[..., tuple[Any, Any, Any, Any, Any]]:
        fn = self._full_cache.get(steps)
        if fn is None:
            fn = _build_compiled_full_relax_fn(steps)
            self._full_cache[steps] = fn
        return fn

    def _get_chunk_fn(self, n_steps: int) -> Callable[..., tuple[Any, Any]]:
        fn = self._chunk_cache.get(n_steps)
        if fn is None:
            fn = _build_compiled_steps_fn(n_steps)
            self._chunk_cache[n_steps] = fn
        return fn

    def compute_energy_np(
        self,
        states: np.ndarray,
        W_coupling: np.ndarray,
        b_bias: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the EGM energy in NumPy float32 for state(s) of shape ``(N,)`` or ``(B, N)``."""
        W_sym = _symmetrize_f32(W_coupling)
        b = np.asarray(b_bias, dtype=np.float32)
        s = np.asarray(states, dtype=np.float32)
        s2 = s * s
        l2 = np.float32(self.l2_reg)
        l4 = np.float32(self.l4_reg)
        quad = np.float32(-0.5) * np.sum((s @ W_sym) * s, axis=-1)
        lin = -np.sum(s * b, axis=-1)
        reg = (
            np.float32(0.5) * l2 * np.sum(s2, axis=-1)
            + np.float32(0.25) * l4 * np.sum(s2 * s2, axis=-1)
        )
        return quad + lin + reg

    def _run_gpu_arrays(
        self,
        s0_mx: Any,
        W_mx: Any,
        b_mx: Any,
        free_mx: Any,
        cterm_mx: Any,
        *,
        steps: int,
        dt: float,
        gamma: float,
    ) -> tuple[Any, Any, Any, Any, Any]:
        dt_mx = mx.array(dt, dtype=mx.float32)
        damp_mx = mx.array(math.exp(-gamma * dt), dtype=mx.float32)
        l2_mx = mx.array(self.l2_reg, dtype=mx.float32)
        l4_mx = mx.array(self.l4_reg, dtype=mx.float32)

        if steps <= _MAX_UNROLLED_STEPS:
            fn = self._get_full_fn(steps)
            return fn(s0_mx, W_mx, b_mx, free_mx, cterm_mx, dt_mx, damp_mx, l2_mx, l4_mx)

        s = s0_mx * free_mx + cterm_mx
        v = mx.zeros_like(s)
        full_chunks, rem = divmod(steps, _CHUNK_STEPS)
        if full_chunks > 0:
            chunk_fn = self._get_chunk_fn(_CHUNK_STEPS)
            for _ in range(full_chunks):
                s, v = chunk_fn(
                    s, v, W_mx, b_mx, free_mx, cterm_mx, dt_mx, damp_mx, l2_mx, l4_mx
                )
        if rem > 0:
            rem_fn = self._get_chunk_fn(rem)
            s, v = rem_fn(
                s, v, W_mx, b_mx, free_mx, cterm_mx, dt_mx, damp_mx, l2_mx, l4_mx
            )
        return self._select_fn(s, W_mx, b_mx, l2_mx, l4_mx)

    def relax_parallel(
        self,
        W_coupling: Any,
        b_bias: Any,
        clamp_mask: Any,
        clamp_values: Any,
        *,
        n_restarts: int = 128,
        steps: int = 40,
        dt: float = 0.12,
        gamma: float = 0.2,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run ``n_restarts`` parallel EGM relaxations on Metal GPU.

        Enforces ``.handbook`` hard clamps (``clamp_mask * clamp_values``) at
        every GPU relaxation step, evaluates energies for all restarts in
        parallel on GPU, and selects the global lowest-energy equilibrium state.
        """
        W_sym, b_np, mask_np, cvals_np = _validate_inputs(
            W_coupling,
            b_bias,
            clamp_mask,
            clamp_values,
            n_restarts=n_restarts,
            steps=steps,
            dt=dt,
            gamma=gamma,
        )
        n_vars = W_sym.shape[0]

        W_mx = mx.array(W_sym, dtype=mx.float32)
        b_mx = mx.array(b_np, dtype=mx.float32)
        mask_mx = mx.array(mask_np, dtype=mx.float32)
        cvals_mx = mx.array(cvals_np, dtype=mx.float32)
        free_mx = mx.array(1.0, dtype=mx.float32) - mask_mx
        cterm_mx = mask_mx * cvals_mx

        t0 = time.perf_counter()
        key = mx.random.key(int(seed))
        s0_mx = (
            mx.random.normal((n_restarts, n_vars), dtype=mx.float32, key=key)
            * mx.array(self.init_scale, dtype=mx.float32)
        )
        best_state_mx, best_energy_mx, min_e_mx, mean_e_mx, _ = self._run_gpu_arrays(
            s0_mx,
            W_mx,
            b_mx,
            free_mx,
            cterm_mx,
            steps=steps,
            dt=dt,
            gamma=gamma,
        )
        mx.eval(best_state_mx, best_energy_mx, min_e_mx, mean_e_mx)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)

        best_state = np.asarray(best_state_mx, dtype=np.float32)
        if np.any(mask_np > 0.5):
            clamp_error = float(np.max(np.abs(best_state - cvals_np) * mask_np))
        else:
            clamp_error = 0.0

        elapsed_ms = elapsed_s * 1000.0
        return {
            "best_state": best_state,
            "best_energy": float(best_energy_mx.item()),
            "all_energies_min": float(min_e_mx.item()),
            "all_energies_mean": float(mean_e_mx.item()),
            "elapsed_ms": elapsed_ms,
            "restarts_per_sec": float(n_restarts / elapsed_s),
            "clamp_error": clamp_error,
            "device": str(self.device),
        }

    def relax_parallel_cpu(
        self,
        W_coupling: Any,
        b_bias: Any,
        clamp_mask: Any,
        clamp_values: Any,
        *,
        n_restarts: int = 128,
        steps: int = 40,
        dt: float = 0.12,
        gamma: float = 0.2,
        seed: int = 0,
    ) -> dict[str, Any]:
        """NumPy CPU reference implementation of batched parallel-restart EGM relaxation."""
        W_sym, b_np, mask_np, cvals_np = _validate_inputs(
            W_coupling,
            b_bias,
            clamp_mask,
            clamp_values,
            n_restarts=n_restarts,
            steps=steps,
            dt=dt,
            gamma=gamma,
        )
        n_vars = W_sym.shape[0]
        free_np = np.float32(1.0) - mask_np
        cterm_np = mask_np * cvals_np
        dt_f = np.float32(dt)
        damp_f = np.float32(math.exp(-gamma * dt))
        l2_f = np.float32(self.l2_reg)
        l4_f = np.float32(self.l4_reg)

        rng = np.random.default_rng(int(seed))
        t0 = time.perf_counter()
        s = (
            rng.standard_normal((n_restarts, n_vars)).astype(np.float32)
            * np.float32(self.init_scale)
        ) * free_np + cterm_np
        v = np.zeros_like(s)

        for _ in range(steps):
            grad = (-(s @ W_sym + b_np) + l2_f * s + l4_f * (s * s * s)) * free_np
            v = (damp_f * v - dt_f * grad) * free_np
            s = (s + dt_f * v) * free_np + cterm_np

        s2 = s * s
        energies = (
            np.float32(-0.5) * np.sum((s @ W_sym) * s, axis=-1)
            - np.sum(s * b_np, axis=-1)
            + np.float32(0.5) * l2_f * np.sum(s2, axis=-1)
            + np.float32(0.25) * l4_f * np.sum(s2 * s2, axis=-1)
        )
        best_idx = int(np.argmin(energies))
        best_state = s[best_idx].copy()
        elapsed_s = max(time.perf_counter() - t0, 1e-9)

        if np.any(mask_np > 0.5):
            clamp_error = float(np.max(np.abs(best_state - cvals_np) * mask_np))
        else:
            clamp_error = 0.0

        elapsed_ms = elapsed_s * 1000.0
        return {
            "best_state": best_state,
            "best_energy": float(energies[best_idx]),
            "all_energies_min": float(np.min(energies)),
            "all_energies_mean": float(np.mean(energies)),
            "elapsed_ms": elapsed_ms,
            "restarts_per_sec": float(n_restarts / elapsed_s),
            "clamp_error": clamp_error,
            "device": "cpu(numpy)",
        }

    def benchmark_gpu_vs_cpu(
        self,
        n_vars: int = 64,
        n_restarts: int = 128,
        steps: int = 40,
        *,
        dt: float = 0.12,
        gamma: float = 0.2,
        seed: int = 0,
        repeats: int = 5,
    ) -> dict[str, Any]:
        """Compare Metal GPU (``mlx.core``) vs NumPy CPU parallel-restart throughput.

        Warms up the ``mx.compile`` Metal shader cache before timing steady-state
        execution across ``repeats`` runs and returns exact latency, throughput
        (restarts/sec), and speedup metrics.
        """
        if n_vars < 2:
            raise ValueError(f"n_vars must be >= 2, got {n_vars}")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        if not HAS_MLX:
            return self._benchmark_cpu_only(
                n_vars=n_vars,
                n_restarts=n_restarts,
                steps=steps,
                dt=dt,
                gamma=gamma,
                seed=seed,
                repeats=repeats,
            )

        rng = np.random.default_rng(int(seed))
        W_raw = rng.standard_normal((n_vars, n_vars)).astype(np.float32) / np.float32(
            math.sqrt(n_vars)
        )
        W_coupling = np.float32(0.5) * (W_raw + W_raw.T)
        b_bias = rng.standard_normal(n_vars).astype(np.float32) * np.float32(0.25)

        n_clamped = max(1, n_vars // 8)
        clamp_mask = np.zeros(n_vars, dtype=np.float32)
        clamp_mask[:n_clamped] = 1.0
        clamp_values = np.zeros(n_vars, dtype=np.float32)
        clamp_values[:n_clamped] = rng.uniform(-1.0, 1.0, size=n_clamped).astype(
            np.float32
        )

        # Warm up compiled Metal GPU kernel and NumPy BLAS paths
        for w in range(2):
            self.relax_parallel(
                W_coupling,
                b_bias,
                clamp_mask,
                clamp_values,
                n_restarts=n_restarts,
                steps=steps,
                dt=dt,
                gamma=gamma,
                seed=seed + w,
            )
        self.relax_parallel_cpu(
            W_coupling,
            b_bias,
            clamp_mask,
            clamp_values,
            n_restarts=n_restarts,
            steps=steps,
            dt=dt,
            gamma=gamma,
            seed=seed,
        )

        gpu_times: list[float] = []
        gpu_last: dict[str, Any] = {}
        for r in range(repeats):
            gpu_last = self.relax_parallel(
                W_coupling,
                b_bias,
                clamp_mask,
                clamp_values,
                n_restarts=n_restarts,
                steps=steps,
                dt=dt,
                gamma=gamma,
                seed=seed + 100 + r,
            )
            gpu_times.append(gpu_last["elapsed_ms"])

        cpu_times: list[float] = []
        cpu_last: dict[str, Any] = {}
        for r in range(repeats):
            cpu_last = self.relax_parallel_cpu(
                W_coupling,
                b_bias,
                clamp_mask,
                clamp_values,
                n_restarts=n_restarts,
                steps=steps,
                dt=dt,
                gamma=gamma,
                seed=seed + 100 + r,
            )
            cpu_times.append(cpu_last["elapsed_ms"])

        gpu_ms = float(np.median(gpu_times))
        cpu_ms = float(np.median(cpu_times))
        gpu_rps = float(n_restarts / max(gpu_ms / 1000.0, 1e-9))
        cpu_rps = float(n_restarts / max(cpu_ms / 1000.0, 1e-9))

        return {
            "n_vars": int(n_vars),
            "n_restarts": int(n_restarts),
            "steps": int(steps),
            "device": str(self.device),
            "gpu_elapsed_ms": gpu_ms,
            "cpu_elapsed_ms": cpu_ms,
            "gpu_restarts_per_sec": gpu_rps,
            "cpu_restarts_per_sec": cpu_rps,
            "speedup": float(cpu_ms / max(gpu_ms, 1e-9)),
            "gpu_best_energy": float(gpu_last["best_energy"]),
            "cpu_best_energy": float(cpu_last["best_energy"]),
            "gpu_clamp_error": float(gpu_last["clamp_error"]),
            "cpu_clamp_error": float(cpu_last["clamp_error"]),
        }

    def _benchmark_cpu_only(
        self,
        *,
        n_vars: int,
        n_restarts: int,
        steps: int,
        dt: float,
        gamma: float,
        seed: int,
        repeats: int,
    ) -> dict[str, Any]:
        """Honest CPU-only benchmark used when MLX/Metal is unavailable."""
        rng = np.random.default_rng(int(seed))
        W_raw = rng.standard_normal((n_vars, n_vars)).astype(np.float32) / np.float32(
            math.sqrt(n_vars)
        )
        W_coupling = np.float32(0.5) * (W_raw + W_raw.T)
        b_bias = rng.standard_normal(n_vars).astype(np.float32) * np.float32(0.25)
        n_clamped = max(1, n_vars // 8)
        clamp_mask = np.zeros(n_vars, dtype=np.float32)
        clamp_mask[:n_clamped] = 1.0
        clamp_values = np.zeros(n_vars, dtype=np.float32)
        clamp_values[:n_clamped] = rng.uniform(-1.0, 1.0, size=n_clamped).astype(np.float32)

        self.relax_parallel_cpu(
            W_coupling, b_bias, clamp_mask, clamp_values,
            n_restarts=n_restarts, steps=steps, dt=dt, gamma=gamma, seed=seed,
        )
        cpu_times: list[float] = []
        cpu_last: dict[str, Any] = {}
        for r in range(repeats):
            cpu_last = self.relax_parallel_cpu(
                W_coupling, b_bias, clamp_mask, clamp_values,
                n_restarts=n_restarts, steps=steps, dt=dt, gamma=gamma,
                seed=seed + 100 + r,
            )
            cpu_times.append(cpu_last["elapsed_ms"])
        cpu_ms = float(np.median(cpu_times))
        cpu_rps = float(n_restarts / max(cpu_ms / 1000.0, 1e-9))
        return {
            "n_vars": int(n_vars),
            "n_restarts": int(n_restarts),
            "steps": int(steps),
            "device": "cpu(numpy)",
            "gpu_elapsed_ms": cpu_ms,
            "cpu_elapsed_ms": cpu_ms,
            "gpu_restarts_per_sec": cpu_rps,
            "cpu_restarts_per_sec": cpu_rps,
            "speedup": 1.0,
            "gpu_best_energy": float(cpu_last["best_energy"]),
            "cpu_best_energy": float(cpu_last["best_energy"]),
            "gpu_clamp_error": float(cpu_last["clamp_error"]),
            "cpu_clamp_error": float(cpu_last["clamp_error"]),
            "mlx_available": False,
        }

def benchmark_gpu_vs_cpu(
    n_vars: int = 64,
    n_restarts: int = 128,
    steps: int = 40,
    *,
    dt: float = 0.12,
    gamma: float = 0.2,
    seed: int = 0,
    repeats: int = 5,
) -> dict[str, Any]:
    """Module-level convenience wrapper for ``MlxParallelEgmKernel.benchmark_gpu_vs_cpu``."""
    kernel = MlxParallelEgmKernel(prefer_gpu=HAS_MLX)
    return kernel.benchmark_gpu_vs_cpu(
        n_vars=n_vars,
        n_restarts=n_restarts,
        steps=steps,
        dt=dt,
        gamma=gamma,
        seed=seed,
        repeats=repeats,
    )

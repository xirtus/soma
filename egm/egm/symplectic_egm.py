"""Damped Symplectic / Hamiltonian EGM Settling (Wave 28).

Replaces first-order gradient descent settling with a damped Stormer-Verlet /
Leapfrog Hamiltonian integrator:

    dx/dt = p
    dp/dt = -grad E(x) - gamma * p

using a symmetric conformal splitting (half-damping -> half-kick -> full-drift
-> half-kick -> half-damping) combined with O'Donoghue-Candes adaptive momentum
restart whenever momentum opposes the negative gradient (<p, -grad E(x)> < 0).

This accelerates relaxation across frustrated non-convex multi-well relational
constraint landscapes while suppressing overshoot and preserving numerical
stability.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

EnergyAndGradFn = Callable[[np.ndarray], tuple[float, np.ndarray]]


class SymplecticSettler:
    """Damped Stormer-Verlet / Leapfrog Hamiltonian settler with adaptive restart.

    Integrates the damped Hamiltonian system
        dx/dt = p,  dp/dt = -grad E(x) - gamma * p
    using a second-order conformal symplectic splitting (exact exponential
    damping wrapped symmetrically around the Stormer-Verlet kick-drift-kick
    step). When ``adaptive_restart`` is enabled, momentum is reset to zero
    whenever ``<p, -grad E(x)> < 0`` (O'Donoghue & Candes, 2015).
    """

    def __init__(
        self,
        dt: float = 0.15,
        gamma: float = 0.25,
        adaptive_restart: bool = True,
        max_grad_norm: float | None = None,
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if max_grad_norm is not None and max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")

        self.dt = float(dt)
        self.gamma = float(gamma)
        self.adaptive_restart = bool(adaptive_restart)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)

    def _clip_grad(self, grad: np.ndarray) -> np.ndarray:
        if self.max_grad_norm is None:
            return grad
        norm = float(np.linalg.norm(grad))
        if norm > self.max_grad_norm and norm > 0.0:
            return grad * (self.max_grad_norm / norm)
        return grad

    def step(
        self,
        x: np.ndarray,
        p: np.ndarray,
        grad: np.ndarray,
        energy_and_grad: EnergyAndGradFn,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]:
        """Perform one damped Stormer-Verlet / Leapfrog step.

        Returns ``(x_next, p_next, energy_next, grad_next, restarted)``.
        """
        dt = self.dt
        half_damp = math.exp(-0.5 * self.gamma * dt)

        g = self._clip_grad(grad)
        restarted = False
        if self.adaptive_restart and float(np.dot(p, -g)) < 0.0:
            p = np.zeros_like(p)
            restarted = True

        # Symmetric conformal Stormer-Verlet (damped Leapfrog):
        # half-damping -> half-kick -> full-drift -> half-kick -> half-damping
        p_half = half_damp * p - 0.5 * dt * g
        x_next = x + dt * p_half
        e_next_raw, g_next_raw = energy_and_grad(x_next)
        e_next = float(e_next_raw)
        g_next = np.asarray(g_next_raw, dtype=np.float64)
        g_next_eff = self._clip_grad(g_next)

        p_next = half_damp * (p_half - 0.5 * dt * g_next_eff)
        return x_next, p_next, e_next, g_next, restarted

    def settle(
        self,
        x0: np.ndarray,
        energy_and_grad: EnergyAndGradFn,
        *,
        steps: int = 60,
        p0: np.ndarray | None = None,
        target_energy: float | None = None,
    ) -> dict[str, Any]:
        """Relax ``x0`` on ``energy_and_grad`` for ``steps`` Leapfrog iterations."""
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")

        x = np.array(x0, dtype=np.float64, copy=True)
        if p0 is None:
            p = np.zeros_like(x)
        else:
            p = np.array(p0, dtype=np.float64, copy=True)
            if p.shape != x.shape:
                raise ValueError(f"p0 shape {p.shape} does not match x0 shape {x.shape}")

        e0_raw, g_raw = energy_and_grad(x)
        e = float(e0_raw)
        g = np.asarray(g_raw, dtype=np.float64)

        energies: list[float] = [e]
        ke0 = 0.5 * float(np.dot(p, p))
        hamiltonians: list[float] = [e + ke0]
        restarts = 0
        steps_to_target: int | None = None
        if target_energy is not None and e <= target_energy:
            steps_to_target = 0

        finite = bool(
            math.isfinite(e) and np.all(np.isfinite(x)) and np.all(np.isfinite(p)) and np.all(np.isfinite(g))
        )

        for k in range(1, steps + 1):
            x, p, e, g, restarted = self.step(x, p, g, energy_and_grad)
            if restarted:
                restarts += 1
            ke = 0.5 * float(np.dot(p, p))
            energies.append(e)
            hamiltonians.append(e + ke)

            if steps_to_target is None and target_energy is not None and e <= target_energy:
                steps_to_target = k

            if not (
                math.isfinite(e)
                and np.all(np.isfinite(x))
                and np.all(np.isfinite(p))
                and np.all(np.isfinite(g))
            ):
                finite = False
                break

        ke_final = 0.5 * float(np.dot(p, p))
        grad_norm = float(np.linalg.norm(g)) if np.all(np.isfinite(g)) else float("nan")
        converged = (
            (steps_to_target is not None)
            if target_energy is not None
            else (finite and grad_norm < 1e-4)
        )

        return {
            "x": x,
            "p": p,
            "energy": e,
            "initial_energy": energies[0],
            "kinetic_energy": ke_final,
            "hamiltonian": e + ke_final,
            "energies": energies,
            "hamiltonians": hamiltonians,
            "grad_norm": grad_norm,
            "restarts": restarts,
            "steps": len(energies) - 1,
            "steps_to_target": steps_to_target,
            "converged": converged,
            "finite": finite,
        }


def settle_gd(
    x0: np.ndarray,
    energy_and_grad: EnergyAndGradFn,
    *,
    steps: int = 60,
    lr: float = 0.05,
    target_energy: float | None = None,
) -> dict[str, Any]:
    """Vanilla first-order gradient descent settling baseline."""
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")

    x = np.array(x0, dtype=np.float64, copy=True)
    e0_raw, g_raw = energy_and_grad(x)
    e = float(e0_raw)
    g = np.asarray(g_raw, dtype=np.float64)

    energies: list[float] = [e]
    steps_to_target: int | None = None
    if target_energy is not None and e <= target_energy:
        steps_to_target = 0

    finite = bool(math.isfinite(e) and np.all(np.isfinite(x)) and np.all(np.isfinite(g)))

    for k in range(1, steps + 1):
        x = x - lr * g
        e_raw, g_raw = energy_and_grad(x)
        e = float(e_raw)
        g = np.asarray(g_raw, dtype=np.float64)
        energies.append(e)

        if steps_to_target is None and target_energy is not None and e <= target_energy:
            steps_to_target = k

        if not (math.isfinite(e) and np.all(np.isfinite(x)) and np.all(np.isfinite(g))):
            finite = False
            break

    grad_norm = float(np.linalg.norm(g)) if np.all(np.isfinite(g)) else float("nan")
    converged = (
        (steps_to_target is not None)
        if target_energy is not None
        else (finite and grad_norm < 1e-4)
    )

    return {
        "x": x,
        "energy": e,
        "initial_energy": energies[0],
        "energies": energies,
        "grad_norm": grad_norm,
        "steps": len(energies) - 1,
        "steps_to_target": steps_to_target,
        "converged": converged,
        "finite": finite,
    }


def settle_symplectic(
    x0: np.ndarray,
    energy_and_grad: EnergyAndGradFn,
    *,
    steps: int = 60,
    dt: float = 0.15,
    gamma: float = 0.25,
    adaptive_restart: bool = True,
    target_energy: float | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for damped Stormer-Verlet / Leapfrog settling."""
    settler = SymplecticSettler(
        dt=dt,
        gamma=gamma,
        adaptive_restart=adaptive_restart,
    )
    return settler.settle(
        x0,
        energy_and_grad,
        steps=steps,
        target_energy=target_energy,
    )


def make_nonconvex_constraint_energy(
    n_vars: int,
    rng: np.random.Generator,
    *,
    well_weight: float = 0.65,
    quad_weight: float = 0.25,
    repulsion_weight: float = 0.35,
    repulsion_sigma: float = 0.6,
) -> EnergyAndGradFn:
    """Build a frustrated non-convex multi-well relational constraint energy.

    Combines three terms mimicking loopy discrete-continuous EGM settling:
      1. Quartic double-well potential: ``(alpha/4) * sum_i (x_i^2 - 1)^2``
         encouraging discrete {-1, +1} assignments.
      2. Frustrated signed relational quadratic couplings:
         ``0.5 * x^T L_s x + b^T x`` over a loopy graph (ring + random chords
         with mixed attractive/repulsive signs creating frustrated cycles).
      3. Smooth pairwise Gaussian repulsion on conflicting variable pairs:
         ``(beta/2) * sum_{(i,j) in R} exp(-(x_i - x_j)^2 / (2 * sigma^2))``.
    """
    if n_vars < 3:
        raise ValueError(f"n_vars must be >= 3, got {n_vars}")

    # Build a loopy signed relational graph (ring + random chords) with frustration.
    signed_laplacian = np.zeros((n_vars, n_vars), dtype=np.float64)
    edges: list[tuple[int, int, float, float]] = []

    # Ring backbone with deterministic frustration (at least one negative edge).
    for i in range(n_vars):
        j = (i + 1) % n_vars
        sign = -1.0 if (i % 3 == 0) else 1.0
        weight = float(rng.uniform(0.6, 1.4))
        edges.append((i, j, sign, weight))

    # Add loopy chordal constraints (2 * n_vars extra edges).
    n_chords = max(n_vars, 2 * n_vars)
    for _ in range(n_chords):
        i = int(rng.integers(0, n_vars))
        j = int(rng.integers(0, n_vars - 1))
        if j >= i:
            j += 1
        sign = -1.0 if rng.random() < 0.45 else 1.0
        weight = float(rng.uniform(0.3, 1.0))
        edges.append((i, j, sign, weight))

    for i, j, sign, w in edges:
        signed_laplacian[i, i] += w
        signed_laplacian[j, j] += w
        signed_laplacian[i, j] -= sign * w
        signed_laplacian[j, i] -= sign * w

    # Scale quadratic term so its spectral norm stays moderate across n_vars.
    max_diag = float(np.max(np.diag(signed_laplacian)))
    if max_diag > 0.0:
        signed_laplacian *= (4.0 * quad_weight) / max_diag

    # Small unary preference field breaking exact Z2 symmetry.
    unary_bias = rng.normal(0.0, 0.12, size=n_vars)

    # Conflicting pairs for smooth pairwise repulsion.
    n_rep = max(n_vars, int(1.5 * n_vars))
    rep_i = np.empty(n_rep, dtype=np.intp)
    rep_j = np.empty(n_rep, dtype=np.intp)
    for k in range(n_rep):
        i = int(rng.integers(0, n_vars))
        j = int(rng.integers(0, n_vars - 1))
        if j >= i:
            j += 1
        rep_i[k] = i
        rep_j[k] = j

    inv_two_sigma2 = 1.0 / (2.0 * repulsion_sigma * repulsion_sigma)
    inv_sigma2 = 1.0 / (repulsion_sigma * repulsion_sigma)

    def energy_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        xv = np.asarray(x, dtype=np.float64)

        # 1. Quartic double-well: (well_weight / 4) * sum (x^2 - 1)^2
        x2_minus_1 = xv * xv - 1.0
        e_well = 0.25 * well_weight * float(np.dot(x2_minus_1, x2_minus_1))
        g_well = well_weight * xv * x2_minus_1

        # 2. Frustrated relational quadratic coupling + unary bias
        lx = signed_laplacian @ xv
        e_quad = 0.5 * float(np.dot(xv, lx)) + float(np.dot(unary_bias, xv))
        g_quad = lx + unary_bias

        # 3. Smooth pairwise Gaussian repulsion
        diff = xv[rep_i] - xv[rep_j]
        kernel = np.exp(-(diff * diff) * inv_two_sigma2)
        e_rep = 0.5 * repulsion_weight * float(np.sum(kernel))

        # d/dx_i [0.5 * beta * exp(-diff^2 / (2 sigma^2))] = -0.5 * beta / sigma^2 * diff * kernel
        force = -0.5 * repulsion_weight * inv_sigma2 * diff * kernel
        g_rep = np.zeros_like(xv)
        np.add.at(g_rep, rep_i, force)
        np.add.at(g_rep, rep_j, -force)

        return e_well + e_quad + e_rep, g_well + g_quad + g_rep

    return energy_and_grad


def benchmark_on_nonconvex_constraints(
    n_vars: int = 24,
    n_trials: int = 20,
    steps: int = 50,
    seed: int = 0,
    *,
    gd_lr: float = 0.05,
    dt: float = 0.15,
    gamma: float = 0.25,
    adaptive_restart: bool = True,
) -> dict[str, Any]:
    """Compare vanilla GD vs damped Symplectic Leapfrog on frustrated constraints.

    For each trial, builds a fresh frustrated non-convex multi-well relational
    constraint energy and starts both solvers from the exact same continuous
    initialization ``x0``. Measures mean final energy at equal step budget
    ``steps``, mean steps to reach the trial target energy (set to the final
    energy achieved by vanilla GD, so ``gd_steps_to_target`` reflects the steps
    GD needs to reach its own terminal basin while ``symplectic_steps_to_target``
    measures how many steps Symplectic Leapfrog needs to match or beat it), and
    the resulting ``speedup_ratio``.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    rng = np.random.default_rng(seed)

    gd_final_energies: list[float] = []
    sym_final_energies: list[float] = []
    gd_steps_list: list[int] = []
    sym_steps_list: list[int] = []
    total_restarts = 0
    all_finite = True

    for _ in range(n_trials):
        energy_and_grad = make_nonconvex_constraint_energy(n_vars, rng)
        # Continuous initialization near the ambiguous origin/saddle manifold.
        x0 = rng.normal(0.0, 0.35, size=n_vars)

        gd_res = settle_gd(x0, energy_and_grad, steps=steps, lr=gd_lr)
        # Target energy: 99% of the energy reduction achieved by GD within `steps`
        # (equivalently gd_final + 1% of (e0 - gd_final)), giving a fair target
        # reachable by both solvers so step counts are directly comparable.
        e0 = gd_res["initial_energy"]
        gd_final = gd_res["energy"]
        target = gd_final + 0.01 * max(e0 - gd_final, 0.0)

        sym_res = settle_symplectic(
            x0,
            energy_and_grad,
            steps=steps,
            dt=dt,
            gamma=gamma,
            adaptive_restart=adaptive_restart,
            target_energy=target,
        )

        # Compute GD's first step hitting `target`.
        gd_hit = steps
        for idx, val in enumerate(gd_res["energies"]):
            if val <= target:
                gd_hit = idx
                break

        sym_hit = sym_res["steps_to_target"]
        if sym_hit is None:
            sym_hit = steps

        gd_final_energies.append(gd_final)
        sym_final_energies.append(sym_res["energy"])
        gd_steps_list.append(gd_hit)
        sym_steps_list.append(sym_hit)
        total_restarts += int(sym_res["restarts"])
        all_finite = all_finite and bool(gd_res["finite"]) and bool(sym_res["finite"])

    gd_mean_energy = float(np.mean(gd_final_energies))
    symplectic_mean_energy = float(np.mean(sym_final_energies))
    gd_steps_to_target = float(np.mean(gd_steps_list))
    symplectic_steps_to_target = float(np.mean(sym_steps_list))
    speedup_ratio = (
        gd_steps_to_target / symplectic_steps_to_target
        if symplectic_steps_to_target > 0.0
        else float("inf")
    )

    return {
        "gd_mean_energy": gd_mean_energy,
        "symplectic_mean_energy": symplectic_mean_energy,
        "gd_steps_to_target": gd_steps_to_target,
        "symplectic_steps_to_target": symplectic_steps_to_target,
        "speedup_ratio": speedup_ratio,
        "n_vars": int(n_vars),
        "n_trials": int(n_trials),
        "steps": int(steps),
        "mean_restarts": total_restarts / float(n_trials),
        "all_finite": all_finite,
    }


__all__ = [
    "SymplecticSettler",
    "settle_gd",
    "settle_symplectic",
    "make_nonconvex_constraint_energy",
    "benchmark_on_nonconvex_constraints",
]

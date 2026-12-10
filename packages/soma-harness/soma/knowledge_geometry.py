# SPDX-License-Identifier: GPL-3.0-or-later
"""Knowledge Geometry for Soma: UFO compressibility and Fisher nullspace gating.

Implements two complementary geometric primitives for Weight-Space Programming
(arXiv:2611.21885) organ synthesis and collateral-bounded editing:

1. **UFO (Unified Factored Organizer) Compressibility** (Sean Pedersen):
   Measures how cleanly a weight delta ``ΔW`` or activation matrix ``H``
   factors through a low-rank bottleneck using truncated SVD fidelity,
   Roy & Vetterli spectral-entropy effective rank, spectral concentration,
   sparsity, and a fast 2-layer ``UFOBottleneckAutoencoder``.

2. **Diagonal Fisher & Activation-Sensitivity Nullspace Projector**:
   Constructs a localized ``FisherSensitivityMask`` from unrelated reference
   activations ``H_prot`` (capturing both diagonal feature sensitivity and the
   top-k protected subspace basis ``U_prot``), estimates collateral disturbance
   without running full benchmark evaluations, projects proposed weight edits
   into the orthogonal nullspace, and gates edits via ``gate_weight_edit``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

_EPS = 1e-12


def _as_2d_float64(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    """Validate and coerce an input array to a finite 2D float64 matrix."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _roy_vetterli_effective_rank(singular_values: np.ndarray) -> float:
    """Compute Roy & Vetterli (2007) spectral-entropy effective rank."""
    s_pos = singular_values[singular_values > _EPS]
    if s_pos.size == 0:
        return 0.0
    probs = s_pos / np.sum(s_pos)
    entropy = float(-np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


@dataclass(frozen=True)
class GeometryReport:
    """Geometric disentanglement and compressibility metrics for a matrix."""

    ufo_compressibility: float
    effective_rank: float
    spectral_concentration: float
    sparsity_ratio: float
    overall_score: float


class UFOBottleneckAutoencoder:
    """Lightweight 2-layer numpy linear/tanh bottleneck autoencoder.

    Used as a fast proxy for UFO bottleneck regularization quality on a weight
    delta ``ΔW`` or activation matrix ``H``.
    """

    def __init__(
        self,
        input_dim: int,
        bottleneck_dim: int = 8,
        seed: int = 0,
    ) -> None:
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(min(bottleneck_dim, input_dim))
        self._rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(self.input_dim)
        self.W_enc: np.ndarray = self._rng.normal(
            0.0, scale, size=(self.input_dim, self.bottleneck_dim)
        )
        self.b_enc: np.ndarray = np.zeros(self.bottleneck_dim, dtype=np.float64)
        self.W_dec: np.ndarray = self._rng.normal(
            0.0, scale, size=(self.bottleneck_dim, self.input_dim)
        )
        self.b_dec: np.ndarray = np.zeros(self.input_dim, dtype=np.float64)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Project input rows into the tanh bottleneck latent space."""
        arr = _as_2d_float64(x, name="x")
        return np.tanh(arr @ self.W_enc + self.b_enc)

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Reconstruct input space from bottleneck latent coordinates."""
        arr = _as_2d_float64(z, name="z")
        return arr @ self.W_dec + self.b_dec

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run encoder followed by decoder."""
        return self.decode(self.encode(x))

    def fit(
        self,
        x: np.ndarray,
        steps: int = 8,
        lr: float = 0.05,
        ridge: float = 1e-6,
    ) -> "UFOBottleneckAutoencoder":
        """Initialize via truncated SVD and refine with quick gradient steps."""
        arr = _as_2d_float64(x, name="x")
        if arr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected x with {self.input_dim} columns, got {arr.shape[1]}"
            )
        norm = float(np.linalg.norm(arr, ord="fro"))
        if norm <= _EPS:
            self.W_enc.fill(0.0)
            self.b_enc.fill(0.0)
            self.W_dec.fill(0.0)
            self.b_dec.fill(0.0)
            return self

        row_norms = np.linalg.norm(arr, axis=1)
        max_row_norm = float(np.max(row_norms))
        scale = max(max_row_norm, _EPS)

        # SVD initialization places encoder outputs in the linear regime of tanh.
        _, s, vt = np.linalg.svd(arr / scale, full_matrices=False)
        k = min(self.bottleneck_dim, vt.shape[0])
        active_k = int(np.sum(s[:k] > _EPS))
        v_k = vt[:active_k, :]

        self.W_enc.fill(0.0)
        if active_k > 0:
            self.W_enc[:, :active_k] = (0.1 / scale) * v_k.T
        self.b_enc.fill(0.0)
        self.b_dec.fill(0.0)

        # Closed-form ridge solve for decoder weights given initial latent codes.
        z = self.encode(arr)
        gram = z.T @ z + (ridge * 1e-3) * np.eye(self.bottleneck_dim, dtype=np.float64)
        self.W_dec = np.linalg.solve(gram, z.T @ arr)

        best_loss = float(np.sum((arr - self.forward(arr)) ** 2))
        n_samples = float(arr.shape[0])
        inv_norm_sq = 1.0 / max(norm * norm, _EPS)
        enc_lr = lr / max(scale, 1.0)
        for _ in range(max(0, int(steps))):
            pre = arr @ self.W_enc + self.b_enc
            z = np.tanh(pre)
            x_hat = z @ self.W_dec + self.b_dec
            err = x_hat - arr

            grad_dec = (z.T @ err) * inv_norm_sq
            grad_b_dec = np.mean(err, axis=0) * 0.1
            grad_z = (err @ self.W_dec.T) * inv_norm_sq
            grad_pre = grad_z * (1.0 - z * z)
            grad_enc = arr.T @ grad_pre
            grad_b_enc = np.sum(grad_pre, axis=0) / max(n_samples, 1.0)

            cand_w_dec = self.W_dec - lr * np.clip(grad_dec, -1.0, 1.0)
            cand_b_dec = self.b_dec - lr * np.clip(grad_b_dec, -1.0, 1.0)
            cand_w_enc = self.W_enc - enc_lr * np.clip(grad_enc, -1.0, 1.0)
            cand_b_enc = self.b_enc - enc_lr * np.clip(grad_b_enc, -1.0, 1.0)

            cand_x_hat = np.tanh(arr @ cand_w_enc + cand_b_enc) @ cand_w_dec + cand_b_dec
            cand_loss = float(np.sum((arr - cand_x_hat) ** 2))
            if cand_loss <= best_loss:
                self.W_dec = cand_w_dec
                self.b_dec = cand_b_dec
                self.W_enc = cand_w_enc
                self.b_enc = cand_b_enc
                best_loss = cand_loss
            else:
                lr *= 0.5
                enc_lr *= 0.5

        return self

    def reconstruction_fidelity(self, x: np.ndarray) -> float:
        """Compute normalized Frobenius reconstruction fidelity in [0, 1]."""
        arr = _as_2d_float64(x, name="x")
        norm = float(np.linalg.norm(arr, ord="fro"))
        if norm <= _EPS:
            return 0.0
        err = arr - self.forward(arr)
        rel_err = float(np.linalg.norm(err, ord="fro")) / (norm + _EPS)
        return float(np.clip(1.0 - rel_err, 0.0, 1.0))


def ufo_compressibility_score(
    matrix: np.ndarray,
    bottleneck_rank: int = 8,
    *,
    use_autoencoder: bool = True,
    ae_steps: int = 8,
    sparsity_tol: float = 1e-3,
) -> GeometryReport:
    """Score how cleanly ``matrix`` compresses through a low-rank UFO bottleneck.

    Combines truncated-SVD reconstruction fidelity, optional 2-layer
    ``UFOBottleneckAutoencoder`` fidelity, normalized Roy & Vetterli effective
    rank compactness, spectral concentration, and entrywise sparsity.
    """
    if bottleneck_rank <= 0:
        raise ValueError(f"bottleneck_rank must be positive, got {bottleneck_rank}")

    mat = _as_2d_float64(matrix, name="matrix")
    frob_norm = float(np.linalg.norm(mat, ord="fro"))
    if frob_norm <= _EPS:
        return GeometryReport(
            ufo_compressibility=0.0,
            effective_rank=0.0,
            spectral_concentration=0.0,
            sparsity_ratio=1.0,
            overall_score=0.0,
        )

    s = np.linalg.svd(mat, compute_uv=False)
    min_dim = min(mat.shape)
    k = min(int(bottleneck_rank), len(s))

    effective_rank = _roy_vetterli_effective_rank(s)
    total_energy = float(np.sum(s * s))
    topk_energy = float(np.sum(s[:k] * s[:k]))
    spectral_concentration = float(np.clip(topk_energy / (total_energy + _EPS), 0.0, 1.0))

    residual_energy = max(total_energy - topk_energy, 0.0)
    svd_fidelity = float(
        np.clip(1.0 - np.sqrt(residual_energy) / (np.sqrt(total_energy) + _EPS), 0.0, 1.0)
    )

    if use_autoencoder:
        ae = UFOBottleneckAutoencoder(input_dim=mat.shape[1], bottleneck_dim=k)
        ae.fit(mat, steps=ae_steps)
        ae_fidelity = ae.reconstruction_fidelity(mat)
        bottleneck_fidelity = 0.6 * svd_fidelity + 0.4 * ae_fidelity
    else:
        bottleneck_fidelity = svd_fidelity

    if min_dim <= 1:
        rank_compactness = 1.0
    else:
        rank_compactness = float(
            np.clip(1.0 - (effective_rank - 1.0) / float(min_dim - 1), 0.0, 1.0)
        )

    max_abs = float(np.max(np.abs(mat)))
    sparsity_ratio = float(np.mean(np.abs(mat) <= sparsity_tol * (max_abs + _EPS)))

    ufo_compressibility = float(
        np.clip(
            0.50 * bottleneck_fidelity
            + 0.30 * rank_compactness
            + 0.20 * spectral_concentration,
            0.0,
            1.0,
        )
    )
    overall_score = float(
        np.clip(0.85 * ufo_compressibility + 0.15 * sparsity_ratio, 0.0, 1.0)
    )

    return GeometryReport(
        ufo_compressibility=ufo_compressibility,
        effective_rank=effective_rank,
        spectral_concentration=spectral_concentration,
        sparsity_ratio=sparsity_ratio,
        overall_score=overall_score,
    )


class FisherSensitivityMask:
    """Diagonal Fisher & activation-sensitivity nullspace projector.

    Extracts both diagonal feature sensitivity and the top-k orthonormal basis
    ``U_prot`` from unrelated reference activations ``H_prot`` so proposed weight
    edits ``ΔW`` can be scored and projected into a collateral-bounded subspace.
    """

    def __init__(
        self,
        protected_activations: np.ndarray,
        fisher_diag: np.ndarray,
        u_prot: np.ndarray,
        singular_values: np.ndarray,
        damping: float = 1e-4,
    ) -> None:
        self.protected_activations = protected_activations
        self.fisher_diag = fisher_diag
        self.U_prot = u_prot
        self.singular_values = singular_values
        self.damping = float(damping)
        self.feature_dim = int(protected_activations.shape[1])
        self.top_k_protected = int(u_prot.shape[1])
        self._sigma_max = float(singular_values[0]) if singular_values.size > 0 else 0.0

    @classmethod
    def from_activations(
        cls,
        protected_activations: np.ndarray,
        top_k_protected: int = 16,
        damping: float = 1e-4,
    ) -> "FisherSensitivityMask":
        """Build a mask from reference activations ``H_prot`` of shape ``(n, d)``."""
        if top_k_protected < 0:
            raise ValueError(
                f"top_k_protected must be non-negative, got {top_k_protected}"
            )
        if damping <= 0.0:
            raise ValueError(f"damping must be positive, got {damping}")

        h_prot = _as_2d_float64(protected_activations, name="protected_activations")
        # Diagonal empirical Fisher sensitivity (squared activation energy + variance).
        sq_energy = np.mean(h_prot * h_prot, axis=0)
        feat_var = np.var(h_prot, axis=0)
        fisher_diag = 0.5 * (sq_energy + feat_var) + float(damping)

        _, s, vt = np.linalg.svd(h_prot, full_matrices=False)
        nonzero_rank = int(np.sum(s > _EPS))
        k = min(int(top_k_protected), nonzero_rank, vt.shape[0])
        u_prot = vt[:k, :].T if k > 0 else np.zeros((h_prot.shape[1], 0), dtype=np.float64)

        return cls(
            protected_activations=h_prot,
            fisher_diag=fisher_diag,
            u_prot=u_prot,
            singular_values=s,
            damping=damping,
        )

    def _validate_delta(self, delta_w: np.ndarray) -> np.ndarray:
        arr = _as_2d_float64(delta_w, name="delta_w")
        if arr.shape[1] != self.feature_dim:
            raise ValueError(
                f"delta_w input dimension {arr.shape[1]} does not match "
                f"protected feature dimension {self.feature_dim}"
            )
        return arr

    def estimate_collateral_impact(self, delta_w: np.ndarray) -> float:
        """Estimate normalized disturbance on protected reference activations in [0, 1].

        Computes ``||ΔW @ H_prot.T||_F / (||ΔW||_F * sigma_max(H_prot) + eps)``
        without running downstream benchmark evaluations.
        """
        dw = self._validate_delta(delta_w)
        dw_norm = float(np.linalg.norm(dw, ord="fro"))
        if dw_norm <= _EPS or self._sigma_max <= _EPS:
            return 0.0

        disturbance = dw @ self.protected_activations.T
        disturbance_norm = float(np.linalg.norm(disturbance, ord="fro"))
        impact = disturbance_norm / (dw_norm * self._sigma_max + _EPS)
        return float(np.clip(impact, 0.0, 1.0))

    def fisher_weighted_norm(self, delta_w: np.ndarray) -> float:
        """Compute normalized diagonal Fisher-weighted Frobenius sensitivity in [0, 1]."""
        dw = self._validate_delta(delta_w)
        dw_sq_norm = float(np.sum(dw * dw))
        if dw_sq_norm <= _EPS:
            return 0.0
        max_fisher = float(np.max(self.fisher_diag))
        if max_fisher <= _EPS:
            return 0.0
        f_norm = self.fisher_diag / max_fisher
        weighted = float(np.sum((dw * dw) * f_norm[np.newaxis, :]))
        return float(np.clip(np.sqrt(weighted / (dw_sq_norm + _EPS)), 0.0, 1.0))

    def project_delta_to_nullspace(
        self,
        delta_w: np.ndarray,
        strength: float = 1.0,
        *,
        use_fisher_scaling: bool = False,
    ) -> np.ndarray:
        """Project ``ΔW`` orthogonally away from ``U_prot``.

        Optionally applies inverse diagonal Fisher sensitivity weighting before
        final orthogonal projection so the returned edit remains localized and
        collateral-bounded while preserving orthogonal target directions.
        """
        if not (0.0 <= strength <= 1.0):
            raise ValueError(f"strength must be in [0, 1], got {strength}")

        dw = self._validate_delta(delta_w).copy()
        if use_fisher_scaling:
            max_f = float(np.max(self.fisher_diag))
            if max_f > _EPS:
                f_rel = self.fisher_diag / max_f
                inv_scale = 1.0 / (1.0 + strength * f_rel)
                dw = dw * inv_scale[np.newaxis, :]

        if self.U_prot.shape[1] == 0 or strength == 0.0:
            return dw

        prot_component = (dw @ self.U_prot) @ self.U_prot.T
        return dw - float(strength) * prot_component

    def gate_weight_edit(
        self,
        delta_w: np.ndarray,
        max_collateral: float = 0.15,
        min_ufo_score: float = 0.5,
        *,
        bottleneck_rank: int = 8,
        strength: float = 1.0,
        use_fisher_scaling: bool = False,
        min_retention_ratio: float = 1e-3,
    ) -> dict[str, Any]:
        """Project and gate a proposed weight edit for localized, reversible updates.

        Returns a verdict dict containing ``accepted``, ``projected_delta``,
        ``collateral_before``, ``collateral_after``, ``geometry``,
        ``retention_ratio``, and ``reason``.
        """
        dw = self._validate_delta(delta_w)
        orig_norm = float(np.linalg.norm(dw, ord="fro"))
        collateral_before = self.estimate_collateral_impact(dw)

        projected_delta = self.project_delta_to_nullspace(
            dw, strength=strength, use_fisher_scaling=use_fisher_scaling
        )
        proj_norm = float(np.linalg.norm(projected_delta, ord="fro"))
        retention_ratio = (
            float(proj_norm / (orig_norm + _EPS)) if orig_norm > _EPS else 0.0
        )

        collateral_after = self.estimate_collateral_impact(projected_delta)
        geometry = ufo_compressibility_score(
            projected_delta, bottleneck_rank=bottleneck_rank
        )

        reasons: list[str] = []
        if orig_norm <= _EPS or retention_ratio < min_retention_ratio:
            reasons.append("projected_delta_collapsed")
        if collateral_after > max_collateral:
            reasons.append(
                f"collateral_after {collateral_after:.4f} > max_collateral {max_collateral:.4f}"
            )
        if geometry.overall_score < min_ufo_score:
            reasons.append(
                f"ufo_overall_score {geometry.overall_score:.4f} < min_ufo_score {min_ufo_score:.4f}"
            )

        accepted = len(reasons) == 0
        reason = "accepted" if accepted else "; ".join(reasons)

        return {
            "accepted": accepted,
            "projected_delta": projected_delta,
            "collateral_before": collateral_before,
            "collateral_after": collateral_after,
            "geometry": geometry,
            "retention_ratio": retention_ratio,
            "reason": reason,
        }


__all__ = [
    "GeometryReport",
    "UFOBottleneckAutoencoder",
    "ufo_compressibility_score",
    "FisherSensitivityMask",
]

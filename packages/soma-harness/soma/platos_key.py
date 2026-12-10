# SPDX-License-Identifier: GPL-3.0-or-later
"""Plato's Key: linear and orthogonal cross-Spine alignment for Soma.

Provides :class:`PlatosKey`, a lightweight, geometry-preserving, portable
linear transform ``P_align`` that translates existing organ embeddings, JEPA
latents, and Holographic VSA vectors from an older Spine onto a newer Spine
without retraining or re-earning organs.
"""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .util import atomic_write

PLATOS_KEY_FORMAT = "soma.platos_key/0.1"
WEIGHTS_FILENAME = "platos_key.safetensors"
MANIFEST_FILENAME = "manifest.toml"

DEFAULT_ANCHOR_PROMPTS: list[str] = [
    # Math
    "Prove that the square root of 2 is irrational by contradiction.",
    "Compute the eigenvalues and eigenvectors of a 2x2 symmetric real matrix.",
    "State Bayes theorem and contrast prior, likelihood, and posterior terms.",
    "Solve the linear recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0=1, a_1=2.",
    "Explain gradient descent with momentum and why it dampens oscillations.",
    "Derive the orthogonal Procrustes solution via singular value decomposition.",
    # Rust / Python code
    "Write a Rust function that parses a TOML manifest and returns a Result.",
    "Explain Rust lifetimes, borrowing rules, and zero-cost abstractions.",
    "Implement binary search in Python with explicit loop invariants.",
    "Write an async Python producer-consumer queue using asyncio primitives.",
    "Compare lock-free ring buffers against mutex-guarded queues in Rust.",
    "Explain Python descriptors and how property decorators dispatch attribute access.",
    # Systems architecture
    "Design a content-addressed storage layout using SHA-256 digests.",
    "Describe copy-on-write B-trees for atomic snapshot persistence.",
    "Explain how residual streams carry superposition features across transformer layers.",
    "Compare LoRA low-rank adapters against full fine-tuning memory budgets.",
    "Describe vector symbolic architectures and holographic reduced representations.",
    "Explain JEPA latent prediction compared to token-level reconstruction.",
    # Reasoning
    "Trace an off-by-one boundary defect in a sliding window parser.",
    "Evaluate trade-offs between eventual consistency and linearizability.",
    "Identify hidden assumptions in a distributed consensus protocol.",
    "Construct a minimal reproducing test case for an ordering race condition.",
    "Explain why dimensional analysis catches unit mismatches before execution.",
    "Compare inductive and deductive reasoning in formal software verification.",
]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return mean row-wise cosine similarity between ``a`` and ``b``."""
    a_f64 = np.asarray(a, dtype=np.float64)
    b_f64 = np.asarray(b, dtype=np.float64)
    if a_f64.ndim == 1:
        a_f64 = a_f64[None, :]
    if b_f64.ndim == 1:
        b_f64 = b_f64[None, :]
    a_norm = np.linalg.norm(a_f64, axis=-1, keepdims=True)
    b_norm = np.linalg.norm(b_f64, axis=-1, keepdims=True)
    denom = np.maximum(a_norm * b_norm, 1e-12)
    per_row = np.sum(a_f64 * b_f64, axis=-1) / denom[:, 0]
    return float(np.mean(per_row))


def _fit_procrustes(xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
    """Compute exact orthogonal Procrustes transform ``U @ Vt`` for centered pairs."""
    cross_cov = xc.T @ yc
    u, _singular_values, vt = np.linalg.svd(cross_cov, full_matrices=False)
    return u @ vt


def _fit_ridge(xc: np.ndarray, yc: np.ndarray, ridge_lambda: float) -> np.ndarray:
    """Compute closed-form ridge regression using primal or dual form."""
    n_anchors, source_dim = xc.shape
    reg = float(ridge_lambda)
    if n_anchors < source_dim:
        gram = xc @ xc.T
        gram[np.diag_indices(n_anchors)] += reg
        dual_coeff = np.linalg.solve(gram, yc)
        return xc.T @ dual_coeff

    cov = xc.T @ xc
    cov[np.diag_indices(source_dim)] += reg
    return np.linalg.solve(cov, xc.T @ yc)


def _solve_alignment(
    x: np.ndarray,
    y: np.ndarray,
    resolved_method: str,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center anchor matrices and solve for ``(weight, source_mean, target_mean)``."""
    source_mean = np.mean(x, axis=0)
    target_mean = np.mean(y, axis=0)
    xc = x - source_mean
    yc = y - target_mean

    if resolved_method == "procrustes":
        weight = _fit_procrustes(xc, yc)
    elif resolved_method == "ridge":
        weight = _fit_ridge(xc, yc, ridge_lambda)
    else:
        raise ValueError(f"unsupported alignment method: {resolved_method!r}")

    return weight, source_mean, target_mean


@dataclass
class PlatosKey:
    """Learned linear or orthogonal cross-Spine alignment transform.

    Maps vectors from ``source_spine`` (dimension ``source_dim``) into
    ``target_spine`` (dimension ``target_dim``) via:

    ``y = (x - source_mean) @ weight + target_mean``
    """

    source_spine: str
    target_spine: str
    source_dim: int
    target_dim: int
    method: str
    weight: np.ndarray
    source_mean: np.ndarray
    target_mean: np.ndarray
    train_cosine: float
    val_cosine: float

    def __post_init__(self) -> None:
        if self.method not in ("procrustes", "ridge"):
            raise ValueError(f"method must be 'procrustes' or 'ridge', got {self.method!r}")
        self.source_dim = int(self.source_dim)
        self.target_dim = int(self.target_dim)
        if self.source_dim <= 0 or self.target_dim <= 0:
            raise ValueError("source_dim and target_dim must be positive")
        if self.method == "procrustes" and self.source_dim != self.target_dim:
            raise ValueError("procrustes requires source_dim == target_dim")

        self.weight = np.ascontiguousarray(self.weight, dtype=np.float32)
        self.source_mean = np.ascontiguousarray(self.source_mean, dtype=np.float32)
        self.target_mean = np.ascontiguousarray(self.target_mean, dtype=np.float32)

        if self.weight.shape != (self.source_dim, self.target_dim):
            raise ValueError(
                f"weight shape {self.weight.shape} does not match "
                f"({self.source_dim}, {self.target_dim})"
            )
        if self.source_mean.shape != (self.source_dim,):
            raise ValueError(
                f"source_mean shape {self.source_mean.shape} does not match ({self.source_dim},)"
            )
        if self.target_mean.shape != (self.target_dim,):
            raise ValueError(
                f"target_mean shape {self.target_mean.shape} does not match ({self.target_dim},)"
            )

        self.train_cosine = float(self.train_cosine)
        self.val_cosine = float(self.val_cosine)

    @classmethod
    def fit(
        cls,
        source_anchors: np.ndarray,
        target_anchors: np.ndarray,
        source_spine: str,
        target_spine: str,
        method: str = "auto",
        ridge_lambda: float = 1e-2,
        *,
        val_fraction: float = 0.2,
        split_seed: int = 0,
    ) -> PlatosKey:
        """Fit a :class:`PlatosKey` alignment from paired anchor activations."""
        x = np.asarray(source_anchors, dtype=np.float64)
        y = np.asarray(target_anchors, dtype=np.float64)

        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(
                f"source_anchors and target_anchors must be 2D, got {x.ndim}D and {y.ndim}D"
            )
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"anchor count mismatch: source has {x.shape[0]}, target has {y.shape[0]}"
            )
        if x.shape[0] < 1:
            raise ValueError("at least one anchor pair is required")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("anchor arrays must contain only finite values")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be non-negative")

        n_anchors, source_dim = x.shape
        target_dim = y.shape[1]

        if method == "auto":
            resolved_method = "procrustes" if source_dim == target_dim else "ridge"
        elif method == "procrustes":
            if source_dim != target_dim:
                raise ValueError(
                    f"procrustes requires equal dimensions, got {source_dim} and {target_dim}"
                )
            resolved_method = "procrustes"
        elif method == "ridge":
            resolved_method = "ridge"
        else:
            raise ValueError(f"method must be 'auto', 'procrustes', or 'ridge', got {method!r}")

        if n_anchors >= 5 and 0.0 < val_fraction < 1.0:
            n_val = max(1, int(round(n_anchors * val_fraction)))
            if n_anchors - n_val >= 2:
                rng = np.random.default_rng(split_seed)
                perm = rng.permutation(n_anchors)
                val_idx = perm[:n_val]
                train_idx = perm[n_val:]
                w_cv, xm_cv, ym_cv = _solve_alignment(
                    x[train_idx], y[train_idx], resolved_method, ridge_lambda
                )
                pred_val = ((x[val_idx] - xm_cv) @ w_cv) + ym_cv
                val_cosine = _cosine_similarity(pred_val, y[val_idx])
            else:
                val_cosine = None
        else:
            val_cosine = None

        weight, source_mean, target_mean = _solve_alignment(x, y, resolved_method, ridge_lambda)
        pred_full = ((x - source_mean) @ weight) + target_mean
        train_cosine = _cosine_similarity(pred_full, y)
        if val_cosine is None:
            val_cosine = train_cosine

        return cls(
            source_spine=str(source_spine),
            target_spine=str(target_spine),
            source_dim=source_dim,
            target_dim=target_dim,
            method=resolved_method,
            weight=weight.astype(np.float32),
            source_mean=source_mean.astype(np.float32),
            target_mean=target_mean.astype(np.float32),
            train_cosine=train_cosine,
            val_cosine=val_cosine,
        )

    def translate(self, vectors: np.ndarray) -> np.ndarray:
        """Translate ``(..., source_dim)`` vectors into ``(..., target_dim)``."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim < 1 or arr.shape[-1] != self.source_dim:
            raise ValueError(
                f"expected trailing dimension {self.source_dim}, got shape {arr.shape}"
            )
        return ((arr - self.source_mean) @ self.weight) + self.target_mean

    def translate_organ_bundle(
        self, organ_vectors: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Translate all matching-dimension vectors in an organ/JEPA/VSA bundle."""
        translated: dict[str, np.ndarray] = {}
        for key, value in organ_vectors.items():
            arr = np.asarray(value)
            if arr.ndim >= 1 and arr.shape[-1] == self.source_dim:
                translated[key] = self.translate(arr)
            else:
                translated[key] = np.array(arr, copy=True)
        return translated

    def save(self, out_dir: Path) -> Path:
        """Persist ``platos_key.safetensors`` and ``manifest.toml`` into ``out_dir``."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        weights_path = target_dir / WEIGHTS_FILENAME
        tensors = {
            "weight": np.ascontiguousarray(self.weight, dtype=np.float32),
            "source_mean": np.ascontiguousarray(self.source_mean, dtype=np.float32),
            "target_mean": np.ascontiguousarray(self.target_mean, dtype=np.float32),
        }
        save_safetensors(tensors, str(weights_path))
        weights_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

        manifest: dict[str, Any] = {
            "format": PLATOS_KEY_FORMAT,
            "source_spine": self.source_spine,
            "target_spine": self.target_spine,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "method": self.method,
            "train_cosine": self.train_cosine,
            "val_cosine": self.val_cosine,
            "weights_file": WEIGHTS_FILENAME,
            "weights_sha256": weights_sha256,
        }
        atomic_write(target_dir / MANIFEST_FILENAME, tomli_w.dumps(manifest))
        return target_dir

    @classmethod
    def load(cls, key_dir: Path) -> PlatosKey:
        """Load and digest-verify a persisted :class:`PlatosKey` directory."""
        source_dir = Path(key_dir)
        manifest_path = source_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing {MANIFEST_FILENAME} in {source_dir}")

        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        fmt = manifest.get("format")
        if fmt != PLATOS_KEY_FORMAT:
            raise ValueError(f"unsupported manifest format {fmt!r}, expected {PLATOS_KEY_FORMAT!r}")

        weights_rel = str(manifest.get("weights_file", WEIGHTS_FILENAME))
        if Path(weights_rel).name != weights_rel:
            raise ValueError(f"invalid weights_file path: {weights_rel!r}")
        weights_path = source_dir / weights_rel
        if not weights_path.is_file():
            raise FileNotFoundError(f"missing {weights_rel} in {source_dir}")

        expected_sha256 = str(manifest["weights_sha256"])
        actual_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {weights_rel}: expected {expected_sha256}, got {actual_sha256}"
            )

        tensors = load_safetensors(str(weights_path))
        for required_key in ("weight", "source_mean", "target_mean"):
            if required_key not in tensors:
                raise ValueError(f"missing tensor {required_key!r} in {weights_path}")

        return cls(
            source_spine=str(manifest["source_spine"]),
            target_spine=str(manifest["target_spine"]),
            source_dim=int(manifest["source_dim"]),
            target_dim=int(manifest["target_dim"]),
            method=str(manifest["method"]),
            weight=tensors["weight"],
            source_mean=tensors["source_mean"],
            target_mean=tensors["target_mean"],
            train_cosine=float(manifest["train_cosine"]),
            val_cosine=float(manifest["val_cosine"]),
        )

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import math
import numpy as np

@dataclass(frozen=True)
class TapFailureDecision:
    """A governed, deterministic escalation decision from a tap-failure head."""

    probability: float
    threshold: float
    should_escalate: bool
    rule_id: str
    budget: str


class TapFailureHead:
    """Deterministic PCA + logistic failure-prediction head for a mid-layer tap.

    M-S2 consumes the hidden-state residual tap (for example a ``h_mid`` vector)
    together with the logit-lens Jensen-Shannon surprise.  The head is kept
    deliberately small and NumPy-only so that its training, serialization, and
    decision boundary are inspectable and deterministic.
    """

    def __init__(self, pca_dim: int = 12, l2: float = 1.0, lr: float = 0.25,
                 steps: int = 800, seed: int = 0) -> None:
        if pca_dim < 1:
            raise ValueError("pca_dim must be >= 1")
        self.pca_dim = int(pca_dim)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.steps = int(steps)
        self.seed = int(seed)
        self.feature_dim: int = 0
        self.pca_components_: np.ndarray | None = None
        self.feature_mean: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.train_n: int = 0
        self.train_positives: int = 0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TapFailureHead":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[0] < 2:
            raise ValueError("X must be 2D and aligned with at least two labels")
        if len(set(y.astype(int).tolist())) < 2:
            raise ValueError("TapFailureHead requires both pass and fail examples")
        self.feature_dim = int(X.shape[1])
        self.feature_mean = X.mean(axis=0)
        scale = X.std(axis=0)
        self.feature_scale = np.where(scale > 1e-12, scale, 1.0)
        Z = (X - self.feature_mean) / self.feature_scale
        # Keep the strongest deterministic signal components.  Center again in
        # case the caller supplied an uncentered feature block.
        Zc = Z - Z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        k = max(1, min(self.pca_dim, vt.shape[0], X.shape[0] - 1))
        self.pca_components_ = np.asarray(vt[:k], dtype=np.float64)
        F = Z @ self.pca_components_.T
        # Deterministic full-batch L2 logistic regression.
        self.weights = np.zeros(k, dtype=np.float64)
        mean_p = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        self.bias = float(np.log(mean_p / (1.0 - mean_p)))
        for _ in range(self.steps):
            p = self._sigmoid(F @ self.weights + self.bias)
            err = p - y
            grad_w = (F.T @ err) / float(len(y)) + self.l2 * self.weights
            grad_b = float(err.mean())
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        self.train_n = int(len(y))
        self.train_positives = int(y.sum())
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_scale is None or self.pca_components_ is None:
            raise RuntimeError("TapFailureHead is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.feature_dim:
            raise ValueError(f"expected feature_dim {self.feature_dim}, got {X.shape[1]}")
        Z = (X - self.feature_mean) / self.feature_scale
        return Z @ self.pca_components_.T

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("TapFailureHead is not fitted")
        F = self.transform(X)
        return self._sigmoid(F @ self.weights + self.bias)

    def to_dict(self) -> dict[str, Any]:
        if self.weights is None:
            raise RuntimeError("TapFailureHead is not fitted")
        return {
            "schema": "soma.tap_failure_head/0.1",
            "pca_dim": self.pca_dim,
            "l2": self.l2,
            "lr": self.lr,
            "steps": self.steps,
            "seed": self.seed,
            "feature_dim": self.feature_dim,
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "pca_components": self.pca_components_.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "train_n": self.train_n,
            "train_positives": self.train_positives,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TapFailureHead":
        head = cls(
            pca_dim=int(data["pca_dim"]),
            l2=float(data.get("l2", 1.0)),
            lr=float(data.get("lr", 0.25)),
            steps=int(data.get("steps", 800)),
            seed=int(data.get("seed", 0)),
        )
        head.feature_dim = int(data["feature_dim"])
        head.feature_mean = np.asarray(data["feature_mean"], dtype=np.float64)
        head.feature_scale = np.asarray(data["feature_scale"], dtype=np.float64)
        head.pca_components_ = np.asarray(data["pca_components"], dtype=np.float64)
        head.weights = np.asarray(data["weights"], dtype=np.float64)
        head.bias = float(data["bias"])
        head.train_n = int(data.get("train_n", 0))
        head.train_positives = int(data.get("train_positives", 0))
        return head


def tap_failure_decision(
    probability: float,
    *,
    threshold: float,
    rule_id: str = "M-S2-TAP-1",
    budget: str = "one verifier/cartridge escalation per flagged output",
) -> TapFailureDecision:
    """Return the deterministic governed policy output for a tap-failure score."""
    prob = float(probability)
    thr = float(threshold)
    return TapFailureDecision(
        probability=prob,
        threshold=thr,
        should_escalate=bool(prob >= thr),
        rule_id=rule_id,
        budget=budget,
    )

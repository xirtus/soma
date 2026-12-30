# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 41: RS-JEPA Recursive Self-Model + LeWorldModel SIGReg + LLM-JEPA Alignment.

Provides native Apple Silicon MLX implementations of:
- :func:`sigreg_loss`: LeWorldModel Skeptical Isotropic Gaussian Regularizer
  (mean-centering + unit-variance + off-diagonal covariance decorrelation).
- :func:`llm_jepa_alignment_loss`: Paired-view cosine alignment + SIGReg
  regularization (LeCun & Balestriero LLM-JEPA objective).
- :class:`RsJepaWorldModel`: Recursive Self-Model JEPA world model with
  ``self_pred(z_ctx, z_goal) -> z_actual_landed``, outcome transition
  predictor ``trans_pred(z_ctx, z_act) -> z_outcome``, strict
  optimistic-drift guard (rejects ``executed=False`` records), hindsight
  relabeling, candidate ranking, and checkpoint persistence.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from .critic import _encode_context
from .mlx_neural import _augment_numeric_features, _encode_pair_mlx, _to_mx_f32
from .util import atomic_write, now

RS_JEPA_SCHEMA = "soma.rs_jepa.mlx/0.1"


def _ensure_2d(z: mx.array) -> mx.array:
    """Promote 1D ``(D,)`` latent vectors to ``(1, D)``."""
    z = _to_mx_f32(z)
    if z.ndim == 1:
        return z[None, :]
    if z.ndim != 2:
        raise ValueError(f"expected 1D or 2D latent tensor, got shape {tuple(z.shape)}")
    return z


def _cov_offdiag_penalty(z: mx.array) -> mx.array:
    """Compute ``sum_{i != j} Cov(z)_{i,j}^2 / D`` for a 2D latent batch."""
    z2 = _ensure_2d(z)
    b, d = z2.shape
    if b < 2 or d < 2:
        return mx.array(0.0, dtype=mx.float32)
    z_centered = z2 - mx.mean(z2, axis=0, keepdims=True)
    cov = (z_centered.T @ z_centered) / float(b)
    off_mask = 1.0 - mx.eye(d, dtype=mx.float32)
    cov_off = cov * off_mask
    return mx.sum(cov_off * cov_off) / float(d)


def sigreg_loss(z: mx.array) -> mx.array:
    """LeWorldModel Skeptical Isotropic Gaussian Regularizer (SIGReg).

    Combines three anti-collapse terms in native ``mlx.core``:
      1. Mean-centering penalty: ``mean(mean(z, axis=0)^2)``
      2. Isotropic variance penalty: ``mean((var(z, axis=0) - 1.0)^2)``
      3. Off-diagonal covariance decorrelation: ``sum_{i != j} Cov(z)_{i,j}^2 / D``
    """
    z2 = _ensure_2d(z)
    mean_pen = mx.mean(mx.mean(z2, axis=0) ** 2)
    var_pen = mx.mean((mx.var(z2, axis=0) - 1.0) ** 2)
    offdiag_pen = _cov_offdiag_penalty(z2)
    return mean_pen + var_pen + offdiag_pen


def llm_jepa_alignment_loss(
    z_nl: mx.array,
    z_code: mx.array,
    *,
    sigreg_weight: float = 0.25,
) -> mx.array:
    """LLM-JEPA paired-view cosine alignment loss plus SIGReg on both views."""
    nl = _ensure_2d(z_nl)
    code = _ensure_2d(z_code)
    nl_norm = nl / mx.maximum(mx.linalg.norm(nl, axis=-1, keepdims=True), 1e-8)
    code_norm = code / mx.maximum(mx.linalg.norm(code, axis=-1, keepdims=True), 1e-8)
    cos_sim = mx.sum(nl_norm * code_norm, axis=-1)
    align_loss = 1.0 - mx.mean(cos_sim)
    reg = float(sigreg_weight) * (sigreg_loss(nl) + sigreg_loss(code))
    return align_loss + reg


class _EncoderMLP(nn.Module):
    """Two-layer MLP mapping sparse/hashed feature vectors into ``R^latent_dim``."""

    def __init__(self, feat_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, latent_dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class _ResidualPredictor(nn.Module):
    """Residual 2-layer latent predictor ``0.5*(a+b) + MLP([a, b])``."""

    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, latent_dim)

    def __call__(self, z_a: mx.array, z_b: mx.array) -> mx.array:
        h = mx.concatenate([z_a, z_b], axis=-1)
        delta = self.fc2(nn.gelu(self.fc1(h)))
        return 0.5 * (z_a + z_b) + delta


def _encode_single_text(text: str, feat_dim: int) -> np.ndarray:
    vec, _, _ = _encode_context(text, 0, feat_dim)
    vec = _augment_numeric_features(vec, text, max(feat_dim - 16, 0))
    return vec.astype(np.float32)


class RsJepaWorldModel(nn.Module):
    """Recursive Self-Model JEPA world model in native Apple Silicon MLX."""

    def __init__(
        self,
        *,
        feat_dim: int = 256,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        seed: int = 42,
        feature_encoder: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.feat_dim = int(feat_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self._feature_encoder = feature_encoder

        self.ctx_enc = _EncoderMLP(self.feat_dim, self.hidden_dim, self.latent_dim)
        self.act_enc = _EncoderMLP(self.feat_dim, self.hidden_dim, self.latent_dim)
        self.outcome_enc = _EncoderMLP(self.feat_dim, self.hidden_dim, self.latent_dim)
        self.goal_enc = _EncoderMLP(self.feat_dim, self.hidden_dim, self.latent_dim)

        self.self_pred = _ResidualPredictor(self.latent_dim, self.hidden_dim)
        self.trans_pred = _ResidualPredictor(self.latent_dim, self.hidden_dim)

        self.pass_head = nn.Linear(self.latent_dim, 1)
        self.cost_head = nn.Linear(self.latent_dim, 1)

    def set_feature_encoder(
        self, encoder: Callable[[str], np.ndarray] | None
    ) -> None:
        """Attach or clear an external text feature encoder (e.g. real MLX hidden states)."""
        self._feature_encoder = encoder

    def _encode_text(self, text: str) -> np.ndarray:
        if self._feature_encoder is None:
            return _encode_single_text(str(text), self.feat_dim)
        vec = np.asarray(self._feature_encoder(str(text)), dtype=np.float32)
        if vec.ndim == 2 and vec.shape[0] == 1:
            vec = vec[0]
        if vec.shape != (self.feat_dim,):
            raise ValueError(
                f"feature_encoder must return shape ({self.feat_dim},), got {vec.shape}"
            )
        return vec

    def _encode_pair(self, prompt: str, action: str) -> tuple[np.ndarray, np.ndarray]:
        if self._feature_encoder is None:
            return _encode_pair_mlx(prompt, action, 0, self.feat_dim)
        return self._encode_text(prompt), self._encode_text(action)

    def encode_context(self, prompt: str) -> mx.array:
        return self.ctx_enc(_to_mx_f32(self._encode_text(prompt)[None, :]))

    def encode_goal(self, goal: str) -> mx.array:
        return self.goal_enc(_to_mx_f32(self._encode_text(goal)[None, :]))

    def encode_outcome(self, outcome: str) -> mx.array:
        return self.outcome_enc(_to_mx_f32(self._encode_text(outcome)[None, :]))

    def _prepare_batch(
        self,
        executed_transitions: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, mx.array] | None, int, int]:
        """Filter unexecuted records (optimistic-drift guard) and apply hindsight relabeling."""
        valid: list[dict[str, Any]] = []
        skipped_unexecuted = 0
        for rec in executed_transitions:
            if rec.get("executed") is False:
                skipped_unexecuted += 1
                continue
            valid.append(rec)

        if not valid:
            return None, skipped_unexecuted, 0

        ctx_rows: list[np.ndarray] = []
        act_rows: list[np.ndarray] = []
        out_rows: list[np.ndarray] = []
        goal_rows: list[np.ndarray] = []
        y_pass: list[float] = []
        y_cost: list[float] = []
        hindsight_relabels = 0

        for rec in valid:
            prompt = str(rec.get("prompt", ""))
            action = str(rec.get("action", rec.get("candidate", "")))
            outcome = str(rec.get("outcome", action))
            passed = bool(rec.get("passed", True))
            cost = float(rec.get("cost", 0.0 if passed else 1.0))

            orig_goal = str(rec.get("goal", ""))
            hindsight_goal = rec.get("hindsight_goal")
            if isinstance(hindsight_goal, str) and hindsight_goal.strip():
                target_goal = hindsight_goal
                hindsight_relabels += 1
            elif orig_goal and not passed and outcome:
                target_goal = outcome
                hindsight_relabels += 1
            else:
                target_goal = orig_goal or outcome

            xc, xa = self._encode_pair(prompt, action)
            xo = self._encode_text(outcome)
            xg = self._encode_text(target_goal)

            ctx_rows.append(xc)
            act_rows.append(xa)
            out_rows.append(xo)
            goal_rows.append(xg)
            y_pass.append(1.0 if passed else 0.0)
            y_cost.append(cost)

        batch = {
            "x_ctx": _to_mx_f32(np.stack(ctx_rows, axis=0)),
            "x_act": _to_mx_f32(np.stack(act_rows, axis=0)),
            "x_out": _to_mx_f32(np.stack(out_rows, axis=0)),
            "x_goal": _to_mx_f32(np.stack(goal_rows, axis=0)),
            "y_pass": _to_mx_f32(np.asarray(y_pass, dtype=np.float32)),
            "y_cost": _to_mx_f32(np.asarray(y_cost, dtype=np.float32)),
        }
        return batch, skipped_unexecuted, hindsight_relabels

    def _compute_losses(self, batch: dict[str, mx.array]) -> tuple[mx.array, mx.array, mx.array]:
        z_ctx = self.ctx_enc(batch["x_ctx"])
        z_act = self.act_enc(batch["x_act"])
        z_out = self.outcome_enc(batch["x_out"])
        z_goal = self.goal_enc(batch["x_goal"])

        z_target = mx.stop_gradient(z_out)
        z_trans = self.trans_pred(z_ctx, z_act)
        z_self = self.self_pred(z_ctx, z_goal)

        trans_loss = mx.mean((z_trans - z_target) ** 2)
        self_loss = mx.mean((z_self - z_target) ** 2)

        pass_logits = self.pass_head(z_trans).squeeze(-1)
        bce = nn.losses.binary_cross_entropy(pass_logits, batch["y_pass"], with_logits=True)
        pass_loss = mx.mean(bce)

        pred_cost = nn.softplus(self.cost_head(z_trans)).squeeze(-1)
        cost_loss = mx.mean((pred_cost - batch["y_cost"]) ** 2)

        sigreg = 0.25 * (
            sigreg_loss(z_ctx)
            + sigreg_loss(z_act)
            + sigreg_loss(z_out)
            + sigreg_loss(z_goal)
        )
        total = trans_loss + self_loss + pass_loss + 0.25 * cost_loss + 0.5 * sigreg
        offdiag = 0.25 * (
            _cov_offdiag_penalty(z_ctx)
            + _cov_offdiag_penalty(z_act)
            + _cov_offdiag_penalty(z_out)
            + _cov_offdiag_penalty(z_goal)
        )
        return total, sigreg, offdiag

    def train_on_executed(
        self,
        executed_transitions: list[dict[str, Any]],
        *,
        epochs: int = 20,
        lr: float = 1e-2,
    ) -> dict[str, Any]:
        """Train on executed transitions only; ``executed=False`` records never update weights."""
        batch, skipped_unexecuted, hindsight_relabels = self._prepare_batch(executed_transitions)
        if batch is None:
            return {
                "loss_before": 0.0,
                "loss_after": 0.0,
                "sigreg_before": 0.0,
                "sigreg_after": 0.0,
                "executed_count": 0,
                "skipped_unexecuted": skipped_unexecuted,
                "hindsight_relabels": 0,
                "latent_cov_offdiag": 0.0,
            }

        executed_count = int(batch["x_ctx"].shape[0])
        loss_b, sig_b, off_b = self._compute_losses(batch)
        mx.eval(loss_b, sig_b, off_b)
        loss_before = float(loss_b.item())
        sigreg_before = float(sig_b.item())

        optimizer = optim.Adam(learning_rate=lr)

        def loss_fn(model: RsJepaWorldModel) -> mx.array:
            total, _, _ = model._compute_losses(batch)
            return total

        loss_and_grad = nn.value_and_grad(self, loss_fn)
        for _ in range(max(int(epochs), 0)):
            loss_val, grads = loss_and_grad(self)
            optimizer.update(self, grads)
            mx.eval(loss_val, self.parameters(), optimizer.state)

        loss_a, sig_a, off_a = self._compute_losses(batch)
        mx.eval(loss_a, sig_a, off_a)

        return {
            "loss_before": loss_before,
            "loss_after": float(loss_a.item()),
            "sigreg_before": sigreg_before,
            "sigreg_after": float(sig_a.item()),
            "executed_count": executed_count,
            "skipped_unexecuted": skipped_unexecuted,
            "hindsight_relabels": hindsight_relabels,
            "latent_cov_offdiag": float(off_a.item()),
        }

    def predict_and_rank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        goal: str = "",
    ) -> list[dict[str, Any]]:
        """Score and rank candidate actions using outcome prediction + self-model alignment."""
        if not candidates:
            return []

        goal_text = goal or prompt
        z_ctx = self.encode_context(prompt)
        z_goal = self.encode_goal(goal_text)
        z_landed = self.self_pred(z_ctx, z_goal)
        z_landed_norm = z_landed / mx.maximum(mx.linalg.norm(z_landed, axis=-1, keepdims=True), 1e-8)

        act_rows = [self._encode_pair(prompt, cand)[1] for cand in candidates]
        x_act = _to_mx_f32(np.stack(act_rows, axis=0))
        z_act = self.act_enc(x_act)

        z_ctx_rep = mx.repeat(z_ctx, repeats=len(candidates), axis=0)
        z_out = self.trans_pred(z_ctx_rep, z_act)

        pass_probs = mx.sigmoid(self.pass_head(z_out).squeeze(-1))
        exp_costs = nn.softplus(self.cost_head(z_out).squeeze(-1))

        z_out_norm = z_out / mx.maximum(mx.linalg.norm(z_out, axis=-1, keepdims=True), 1e-8)
        self_align = mx.sum(z_out_norm * z_landed_norm, axis=-1)
        mx.eval(pass_probs, exp_costs, self_align)

        results: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            p = float(pass_probs[idx].item())
            c = float(exp_costs[idx].item())
            a = float(self_align[idx].item())
            score = p + 0.25 * a - 0.1 * c
            results.append(
                {
                    "index": idx,
                    "candidate": cand,
                    "pass_prob": p,
                    "expected_cost": c,
                    "self_alignment": a,
                    "score": score,
                }
            )
        results.sort(key=lambda r: r["score"], reverse=True)
        return results

    def save(self, dir_path: str | Path) -> Path:
        """Persist RS-JEPA weights and metadata into ``dir_path``."""
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)

        flat_params = {k: v for k, v in tree_flatten(self.parameters())}
        mx.eval(*flat_params.values())

        weights_path = out_dir / "rs_jepa_mlx.npz"
        mx.savez(str(weights_path), **flat_params)
        weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

        meta = {
            "schema": RS_JEPA_SCHEMA,
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "weights_file": weights_path.name,
            "weights_sha256": weights_sha,
            "updated_at": now(),
        }
        atomic_write(
            out_dir / "rs_jepa.json",
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        )
        return out_dir

    @classmethod
    def load(cls, dir_path: str | Path) -> RsJepaWorldModel:
        """Load a previously saved :class:`RsJepaWorldModel` from ``dir_path``."""
        src_dir = Path(dir_path)
        meta_path = src_dir / "rs_jepa.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"RS-JEPA metadata not found: {meta_path}")

        meta = json.loads(meta_path.read_text("utf-8"))
        weights_path = src_dir / meta.get("weights_file", "rs_jepa_mlx.npz")
        if not weights_path.is_file():
            raise FileNotFoundError(f"RS-JEPA weights not found: {weights_path}")

        expected_sha = meta.get("weights_sha256")
        if expected_sha and hashlib.sha256(weights_path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"RS-JEPA weights checksum mismatch for {weights_path}")

        model = cls(
            feat_dim=int(meta["feat_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            seed=int(meta.get("seed", 0)),
        )
        loaded = mx.load(str(weights_path))
        assert isinstance(loaded, dict)
        model.update(tree_unflatten(list(loaded.items())))
        mx.eval(model.parameters())
        return model

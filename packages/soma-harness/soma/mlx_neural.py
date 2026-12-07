# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Apple Silicon MLX Neural Critic, MLX Fast-Weights & Counterfactual Dreaming Sleep.

Provides three MLX-native building blocks for Soma's living-mind loop:
- :class:`MlxWorldModelCritic`: Native ``mlx.core`` + ``mlx.nn`` dual-encoder JEPA
  world-model critic supporting both text inputs and raw Spine hidden-state tensors,
  trained via ``mlx.nn.value_and_grad`` + ``mlx.optimizers.Adam`` with BCE + failure-mode
  CE + VICReg-style latent variance regularization.
- :class:`MlxFastWeightCortex`: Native ``mlx.core`` Titans-style surprise-gated
  residual-stream fast-weight memory that injects directly into Spine hidden states
  via ``h_mid + scale * (h_mid @ M)`` without touching prompts.
- :func:`dream_augmented_sleep_rows`: Expands failed struct/ABI episodes through
  ``egm.meta_egm.CounterfactualDreamer`` into contrastive chat/verifier training rows
  ready for ``soma sleep``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from .critic import (
    FAILURE_MODES,
    FAILURE_MODE_TO_IDX,
    CriticPrediction,
    _encode_action,
    _encode_context,
)
from .util import atomic_write, now

MLX_CRITIC_SCHEMA = "soma.world_model.mlx/0.1"
MLX_CORTEX_SCHEMA = "soma.fast_cortex.mlx/0.1"

_NUM_TOKEN_RE = re.compile(r"[A-Za-z_]*\d+")


def _augment_numeric_features(vec: np.ndarray, text: str, n_hash_buckets: int) -> np.ndarray:
    """Fold numeric literals (e.g. ABI byte sizes/pads) into hash buckets."""
    if n_hash_buckets <= 0 or not text:
        return vec
    nums = _NUM_TOKEN_RE.findall(text)
    if not nums:
        return vec
    out = vec.copy()
    num_vec = np.zeros(n_hash_buckets, dtype=np.float64)
    for pos, tok in enumerate(nums[:64]):
        h = zlib.crc32(f"num:{pos}:{tok}".encode("utf-8"))
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        num_vec[h % n_hash_buckets] += sign
        h2 = zlib.crc32(f"numval:{tok}".encode("utf-8"))
        sign2 = 1.0 if ((h2 >> 16) & 1) == 0 else -1.0
        num_vec[h2 % n_hash_buckets] += 0.5 * sign2
    norm = float(np.linalg.norm(num_vec))
    if norm > 1e-12:
        out[:n_hash_buckets] = out[:n_hash_buckets] + 0.5 * (num_vec / norm)
    return out


def _encode_pair_mlx(
    prompt: str,
    candidate: str,
    handbook_hits: int,
    feat_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    xc, p_toks, p_lines = _encode_context(prompt, handbook_hits, feat_dim)
    xa = _encode_action(prompt, candidate, handbook_hits, feat_dim, p_toks, p_lines)
    xc = _augment_numeric_features(xc, prompt, max(feat_dim - 16, 0))
    xa = _augment_numeric_features(xa, candidate, max(feat_dim - 24, 0))
    return xc.astype(np.float32), xa.astype(np.float32)


def _to_mx_f32(arr: mx.array | np.ndarray | Sequence[float]) -> mx.array:
    if isinstance(arr, mx.array):
        return arr.astype(mx.float32) if arr.dtype != mx.float32 else arr
    return mx.array(np.asarray(arr, dtype=np.float32), dtype=mx.float32)


def _collapse_to_2d(h: mx.array) -> tuple[mx.array, bool]:
    """Normalize a 1D (D,), 2D (B, D), or 3D (B, T, D) tensor to 2D (B, D).

    Returns ``(tensor_2d, was_1d)``.
    """
    if h.ndim == 1:
        return h[None, :], True
    if h.ndim == 2:
        return h, False
    if h.ndim == 3:
        return mx.mean(h, axis=1), False
    raise ValueError(f"expected 1D, 2D, or 3D hidden-state tensor, got shape {tuple(h.shape)}")


class MlxWorldModelCritic(nn.Module):
    """Native Apple Silicon MLX dual-encoder JEPA world-model critic.

    Architecture:
      - Dual encoders: ``ctx_enc(x_ctx) -> z_ctx``, ``act_enc(x_act) -> z_act``
      - 2-layer residual latent predictor:
        ``z_outcome = 0.5 * (z_ctx + z_act) + tanh(pred_fc2(gelu(pred_fc1([z_ctx, z_act]))))``
      - Outcome heads: ``pass_head(z_outcome) -> pass_logit`` and
        ``mode_head(z_outcome) -> mode_logits`` (5 failure modes)

    Supports both text inputs (``predict_text``) and raw Spine residual-stream
    hidden-state tensors (``predict_hidden``).
    """

    def __init__(
        self,
        *,
        feat_dim: int = 256,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if feat_dim < 8:
            raise ValueError(f"feat_dim must be >= 8, got {feat_dim}")
        if latent_dim < 4:
            raise ValueError(f"latent_dim must be >= 4, got {latent_dim}")
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim}")

        self.feat_dim = int(feat_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        mx.random.seed(self.seed)

        # Dual encoders
        self.ctx_enc = nn.Linear(self.feat_dim, self.latent_dim)
        self.act_enc = nn.Linear(self.feat_dim, self.latent_dim)

        # 2-layer residual latent predictor P(z_ctx, z_act) -> z_outcome
        self.pred_fc1 = nn.Linear(2 * self.latent_dim, self.hidden_dim)
        self.pred_fc2 = nn.Linear(self.hidden_dim, self.latent_dim)

        # Outcome heads
        self.pass_head = nn.Linear(self.latent_dim, 1)
        self.mode_head = nn.Linear(self.latent_dim, len(FAILURE_MODES))

        # Running latent centroid & diagonal second-moment stats (kept in NumPy
        # so mlx.nn.Module does not treat them as trainable weights).
        self._latent_count: int = 0
        self._latent_mean: np.ndarray = np.zeros(2 * self.latent_dim, dtype=np.float64)
        self._latent_m2: np.ndarray = np.zeros(2 * self.latent_dim, dtype=np.float64)

        # Calibration metadata
        self.calibration_samples: int = 0
        self.calibration_runs: int = 0

        # Deterministic projection cache for Spine hidden tensors whose dim != feat_dim
        self._proj_cache: dict[int, mx.array] = {}

        mx.eval(self.parameters())

    # ------------------------------------------------------------ projections

    def _align_feature_dim(self, x: mx.array) -> mx.array:
        """Align last dimension of ``x`` to ``self.feat_dim`` if needed."""
        d_in = int(x.shape[-1])
        if d_in == self.feat_dim:
            return x
        proj = self._proj_cache.get(d_in)
        if proj is None:
            rng = np.random.default_rng(self.seed + d_in * 1009 + self.feat_dim * 37)
            mat = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, self.feat_dim)).astype(np.float32)
            proj = mx.array(mat, dtype=mx.float32)
            self._proj_cache[d_in] = proj
        return x @ proj

    # ------------------------------------------------------------ forward

    def forward_tensors(
        self,
        x_ctx: mx.array,
        x_act: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Core MLX forward pass.

        Returns ``(pass_logit, mode_logits, z_outcome, z_joint)`` where:
          - ``pass_logit`` has shape ``(B,)``
          - ``mode_logits`` has shape ``(B, len(FAILURE_MODES))``
          - ``z_outcome`` has shape ``(B, latent_dim)``
          - ``z_joint`` has shape ``(B, 2 * latent_dim)``
        """
        x_ctx = self._align_feature_dim(x_ctx)
        x_act = self._align_feature_dim(x_act)

        z_ctx = mx.tanh(self.ctx_enc(x_ctx))
        z_act = mx.tanh(self.act_enc(x_act))
        z_joint = mx.concatenate([z_ctx, z_act], axis=-1)

        h = nn.gelu(self.pred_fc1(z_joint))
        delta = mx.tanh(self.pred_fc2(h))
        z_outcome = 0.5 * (z_ctx + z_act) + delta

        pass_logit = self.pass_head(z_outcome).squeeze(-1)
        mode_logits = self.mode_head(z_outcome)
        return pass_logit, mode_logits, z_outcome, z_joint

    def __call__(
        self,
        x_ctx: mx.array,
        x_act: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        return self.forward_tensors(x_ctx, x_act)

    # ------------------------------------------------------------ surprise

    def _epistemic_surprise(self, z_joint_np: np.ndarray) -> float:
        if self._latent_count < 2:
            return 0.5
        diff = z_joint_np - self._latent_mean
        var = self._latent_m2 / max(self._latent_count - 1, 1) + 1e-2
        maha = math.sqrt(float(np.mean((diff * diff) / var)))
        maha_term = maha / (maha + 2.0)

        norm_z = float(np.linalg.norm(z_joint_np))
        norm_mu = float(np.linalg.norm(self._latent_mean))
        if norm_z > 1e-12 and norm_mu > 1e-12:
            cos_sim = float(np.dot(z_joint_np, self._latent_mean) / (norm_z * norm_mu))
            cos_dist = 0.5 * (1.0 - max(-1.0, min(1.0, cos_sim)))
        else:
            cos_dist = 0.5
        return float(np.clip(0.45 * cos_dist + 0.55 * maha_term, 0.0, 1.0))

    def _reset_latent_stats(self, z_joint_batch: np.ndarray) -> None:
        n = int(z_joint_batch.shape[0])
        if n == 0:
            return
        self._latent_count = n
        self._latent_mean = np.mean(z_joint_batch, axis=0).astype(np.float64)
        diff = z_joint_batch - self._latent_mean
        self._latent_m2 = np.sum(diff * diff, axis=0).astype(np.float64)

    def _predictions_from_outputs(
        self,
        pass_logit: mx.array,
        mode_logits: mx.array,
        z_outcome: mx.array,
        z_joint: mx.array,
    ) -> list[CriticPrediction]:
        pass_prob = mx.sigmoid(pass_logit)
        mode_idx = mx.argmax(mode_logits, axis=-1)
        latent_norm = mx.sqrt(mx.sum(z_outcome * z_outcome, axis=-1) + 1e-12)
        mx.eval(pass_prob, mode_idx, latent_norm, z_joint)

        probs_np = np.asarray(pass_prob, dtype=np.float64).reshape(-1)
        modes_np = np.asarray(mode_idx, dtype=np.int64).reshape(-1)
        norms_np = np.asarray(latent_norm, dtype=np.float64).reshape(-1)
        z_joint_np = np.asarray(z_joint, dtype=np.float64)
        if z_joint_np.ndim == 1:
            z_joint_np = z_joint_np[None, :]

        preds: list[CriticPrediction] = []
        for i in range(len(probs_np)):
            p = float(probs_np[i])
            fm = FAILURE_MODES[int(modes_np[i])]
            ep = self._epistemic_surprise(z_joint_np[i])
            ln = float(norms_np[i])
            score = p - 0.25 * ep
            preds.append(
                CriticPrediction(
                    pass_prob=p,
                    failure_mode=fm,
                    epistemic_surprise=ep,
                    latent_norm=ln,
                    score=score,
                )
            )
        return preds

    # ------------------------------------------------------------ inference

    def predict_hidden(
        self,
        h_ctx: mx.array | np.ndarray,
        h_act: mx.array | np.ndarray,
    ) -> CriticPrediction | list[CriticPrediction]:
        """Predict verifier outcome directly from Spine hidden-state tensors.

        Accepts 1D ``(D,)`` (returns a single :class:`CriticPrediction`), or
        batched 2D ``(B, D)`` / 3D ``(B, T, D)`` tensors (returns a list of
        :class:`CriticPrediction`).
        """
        hc_2d, hc_was_1d = _collapse_to_2d(_to_mx_f32(h_ctx))
        ha_2d, ha_was_1d = _collapse_to_2d(_to_mx_f32(h_act))
        if hc_2d.shape[0] != ha_2d.shape[0]:
            if hc_2d.shape[0] == 1:
                hc_2d = mx.broadcast_to(hc_2d, (ha_2d.shape[0], hc_2d.shape[1]))
            else:
                raise ValueError(
                    f"batch size mismatch between h_ctx {tuple(hc_2d.shape)} and h_act {tuple(ha_2d.shape)}"
                )
        pass_logit, mode_logits, z_outcome, z_joint = self.forward_tensors(hc_2d, ha_2d)
        preds = self._predictions_from_outputs(pass_logit, mode_logits, z_outcome, z_joint)
        if hc_was_1d and ha_was_1d:
            return preds[0]
        return preds

    def predict_text(
        self,
        prompt: str,
        candidate: str,
        *,
        handbook_hits: int = 0,
    ) -> CriticPrediction:
        """Predict verifier outcome from prompt + candidate text."""
        xc_f32, xa_f32 = _encode_pair_mlx(prompt, candidate, handbook_hits, self.feat_dim)
        pred = self.predict_hidden(mx.array(xc_f32), mx.array(xa_f32))
        assert isinstance(pred, CriticPrediction)
        return pred

    def predict(
        self,
        prompt: str,
        candidate: str,
        *,
        handbook_hits: int = 0,
    ) -> CriticPrediction:
        """Alias for :meth:`predict_text` (drop-in compatibility with ``WorldModelCritic``)."""
        return self.predict_text(prompt, candidate, handbook_hits=handbook_hits)

    def rerank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        handbook_hits: int = 0,
    ) -> list[tuple[int, CriticPrediction]]:
        """Score and rank candidate responses/patches best-first in a batched MLX pass."""
        if not candidates:
            return []
        xc_np, prompt_toks, prompt_lines = _encode_context(prompt, handbook_hits, self.feat_dim)
        xc_f32 = _augment_numeric_features(xc_np, prompt, max(self.feat_dim - 16, 0)).astype(np.float32)
        xa_rows = [
            _augment_numeric_features(
                _encode_action(prompt, cand, handbook_hits, self.feat_dim, prompt_toks, prompt_lines),
                cand,
                max(self.feat_dim - 24, 0),
            ).astype(np.float32)
            for cand in candidates
        ]
        x_ctx = mx.array(np.broadcast_to(xc_f32, (len(candidates), self.feat_dim)))
        x_act = mx.array(np.stack(xa_rows, axis=0))
        preds = self.predict_hidden(x_ctx, x_act)
        assert isinstance(preds, list)
        scored = list(enumerate(preds))
        scored.sort(key=lambda item: (-item[1].score, -item[1].pass_prob, item[0]))
        return scored

    # ------------------------------------------------------------ training

    @staticmethod
    def _loss_fn(
        model: MlxWorldModelCritic,
        x_ctx: mx.array,
        x_act: mx.array,
        y_pass: mx.array,
        y_mode: mx.array,
        fm_weight: float,
        var_weight: float,
    ) -> mx.array:
        pass_logit, mode_logits, z_outcome, _ = model.forward_tensors(x_ctx, x_act)

        # Numerically stable binary cross-entropy with logits
        bce = mx.mean(
            mx.maximum(pass_logit, 0.0)
            - pass_logit * y_pass
            + mx.log1p(mx.exp(-mx.abs(pass_logit)))
        )

        # 5-class failure-mode cross-entropy
        ce = mx.mean(nn.losses.cross_entropy(mode_logits, y_mode))

        # VICReg-style latent variance regularization to prevent JEPA collapse
        if int(z_outcome.shape[0]) > 1:
            std = mx.sqrt(mx.var(z_outcome, axis=0) + 1e-4)
            var_reg = mx.mean(mx.maximum(0.0, 0.5 - std))
        else:
            var_reg = mx.array(0.0, dtype=mx.float32)

        return bce + fm_weight * ce + var_weight * var_reg

    def train_step(
        self,
        x_ctx: mx.array,
        x_act: mx.array,
        y_pass: mx.array,
        y_mode: mx.array,
        optimizer: optim.Optimizer,
        *,
        fm_weight: float = 0.4,
        var_weight: float = 0.05,
    ) -> float:
        """Execute one MLX ``value_and_grad`` + optimizer update step."""
        loss_and_grad = nn.value_and_grad(self, self._loss_fn)
        loss, grads = loss_and_grad(self, x_ctx, x_act, y_pass, y_mode, fm_weight, var_weight)
        optimizer.update(self, grads)
        mx.eval(self.parameters(), optimizer.state, loss)
        return float(loss.item())

    def _prepare_examples(
        self,
        examples: Sequence[Mapping[str, Any]],
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        n = len(examples)
        x_ctx_rows: list[np.ndarray] = []
        x_act_rows: list[np.ndarray] = []
        y_pass = np.zeros(n, dtype=np.float32)
        y_mode = np.zeros(n, dtype=np.int32)

        for i, ex in enumerate(examples):
            passed = bool(ex.get("passed", False))
            fm_raw = str(ex.get("failure_mode") or "")
            if fm_raw in FAILURE_MODE_TO_IDX:
                fm_idx = FAILURE_MODE_TO_IDX[fm_raw]
            else:
                fm_idx = 0 if passed else FAILURE_MODE_TO_IDX["test_failed"]

            if "h_ctx" in ex and "h_act" in ex:
                hc = np.asarray(ex["h_ctx"], dtype=np.float32).reshape(-1)
                ha = np.asarray(ex["h_act"], dtype=np.float32).reshape(-1)
                x_ctx_rows.append(hc)
                x_act_rows.append(ha)
            else:
                prompt = str(ex.get("prompt") or ex.get("user_prompt") or ex.get("query") or "")
                candidate = str(
                    ex.get("candidate")
                    or ex.get("response")
                    or ex.get("patch")
                    or ex.get("completion")
                    or ex.get("output")
                    or ""
                )
                hits = int(ex.get("handbook_hits", 0) or 0)
                xc_f32, xa_f32 = _encode_pair_mlx(prompt, candidate, hits, self.feat_dim)
                x_ctx_rows.append(xc_f32)
                x_act_rows.append(xa_f32)

            y_pass[i] = 1.0 if passed else 0.0
            y_mode[i] = fm_idx

        return (
            mx.array(np.stack(x_ctx_rows, axis=0), dtype=mx.float32),
            mx.array(np.stack(x_act_rows, axis=0), dtype=mx.float32),
            mx.array(y_pass, dtype=mx.float32),
            mx.array(y_mode, dtype=mx.int32),
        )

    def calibrate(
        self,
        examples: Sequence[Mapping[str, Any]],
        *,
        epochs: int = 25,
        lr: float = 1e-2,
        batch_size: int = 16,
        fm_weight: float = 0.4,
        var_weight: float = 0.05,
        seed: int = 0,
    ) -> dict[str, float | int]:
        """Train/calibrate the MLX critic via Adam + ``mlx.nn.value_and_grad``.

        Accepts either text examples (``prompt``, ``candidate``, ``passed``,
        optional ``failure_mode``, ``handbook_hits``) or raw hidden-state
        examples (``h_ctx``, ``h_act``, ``passed``, optional ``failure_mode``).
        """
        n = len(examples)
        if n == 0:
            return {
                "loss_before": 0.0,
                "loss_after": 0.0,
                "accuracy": 0.0,
                "n_samples": 0,
            }

        X_ctx, X_act, y_pass, y_mode = self._prepare_examples(examples)

        def _eval_metrics() -> tuple[float, float, np.ndarray]:
            loss = self._loss_fn(self, X_ctx, X_act, y_pass, y_mode, fm_weight, var_weight)
            pass_logit, _, _, z_joint = self.forward_tensors(X_ctx, X_act)
            preds = (mx.sigmoid(pass_logit) >= 0.5).astype(mx.float32)
            acc = mx.mean((preds == y_pass).astype(mx.float32))
            mx.eval(loss, acc, z_joint)
            return float(loss.item()), float(acc.item()), np.asarray(z_joint, dtype=np.float64)

        loss_before, _, _ = _eval_metrics()

        optimizer = optim.Adam(learning_rate=float(lr))
        loss_and_grad = nn.value_and_grad(self, self._loss_fn)
        rng = np.random.default_rng(seed)
        bs = max(1, min(int(batch_size), n))

        for _ in range(max(int(epochs), 0)):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                idx = mx.array(perm[start : start + bs], dtype=mx.int32)
                loss, grads = loss_and_grad(
                    self,
                    X_ctx[idx],
                    X_act[idx],
                    y_pass[idx],
                    y_mode[idx],
                    fm_weight,
                    var_weight,
                )
                optimizer.update(self, grads)
                mx.eval(self.parameters(), optimizer.state, loss)

        loss_after, accuracy, z_joint_np = _eval_metrics()
        self._reset_latent_stats(z_joint_np)
        self.calibration_samples += n
        self.calibration_runs += 1

        return {
            "loss_before": float(loss_before),
            "loss_after": float(loss_after),
            "accuracy": float(accuracy),
            "n_samples": int(n),
        }

    # ------------------------------------------------------------ persistence

    def save(self, world_model_dir: str | Path) -> Path:
        """Persist MLX critic weights (``critic_mlx.npz``) and metadata (``world_mlx.json``)."""
        out_dir = Path(world_model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        flat_params = {k: v for k, v in tree_flatten(self.parameters())}
        flat_params["_latent_mean"] = mx.array(self._latent_mean.astype(np.float32))
        flat_params["_latent_m2"] = mx.array(self._latent_m2.astype(np.float32))
        mx.eval(*flat_params.values())

        weights_path = out_dir / "critic_mlx.npz"
        mx.savez(str(weights_path), **flat_params)
        weights_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

        meta = {
            "schema": MLX_CRITIC_SCHEMA,
            "architecture": "mlx-jepa-critic",
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "latent_count": self._latent_count,
            "calibration_samples": self.calibration_samples,
            "calibration_runs": self.calibration_runs,
            "weights_file": weights_path.name,
            "weights_sha256": weights_sha,
            "updated_at": now(),
        }
        atomic_write(
            out_dir / "world_mlx.json",
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        )
        return out_dir

    @classmethod
    def load(cls, world_model_dir: str | Path) -> MlxWorldModelCritic:
        """Load a previously saved MLX critic from ``world_model_dir``."""
        src_dir = Path(world_model_dir)
        meta_path = src_dir / "world_mlx.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"MLX world model metadata not found: {meta_path}")

        meta = json.loads(meta_path.read_text("utf-8"))
        weights_path = src_dir / meta.get("weights_file", "critic_mlx.npz")
        if not weights_path.is_file():
            raise FileNotFoundError(f"MLX world model weights not found: {weights_path}")

        expected_sha = meta.get("weights_sha256")
        if expected_sha and hashlib.sha256(weights_path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"MLX world model weights checksum mismatch for {weights_path}")

        critic = cls(
            feat_dim=int(meta["feat_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            seed=int(meta.get("seed", 0)),
        )

        loaded = mx.load(str(weights_path))
        assert isinstance(loaded, dict)
        param_items: list[tuple[str, mx.array]] = []
        for k, v in loaded.items():
            if k == "_latent_mean":
                critic._latent_mean = np.asarray(v, dtype=np.float64)
            elif k == "_latent_m2":
                critic._latent_m2 = np.asarray(v, dtype=np.float64)
            else:
                param_items.append((k, v))

        critic.update(tree_unflatten(param_items))
        mx.eval(critic.parameters())

        critic._latent_count = int(meta.get("latent_count", 0))
        critic.calibration_samples = int(meta.get("calibration_samples", 0))
        critic.calibration_runs = int(meta.get("calibration_runs", 0))
        return critic


class MlxFastWeightCortex:
    """Native Apple Silicon MLX Titans-style residual-stream fast-weight memory.

    Maintains MLX arrays ``M`` (``d x d``) and momentum ``S`` (``d x d``) so
    mid-session lessons can be written directly into the Spine's residual stream
    via ``h_mid + scale * (h_mid @ M)`` without modifying prompts.
    """

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        self.M: mx.array = mx.zeros((self.dim, self.dim), dtype=mx.float32)
        self.S: mx.array = mx.zeros((self.dim, self.dim), dtype=mx.float32)
        self.updates: int = 0
        mx.eval(self.M, self.S)

    def update_hidden(
        self,
        k_vec: mx.array | np.ndarray,
        v_target: mx.array | np.ndarray,
        *,
        surprise: float,
        momentum: float = 0.7,
        decay: float = 0.05,
        lr: float = 0.15,
    ) -> None:
        """Apply a Titans-style surprise-gated fast-weight update in MLX.

        Minimizes normalized associative loss ``0.5 * ||k M - v||_2^2 / ||k||_2^2``:
          - ``grad = outer(k, k @ M - v) / (||k||_2^2 + 1e-8)``
          - ``S_t = momentum * S_{t-1} - (lr * surprise) * grad``
          - ``M_t = (1 - decay) * M_{t-1} + S_t``
        """
        s = max(0.0, float(surprise))
        m = float(momentum)
        d = min(1.0, max(0.0, float(decay)))
        eta = max(0.0, float(lr))

        k = _to_mx_f32(k_vec)
        v = _to_mx_f32(v_target)
        if k.ndim > 1:
            k = mx.mean(k.reshape(-1, k.shape[-1]), axis=0)
        if v.ndim > 1:
            v = mx.mean(v.reshape(-1, v.shape[-1]), axis=0)
        if k.shape != (self.dim,) or v.shape != (self.dim,):
            raise ValueError(
                f"expected vectors of shape ({self.dim},), got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )

        k_norm_sq = mx.sum(k * k)
        if float(k_norm_sq.item()) > 1e-12 and s > 0.0 and eta > 0.0:
            err = (k @ self.M) - v
            grad = mx.outer(k, err) / (k_norm_sq + 1e-8)
            self.S = m * self.S - (eta * s) * grad
        else:
            self.S = m * self.S

        self.M = (1.0 - d) * self.M + self.S
        self.updates += 1
        mx.eval(self.M, self.S)

    def inject_residual(
        self,
        h_mid: mx.array | np.ndarray,
        *,
        scale: float = 0.1,
    ) -> mx.array:
        """Inject fast-weight memory directly into a Spine residual stream.

        Computes ``h_mid + scale * (h_mid @ M)`` for ``(d,)``, ``(B, d)``, or
        ``(B, T, d)`` hidden states.
        """
        h = _to_mx_f32(h_mid)
        if int(h.shape[-1]) != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got shape {tuple(h.shape)}")
        out = h + float(scale) * (h @ self.M)
        mx.eval(out)
        return out

    def reset(self) -> None:
        """Zero out fast weights ``M``, momentum ``S``, and update counter."""
        self.M = mx.zeros((self.dim, self.dim), dtype=mx.float32)
        self.S = mx.zeros((self.dim, self.dim), dtype=mx.float32)
        self.updates = 0
        mx.eval(self.M, self.S)

    def save(self, path: str | Path) -> Path:
        """Persist ``M`` and ``S`` via ``mx.savez`` to a directory or ``.npz`` path."""
        target = Path(path)
        if target.suffix == ".npz":
            target.parent.mkdir(parents=True, exist_ok=True)
            weights_path = target
            meta_path = target.with_suffix(".json")
        else:
            target.mkdir(parents=True, exist_ok=True)
            weights_path = target / "fast_cortex_mlx.npz"
            meta_path = target / "fast_cortex_mlx.json"

        mx.eval(self.M, self.S)
        mx.savez(
            str(weights_path),
            M=self.M,
            S=self.S,
            dim=mx.array([self.dim], dtype=mx.int32),
            updates=mx.array([self.updates], dtype=mx.int32),
        )
        meta = {
            "schema": MLX_CORTEX_SCHEMA,
            "dim": self.dim,
            "updates": self.updates,
            "weights_file": weights_path.name,
            "updated_at": now(),
        }
        atomic_write(meta_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path, *, dim: int = 64) -> MlxFastWeightCortex:
        """Load fast weights ``M`` and ``S`` from a directory or ``.npz`` path."""
        target = Path(path)
        weights_path = target if target.suffix == ".npz" else target / "fast_cortex_mlx.npz"
        if not weights_path.is_file():
            return cls(dim=dim)

        loaded = mx.load(str(weights_path))
        assert isinstance(loaded, dict)
        loaded_dim = int(loaded["dim"].item()) if "dim" in loaded else int(loaded["M"].shape[0])
        cortex = cls(dim=loaded_dim)
        if "M" in loaded:
            cortex.M = loaded["M"].astype(mx.float32)
        if "S" in loaded:
            cortex.S = loaded["S"].astype(mx.float32)
        if "updates" in loaded:
            cortex.updates = int(loaded["updates"].item())
        mx.eval(cortex.M, cortex.S)
        return cortex


def _format_struct_prompt(fields: Sequence[str], repr_name: str) -> str:
    field_lines = ", ".join(f"f{i}: {ty}" for i, ty in enumerate(fields))
    return (
        f"Compute the exact ABI layout for `#[repr({repr_name})] struct S {{ {field_lines} }}`. "
        "Report `size`, `align`, per-field `pads`, and `tail` padding in bytes."
    )


def _format_layout_response(layout: Mapping[str, Any]) -> str:
    return (
        f"size={int(layout['size'])}, "
        f"align={int(layout['align'])}, "
        f"pads={list(layout['pads'])}, "
        f"tail={int(layout['tail'])}"
    )


def dream_augmented_sleep_rows(
    failed_structs: list[tuple[list[str], str]],
    *,
    handbook: Any = None,
    max_dreams_per_failure: int = 6,
) -> list[dict[str, Any]]:
    """Expand failed struct/ABI episodes into contrastive ``soma sleep`` training rows.

    Uses ``egm.meta_egm.CounterfactualDreamer`` to generate boundary-probing
    counterfactual variants (repr switches, adjacent field swaps, and field type
    mutations) with exact ABI ground-truth positives and guaranteed-violating
    hard negatives.

    Each returned row contains:
      - ``prompt``: struct ABI layout prompt
      - ``positive_response``: exact verified layout string
      - ``negative_response``: hard-negative violating layout string
      - ``boundary_delta``: mutation kind and size/padding/alignment deltas
      - ``messages``: chat-format ``[user, assistant]`` pair for ``soma sleep``
      - ``fields``, ``repr``, ``positive``, ``negative``, ``source``
    """
    if not failed_structs or max_dreams_per_failure <= 0:
        return []

    from egm.meta_egm import CounterfactualDreamer

    dreamer = CounterfactualDreamer(handbook=handbook)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], str]] = set()

    for fields, repr_name in failed_structs:
        dreams = dreamer.dream_struct_boundaries(
            fields,
            repr_name,
            handbook=handbook,
            max_dreams=max_dreams_per_failure,
        )
        for dream in dreams:
            key = (tuple(dream["fields"]), str(dream["repr"]))
            if key in seen:
                continue
            seen.add(key)

            prompt = _format_struct_prompt(dream["fields"], dream["repr"])
            pos_resp = _format_layout_response(dream["positive"])
            neg_resp = _format_layout_response(dream["negative"])

            rows.append(
                {
                    "prompt": prompt,
                    "positive_response": pos_resp,
                    "negative_response": neg_resp,
                    "boundary_delta": dict(dream["boundary_delta"]),
                    "fields": list(dream["fields"]),
                    "repr": str(dream["repr"]),
                    "positive": dict(dream["positive"]),
                    "negative": dict(dream["negative"]),
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": pos_resp},
                    ],
                    "source": "counterfactual_dream",
                }
            )

    return rows

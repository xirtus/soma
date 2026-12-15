"""Megawave XXV: EMA-Free LeJEPA + Open-Weight Hidden-State & Attention-Graph-to-EGM Distiller.

Implements four composable primitives in pure MLX + NumPy + safetensors:

1. ``sketched_epps_pulley_sigreg``: Sketched 1D Epps-Pulley characteristic-function
   SIGReg (Balestriero & LeCun, LeJEPA) in ``O(B * M * num_t)`` time without any
   lagging EMA target encoder.
2. ``LeJepaWorldModel`` & ``LeJepaNoEmaTrainer``: Single-encoder, EMA-free
   action-conditioned LeJEPA world model cutting encoder VRAM by 50%.
3. ``distill_attention_graph_to_16kb_egm``: Zero-backprop attention-graph to
   exact 16,384-byte (``4096 x float32``) VSA EGM + ``soma.capsule/0.1`` emitter.
4. ``extract_logit_lens_surprise``: Layer-wise logit-lens symmetric Jensen-Shannon
   divergence in ``[0.0, 1.0]`` as ground-truth ``epistemic_surprise`` labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from safetensors.numpy import save_file

from .lora_to_organ import (
    CAPSULE_SCHEMA,
    DEFAULT_VSA_SEED,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    EGM_VSA_SCHEMA,
    encode_triple_vsa,
)

LOBE_FORMAT = "soma.lobe/1.0"
LOBE_TEMPORAL_FORECASTER_KIND = "temporal_forecaster"

__all__ = [
    "LOBE_FORMAT",
    "LOBE_TEMPORAL_FORECASTER_KIND",
    "LeJepaEncoder",
    "LeJepaPredictor",
    "LeJepaWorldModel",
    "LeJepaNoEmaTrainer",
    "MultiHorizonLeJepaWorldModel",
    "MultiHorizonTrainMetrics",
    "MultiHorizonLeJepaTrainer",
    "MlxPatchQuantileForecaster",
    "QuantileTrainMetrics",
    "MlxPatchQuantileTrainer",
    "pinball_loss",
    "sketched_epps_pulley_sigreg",
    "distill_attention_graph_to_16kb_egm",
    "extract_logit_lens_surprise",
    "build_tap_failure_features",
]


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via ``tempfile`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a ``.safetensors`` file atomically via ``tempfile`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _file_digests(path: Path) -> dict[str, str]:
    """Compute SHA-256 and BLAKE2b-256 hex digests for ``path``."""
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "blake2b": hashlib.blake2b(data, digest_size=32).hexdigest(),
    }


def _orthonormal_projection(in_dim: int, out_dim: int, seed: int = 0) -> mx.array:
    """Build a deterministic norm-preserving ``(in_dim, out_dim)`` projection."""
    rng = np.random.default_rng(int(seed) + in_dim * 1009 + out_dim * 37)
    if in_dim >= out_dim:
        raw = rng.standard_normal((in_dim, out_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        mat = q.astype(np.float32)
    else:
        raw = rng.standard_normal((out_dim, in_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        mat = q.T.astype(np.float32)
    proj = mx.array(mat, dtype=mx.float32)
    mx.eval(proj)
    return proj


def _ensure_2d_float32(z: mx.array) -> mx.array:
    """Coerce an MLX tensor to 2D ``(B, d)`` ``float32``."""
    z_f = z.astype(mx.float32)
    if z_f.ndim == 1:
        return z_f[None, :]
    if z_f.ndim > 2:
        return z_f.reshape(-1, z_f.shape[-1])
    return z_f


def sketched_epps_pulley_sigreg(
    z: mx.array,
    *,
    num_slices: int = 32,
    t_max: float = 3.0,
    num_t: int = 17,
    seed: int | None = None,
) -> mx.array:
    """Sketched 1D Epps-Pulley SIGReg isotropic Gaussian regularizer.

    Draws ``num_slices`` unit directions ``U`` in ``R^(d x M)``, projects
    ``z`` to 1D slices ``p = z @ U``, and compares the empirical characteristic
    function ``E_b[exp(i * t * p)]`` against the standard-normal CF
    ``phi_0(t) = exp(-0.5 * t^2)`` over ``t in [-t_max, t_max]`` weighted by
    ``w(t) = exp(-0.5 * t^2)`` in ``O(B * M * num_t)`` time.
    """
    if num_slices < 1:
        raise ValueError(f"num_slices must be >= 1, got {num_slices}")
    if t_max <= 0.0:
        raise ValueError(f"t_max must be > 0, got {t_max}")
    if num_t < 1:
        raise ValueError(f"num_t must be >= 1, got {num_t}")

    z_2d = _ensure_2d_float32(z)
    dim = int(z_2d.shape[-1])
    if dim < 1:
        raise ValueError("z must have non-zero feature dimension")

    if seed is not None:
        raw_u = mx.random.normal(
            (dim, num_slices),
            dtype=mx.float32,
            key=mx.random.key(int(seed)),
        )
    else:
        raw_u = mx.random.normal((dim, num_slices), dtype=mx.float32)

    u_norms = mx.sqrt(mx.sum(raw_u * raw_u, axis=0, keepdims=True) + 1e-12)
    u = raw_u / u_norms  # (d, M), unit-norm columns

    p = z_2d @ u  # (B, M)

    if num_t == 1:
        t = mx.array([float(t_max)], dtype=mx.float32)
    else:
        t = mx.linspace(-float(t_max), float(t_max), int(num_t)).astype(mx.float32)

    tp = p[:, :, None] * t[None, None, :]  # (B, M, num_t)
    cos_mean = mx.mean(mx.cos(tp), axis=0)  # (M, num_t)
    sin_mean = mx.mean(mx.sin(tp), axis=0)  # (M, num_t)

    phi_0 = mx.exp(-0.5 * (t * t))  # (num_t,)
    w = phi_0  # Epps-Pulley Gaussian weight exp(-0.5 * t^2)

    cos_err = cos_mean - phi_0[None, :]
    integrand = w[None, :] * (cos_err * cos_err + sin_mean * sin_mean)
    return mx.mean(integrand)


class LeJepaEncoder(nn.Module):
    """Single shared online encoder ``in_dim -> latent_dim`` (no EMA twin)."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if in_dim < 1 or latent_dim < 1:
            raise ValueError(f"in_dim and latent_dim must be >= 1, got {in_dim}, {latent_dim}")
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim or max(self.in_dim, self.latent_dim))
        self.in_norm = nn.BatchNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc1.weight = mx.random.normal((self.hidden_dim, self.in_dim)) * (
            (2.0 / float(self.in_dim)) ** 0.5
        )
        self.fc2.weight = mx.random.normal((self.latent_dim, self.hidden_dim)) * (
            (2.0 / float(self.hidden_dim)) ** 0.5
        )

    def __call__(self, x: mx.array) -> mx.array:
        x_f = _ensure_2d_float32(x)
        if x_f.shape[0] <= 1 and self.in_norm.training:
            rm = mx.stop_gradient(self.in_norm.running_mean)
            rv = mx.stop_gradient(self.in_norm.running_var)
            x_norm = (x_f - rm) / mx.sqrt(rv + self.in_norm.eps)
            if self.in_norm.affine:
                x_norm = x_norm * self.in_norm.weight + self.in_norm.bias
        else:
            x_norm = self.in_norm(x_f)
        h = nn.silu(self.fc1(x_norm))
        return self.fc2(h)


class LeJepaPredictor(nn.Module):
    """Action-conditioned latent predictor ``(z_before, z_action) -> z_pred_after``."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int | None = None,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim if action_dim is not None else self.latent_dim)
        self.hidden_dim = int(hidden_dim or (2 * self.latent_dim))
        in_features = self.latent_dim + self.action_dim
        self.in_norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.latent_dim)

    def __call__(self, z_before: mx.array, z_action: mx.array) -> mx.array:
        zb = z_before.astype(mx.float32)
        za = z_action.astype(mx.float32)
        x = mx.concatenate([zb, za], axis=-1)
        h = nn.silu(self.fc1(self.in_norm(x)))
        return zb + self.fc2(h)


class LeJepaWorldModel(nn.Module):
    """EMA-free single-encoder LeJEPA world model (50% encoder VRAM reduction)."""

    has_ema_copy: bool = False

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 64,
        *,
        hidden_dim: int | None = None,
        pred_hidden_dim: int | None = None,
        action_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim if action_dim is not None else self.latent_dim)
        self.has_ema_copy = False
        self.encoder = LeJepaEncoder(self.in_dim, self.latent_dim, hidden_dim=hidden_dim)
        self.predictor = LeJepaPredictor(
            self.latent_dim,
            action_dim=self.action_dim,
            hidden_dim=pred_hidden_dim,
        )

    def encode(self, x: mx.array) -> mx.array:
        """Encode observation tensor into the shared LeJEPA latent space."""
        return self.encoder(x)

    def predict(self, z_before: mx.array, z_action: mx.array) -> mx.array:
        """Predict next latent state from ``(z_before, z_action)``."""
        return self.predictor(z_before, z_action)

    def __call__(
        self, x_before: mx.array, z_action: mx.array
    ) -> tuple[mx.array, mx.array]:
        z_before = self.encoder(x_before)
        z_pred_after = self.predictor(z_before, z_action)
        return z_before, z_pred_after


class LeJepaNoEmaTrainer:
    """EMA-free LeJEPA trainer using sketched Epps-Pulley SIGReg + teacher alignment."""

    has_ema_copy: bool = False

    def __init__(
        self,
        model: LeJepaWorldModel,
        *,
        lr: float = 1e-3,
        lambda_sigreg: float = 0.5,
        lambda_teacher: float = 0.25,
        sigreg_num_slices: int = 32,
        sigreg_t_max: float = 3.0,
        sigreg_num_t: int = 17,
        max_grad_norm: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        if getattr(model, "has_ema_copy", False):
            raise ValueError("LeJepaNoEmaTrainer requires an EMA-free model")
        self.model = model
        self.has_ema_copy = False
        self.lambda_sigreg = float(lambda_sigreg)
        self.lambda_teacher = float(lambda_teacher)
        self.sigreg_num_slices = int(sigreg_num_slices)
        self.sigreg_t_max = float(sigreg_t_max)
        self.sigreg_num_t = int(sigreg_num_t)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = seed
        self.optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=1e-4)
        self._step = 0
        self._teacher_proj_cache: dict[int, mx.array] = {}
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss_fn)

    def _project_teacher(self, teacher_h_mid: mx.array) -> mx.array:
        t = _ensure_2d_float32(teacher_h_mid)
        t_dim = int(t.shape[-1])
        if t_dim == self.model.latent_dim:
            return t
        proj = self._teacher_proj_cache.get(t_dim)
        if proj is None:
            proj_seed = 0 if self.seed is None else int(self.seed)
            proj = _orthonormal_projection(t_dim, self.model.latent_dim, seed=proj_seed)
            self._teacher_proj_cache[t_dim] = proj
        return t @ proj

    def _loss_fn(
        self,
        model: LeJepaWorldModel,
        x_before: mx.array,
        z_action: mx.array,
        x_after: mx.array,
        teacher_h_mid_proj: mx.array | None,
        step_seed: int | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
        xb = _ensure_2d_float32(x_before)
        xa = _ensure_2d_float32(x_after)
        za_in = _ensure_2d_float32(z_action)
        if int(za_in.shape[-1]) == model.action_dim:
            act = za_in
        elif int(za_in.shape[-1]) == model.in_dim:
            act = model.encoder(za_in)
        else:
            raise ValueError(
                f"Expected z_action last dim {model.action_dim} or {model.in_dim}, "
                f"got {za_in.shape[-1]}"
            )

        z_before = model.encoder(xb)
        z_pred_after = model.predictor(z_before, act)
        z_after_online = model.encoder(xa)

        pred_loss = mx.mean((z_pred_after - z_after_online) ** 2)

        sig_before = sketched_epps_pulley_sigreg(
            z_before,
            num_slices=self.sigreg_num_slices,
            t_max=self.sigreg_t_max,
            num_t=self.sigreg_num_t,
            seed=step_seed,
        )
        sig_after_seed = None if step_seed is None else step_seed + 100003
        sig_after = sketched_epps_pulley_sigreg(
            z_after_online,
            num_slices=self.sigreg_num_slices,
            t_max=self.sigreg_t_max,
            num_t=self.sigreg_num_t,
            seed=sig_after_seed,
        )
        sigreg_val = sig_before + sig_after

        if teacher_h_mid_proj is not None:
            t_proj = mx.stop_gradient(self._project_teacher(teacher_h_mid_proj))
            z_norm = z_after_online / (
                mx.sqrt(mx.sum(z_after_online * z_after_online, axis=-1, keepdims=True)) + 1e-8
            )
            t_norm = t_proj / (
                mx.sqrt(mx.sum(t_proj * t_proj, axis=-1, keepdims=True)) + 1e-8
            )
            teacher_loss = mx.mean(1.0 - mx.sum(z_norm * t_norm, axis=-1))
        else:
            teacher_loss = mx.array(0.0, dtype=mx.float32)

        total_loss = (
            pred_loss
            + self.lambda_sigreg * sigreg_val
            + self.lambda_teacher * teacher_loss
        )
        return total_loss, (pred_loss, sigreg_val, teacher_loss, z_before, z_after_online)

    def train_step(
        self,
        x_before: mx.array,
        z_action: mx.array,
        x_after: mx.array,
        teacher_h_mid_proj: mx.array | None = None,
    ) -> dict[str, Any]:
        """Run one EMA-free optimization step and return scalar metrics."""
        step_seed = None if self.seed is None else int(self.seed) + self._step * 7
        (total_loss, aux), grads = self._loss_and_grad(
            self.model,
            x_before,
            z_action,
            x_after,
            teacher_h_mid_proj,
            step_seed,
        )
        pred_loss, sigreg_val, teacher_loss, z_before, z_after_online = aux

        if self.max_grad_norm > 0.0:
            grads, _ = optim.clip_grad_norm(grads, max_norm=self.max_grad_norm)

        self.optimizer.update(self.model, grads)

        z_all = mx.concatenate([z_before, z_after_online], axis=0)
        z_centered = z_all - mx.mean(z_all, axis=0, keepdims=True)
        latent_std = mx.mean(mx.sqrt(mx.mean(z_centered * z_centered, axis=0) + 1e-8))

        mx.eval(
            self.model.parameters(),
            self.optimizer.state,
            total_loss,
            pred_loss,
            sigreg_val,
            teacher_loss,
            latent_std,
        )
        self._step += 1

        return {
            "step": self._step,
            "total_loss": float(total_loss.item()),
            "pred_loss": float(pred_loss.item()),
            "sigreg_loss": float(sigreg_val.item()),
            "teacher_loss": float(teacher_loss.item()),
            "latent_std": float(latent_std.item()),
            "has_ema_copy": False,
        }


def distill_attention_graph_to_16kb_egm(
    tokens: list[str] | Sequence[str],
    attn_weights: np.ndarray,
    out_dir: str | Path,
    organ_name: str = "egm_attn_graph",
    top_k_edges: int = 32,
    min_weight: float = 0.08,
    *,
    seed: int = DEFAULT_VSA_SEED,
) -> dict[str, Any]:
    """Distill a multi-head or 2D attention graph into an exact 16 KB VSA EGM + capsule.

    Averages across attention heads when ``attn_weights`` is 3D ``(H, T, T)``,
    masks self-diagonal weights, extracts the top-``top_k_edges`` cross-token
    relational edges ``(src_token, "attends_to", dst_token, weight)`` above
    ``min_weight``, binds them via deterministic seeded VSA into a ``4096 x float32``
    (16,384-byte) ``<organ_name>.egm.safetensors`` under key
    ``"egm.vsa_superposition"``, and emits a ``soma.capsule/0.1`` ``capsule.json``.
    """
    token_list = [str(tok) for tok in tokens]
    n_tokens = len(token_list)
    if n_tokens == 0:
        raise ValueError("tokens must be non-empty")
    if top_k_edges < 1:
        raise ValueError(f"top_k_edges must be >= 1, got {top_k_edges}")

    attn = np.asarray(attn_weights, dtype=np.float64)
    if attn.ndim == 3:
        attn_2d = np.mean(attn, axis=0)
    elif attn.ndim == 2:
        attn_2d = attn.copy()
    else:
        raise ValueError(
            f"Expected 2D (T, T) or 3D (H, T, T) attn_weights, got shape {attn.shape}"
        )

    if attn_2d.shape != (n_tokens, n_tokens):
        raise ValueError(
            f"Attention shape {attn_2d.shape} does not match len(tokens)={n_tokens}"
        )

    np.fill_diagonal(attn_2d, 0.0)

    candidates: list[tuple[float, int, int]] = []
    for i in range(n_tokens):
        for j in range(n_tokens):
            if i == j:
                continue
            w = float(attn_2d[i, j])
            if w >= float(min_weight):
                candidates.append((w, i, j))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected = candidates[: int(top_k_edges)]

    top_edges: list[tuple[str, str, str, float]] = [
        (token_list[i], "attends_to", token_list[j], float(w))
        for w, i, j in selected
    ]

    superposition = np.zeros(EGM_VSA_DIM, dtype=np.float64)
    for src, rel, dst, w in top_edges:
        edge_vec = encode_triple_vsa(
            src,
            rel,
            dst,
            dim=EGM_VSA_DIM,
            seed=int(seed),
            binding_mode="circular_conv",
        )
        superposition += float(w) * edge_vec.astype(np.float64)

    norm = float(np.linalg.norm(superposition))
    if norm > 1e-12:
        superposition /= norm
    vsa_vec = superposition.astype(np.float32)

    if vsa_vec.shape != (EGM_VSA_DIM,) or vsa_vec.dtype != np.float32 or vsa_vec.nbytes != EGM_VSA_BYTES:
        raise ValueError(
            f"Invalid EGM tensor layout: shape={vsa_vec.shape}, dtype={vsa_vec.dtype}, nbytes={vsa_vec.nbytes}"
        )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_organ = organ_name.strip() or "egm_attn_graph"
    egm_path = target_dir / f"{clean_organ}.egm.safetensors"
    capsule_path = target_dir / "capsule.json"

    _atomic_save_safetensors(
        {"egm.vsa_superposition": vsa_vec},
        egm_path,
        metadata={
            "schema": EGM_VSA_SCHEMA,
            "organ_name": clean_organ,
            "dim": str(EGM_VSA_DIM),
            "bytes": str(EGM_VSA_BYTES),
            "edges_extracted": str(len(top_edges)),
            "binding_mode": "circular_conv",
            "source": "attention_graph_zero_backprop",
        },
    )
    egm_digests = _file_digests(egm_path)

    capsule_body: dict[str, Any] = {
        "schema": CAPSULE_SCHEMA,
        "capsule_id": f"attn-egm-{clean_organ}",
        "organ_name": clean_organ,
        "spine_agnostic": True,
        "source_kind": "attention_graph_zero_backprop",
        "egm_16kb_bytes": EGM_VSA_BYTES,
        "egm_16kb_file_bytes": int(egm_path.stat().st_size),
        "egm_16kb_sha256": egm_digests["sha256"],
        "egm_16kb_blake2b": egm_digests["blake2b"],
        "edges_extracted": len(top_edges),
        "triples": [[src, rel, dst] for src, rel, dst, _ in top_edges],
        "top_edges": [
            {
                "subject": src,
                "relation": rel,
                "object": dst,
                "weight": w,
            }
            for src, rel, dst, w in top_edges
        ],
        "artifacts": {
            "egm_16kb": {
                "path": egm_path.name,
                "tensor_key": "egm.vsa_superposition",
                "tensor_bytes": EGM_VSA_BYTES,
                **egm_digests,
            }
        },
    }
    canonical_bytes = json.dumps(
        capsule_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    capsule_manifest = {
        **capsule_body,
        "content_hash_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        "content_hash_blake2b": hashlib.blake2b(canonical_bytes, digest_size=32).hexdigest(),
    }
    _atomic_write_text(
        capsule_path,
        json.dumps(capsule_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )

    return {
        "egm_path": egm_path,
        "capsule_path": capsule_path,
        "egm_bytes": EGM_VSA_BYTES,
        "edges_extracted": len(top_edges),
        "top_edges": top_edges,
    }


def extract_logit_lens_surprise(
    early_logits: mx.array | np.ndarray,
    final_logits: mx.array | np.ndarray,
) -> mx.array:
    """Compute normalized symmetric Jensen-Shannon divergence in ``[0.0, 1.0]``.

    Measures layer-wise logit-lens disagreement between ``early_logits`` and
    ``final_logits`` as ground-truth ``epistemic_surprise`` labels for Tier 1
    ``WorldModelCritic``.
    """
    early = early_logits if isinstance(early_logits, mx.array) else mx.array(early_logits)
    final = final_logits if isinstance(final_logits, mx.array) else mx.array(final_logits)
    early_f = early.astype(mx.float32)
    final_f = final.astype(mx.float32)
    if early_f.shape != final_f.shape:
        raise ValueError(
            f"early_logits shape {early_f.shape} must match final_logits shape {final_f.shape}"
        )

    log_p = nn.log_softmax(early_f, axis=-1)
    log_q = nn.log_softmax(final_f, axis=-1)
    p = mx.exp(log_p)
    q = mx.exp(log_q)

    log_m = mx.logaddexp(log_p, log_q) - math.log(2.0)
    kl_pm = mx.sum(mx.where(p > 1e-30, p * (log_p - log_m), 0.0), axis=-1)
    kl_qm = mx.sum(mx.where(q > 1e-30, q * (log_q - log_m), 0.0), axis=-1)

    jsd = 0.5 * (kl_pm + kl_qm) / math.log(2.0)
    return mx.clip(jsd, 0.0, 1.0)


def _as_mx_float32(arr: mx.array | np.ndarray) -> mx.array:
    """Convert an MLX array or NumPy array into a ``float32`` MLX array."""
    if isinstance(arr, mx.array):
        return arr.astype(mx.float32)
    return mx.array(np.asarray(arr, dtype=np.float32), dtype=mx.float32)


def _resolve_num_heads(dim: int, requested: int) -> int:
    """Pick the largest head count ``<= requested`` that evenly divides ``dim``."""
    target = max(1, min(int(dim), int(requested)))
    for h in range(target, 0, -1):
        if dim % h == 0:
            return h
    return 1


def _sinusoidal_pos_encoding(seq_len: int, dim: int) -> mx.array:
    """Build deterministic ``(1, seq_len, dim)`` float32 sinusoidal encodings."""
    if seq_len < 1 or dim < 1:
        raise ValueError(f"seq_len and dim must be >= 1, got {seq_len}, {dim}")
    positions = np.arange(seq_len, dtype=np.float32)[:, None]
    half_dim = (dim + 1) // 2
    denom = max(1, half_dim)
    freqs = np.exp(-math.log(10000.0) * np.arange(half_dim, dtype=np.float32) / float(denom))
    angles = positions * freqs[None, :]
    emb = np.zeros((seq_len, dim), dtype=np.float32)
    sin_vals = np.sin(angles)
    cos_vals = np.cos(angles)
    emb[:, 0::2] = sin_vals[:, : emb[:, 0::2].shape[1]]
    if dim > 1:
        emb[:, 1::2] = cos_vals[:, : emb[:, 1::2].shape[1]]
    return mx.array(emb[None, :, :], dtype=mx.float32)


def _validate_lobe_name(name: str) -> str:
    """Validate and normalize a ``.lobe`` cartridge stem."""
    clean = name.strip()
    if not clean or clean in {".", ".."} or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Invalid lobe name: {name!r}")
    return clean


class MultiHorizonLeJepaWorldModel(nn.Module):
    """EMA-free single-encoder multi-horizon masked-patch LeJEPA world model."""

    has_ema_copy: bool = False

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 64,
        action_dim: int | None = None,
        *,
        hidden_dim: int | None = None,
        pred_hidden_dim: int | None = None,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if in_dim < 1 or latent_dim < 1:
            raise ValueError(f"in_dim and latent_dim must be >= 1, got {in_dim}, {latent_dim}")
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim if action_dim is not None else self.latent_dim)
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        self.hidden_dim = int(hidden_dim or max(self.in_dim, self.latent_dim))
        self.pred_hidden_dim = int(pred_hidden_dim or (2 * self.latent_dim))
        self.num_heads = _resolve_num_heads(self.latent_dim, int(num_heads))
        self.has_ema_copy = False

        # Strictly single shared online encoder (zero lagging EMA twin).
        self.encoder = LeJepaEncoder(self.in_dim, self.latent_dim, hidden_dim=self.hidden_dim)

        # Multi-horizon masked-patch predictor components.
        self.mask_token = mx.random.normal((1, 1, self.latent_dim), dtype=mx.float32) * 0.02
        self.ctx_pos_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.fut_pos_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.act_proj = nn.Linear(self.action_dim, self.latent_dim)

        self.ctx_norm = nn.LayerNorm(self.latent_dim)
        self.q_norm = nn.LayerNorm(self.latent_dim)
        self.cross_attn = nn.MultiHeadAttention(self.latent_dim, self.num_heads)
        self.self_norm = nn.LayerNorm(self.latent_dim)
        self.self_attn = nn.MultiHeadAttention(self.latent_dim, self.num_heads)
        self.ffn_norm = nn.LayerNorm(self.latent_dim)
        self.ffn_in = nn.Linear(self.latent_dim, self.pred_hidden_dim)
        self.ffn_out = nn.Linear(self.pred_hidden_dim, self.latent_dim)
        self.head = nn.Linear(self.latent_dim, self.latent_dim)

    def encode_patches(self, h_patches: mx.array | np.ndarray) -> mx.array:
        """Map teacher ``h_mid`` patches ``(B, T, D_in)`` or ``(B, D_in)`` into latent space."""
        x = _as_mx_float32(h_patches)
        if x.ndim == 2:
            if int(x.shape[-1]) != self.in_dim:
                raise ValueError(f"Expected feature dim {self.in_dim}, got {x.shape[-1]}")
            return self.encoder(x)
        if x.ndim != 3:
            raise ValueError(f"Expected 2D (B, D_in) or 3D (B, T, D_in), got shape {x.shape}")
        b, t, d = x.shape
        if int(d) != self.in_dim:
            raise ValueError(f"Expected feature dim {self.in_dim}, got {d}")
        z = self.encoder(x.reshape(int(b) * int(t), int(d)))
        return z.reshape(int(b), int(t), self.latent_dim)

    def encode(self, h_patches: mx.array | np.ndarray) -> mx.array:
        """Alias for :meth:`encode_patches`."""
        return self.encode_patches(h_patches)

    def predict_horizon(
        self,
        z_ctx: mx.array | np.ndarray,
        actions: mx.array | np.ndarray,
    ) -> mx.array:
        """Predict all ``K`` future masked latent patches ``(B, K, D_latent)`` in one pass."""
        zc = _as_mx_float32(z_ctx)
        act = _as_mx_float32(actions)
        if zc.ndim == 2:
            zc = zc[:, None, :]
        if act.ndim == 2:
            act = act[:, None, :]
        if zc.ndim != 3:
            raise ValueError(f"Expected z_ctx shape (B, T_ctx, D_latent), got {zc.shape}")
        if act.ndim != 3:
            raise ValueError(f"Expected actions shape (B, K, D_act), got {act.shape}")

        batch_size, t_ctx, z_dim = int(zc.shape[0]), int(zc.shape[1]), int(zc.shape[2])
        act_batch, k_steps, act_dim = int(act.shape[0]), int(act.shape[1]), int(act.shape[2])
        if batch_size != act_batch:
            raise ValueError(f"Batch mismatch: z_ctx={batch_size}, actions={act_batch}")
        if z_dim != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {z_dim}")
        if act_dim != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {act_dim}")
        if t_ctx < 1 or k_steps < 1:
            raise ValueError(f"t_ctx and horizon K must be >= 1, got {t_ctx}, {k_steps}")

        ctx_pe = _sinusoidal_pos_encoding(t_ctx, self.latent_dim)
        ctx_h = self.ctx_norm(zc + self.ctx_pos_proj(ctx_pe))

        fut_pe = _sinusoidal_pos_encoding(k_steps, self.latent_dim)
        queries = self.q_norm(
            self.mask_token + self.fut_pos_proj(fut_pe) + self.act_proj(act)
        )

        h = queries + self.cross_attn(queries, ctx_h, ctx_h)
        causal_mask = mx.triu(mx.full((k_steps, k_steps), -1e9, dtype=mx.float32), k=1)
        h_self = self.self_norm(h)
        h = h + self.self_attn(h_self, h_self, h_self, mask=causal_mask)

        h_ffn = self.ffn_norm(h)
        h = h + self.ffn_out(nn.silu(self.ffn_in(h_ffn)))

        z_anchor = zc[:, -1:, :]
        return z_anchor + self.head(h)

    def __call__(
        self,
        h_ctx: mx.array | np.ndarray,
        actions: mx.array | np.ndarray,
    ) -> tuple[mx.array, mx.array]:
        z_ctx = self.encode_patches(h_ctx)
        z_pred = self.predict_horizon(z_ctx, actions)
        return z_ctx, z_pred


@dataclass
class MultiHorizonTrainMetrics:
    """Metrics returned by :meth:`MultiHorizonLeJepaTrainer.train`."""

    steps: int
    initial_loss: float
    final_loss: float
    final_sigreg: float
    horizon_k: int
    has_ema_copy: bool = False
    initial_pred_loss: float = 0.0
    final_pred_loss: float = 0.0
    latent_std: float = 0.0


class MultiHorizonLeJepaTrainer:
    """EMA-free multi-horizon LeJEPA trainer with sketched Epps-Pulley SIGReg."""

    has_ema_copy: bool = False

    def __init__(
        self,
        model: MultiHorizonLeJepaWorldModel,
        *,
        lr: float = 1e-3,
        lambda_sigreg: float = 15.0,
        sigreg_num_slices: int = 32,
        sigreg_t_max: float = 3.0,
        sigreg_num_t: int = 17,
        max_grad_norm: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        if getattr(model, "has_ema_copy", False):
            raise ValueError("MultiHorizonLeJepaTrainer requires an EMA-free model")
        if max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0.0, got {max_grad_norm}")
        self.model = model
        self.has_ema_copy = False
        self.lambda_sigreg = float(lambda_sigreg)
        self.sigreg_num_slices = int(sigreg_num_slices)
        self.sigreg_t_max = float(sigreg_t_max)
        self.sigreg_num_t = int(sigreg_num_t)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = seed
        self.optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=1e-4)
        self._step = 0
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss_fn)

    def _loss_fn(
        self,
        model: MultiHorizonLeJepaWorldModel,
        h_seq: mx.array,
        actions: mx.array,
        step_seed: int | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
        h = _as_mx_float32(h_seq)
        act = _as_mx_float32(actions)
        if h.ndim != 3:
            raise ValueError(f"Expected h_seq shape (B, T_ctx + K, D_in), got {h.shape}")
        if act.ndim != 3:
            raise ValueError(f"Expected actions shape (B, K, D_act), got {act.shape}")
        if int(h.shape[0]) != int(act.shape[0]):
            raise ValueError(f"Batch mismatch: h_seq={h.shape[0]}, actions={act.shape[0]}")

        k_steps = int(act.shape[1])
        t_total = int(h.shape[1])
        t_ctx = t_total - k_steps
        if t_ctx < 1 or k_steps < 1:
            raise ValueError(
                f"h_seq length ({t_total}) must exceed action horizon ({k_steps}) by >= 1"
            )

        z_all = model.encode_patches(h)
        z_ctx = z_all[:, :t_ctx, :]
        z_future = z_all[:, t_ctx:, :]

        z_pred = model.predict_horizon(z_ctx, act)
        pred_loss = mx.mean((z_pred - z_future) ** 2)

        z_flat = mx.concatenate(
            [
                z_all.reshape(-1, model.latent_dim),
                z_pred.reshape(-1, model.latent_dim),
            ],
            axis=0,
        )
        sigreg_val = sketched_epps_pulley_sigreg(
            z_flat,
            num_slices=self.sigreg_num_slices,
            t_max=self.sigreg_t_max,
            num_t=self.sigreg_num_t,
            seed=step_seed,
        )
        total_loss = pred_loss + self.lambda_sigreg * sigreg_val
        return total_loss, (pred_loss, sigreg_val, z_all, z_pred)

    def train_step(
        self,
        h_seq: mx.array | np.ndarray,
        actions: mx.array | np.ndarray,
    ) -> dict[str, Any]:
        """Run one EMA-free multi-horizon rollout optimization step."""
        h_mx = _as_mx_float32(h_seq)
        act_mx = _as_mx_float32(actions)
        step_seed = None if self.seed is None else int(self.seed) + self._step * 11
        (total_loss, aux), grads = self._loss_and_grad(
            self.model,
            h_mx,
            act_mx,
            step_seed,
        )
        pred_loss, sigreg_val, z_all, _ = aux

        if self.max_grad_norm > 0.0:
            grads, _ = optim.clip_grad_norm(grads, max_norm=self.max_grad_norm)

        self.optimizer.update(self.model, grads)

        z_flat = z_all.reshape(-1, self.model.latent_dim)
        z_centered = z_flat - mx.mean(z_flat, axis=0, keepdims=True)
        latent_std = mx.mean(mx.sqrt(mx.mean(z_centered * z_centered, axis=0) + 1e-8))

        mx.eval(
            self.model.parameters(),
            self.optimizer.state,
            total_loss,
            pred_loss,
            sigreg_val,
            latent_std,
        )
        self._step += 1

        return {
            "step": self._step,
            "total_loss": float(total_loss.item()),
            "pred_loss": float(pred_loss.item()),
            "sigreg_loss": float(sigreg_val.item()),
            "latent_std": float(latent_std.item()),
            "horizon_k": int(act_mx.shape[1]),
            "has_ema_copy": False,
        }

    def train(
        self,
        h_seq: mx.array | np.ndarray,
        actions: mx.array | np.ndarray,
        *,
        steps: int = 20,
    ) -> MultiHorizonTrainMetrics:
        """Train across ``steps`` iterations and return :class:`MultiHorizonTrainMetrics`."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        h_mx = _as_mx_float32(h_seq)
        act_mx = _as_mx_float32(actions)

        first: dict[str, Any] | None = None
        last: dict[str, Any] | None = None
        for _ in range(int(steps)):
            step_metrics = self.train_step(h_mx, act_mx)
            if first is None:
                first = step_metrics
            last = step_metrics

        assert first is not None and last is not None
        return MultiHorizonTrainMetrics(
            steps=int(steps),
            initial_loss=float(first["total_loss"]),
            final_loss=float(last["total_loss"]),
            final_sigreg=float(last["sigreg_loss"]),
            horizon_k=int(last["horizon_k"]),
            has_ema_copy=False,
            initial_pred_loss=float(first["pred_loss"]),
            final_pred_loss=float(last["pred_loss"]),
            latent_std=float(last["latent_std"]),
        )

    def filter_noisy_latent_sequence(
        self,
        h_seq: mx.array | np.ndarray,
        actions: mx.array | np.ndarray,
    ) -> mx.array:
        """Predict denoised future latent patches from noisy trajectory observations.

        Accepts either full ``(B, T_ctx + K, D_in)`` trajectories (slicing the
        first ``T_ctx`` steps as context) or context-only ``(B, T_ctx, D_in)``
        when ``T_ctx <= K``.
        """
        h_mx = _as_mx_float32(h_seq)
        act_mx = _as_mx_float32(actions)
        if h_mx.ndim != 3:
            raise ValueError(f"Expected h_seq shape (B, T, D_in), got {h_mx.shape}")
        if act_mx.ndim != 3:
            raise ValueError(f"Expected actions shape (B, K, D_act), got {act_mx.shape}")

        t_total = int(h_mx.shape[1])
        k_steps = int(act_mx.shape[1])
        t_ctx = t_total - k_steps if t_total > k_steps else t_total
        h_ctx = h_mx[:, :t_ctx, :]
        z_ctx = self.model.encode_patches(h_ctx)
        z_pred = self.model.predict_horizon(z_ctx, act_mx)
        mx.eval(z_pred)
        return z_pred


def pinball_loss(
    y_true: mx.array | np.ndarray,
    p10: mx.array | np.ndarray,
    p50: mx.array | np.ndarray,
    p90: mx.array | np.ndarray,
    *,
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9),
) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
    """Compute quantile pinball loss across ``(q10, q50, q90)`` predictions."""
    y = _as_mx_float32(y_true)
    preds = (_as_mx_float32(p10), _as_mx_float32(p50), _as_mx_float32(p90))
    per_q: list[mx.array] = []
    for q, y_hat in zip(quantiles, preds):
        if y.shape != y_hat.shape:
            raise ValueError(f"Target shape {y.shape} must match quantile prediction shape {y_hat.shape}")
        err = y - y_hat
        loss_q = mx.mean(mx.maximum(float(q) * err, (float(q) - 1.0) * err))
        per_q.append(loss_q)
    total = (per_q[0] + per_q[1] + per_q[2]) / 3.0
    return total, (per_q[0], per_q[1], per_q[2])


class MlxPatchQuantileForecaster(nn.Module):
    """Compact TimesFM-style patched quantile forecaster emitting monotonic (p10, p50, p90)."""

    def __init__(
        self,
        patch_len: int = 8,
        num_patches: int = 4,
        horizon: int = 4,
        covariate_dim: int = 4,
        hidden_dim: int = 64,
        *,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if patch_len < 1 or num_patches < 1 or horizon < 1 or hidden_dim < 1:
            raise ValueError(
                "patch_len, num_patches, horizon, and hidden_dim must all be >= 1"
            )
        if covariate_dim < 0:
            raise ValueError(f"covariate_dim must be >= 0, got {covariate_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.patch_len = int(patch_len)
        self.num_patches = int(num_patches)
        self.context_len = self.patch_len * self.num_patches
        self.horizon = int(horizon)
        self.covariate_dim = int(covariate_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = _resolve_num_heads(self.hidden_dim, int(num_heads))
        self.num_layers = int(num_layers)

        self.patch_embed = nn.Linear(self.patch_len, self.hidden_dim)
        self.patch_pos_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.blocks: list[dict[str, nn.Module]] = []
        for _ in range(self.num_layers):
            self.blocks.append(
                {
                    "norm1": nn.LayerNorm(self.hidden_dim),
                    "attn": nn.MultiHeadAttention(self.hidden_dim, self.num_heads),
                    "norm2": nn.LayerNorm(self.hidden_dim),
                    "ffn_in": nn.Linear(self.hidden_dim, 2 * self.hidden_dim),
                    "ffn_out": nn.Linear(2 * self.hidden_dim, self.hidden_dim),
                }
            )

        self.horizon_pos_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        if self.covariate_dim > 0:
            self.cov_proj = nn.Linear(self.covariate_dim, self.hidden_dim)
        self.fut_norm = nn.LayerNorm(self.hidden_dim)
        self.horizon_cross_attn = nn.MultiHeadAttention(self.hidden_dim, self.num_heads)
        self.fut_ffn_norm = nn.LayerNorm(self.hidden_dim)
        self.fut_ffn_in = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
        self.fut_ffn_out = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.quantile_head = nn.Linear(self.hidden_dim, 3)

    def _reshape_patches(self, history: mx.array | np.ndarray) -> mx.array:
        x = _as_mx_float32(history)
        if x.ndim == 2:
            b, total_len = int(x.shape[0]), int(x.shape[1])
            if total_len != self.context_len:
                raise ValueError(
                    f"Expected history length {self.context_len} "
                    f"(num_patches={self.num_patches} * patch_len={self.patch_len}), got {total_len}"
                )
            return x.reshape(b, self.num_patches, self.patch_len)
        if x.ndim == 3:
            if int(x.shape[1]) == self.num_patches and int(x.shape[2]) == self.patch_len:
                return x
            if int(x.shape[1]) == self.context_len and int(x.shape[2]) == 1:
                return x.reshape(int(x.shape[0]), self.num_patches, self.patch_len)
        raise ValueError(
            f"Expected history shape (B, {self.context_len}) or "
            f"(B, {self.num_patches}, {self.patch_len}), got {x.shape}"
        )

    def _reshape_covariates(
        self,
        future_covariates: mx.array | np.ndarray | None,
        batch_size: int,
    ) -> mx.array | None:
        if self.covariate_dim == 0:
            return None
        if future_covariates is None:
            return mx.zeros((batch_size, self.horizon, self.covariate_dim), dtype=mx.float32)
        cov = _as_mx_float32(future_covariates)
        if cov.ndim == 2:
            if int(cov.shape[0]) != batch_size or int(cov.shape[1]) != self.covariate_dim:
                raise ValueError(
                    f"Expected covariates shape ({batch_size}, {self.covariate_dim}), got {cov.shape}"
                )
            return mx.broadcast_to(
                cov[:, None, :],
                (batch_size, self.horizon, self.covariate_dim),
            )
        if cov.ndim == 3:
            if (
                int(cov.shape[0]) != batch_size
                or int(cov.shape[1]) != self.horizon
                or int(cov.shape[2]) != self.covariate_dim
            ):
                raise ValueError(
                    f"Expected covariates shape ({batch_size}, {self.horizon}, {self.covariate_dim}), "
                    f"got {cov.shape}"
                )
            return cov
        raise ValueError(f"Expected 2D or 3D future_covariates, got shape {cov.shape}")

    def __call__(
        self,
        history: mx.array | np.ndarray,
        future_covariates: mx.array | np.ndarray | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Forecast strictly monotonic ``(p10, p50, p90)`` each with shape ``(B, horizon)``."""
        patches = self._reshape_patches(history)
        batch_size = int(patches.shape[0])
        cov_3d = self._reshape_covariates(future_covariates, batch_size)

        patch_pe = _sinusoidal_pos_encoding(self.num_patches, self.hidden_dim)
        h = self.patch_embed(patches) + self.patch_pos_proj(patch_pe)

        causal_mask = mx.triu(
            mx.full((self.num_patches, self.num_patches), -1e9, dtype=mx.float32),
            k=1,
        )
        for blk in self.blocks:
            h_n = blk["norm1"](h)
            h = h + blk["attn"](h_n, h_n, h_n, mask=causal_mask)
            h_f = blk["norm2"](h)
            h = h + blk["ffn_out"](nn.silu(blk["ffn_in"](h_f)))

        ctx_last = h[:, -1:, :]
        fut_pe = _sinusoidal_pos_encoding(self.horizon, self.hidden_dim)
        fut_q = ctx_last + self.horizon_pos_proj(fut_pe)
        if cov_3d is not None:
            fut_q = fut_q + self.cov_proj(cov_3d)
        fut_q = self.fut_norm(fut_q)

        h_fut = fut_q + self.horizon_cross_attn(fut_q, h, h)
        h_fut = h_fut + self.fut_ffn_out(nn.silu(self.fut_ffn_in(self.fut_ffn_norm(h_fut))))

        raw = self.quantile_head(self.out_norm(h_fut))
        p50 = raw[..., 0]
        d_lo = raw[..., 1]
        d_hi = raw[..., 2]
        p10 = p50 - nn.softplus(d_lo)
        p90 = p50 + nn.softplus(d_hi)
        return p10, p50, p90

    def export_lobe(self, name: str, out_root: str | Path) -> Path:
        """Export forecaster weights + manifest to ``<out_root>/<name>.lobe/``."""
        clean_name = _validate_lobe_name(name)
        lobe_dir = Path(out_root) / f"{clean_name}.lobe"
        lobe_dir.mkdir(parents=True, exist_ok=True)
        weights_path = lobe_dir / "forecaster.safetensors"
        manifest_path = lobe_dir / "lobe.json"

        flat_params = tree_flatten(self.parameters())
        np_tensors: dict[str, np.ndarray] = {}
        for key, arr in flat_params:
            arr_f32 = arr.astype(mx.float32)
            mx.eval(arr_f32)
            np_tensors[str(key)] = np.ascontiguousarray(np.asarray(arr_f32, dtype=np.float32))

        st_metadata = {
            "format": LOBE_FORMAT,
            "kind": LOBE_TEMPORAL_FORECASTER_KIND,
            "name": clean_name,
            "patch_len": str(self.patch_len),
            "num_patches": str(self.num_patches),
            "horizon": str(self.horizon),
            "covariate_dim": str(self.covariate_dim),
            "hidden_dim": str(self.hidden_dim),
        }
        _atomic_save_safetensors(np_tensors, weights_path, metadata=st_metadata)
        digests = _file_digests(weights_path)

        manifest: dict[str, Any] = {
            "format": LOBE_FORMAT,
            "kind": LOBE_TEMPORAL_FORECASTER_KIND,
            "name": clean_name,
            "weights_file": weights_path.name,
            "sha256": digests["sha256"],
            "digest_sha256": digests["sha256"],
            "forecaster_sha256": digests["sha256"],
            "blake2b": digests["blake2b"],
            "quantiles": [0.1, 0.5, 0.9],
            "dims": {
                "patch_len": self.patch_len,
                "num_patches": self.num_patches,
                "context_len": self.context_len,
                "horizon": self.horizon,
                "covariate_dim": self.covariate_dim,
                "hidden_dim": self.hidden_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
            },
            "tensor_shapes": {k: list(v.shape) for k, v in np_tensors.items()},
        }
        _atomic_write_text(
            manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        return lobe_dir


@dataclass
class QuantileTrainMetrics:
    """Metrics produced by :meth:`MlxPatchQuantileTrainer.train`."""

    steps: int
    initial_loss: float
    final_loss: float
    final_p10_loss: float
    final_p50_loss: float
    final_p90_loss: float
    monotonic_ok: bool


class MlxPatchQuantileTrainer:
    """Offline pinball-loss trainer and ``.lobe`` exporter for :class:`MlxPatchQuantileForecaster`."""

    def __init__(
        self,
        model: MlxPatchQuantileForecaster,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9),
    ) -> None:
        if max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0.0, got {max_grad_norm}")
        self.model = model
        self.max_grad_norm = float(max_grad_norm)
        self.quantiles = (float(quantiles[0]), float(quantiles[1]), float(quantiles[2]))
        self.optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=float(weight_decay))
        self._step = 0
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss_fn)

    def _loss_fn(
        self,
        model: MlxPatchQuantileForecaster,
        history: mx.array,
        future_covariates: mx.array | None,
        target_future: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]]:
        p10, p50, p90 = model(history, future_covariates)
        total_loss, (q10_loss, q50_loss, q90_loss) = pinball_loss(
            target_future,
            p10,
            p50,
            p90,
            quantiles=self.quantiles,
        )
        return total_loss, (q10_loss, q50_loss, q90_loss, p10, p50, p90)

    def train_step(
        self,
        history: mx.array | np.ndarray,
        future_covariates: mx.array | np.ndarray | None,
        target_future: mx.array | np.ndarray,
    ) -> dict[str, Any]:
        """Run one pinball-loss optimization step over rolling telemetry + covariates."""
        h_mx = _as_mx_float32(history)
        cov_mx = None if future_covariates is None else _as_mx_float32(future_covariates)
        y_mx = _as_mx_float32(target_future)

        (total_loss, aux), grads = self._loss_and_grad(self.model, h_mx, cov_mx, y_mx)
        q10_loss, q50_loss, q90_loss, p10, p50, p90 = aux

        if self.max_grad_norm > 0.0:
            grads, _ = optim.clip_grad_norm(grads, max_norm=self.max_grad_norm)

        self.optimizer.update(self.model, grads)
        monotonic_ok = mx.all((p10 <= p50) & (p50 <= p90))

        mx.eval(
            self.model.parameters(),
            self.optimizer.state,
            total_loss,
            q10_loss,
            q50_loss,
            q90_loss,
            monotonic_ok,
        )
        self._step += 1

        return {
            "step": self._step,
            "pinball_loss": float(total_loss.item()),
            "p10_loss": float(q10_loss.item()),
            "p50_loss": float(q50_loss.item()),
            "p90_loss": float(q90_loss.item()),
            "monotonic_ok": bool(monotonic_ok.item()),
        }

    def train(
        self,
        history: mx.array | np.ndarray,
        future_covariates: mx.array | np.ndarray | None,
        target_future: mx.array | np.ndarray,
        *,
        steps: int = 40,
        batch_size: int | None = None,
    ) -> QuantileTrainMetrics:
        """Train across ``steps`` iterations with optional mini-batch slicing."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        h_mx = _as_mx_float32(history)
        cov_mx = None if future_covariates is None else _as_mx_float32(future_covariates)
        y_mx = _as_mx_float32(target_future)

        total_rows = int(h_mx.shape[0])
        if total_rows < 1:
            raise ValueError("history must contain at least one sample")
        eff_bs = total_rows if batch_size is None else max(1, min(int(batch_size), total_rows))

        first: dict[str, Any] | None = None
        last: dict[str, Any] | None = None
        for idx in range(int(steps)):
            if eff_bs == total_rows:
                hb, cb, yb = h_mx, cov_mx, y_mx
            else:
                start = (idx * eff_bs) % total_rows
                end = start + eff_bs
                if end <= total_rows:
                    hb = h_mx[start:end]
                    cb = None if cov_mx is None else cov_mx[start:end]
                    yb = y_mx[start:end]
                else:
                    wrap = end - total_rows
                    hb = mx.concatenate([h_mx[start:], h_mx[:wrap]], axis=0)
                    cb = (
                        None
                        if cov_mx is None
                        else mx.concatenate([cov_mx[start:], cov_mx[:wrap]], axis=0)
                    )
                    yb = mx.concatenate([y_mx[start:], y_mx[:wrap]], axis=0)
            step_metrics = self.train_step(hb, cb, yb)
            if first is None:
                first = step_metrics
            last = step_metrics

        assert first is not None and last is not None
        return QuantileTrainMetrics(
            steps=int(steps),
            initial_loss=float(first["pinball_loss"]),
            final_loss=float(last["pinball_loss"]),
            final_p10_loss=float(last["p10_loss"]),
            final_p50_loss=float(last["p50_loss"]),
            final_p90_loss=float(last["p90_loss"]),
            monotonic_ok=bool(last["monotonic_ok"]),
        )

    def export_lobe(self, name: str, out_root: str | Path) -> Path:
        """Write ``<out_root>/<name>.lobe/forecaster.safetensors`` + ``lobe.json``."""
        return self.model.export_lobe(name, out_root)


def build_tap_failure_features(
    h_mid_prompt: Sequence[float] | np.ndarray,
    h_mid_output_mean: Sequence[float] | np.ndarray,
    jsd_token_mean: float,
) -> np.ndarray:
    """Build the M-S2 failure-head input from a mid residual tap + JSD surprise.

    The feature is the prompt-tap vector, the output-mean tap vector, and the
    task's token-weighted logit-lens Jensen-Shannon surprise.  It is NumPy-only
    and deterministic so the M-S1/M-S2 evidence can be reproduced without an
    MLX runtime.
    """
    prompt = np.asarray(h_mid_prompt, dtype=np.float64).reshape(-1)
    output = np.asarray(h_mid_output_mean, dtype=np.float64).reshape(-1)
    if prompt.shape != output.shape:
        raise ValueError(
            f"h_mid prompt/output dimensions differ: {prompt.shape} vs {output.shape}"
        )
    return np.concatenate([prompt, output, np.asarray([float(jsd_token_mean)], dtype=np.float64)])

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
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from safetensors.numpy import save_file

from .lora_to_organ import (
    CAPSULE_SCHEMA,
    DEFAULT_VSA_SEED,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    EGM_VSA_SCHEMA,
    encode_triple_vsa,
)

__all__ = [
    "LeJepaEncoder",
    "LeJepaPredictor",
    "LeJepaWorldModel",
    "LeJepaNoEmaTrainer",
    "sketched_epps_pulley_sigreg",
    "distill_attention_graph_to_16kb_egm",
    "extract_logit_lens_surprise",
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

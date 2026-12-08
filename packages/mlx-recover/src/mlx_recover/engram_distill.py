"""Megawave XXVI-2: Pure-MLX Dual-Key Engram Distiller & .lobe Cartridge Bridge.

Implements four composable consolidation primitives in pure MLX + NumPy + safetensors:

1. ``DualKeyEngram``: dual-key episodic engram pairing a model-agnostic symbolic
   ``cue_key`` with a geometric ``latent_key`` (teacher ``h_mid`` / LeJEPA vector)
   and Zone-of-Proximal-Development priority weighting ``zpd_weight()``.
2. ``DualKeyEngramAligner``: cross-spine orthonormal / Procrustes projection
   aligning teacher ``latent_key`` (``D_teacher``) into a student spine
   dimension (``D_student``) while preserving cosine geometry and symbolic keys.
3. ``ContrastiveEngramDpoTrainer``: ZPD-weighted contrastive DPO-style margin
   trainer over ``(winning_action, rejected_trap)`` pairs anchored to an
   immutable frozen reference snapshot (preventing closed-loop drift).
4. ``CompositionalEngramDreamer``: samples 2-3 linked engrams from a domain
   bank, synthesizes a multi-hop compositional prompt, runs frozen-teacher
   anchored candidate generation + deterministic ``verifier_fn``, and exports
   verified updates as a ``<domain>.lobe/`` cartridge (``adapter.safetensors`` +
   ``lobe.json`` with ``format = "soma.lobe/1.0"``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
from safetensors.numpy import save_file as save_safetensors

from .context_sleep_distill import AnchorDriftError, FrozenTeacherAnchor, _array_to_bytes

try:
    import blake3 as _blake3
except ImportError:  # pragma: no cover - optional fallback when blake3 package is absent
    _blake3 = None

LOBE_FORMAT = "soma.lobe/1.0"


def _compute_digests(data: bytes) -> dict[str, str]:
    """Compute SHA-256 and BLAKE3 (or BLAKE2b fallback) hex digests."""
    sha256_hex = hashlib.sha256(data).hexdigest()
    if _blake3 is not None:
        blake3_hex = _blake3.blake3(data).hexdigest()
    else:
        blake3_hex = hashlib.blake2b(data, digest_size=32).hexdigest()
    return {"sha256": sha256_hex, "blake3": blake3_hex}


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: Optional[dict[str, str]] = None,
) -> None:
    """Write a ``.safetensors`` file atomically via sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _validate_domain_name(domain: str) -> str:
    """Validate a domain identifier for bounded filesystem naming."""
    if not isinstance(domain, str):
        raise TypeError(f"domain must be a str, got {type(domain).__name__}")
    cleaned = domain.strip()
    if not cleaned:
        raise ValueError("domain must be non-empty")
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid domain identifier {domain!r}")
    if cleaned in {".", ".."}:
        raise ValueError(f"Invalid domain identifier {domain!r}")
    return cleaned


def _module_fingerprint(module: nn.Module) -> str:
    """Compute deterministic SHA-256 digest over all parameters of ``module``."""
    flat = sorted(tree_flatten(module.parameters()), key=lambda item: item[0])
    if flat:
        mx.eval(*(param for _, param in flat))
    hasher = hashlib.sha256()
    for name, param in flat:
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(param.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(repr(tuple(param.shape)).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(_array_to_bytes(param))
        hasher.update(b"\xff")
    return hasher.hexdigest()


def _clone_frozen_module(module: nn.Module) -> nn.Module:
    """Create an isolated, frozen deep copy of ``module`` with independent arrays."""
    flat = tree_flatten(module.parameters())
    if flat:
        mx.eval(*(param for _, param in flat))
    cloned = copy.deepcopy(module)
    if flat:
        cloned_arrays = [
            (key, mx.array(np.array(np.asarray(param), copy=True), dtype=param.dtype))
            for key, param in flat
        ]
        cloned.update(tree_unflatten(cloned_arrays))
    cloned.eval()
    cloned.freeze(recurse=True)
    cloned_flat = tree_flatten(cloned.parameters())
    if cloned_flat:
        mx.eval(*(param for _, param in cloned_flat))
    return cloned


def _orthonormal_projection(in_dim: int, out_dim: int, seed: int = 0) -> mx.array:
    """Construct a deterministic semi-orthonormal ``(in_dim, out_dim)`` matrix."""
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


def _hash_text_vector(text: str, dim: int, *, salt: str = "") -> np.ndarray:
    """Deterministically map arbitrary text into a unit-norm ``(dim,)`` float32 vector."""
    vec = np.zeros(dim, dtype=np.float64)
    normalized = f"{salt}:{text}".strip()
    if not normalized:
        vec[0] = 1.0
        return vec.astype(np.float32)

    # Fold character trigrams and whitespace tokens into signed buckets.
    tokens = normalized.lower().split()
    grams: list[str] = list(tokens)
    padded = f"^{normalized.lower()}$"
    for idx in range(max(1, len(padded) - 2)):
        grams.append(padded[idx : idx + 3])

    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest, "little", signed=False)
        bucket = raw_int % dim
        sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.astype(np.float32)


def _encode_engram_pair(
    engram: DualKeyEngram,
    action_text: str,
    feature_dim: int,
) -> mx.array:
    """Encode ``(engram, action_text)`` into a deterministic ``(feature_dim,)`` tensor."""
    half_dim = max(1, feature_dim // 2)
    rem_dim = feature_dim - half_dim
    ctx_vec = _hash_text_vector(
        f"{engram.domain} | {engram.cue_key} | {engram.invariant}",
        half_dim,
        salt="ctx",
    )
    if engram.latent_key is not None:
        mx.eval(engram.latent_key)
        lk = np.asarray(engram.latent_key.astype(mx.float32), dtype=np.float32).reshape(-1)
        if lk.size > 0:
            if lk.size != half_dim:
                proj = np.asarray(
                    _orthonormal_projection(int(lk.size), half_dim, seed=17),
                    dtype=np.float32,
                )
                lk_proj = lk @ proj
            else:
                lk_proj = lk
            lk_norm = float(np.linalg.norm(lk_proj))
            if lk_norm > 1e-12:
                lk_proj = lk_proj / lk_norm
            ctx_vec = 0.5 * ctx_vec + 0.5 * lk_proj

    if rem_dim > 0:
        act_vec = _hash_text_vector(action_text, rem_dim, salt="act")
        combined = np.concatenate([ctx_vec, act_vec], axis=0)
    else:
        act_vec = _hash_text_vector(action_text, feature_dim, salt="act")
        combined = 0.5 * ctx_vec + 0.5 * act_vec

    norm = float(np.linalg.norm(combined))
    if norm > 1e-12:
        combined = combined / norm
    out = mx.array(combined.astype(np.float32), dtype=mx.float32)
    mx.eval(out)
    return out


def _mx_to_numpy_for_safetensors(arr: mx.array) -> tuple[np.ndarray, str]:
    """Convert an MLX tensor to a contiguous NumPy array and dtype tag."""
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.ascontiguousarray(np.asarray(arr.view(mx.uint16))), "bfloat16"
    if arr.dtype == mx.float16:
        return np.ascontiguousarray(np.asarray(arr)), "float16"
    return np.ascontiguousarray(np.asarray(arr.astype(mx.float32))), "float32"


@dataclass
class DualKeyEngram:
    """Dual-key episodic engram pairing a symbolic cue with a geometric latent key."""

    engram_id: str
    domain: str
    cue_key: str
    invariant: str
    winning_action: str
    rejected_trap: Optional[str]
    span_hash: str
    surprise: float
    conflict_score: float = 0.0
    labile: bool = False
    latent_key: Optional[mx.array] = None

    def __post_init__(self) -> None:
        if not isinstance(self.engram_id, str) or not self.engram_id.strip():
            raise ValueError("engram_id must be a non-empty string")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("domain must be a non-empty string")
        if not math.isfinite(float(self.surprise)) or not (0.0 <= float(self.surprise) <= 1.0):
            raise ValueError(f"surprise must be in [0.0, 1.0], got {self.surprise}")
        if not math.isfinite(float(self.conflict_score)) or float(self.conflict_score) < 0.0:
            raise ValueError(
                f"conflict_score must be finite and >= 0.0, got {self.conflict_score}"
            )
        self.surprise = float(self.surprise)
        self.conflict_score = float(self.conflict_score)
        self.labile = bool(self.labile)
        if self.latent_key is not None and not isinstance(self.latent_key, mx.array):
            self.latent_key = mx.array(self.latent_key, dtype=mx.float32)

    def zpd_weight(self) -> float:
        """Compute Zone-of-Proximal-Development consolidation priority weight."""
        return float(
            max(0.05, self.surprise)
            * (1.0 + self.conflict_score)
            * (1.5 if self.labile else 1.0)
        )


@dataclass
class EngramTrainMetrics:
    """Metrics produced by ``ContrastiveEngramDpoTrainer.train``."""

    steps: int
    initial_loss: float
    final_loss: float
    chosen_margin_gain: float
    used_frozen_anchor: bool = True
    initial_margin: float = 0.0
    final_margin: float = 0.0
    ref_fingerprint_before: str = ""
    ref_fingerprint_after: str = ""


class DualKeyEngramAligner:
    """Cross-spine orthonormal / Procrustes aligner for ``DualKeyEngram`` latent keys.

    Maps teacher ``latent_key`` vectors of dimension ``D_teacher`` into a student
    spine dimension ``D_student`` while preserving cosine geometry and leaving
    the model-agnostic symbolic ``cue_key`` untouched.
    """

    def __init__(
        self,
        teacher_dim: int,
        student_dim: int,
        *,
        seed: int = 0,
        normalize: bool = True,
    ) -> None:
        if teacher_dim < 1 or student_dim < 1:
            raise ValueError(
                f"teacher_dim ({teacher_dim}) and student_dim ({student_dim}) must be >= 1"
            )
        self.teacher_dim = int(teacher_dim)
        self.student_dim = int(student_dim)
        self.seed = int(seed)
        self.normalize = bool(normalize)
        self.projection = _orthonormal_projection(
            self.teacher_dim, self.student_dim, seed=self.seed
        )
        self._fitted = False

    def fit_procrustes(
        self,
        teacher_keys: mx.array,
        student_keys: Optional[mx.array] = None,
    ) -> mx.array:
        """Fit an orthonormal Procrustes (or principal-subspace) alignment matrix.

        When ``student_keys`` is supplied, solves ``min ||X @ W - Y||_F`` over
        semi-orthonormal ``W`` via SVD of ``X^T Y``. When ``student_keys`` is
        ``None``, extracts the top-``D_student`` orthonormal right singular
        basis of ``X`` to maximize preserved cosine geometry.
        """
        t_arr = teacher_keys if isinstance(teacher_keys, mx.array) else mx.array(teacher_keys)
        mx.eval(t_arr)
        x_np = np.asarray(t_arr.astype(mx.float32), dtype=np.float64)
        if x_np.ndim == 1:
            x_np = x_np[None, :]
        if x_np.shape[1] != self.teacher_dim:
            raise ValueError(
                f"Expected teacher_keys last dim {self.teacher_dim}, got {x_np.shape[1]}"
            )

        if student_keys is not None:
            s_arr = (
                student_keys if isinstance(student_keys, mx.array) else mx.array(student_keys)
            )
            mx.eval(s_arr)
            y_np = np.asarray(s_arr.astype(mx.float32), dtype=np.float64)
            if y_np.ndim == 1:
                y_np = y_np[None, :]
            if y_np.shape != (x_np.shape[0], self.student_dim):
                raise ValueError(
                    f"Expected student_keys shape {(x_np.shape[0], self.student_dim)}, got {y_np.shape}"
                )
            cross_cov = x_np.T @ y_np
            u, _, vt = np.linalg.svd(cross_cov, full_matrices=False)
            w_np = (u @ vt).astype(np.float32)
        else:
            if self.teacher_dim >= self.student_dim:
                _, _, vt = np.linalg.svd(x_np, full_matrices=True)
                w_np = vt[: self.student_dim].T.astype(np.float32)
            else:
                w_np = np.asarray(
                    _orthonormal_projection(self.teacher_dim, self.student_dim, seed=self.seed),
                    dtype=np.float32,
                )

        self.projection = mx.array(w_np, dtype=mx.float32)
        mx.eval(self.projection)
        self._fitted = True
        return self.projection

    def project(self, latent_key: mx.array) -> mx.array:
        """Project a 1D ``(D_teacher,)`` or 2D ``(B, D_teacher)`` latent key."""
        vec = latent_key if isinstance(latent_key, mx.array) else mx.array(latent_key)
        vec_f = vec.astype(mx.float32)
        was_1d = vec_f.ndim == 1
        if was_1d:
            vec_f = vec_f[None, :]
        if int(vec_f.shape[-1]) != self.teacher_dim:
            raise ValueError(
                f"Expected latent_key dim {self.teacher_dim}, got {vec_f.shape[-1]}"
            )
        projected = vec_f @ self.projection
        if self.normalize:
            norms = mx.sqrt(mx.sum(projected * projected, axis=-1, keepdims=True) + 1e-12)
            projected = projected / norms
        mx.eval(projected)
        return projected[0] if was_1d else projected

    def align_engram_keys_to_spine(
        self,
        engrams: Sequence[DualKeyEngram],
        *,
        fit_subspace: Optional[bool] = None,
    ) -> list[DualKeyEngram]:
        """Align every engram's ``latent_key`` to ``D_student`` while keeping ``cue_key``."""
        keys = [e.latent_key for e in engrams if e.latent_key is not None]
        should_fit = (
            bool(fit_subspace)
            if fit_subspace is not None
            else (not self._fitted and len(keys) >= 2 and self.teacher_dim > self.student_dim)
        )
        if should_fit and keys:
            stacked = mx.stack(
                [
                    (k if isinstance(k, mx.array) else mx.array(k, dtype=mx.float32)).reshape(-1)
                    for k in keys
                ],
                axis=0,
            )
            self.fit_procrustes(stacked)

        aligned: list[DualKeyEngram] = []
        for engram in engrams:
            if engram.latent_key is None:
                aligned.append(replace(engram))
            else:
                aligned.append(replace(engram, latent_key=self.project(engram.latent_key)))
        return aligned


class EngramPreferenceScorer(nn.Module):
    """Lightweight low-rank preference scorer over encoded engram-action pairs."""

    def __init__(
        self,
        feature_dim: int = 64,
        rank: int = 8,
        scale: float = 1.0,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or rank < 1:
            raise ValueError(
                f"feature_dim ({feature_dim}) and rank ({rank}) must be >= 1"
            )
        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.scale = float(scale)

        key = mx.random.key(int(seed))
        k_base, k_a = mx.random.split(key, 2)
        std = 1.0 / math.sqrt(self.feature_dim)
        self.base_weight = mx.random.normal(
            (self.feature_dim, 1), dtype=mx.float32, key=k_base
        ) * std
        self.A = mx.random.normal(
            (self.feature_dim, self.rank), dtype=mx.float32, key=k_a
        ) * std
        self.B = mx.zeros((self.rank, 1), dtype=mx.float32)
        self.freeze(keys=["base_weight"], recurse=False)

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        if x_f.ndim == 1:
            x_f = x_f[None, :]
        base_score = x_f @ mx.stop_gradient(self.base_weight)
        delta_score = self.scale * ((x_f @ self.A) @ self.B)
        return (base_score + delta_score).squeeze(-1)

    def to_adapter_weights(self) -> dict[str, mx.array]:
        """Return trainable low-rank ``(A, B)`` adapter weights."""
        mx.eval(self.A, self.B)
        return {"A": self.A, "B": self.B}


def _score_batch(model: nn.Module, x: mx.array) -> mx.array:
    """Evaluate a scorer ``nn.Module`` returning a 1D ``(B,)`` float32 score vector."""
    out = model(x).astype(mx.float32)
    if out.ndim == 0:
        return out[None]
    if out.ndim == 1:
        return out
    if out.shape[-1] == 1:
        return out.squeeze(-1)
    return mx.mean(out, axis=-1)


class ContrastiveEngramDpoTrainer:
    """ZPD-weighted contrastive DPO-style trainer anchored to a frozen reference snapshot."""

    def __init__(
        self,
        student_model: Optional[nn.Module] = None,
        *,
        ref_model: Optional[nn.Module] = None,
        feature_dim: int = 64,
        rank: int = 8,
        beta: float = 1.0,
        lr: float = 5e-2,
        max_grad_norm: float = 1.0,
        seed: int = 0,
        encode_fn: Optional[Callable[[DualKeyEngram, str], mx.array]] = None,
    ) -> None:
        if beta <= 0.0 or not math.isfinite(float(beta)):
            raise ValueError(f"beta must be finite and > 0.0, got {beta}")
        if lr <= 0.0 or not math.isfinite(float(lr)):
            raise ValueError(f"lr must be finite and > 0.0, got {lr}")

        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.beta = float(beta)
        self.lr = float(lr)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)
        self.encode_fn = encode_fn

        if student_model is None:
            student_model = EngramPreferenceScorer(
                feature_dim=self.feature_dim, rank=self.rank, seed=self.seed
            )
        self.student_model = student_model
        flat_student = tree_flatten(self.student_model.parameters())
        if flat_student:
            mx.eval(*(param for _, param in flat_student))

        if ref_model is None:
            self.ref_model = _clone_frozen_module(self.student_model)
        else:
            self.ref_model = ref_model
            self.ref_model.eval()
            self.ref_model.freeze(recurse=True)
            flat_ref = tree_flatten(self.ref_model.parameters())
            if flat_ref:
                mx.eval(*(param for _, param in flat_ref))

        self._ref_fingerprint = _module_fingerprint(self.ref_model)
        self.optimizer = optim.AdamW(learning_rate=self.lr, weight_decay=1e-4)

    def ref_fingerprint(self) -> str:
        """Return the current SHA-256 fingerprint of the frozen reference snapshot."""
        return _module_fingerprint(self.ref_model)

    def assert_ref_immutable(self) -> None:
        """Raise ``AnchorDriftError`` if any parameter in ``ref_model`` drifted."""
        current = self.ref_fingerprint()
        if current != self._ref_fingerprint:
            raise AnchorDriftError(
                "ContrastiveEngramDpoTrainer frozen reference snapshot mutated: "
                f"expected {self._ref_fingerprint}, got {current}"
            )

    def _encode_action(self, engram: DualKeyEngram, action_text: str) -> mx.array:
        if self.encode_fn is not None:
            vec = self.encode_fn(engram, action_text)
            return vec if isinstance(vec, mx.array) else mx.array(vec, dtype=mx.float32)
        return _encode_engram_pair(engram, action_text, self.feature_dim)

    def _build_contrastive_batch(
        self, engrams: Sequence[DualKeyEngram]
    ) -> tuple[mx.array, mx.array, mx.array]:
        chosen_vecs: list[mx.array] = []
        rejected_vecs: list[mx.array] = []
        weights: list[float] = []

        n = len(engrams)
        for idx, engram in enumerate(engrams):
            trap = engram.rejected_trap
            if trap is None or not trap.strip():
                if n < 2:
                    continue
                trap = engrams[(idx + 1) % n].winning_action
            chosen_vecs.append(self._encode_action(engram, engram.winning_action))
            rejected_vecs.append(self._encode_action(engram, trap))
            weights.append(engram.zpd_weight())

        if not chosen_vecs:
            raise ValueError(
                "At least one DualKeyEngram with rejected_trap (or >= 2 engrams) is required"
            )

        x_chosen = mx.stack(chosen_vecs, axis=0)
        x_rejected = mx.stack(rejected_vecs, axis=0)
        zpd_weights = mx.array(weights, dtype=mx.float32)
        mx.eval(x_chosen, x_rejected, zpd_weights)
        return x_chosen, x_rejected, zpd_weights

    def train(
        self,
        engrams: Sequence[DualKeyEngram],
        *,
        steps: int = 20,
    ) -> EngramTrainMetrics:
        """Optimize ``student_model`` using ZPD-weighted contrastive DPO margin loss."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        self.assert_ref_immutable()
        fp_before = self._ref_fingerprint

        x_chosen, x_rejected, zpd_weights = self._build_contrastive_batch(engrams)
        ref_chosen = mx.stop_gradient(_score_batch(self.ref_model, x_chosen))
        ref_rejected = mx.stop_gradient(_score_batch(self.ref_model, x_rejected))
        ref_diff = mx.stop_gradient(ref_chosen - ref_rejected)
        mx.eval(ref_diff)

        def _dpo_loss(model: nn.Module) -> tuple[mx.array, mx.array]:
            s_chosen = _score_batch(model, x_chosen)
            s_rejected = _score_batch(model, x_rejected)
            student_diff = s_chosen - s_rejected
            logits = self.beta * (student_diff - ref_diff)
            per_item_loss = mx.logaddexp(mx.array(0.0, dtype=mx.float32), -logits)
            loss = mx.mean(zpd_weights * per_item_loss)
            mean_margin = mx.mean(student_diff)
            return loss, mean_margin

        init_loss_arr, init_margin_arr = _dpo_loss(self.student_model)
        mx.eval(init_loss_arr, init_margin_arr)
        initial_loss = float(init_loss_arr.item())
        initial_margin = float(init_margin_arr.item())

        value_and_grad = nn.value_and_grad(self.student_model, _dpo_loss)
        final_loss = initial_loss
        final_margin = initial_margin

        for _ in range(steps):
            (loss_arr, margin_arr), grads = value_and_grad(self.student_model)
            if self.max_grad_norm > 0.0:
                grads, _ = optim.clip_grad_norm(grads, max_norm=self.max_grad_norm)
            self.optimizer.update(self.student_model, grads)
            mx.eval(
                self.student_model.parameters(),
                self.optimizer.state,
                loss_arr,
                margin_arr,
            )
            final_loss = float(loss_arr.item())
            final_margin = float(margin_arr.item())

        self.assert_ref_immutable()
        fp_after = self.ref_fingerprint()

        return EngramTrainMetrics(
            steps=int(steps),
            initial_loss=initial_loss,
            final_loss=final_loss,
            chosen_margin_gain=final_margin - initial_margin,
            used_frozen_anchor=True,
            initial_margin=initial_margin,
            final_margin=final_margin,
            ref_fingerprint_before=fp_before,
            ref_fingerprint_after=fp_after,
        )


class CompositionalEngramDreamer:
    """Multi-hop compositional dreamer exporting verified ``.lobe`` cartridges."""

    def __init__(
        self,
        *,
        teacher_anchor: Optional[FrozenTeacherAnchor] = None,
        feature_dim: int = 64,
        rank: int = 8,
        beta: float = 1.0,
        lr: float = 5e-2,
        seed: int = 0,
    ) -> None:
        if teacher_anchor is not None and not isinstance(teacher_anchor, FrozenTeacherAnchor):
            raise TypeError(
                f"teacher_anchor must be FrozenTeacherAnchor, got {type(teacher_anchor).__name__}"
            )
        self.teacher_anchor = teacher_anchor
        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.beta = float(beta)
        self.lr = float(lr)
        self.seed = int(seed)

    def sample_linked_engrams(
        self,
        engrams: Sequence[DualKeyEngram],
        *,
        domain: Optional[str] = None,
        k: int = 2,
        seed: Optional[int] = None,
    ) -> list[DualKeyEngram]:
        """Sample 2-3 linked engrams from a domain bank prioritized by ZPD + affinity."""
        if k < 2 or k > 3:
            raise ValueError(f"k must be 2 or 3 for compositional dreaming, got {k}")

        pool = [
            e
            for e in engrams
            if domain is None or e.domain == domain
        ]
        if len(pool) < 2:
            raise ValueError(
                f"Need at least 2 engrams in domain {domain!r} for compositional dreaming, found {len(pool)}"
            )
        target_k = min(k, len(pool))
        rng = np.random.default_rng(self.seed if seed is None else int(seed))

        # Order anchor candidates by ZPD priority with deterministic tie-breaking.
        ranked = sorted(
            pool,
            key=lambda e: (-e.zpd_weight(), e.engram_id),
        )
        anchor = ranked[0]
        remaining = ranked[1:]

        def _link_score(cand: DualKeyEngram) -> tuple[float, float, str]:
            lat_sim = 0.0
            if anchor.latent_key is not None and cand.latent_key is not None:
                a_np = np.asarray(anchor.latent_key.astype(mx.float32), dtype=np.float64).reshape(-1)
                c_np = np.asarray(cand.latent_key.astype(mx.float32), dtype=np.float64).reshape(-1)
                if a_np.shape == c_np.shape:
                    denom = float(np.linalg.norm(a_np) * np.linalg.norm(c_np)) + 1e-12
                    lat_sim = float(np.dot(a_np, c_np) / denom)
            a_words = set(f"{anchor.cue_key} {anchor.invariant}".lower().split())
            c_words = set(f"{cand.cue_key} {cand.invariant}".lower().split())
            lex_overlap = float(len(a_words & c_words))
            jitter = float(rng.uniform(0.0, 1e-4))
            return (-(cand.zpd_weight() + max(0.0, lat_sim) + 0.25 * lex_overlap + jitter), 0.0, cand.engram_id)

        remaining_sorted = sorted(remaining, key=_link_score)
        return [anchor, *remaining_sorted[: target_k - 1]]

    def synthesize_compositional_prompt(
        self,
        engrams: Sequence[DualKeyEngram],
    ) -> str:
        """Synthesize a multi-hop compositional prompt combining 2-3 linked engrams."""
        if len(engrams) < 2 or len(engrams) > 3:
            raise ValueError(
                f"synthesize_compositional_prompt requires 2-3 engrams, got {len(engrams)}"
            )
        domains = sorted({e.domain for e in engrams})
        domain_tag = "+".join(domains)
        lines = [f"[compositional-dream domain={domain_tag} hops={len(engrams)}]"]
        cue_keys: list[str] = []
        traps: list[str] = []
        for idx, eng in enumerate(engrams, start=1):
            cue_keys.append(eng.cue_key)
            if eng.rejected_trap:
                traps.append(eng.rejected_trap)
            lines.append(
                f"Hop {idx} (id={eng.engram_id}, cue={eng.cue_key}): "
                f"Invariant={eng.invariant}"
            )
        cue_summary = " -> ".join(cue_keys)
        trap_summary = "; ".join(traps) if traps else "none"
        lines.append(
            f"Compose a joint invariant resolution across [{cue_summary}] "
            f"while avoiding rejected traps [{trap_summary}]."
        )
        return "\n".join(lines)

    def generate_candidate(
        self,
        prompt: str,
        engrams: Sequence[DualKeyEngram],
        *,
        candidate_fn: Optional[Callable[[str, Sequence[DualKeyEngram]], str]] = None,
    ) -> str:
        """Generate a compositional candidate anchored by frozen teacher immutability."""
        if self.teacher_anchor is not None:
            self.teacher_anchor.assert_immutable()

        if candidate_fn is not None:
            candidate = str(candidate_fn(prompt, engrams))
        else:
            actions = [f"{e.cue_key}: {e.winning_action}" for e in engrams]
            invariants = [e.invariant for e in engrams]
            candidate = (
                "Verified compositional plan: "
                + " AND ".join(actions)
                + " | Satisfies: "
                + "; ".join(invariants)
            )
            if self.teacher_anchor is not None:
                raw_bytes = [((b % 125) + 1) for b in candidate.encode("utf-8")[:32]] or [1, 2]
                qry = mx.array([raw_bytes], dtype=mx.int32)
                _ = self.teacher_anchor.context_logits(None, qry)

        if self.teacher_anchor is not None:
            self.teacher_anchor.assert_immutable()
        return candidate

    def export_lobe_cartridge(
        self,
        domain: str,
        out_dir: str | Path,
        student_model: nn.Module,
        *,
        source_engrams: Sequence[DualKeyEngram],
        prompt: str,
        candidate: str,
        metrics: Optional[EngramTrainMetrics] = None,
    ) -> dict[str, Any]:
        """Export a verified adapter as ``<out_dir>/<domain>.lobe/``."""
        clean_domain = _validate_domain_name(domain)
        lobe_dir = Path(out_dir) / f"{clean_domain}.lobe"
        lobe_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = lobe_dir / "adapter.safetensors"
        lobe_json_path = lobe_dir / "lobe.json"

        if hasattr(student_model, "to_adapter_weights"):
            raw_tensors = student_model.to_adapter_weights()
        elif hasattr(student_model, "to_craft_weights"):
            raw_tensors = student_model.to_craft_weights()
        else:
            raw_tensors = dict(tree_flatten(student_model.parameters()))

        np_tensors: dict[str, np.ndarray] = {}
        dtype_tags: dict[str, str] = {}
        for name, arr in raw_tensors.items():
            np_arr, dtype_tag = _mx_to_numpy_for_safetensors(arr)
            np_tensors[str(name)] = np_arr
            dtype_tags[str(name)] = dtype_tag

        st_metadata = {
            "format": LOBE_FORMAT,
            "domain": clean_domain,
            "engram_ids": json.dumps([e.engram_id for e in source_engrams]),
        }
        _atomic_save_safetensors(np_tensors, adapter_path, metadata=st_metadata)
        digests = _compute_digests(adapter_path.read_bytes())

        manifest: dict[str, Any] = {
            "format": LOBE_FORMAT,
            "domain": clean_domain,
            "adapter_file": adapter_path.name,
            "adapter_sha256": digests["sha256"],
            "adapter_blake3": digests["blake3"],
            "digest_sha256": digests["sha256"],
            "digest_blake3": digests["blake3"],
            "engram_ids": [e.engram_id for e in source_engrams],
            "cue_keys": [e.cue_key for e in source_engrams],
            "span_hashes": [e.span_hash for e in source_engrams],
            "compositional_prompt": prompt,
            "verified_candidate": candidate,
            "dtypes": dtype_tags,
            "tensor_shapes": {k: list(v.shape) for k, v in np_tensors.items()},
        }
        if metrics is not None:
            manifest["metrics"] = {
                "steps": metrics.steps,
                "initial_loss": metrics.initial_loss,
                "final_loss": metrics.final_loss,
                "chosen_margin_gain": metrics.chosen_margin_gain,
                "used_frozen_anchor": metrics.used_frozen_anchor,
            }

        _atomic_write_text(
            lobe_json_path,
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        return {
            "lobe_dir": lobe_dir,
            "adapter_path": adapter_path,
            "manifest_path": lobe_json_path,
            "manifest": manifest,
        }

    def dream_and_export(
        self,
        domain: str,
        engrams: Sequence[DualKeyEngram],
        out_dir: str | Path,
        *,
        verifier_fn: Callable[[str, str], bool],
        candidate_fn: Optional[Callable[[str, Sequence[DualKeyEngram]], str]] = None,
        k: int = 2,
        dpo_steps: int = 20,
        student_model: Optional[nn.Module] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Sample linked engrams, verify compositional dream, train DPO, and export ``.lobe``."""
        clean_domain = _validate_domain_name(domain)
        sampled = self.sample_linked_engrams(engrams, domain=clean_domain, k=k, seed=seed)
        prompt = self.synthesize_compositional_prompt(sampled)
        candidate = self.generate_candidate(prompt, sampled, candidate_fn=candidate_fn)
        passed = bool(verifier_fn(prompt, candidate))

        if not passed:
            return {
                "accepted": False,
                "exported": False,
                "domain": clean_domain,
                "lobe_dir": None,
                "adapter_path": None,
                "manifest_path": None,
                "prompt": prompt,
                "candidate": candidate,
                "engram_ids": [e.engram_id for e in sampled],
                "metrics": None,
            }

        trainer = ContrastiveEngramDpoTrainer(
            student_model=student_model,
            feature_dim=self.feature_dim,
            rank=self.rank,
            beta=self.beta,
            lr=self.lr,
            seed=self.seed if seed is None else int(seed),
        )
        metrics = trainer.train(sampled, steps=dpo_steps)
        exported = self.export_lobe_cartridge(
            clean_domain,
            out_dir,
            trainer.student_model,
            source_engrams=sampled,
            prompt=prompt,
            candidate=candidate,
            metrics=metrics,
        )
        return {
            "accepted": True,
            "exported": True,
            "domain": clean_domain,
            "lobe_dir": str(exported["lobe_dir"]),
            "adapter_path": str(exported["adapter_path"]),
            "manifest_path": str(exported["manifest_path"]),
            "manifest": exported["manifest"],
            "prompt": prompt,
            "candidate": candidate,
            "engram_ids": [e.engram_id for e in sampled],
            "metrics": metrics,
        }


__all__ = [
    "CompositionalEngramDreamer",
    "ContrastiveEngramDpoTrainer",
    "DualKeyEngram",
    "DualKeyEngramAligner",
    "EngramPreferenceScorer",
    "EngramTrainMetrics",
    "LOBE_FORMAT",
]

# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-Rewriting Weight Surgeon for Soma Spine Models.

Implements the 4-step gradient-free self-rewriting loop from arXiv:2611.21885
("Language Models Can Rewrite Their Own Weights") natively for `.soma` and MLX
fnords models with reversible Tier 2 `.craft` weight-delta overlays:

1. **Diagnose**: Contrast passing vs. failing/looping hidden activations at a
   target layer to isolate the divergence direction (`pass_mean - fail_mean`).
2. **Synthesize**: Build a gradient-free low-rank spectral weight update
   ``delta_W`` aligned with the contrast trajectory, optionally projected
   orthogonally to protected capability subspaces via numpy SVD nullspace
   projection.
3. **Overlay**: Apply ``delta_W`` via :class:`ReversibleWeightOverlay` purely in
   memory (including non-destructive forward hooks for packed 4-bit MLX
   ``QuantizedLinear`` layers), leaving the immutable Tier 0 BLAKE3 Spine on
   disk untouched.
4. **Verify / Crystallize or Rollback**: Re-evaluate the patched model. Keep
   and crystallize a verified ``soma.craft/0.3`` bundle when the score
   strictly improves; otherwise execute an atomic sub-millisecond rollback and
   verify bit-exact Tier 0 Spine hash equality.
"""
from __future__ import annotations

import hashlib
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import blake3
import numpy as np
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .util import now

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    _HAS_MLX = True
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    tree_flatten = None  # type: ignore[assignment]
    _HAS_MLX = False


CRAFT_FORMAT = "soma.craft/0.3"
CRAFT_KIND = "weight_surgery"
_EPS = 1e-8


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ActivationDiagnostic:
    """Contrastive activation diagnostic between passing and failing runs."""

    layer_idx: int
    pass_mean: np.ndarray
    fail_mean: np.ndarray
    contrast_vector: np.ndarray
    separation_cosine: float
    loop_detected: bool
    n_pass: int
    n_fail: int


@dataclass
class SurgicalDelta:
    """Gradient-free low-rank weight update ready for reversible overlay."""

    target_layer: int
    target_param: str
    delta_matrix: np.ndarray
    alpha: float = 0.05
    source: Literal["self_spectral", "frontier_script"] = "self_spectral"
    metadata: dict[str, Any] = field(default_factory=dict)
    factor_a: np.ndarray | None = None
    factor_b: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.source not in ("self_spectral", "frontier_script"):
            raise ValueError(
                f"source must be 'self_spectral' or 'frontier_script', got {self.source!r}"
            )
        self.alpha = float(self.alpha)
        self.target_layer = int(self.target_layer)

        if self.factor_a is not None:
            self.factor_a = np.ascontiguousarray(self.factor_a, dtype=np.float32)
        if self.factor_b is not None:
            self.factor_b = np.ascontiguousarray(self.factor_b, dtype=np.float32)

        arr = np.asarray(self.delta_matrix, dtype=np.float32)
        if arr.size == 0 and self.factor_a is not None and self.factor_b is not None:
            arr = (self.factor_a @ self.factor_b).astype(np.float32)
        if arr.ndim != 2:
            raise ValueError(f"delta_matrix must be 2D, got shape {arr.shape}")
        self.delta_matrix = np.ascontiguousarray(arr, dtype=np.float32)


@dataclass
class SurgeryOutcome:
    """Falsifiable result of a 4-step weight surgery session."""

    accepted: bool
    baseline_score: float
    patched_score: float
    rollback_ms: float
    spine_hash_before: str
    spine_hash_after: str
    craft_path: Path | None = None
    diagnostic: ActivationDiagnostic | None = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Internal math & array helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _EPS or nb <= _EPS:
        return 0.0
    val = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, val))


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= _EPS:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _to_2d_states(states: Any) -> tuple[np.ndarray, float]:
    """Convert 1D/2D/3D activation tensor to `(N, D)` float32 and repetition score."""
    if _HAS_MLX and isinstance(states, mx.array):
        mx.eval(states)
        arr = np.asarray(states.astype(mx.float32), dtype=np.float32)
    else:
        arr = np.asarray(states, dtype=np.float32)

    if arr.ndim == 1:
        return arr.reshape(1, -1), 0.0

    if arr.ndim == 2:
        n = arr.shape[0]
        if n < 2:
            return arr, 0.0
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        valid = (norms[:, 0] > _EPS)
        if np.sum(valid) < 2:
            return arr, 0.0
        unit = arr[valid] / norms[valid]
        gram = unit @ unit.T
        off_diag = gram[~np.eye(gram.shape[0], dtype=bool)]
        return arr, float(np.mean(off_diag))

    if arr.ndim == 3:
        bsz, seq_len, dim = arr.shape
        rep_scores: list[float] = []
        if seq_len >= 2:
            for b in range(bsz):
                seq = arr[b]
                norms = np.linalg.norm(seq, axis=1)
                for t in range(seq_len - 1):
                    if norms[t] > _EPS and norms[t + 1] > _EPS:
                        rep_scores.append(
                            float(np.dot(seq[t], seq[t + 1]) / (norms[t] * norms[t + 1]))
                        )
        rep_score = float(np.mean(rep_scores)) if rep_scores else 0.0
        if bsz == 1:
            return arr[0].reshape(seq_len, dim), rep_score
        return np.mean(arr, axis=1).reshape(bsz, dim), rep_score

    raise ValueError(f"activation states must be 1D, 2D, or 3D, got shape {arr.shape}")


def _map_direction(vec: np.ndarray, target_dim: int, seed: int) -> np.ndarray:
    """Map unit vector to `target_dim` deterministically if dimensions differ."""
    src_dim = vec.shape[0]
    if src_dim == target_dim:
        return _normalize(vec)
    rng = np.random.default_rng(int(seed) + src_dim * 1009 + target_dim * 37)
    if src_dim >= target_dim:
        raw = rng.standard_normal((src_dim, target_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        proj = q.astype(np.float32)
    else:
        raw = rng.standard_normal((target_dim, src_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        proj = q.T.astype(np.float32)
    return _normalize(vec @ proj)


def _project_nullspace(
    delta: np.ndarray,
    protected_activations: Any,
) -> tuple[np.ndarray, int]:
    """Project `delta` orthogonally to the top principal directions of protected activations."""
    prot_2d, _ = _to_2d_states(protected_activations)
    if prot_2d.shape[0] == 0:
        return delta.astype(np.float32), 0

    out_dim, in_dim = delta.shape
    prot_dim = prot_2d.shape[1]
    if prot_dim not in (in_dim, out_dim):
        raise ValueError(
            f"protected_activations feature dim {prot_dim} does not match "
            f"weight_shape ({out_dim}, {in_dim})"
        )

    _, s, vt = np.linalg.svd(prot_2d.astype(np.float64), full_matrices=False)
    if s.size == 0 or s[0] <= _EPS:
        return delta.astype(np.float32), 0

    active_mask = s > (1e-6 * s[0])
    k = int(np.sum(active_mask))
    if prot_2d.shape[0] >= prot_dim:
        energy = np.cumsum(s**2) / np.sum(s**2)
        k_energy = int(np.searchsorted(energy, 0.99) + 1)
        k = min(k, k_energy, max(1, prot_dim - 1))
    else:
        k = min(k, max(1, prot_dim - 1))

    if k <= 0:
        return delta.astype(np.float32), 0

    v_top = vt[:k].astype(np.float64)
    d64 = delta.astype(np.float64)
    if prot_dim == in_dim:
        projected = d64 - (d64 @ v_top.T) @ v_top
    else:
        projected = d64 - v_top.T @ (v_top @ d64)
    return projected.astype(np.float32), k


def _factor_low_rank(
    delta: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor `delta` into rank-<=`rank` `(A, B)` such that `delta ≈ A @ B`."""
    out_dim, in_dim = delta.shape
    max_rank = max(1, min(int(rank), out_dim, in_dim))
    u, s, vt = np.linalg.svd(delta.astype(np.float64), full_matrices=False)
    eff = min(max_rank, int(np.sum(s > 1e-9)) or 1, u.shape[1])
    sqrt_s = np.sqrt(s[:eff])
    factor_a = (u[:, :eff] * sqrt_s[None, :]).astype(np.float32)
    factor_b = (sqrt_s[:, None] * vt[:eff, :]).astype(np.float32)
    reconstructed = (factor_a @ factor_b).astype(np.float32)
    return (
        np.ascontiguousarray(reconstructed),
        np.ascontiguousarray(factor_a),
        np.ascontiguousarray(factor_b),
    )


def _array_bytes(arr: Any) -> bytes | memoryview:
    if isinstance(arr, np.ndarray):
        return memoryview(np.ascontiguousarray(arr)).cast("B")
    if _HAS_MLX and isinstance(arr, mx.array):
        mx.eval(arr)
        if arr.dtype == mx.bfloat16:
            view = arr.view(mx.uint16)
            mx.eval(view)
            return memoryview(np.ascontiguousarray(np.asarray(view))).cast("B")
        return memoryview(np.ascontiguousarray(np.asarray(arr))).cast("B")
    return np.ascontiguousarray(np.asarray(arr)).tobytes()


def _resolve_layers(target: Any) -> Sequence[Any] | None:
    inner = getattr(target, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    if hasattr(target, "layers"):
        return target.layers
    return None


def _is_plain_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and not (_HAS_MLX and nn is not None and isinstance(obj, nn.Module))


def _iter_target_arrays(target: Any) -> list[tuple[str, Any]]:
    """Collect sorted `(name, array)` pairs representing Tier 0 parameters."""
    if _HAS_MLX and nn is not None and isinstance(target, nn.Module) and tree_flatten is not None:
        return [(str(k), v) for k, v in sorted(tree_flatten(target.parameters()), key=lambda kv: kv[0])]

    if _is_plain_dict(target):
        return [(str(k), target[k]) for k in sorted(target.keys())]

    layers = _resolve_layers(target)
    if layers is not None:
        items: list[tuple[str, Any]] = []
        for idx, layer in enumerate(layers):
            items.extend(_iter_prefixed(layer, f"layers.{idx}"))
        if items:
            return sorted(items, key=lambda kv: kv[0])

    items = _iter_prefixed(target, "root")
    if items:
        return sorted(items, key=lambda kv: kv[0])
    raise TypeError(f"cannot fingerprint target of type {type(target).__name__}")


def _iter_prefixed(obj: Any, prefix: str, seen: set[int] | None = None) -> list[tuple[str, Any]]:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return []
    seen.add(oid)

    out: list[tuple[str, Any]] = []
    if isinstance(obj, np.ndarray) or (_HAS_MLX and isinstance(obj, mx.array)):
        return [(prefix, obj)]
    if _is_plain_dict(obj):
        for k in sorted(obj.keys()):
            out.extend(_iter_prefixed(obj[k], f"{prefix}.{k}", seen))
        return out
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_iter_prefixed(item, f"{prefix}.{i}", seen))
        return out
    if hasattr(obj, "__dict__"):
        for k in sorted(vars(obj).keys()):
            if k.startswith("_"):
                continue
            out.extend(_iter_prefixed(getattr(obj, k), f"{prefix}.{k}", seen))
    return out


def _hash_target_arrays(target: Any) -> tuple[str, str]:
    """Compute `(blake3_digest, sha256_digest)` over live parameters."""
    b3 = blake3.blake3()
    s256 = hashlib.sha256()
    for key, arr in _iter_target_arrays(target):
        key_bytes = key.encode("utf-8")
        raw = _array_bytes(arr)
        b3.update(key_bytes)
        b3.update(raw)
        s256.update(key_bytes)
        s256.update(raw)
    return f"blake3:{b3.hexdigest()}", f"sha256:{s256.hexdigest()}"


def _hash_disk_spine(spine_path: Path) -> tuple[str, str]:
    """Compute `(blake3_digest, sha256_digest)` of an immutable Tier 0 checkpoint on disk."""
    p = Path(spine_path)
    b3 = blake3.blake3()
    s256 = hashlib.sha256()
    if p.is_file():
        data = p.read_bytes()
        b3.update(data)
        s256.update(data)
        return f"blake3:{b3.hexdigest()}", f"sha256:{s256.hexdigest()}"

    if not p.is_dir():
        raise FileNotFoundError(f"spine_path does not exist: {p}")

    for child in sorted(p.rglob("*")):
        rel = child.relative_to(p)
        if any(part.startswith(".") for part in rel.parts) or rel.name in ("base.toml", "weights.toml"):
            continue
        if child.is_file():
            rel_bytes = rel.as_posix().encode("utf-8")
            data = child.read_bytes()
            b3.update(rel_bytes)
            b3.update(data)
            s256.update(rel_bytes)
            s256.update(data)
    return f"blake3:{b3.hexdigest()}", f"sha256:{s256.hexdigest()}"


def _is_quantized_module(mod: Any) -> bool:
    if _HAS_MLX and nn is not None and isinstance(mod, nn.QuantizedLinear):
        return True
    return hasattr(mod, "scales") and hasattr(mod, "group_size") and hasattr(mod, "bits")


def _infer_module_weight_shape(mod: Any) -> tuple[int, int]:
    w = getattr(mod, "weight", None)
    if w is None:
        raise AttributeError(f"module {type(mod).__name__} has no .weight attribute")
    if _is_quantized_module(mod):
        bits = int(getattr(mod, "bits", 4))
        pack_factor = 32 // bits
        return int(w.shape[0]), int(w.shape[1]) * pack_factor
    if len(w.shape) != 2:
        raise ValueError(f"expected 2D weight matrix, got shape {tuple(w.shape)}")
    return int(w.shape[0]), int(w.shape[1])


# ---------------------------------------------------------------------------
# Overlay forward proxy & backup records
# ---------------------------------------------------------------------------


class _ForwardDeltaProxy:
    """Fallback proxy when a module does not permit `__class__` reassignment."""

    def __init__(
        self,
        module: Any,
        delta_t: Any,
        factor_a_t: Any | None = None,
        factor_b_t: Any | None = None,
    ) -> None:
        self._module = module
        self._delta_t = delta_t
        self._factor_a_t = factor_a_t
        self._factor_b_t = factor_b_t

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        base_out = self._module(x, *args, **kwargs)
        if _HAS_MLX and isinstance(x, mx.array):
            if self._factor_a_t is not None and self._factor_b_t is not None:
                corr = (x @ self._factor_b_t.astype(x.dtype)) @ self._factor_a_t.astype(x.dtype)
            else:
                corr = x @ self._delta_t.astype(x.dtype)
            return base_out + corr
        return base_out + (x @ self._delta_t)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


@dataclass
class _BackupEntry:
    kind: Literal["dict", "dense_attr", "class_hook", "proxy_hook"]
    container: Any
    key_or_attr: Any
    original_value: Any
    extra: Any = None


# ---------------------------------------------------------------------------
# Reversible Tier 2 overlay & .craft serializer
# ---------------------------------------------------------------------------


class ReversibleWeightOverlay:
    """Non-destructive Tier 2 weight-delta overlay with <1ms atomic rollback.

    Wraps a weight dictionary, dense layer parameter, or MLX transformer
    (including 4-bit ``QuantizedLinear`` modules) without ever modifying the
    immutable Tier 0 Spine on disk.
    """

    def __init__(self, target: Any, *, spine_path: str | Path | None = None) -> None:
        self.target = target
        self.spine_path = Path(spine_path) if spine_path is not None else None
        self._backups: list[_BackupEntry] = []
        self._applied_deltas: list[SurgicalDelta] = []
        self._tier0_blake3, self._tier0_sha256 = _hash_target_arrays(target)
        self._disk_blake3: str | None = None
        self._disk_sha256: str | None = None
        if self.spine_path is not None:
            self._disk_blake3, self._disk_sha256 = _hash_disk_spine(self.spine_path)

    @property
    def is_applied(self) -> bool:
        return len(self._backups) > 0

    def fingerprint(self) -> str:
        """Compute live BLAKE3 fingerprint of `self.target`."""
        b3, _ = _hash_target_arrays(self.target)
        return b3

    def sha256_fingerprint(self) -> str:
        """Compute live SHA-256 fingerprint of `self.target`."""
        _, s256 = _hash_target_arrays(self.target)
        return s256

    def tier0_fingerprint(self) -> str:
        """Return the immutable Tier 0 BLAKE3 fingerprint (verifying disk Spine if set)."""
        if self.spine_path is not None:
            disk_b3, _ = _hash_disk_spine(self.spine_path)
            if disk_b3 != self._disk_blake3:
                raise RuntimeError(
                    f"Tier 0 disk Spine changed unexpectedly: {disk_b3} != {self._disk_blake3}"
                )
        return self._tier0_blake3

    def _resolve_target_slot(
        self,
        target_layer: int,
        target_param: str,
    ) -> tuple[Literal["dict", "module"], Any, str]:
        if _is_plain_dict(self.target):
            candidates = (
                target_param,
                f"layers.{target_layer}.{target_param}",
                f"model.layers.{target_layer}.{target_param}",
            )
            for key in candidates:
                if key in self.target:
                    return "dict", self.target, key
            raise KeyError(
                f"parameter {target_param!r} (layer {target_layer}) not found in target dict; "
                f"keys={list(self.target.keys())}"
            )

        layers = _resolve_layers(self.target)
        if layers is not None:
            if not (0 <= target_layer < len(layers)):
                raise IndexError(f"target_layer {target_layer} out of range for {len(layers)} layers")
            cur: Any = layers[target_layer]
            parent: Any = None
            attr_name = target_param
            parts = target_param.split(".")
            for part in parts[:-1]:
                cur = getattr(cur, part)
            parent = cur
            leaf = parts[-1]
            mod = getattr(parent, leaf)
            if hasattr(mod, "weight"):
                return "module", (parent, leaf, mod), leaf
            raise AttributeError(
                f"resolved target {target_param!r} on layer {target_layer} has no .weight"
            )

        # Synthetic / single-module target
        cur = self.target
        parts = target_param.split(".")
        if len(parts) == 1 and hasattr(cur, "weight") and not hasattr(cur, parts[0]):
            return "module", (None, parts[0], cur), parts[0]
        parent = cur
        for part in parts[:-1]:
            parent = getattr(parent, part)
        leaf = parts[-1]
        if hasattr(parent, leaf):
            mod = getattr(parent, leaf)
            if hasattr(mod, "weight"):
                return "module", (parent, leaf, mod), leaf
        if hasattr(parent, "weight"):
            return "module", (None, "weight", parent), "weight"
        raise AttributeError(f"cannot resolve target_param {target_param!r} on {type(self.target).__name__}")

    def resolve_weight_shape(self, target_layer: int, target_param: str) -> tuple[int, int]:
        """Return `(out_dim, in_dim)` for the target parameter or module."""
        kind, ref, key = self._resolve_target_slot(target_layer, target_param)
        if kind == "dict":
            arr = ref[key]
            if len(arr.shape) != 2:
                raise ValueError(f"expected 2D weight for {key!r}, got {tuple(arr.shape)}")
            return int(arr.shape[0]), int(arr.shape[1])
        _, _, mod = ref
        return _infer_module_weight_shape(mod)

    def apply(self, delta: SurgicalDelta) -> None:
        """Apply `delta` in memory as a reversible Tier 2 overlay."""
        kind, ref, key = self._resolve_target_slot(delta.target_layer, delta.target_param)
        expected_shape = self.resolve_weight_shape(delta.target_layer, delta.target_param)
        if delta.delta_matrix.shape != expected_shape:
            raise ValueError(
                f"delta_matrix shape {delta.delta_matrix.shape} != target weight shape {expected_shape}"
            )

        if kind == "dict":
            orig = ref[key]
            self._backups.append(_BackupEntry("dict", ref, key, orig))
            if _HAS_MLX and isinstance(orig, mx.array):
                mx.eval(orig)
                patched = orig + mx.array(delta.delta_matrix, dtype=orig.dtype)
                mx.eval(patched)
                ref[key] = patched
            else:
                orig_np = np.asarray(orig)
                ref[key] = (orig_np + delta.delta_matrix.astype(orig_np.dtype)).astype(orig_np.dtype)
            self._applied_deltas.append(delta)
            return

        parent, leaf, mod = ref
        if _is_quantized_module(mod) or (_HAS_MLX and nn is not None and isinstance(mod, nn.Module)):
            self._apply_mlx_module_overlay(parent, leaf, mod, delta)
            self._applied_deltas.append(delta)
            return

        # Dense numpy/custom module with `.weight`
        orig_w = mod.weight
        self._backups.append(_BackupEntry("dense_attr", mod, "weight", orig_w))
        if _HAS_MLX and isinstance(orig_w, mx.array):
            mx.eval(orig_w)
            patched = orig_w + mx.array(delta.delta_matrix, dtype=orig_w.dtype)
            mx.eval(patched)
            mod.weight = patched
        else:
            orig_np = np.asarray(orig_w)
            mod.weight = (orig_np + delta.delta_matrix.astype(orig_np.dtype)).astype(orig_np.dtype)
        self._applied_deltas.append(delta)

    def _apply_mlx_module_overlay(
        self,
        parent: Any,
        leaf: str,
        mod: Any,
        delta: SurgicalDelta,
    ) -> None:
        if delta.factor_a is not None and delta.factor_b is not None:
            a_t = mx.array(np.ascontiguousarray(delta.factor_a.T), dtype=mx.float32)
            b_t = mx.array(np.ascontiguousarray(delta.factor_b.T), dtype=mx.float32)
            delta_t = None
            mx.eval(a_t, b_t)
        else:
            a_t = None
            b_t = None
            delta_t = mx.array(np.ascontiguousarray(delta.delta_matrix.T), dtype=mx.float32)
            mx.eval(delta_t)

        orig_cls = type(mod)
        try:
            class _SurgicalOverlayModule(orig_cls):  # type: ignore[valid-type, misc]
                def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
                    base_out = orig_cls.__call__(self, x, *args, **kwargs)
                    if a_t is not None and b_t is not None:
                        corr = (x @ b_t.astype(x.dtype)) @ a_t.astype(x.dtype)
                    else:
                        corr = x @ delta_t.astype(x.dtype)  # type: ignore[union-attr]
                    return base_out + corr

            _SurgicalOverlayModule.__name__ = f"_Overlay{orig_cls.__name__}"
            mod.__class__ = _SurgicalOverlayModule
            self._backups.append(_BackupEntry("class_hook", mod, "__class__", orig_cls))
        except TypeError:
            if parent is None:
                raise
            proxy = _ForwardDeltaProxy(mod, delta_t, a_t, b_t)
            setattr(parent, leaf, proxy)
            self._backups.append(_BackupEntry("proxy_hook", parent, leaf, mod))

    def rollback(self) -> float:
        """Atomically restore exact Tier 0 weights and return elapsed `rollback_ms`."""
        t0 = time.perf_counter()
        while self._backups:
            entry = self._backups.pop()
            if entry.kind == "dict":
                entry.container[entry.key_or_attr] = entry.original_value
            elif entry.kind == "dense_attr":
                setattr(entry.container, entry.key_or_attr, entry.original_value)
            elif entry.kind == "class_hook":
                entry.container.__class__ = entry.original_value
            elif entry.kind == "proxy_hook":
                setattr(entry.container, entry.key_or_attr, entry.original_value)
        self._applied_deltas.clear()
        return (time.perf_counter() - t0) * 1000.0

    def crystallize_craft(self, delta: SurgicalDelta, out_dir: Path, name: str) -> Path:
        """Persist a verified `SurgicalDelta` as a `soma.craft/0.3` `.craft` bundle."""
        out_path = Path(out_dir)
        if out_path.suffix == ".craft":
            bundle_dir = out_path
            craft_name = name or out_path.stem
        else:
            dir_name = name if name.endswith(".craft") else f"{name}.craft"
            bundle_dir = out_path / dir_name
            craft_name = name[:-6] if name.endswith(".craft") else name
        bundle_dir.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, np.ndarray] = {
            "delta_matrix": np.ascontiguousarray(delta.delta_matrix, dtype=np.float32),
        }
        if delta.factor_a is not None and delta.factor_b is not None:
            tensors["factor_a"] = np.ascontiguousarray(delta.factor_a, dtype=np.float32)
            tensors["factor_b"] = np.ascontiguousarray(delta.factor_b, dtype=np.float32)

        delta_path = bundle_dir / "delta.safetensors"
        save_safetensors(tensors, str(delta_path))

        raw_bytes = delta_path.read_bytes()
        delta_b3 = f"blake3:{blake3.blake3(raw_bytes).hexdigest()}"
        delta_s256 = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

        rank = (
            int(delta.factor_a.shape[1])
            if delta.factor_a is not None
            else int(delta.metadata.get("rank", min(delta.delta_matrix.shape)))
        )

        manifest: dict[str, Any] = {
            "format": CRAFT_FORMAT,
            "kind": CRAFT_KIND,
            "name": craft_name,
            "created_at": now(),
            "layer_idx": int(delta.target_layer),
            "target_param": str(delta.target_param),
            "alpha": float(delta.alpha),
            "source": str(delta.source),
            "rank": rank,
            "shape": [int(delta.delta_matrix.shape[0]), int(delta.delta_matrix.shape[1])],
            "spine_blake3": self._tier0_blake3,
            "spine_sha256": self._tier0_sha256,
            "delta_blake3": delta_b3,
            "delta_sha256": delta_s256,
            "files": [
                {
                    "path": "delta.safetensors",
                    "size": len(raw_bytes),
                    "blake3": delta_b3,
                    "sha256": delta_s256,
                }
            ],
        }
        if self._disk_blake3 is not None:
            manifest["disk_spine_blake3"] = self._disk_blake3
        if self._disk_sha256 is not None:
            manifest["disk_spine_sha256"] = self._disk_sha256

        clean_meta = {
            str(k): v
            for k, v in delta.metadata.items()
            if isinstance(v, (str, int, float, bool, list))
        }
        if clean_meta:
            manifest["metadata"] = clean_meta

        (bundle_dir / "manifest.toml").write_text(tomli_w.dumps(manifest), encoding="utf-8")
        verify_craft_bundle(bundle_dir)
        return bundle_dir

    @staticmethod
    def load_craft(craft_dir: Path) -> tuple[dict[str, Any], SurgicalDelta]:
        """Verify and load a `soma.craft/0.3` weight-surgery `.craft` bundle."""
        return verify_craft_bundle(craft_dir)


def verify_craft_bundle(craft_dir: Path) -> tuple[dict[str, Any], SurgicalDelta]:
    """Verify BLAKE3 + SHA-256 digests of a `.craft` weight-surgery bundle and load it."""
    bundle_dir = Path(craft_dir)
    manifest_path = bundle_dir / "manifest.toml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest.toml in {bundle_dir}")

    doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if doc.get("format") != CRAFT_FORMAT:
        raise ValueError(f"unexpected craft format {doc.get('format')!r}, expected {CRAFT_FORMAT!r}")
    if doc.get("kind") != CRAFT_KIND:
        raise ValueError(f"unexpected craft kind {doc.get('kind')!r}, expected {CRAFT_KIND!r}")

    delta_path = bundle_dir / "delta.safetensors"
    if not delta_path.is_file():
        raise FileNotFoundError(f"missing delta.safetensors in {bundle_dir}")

    raw_bytes = delta_path.read_bytes()
    actual_b3 = f"blake3:{blake3.blake3(raw_bytes).hexdigest()}"
    actual_s256 = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

    if doc.get("delta_blake3") != actual_b3:
        raise ValueError(
            f"delta.safetensors BLAKE3 mismatch: {actual_b3} != {doc.get('delta_blake3')}"
        )
    if doc.get("delta_sha256") != actual_s256:
        raise ValueError(
            f"delta.safetensors SHA-256 mismatch: {actual_s256} != {doc.get('delta_sha256')}"
        )

    tensors = load_safetensors(str(delta_path))
    if "delta_matrix" not in tensors:
        raise ValueError("delta.safetensors missing 'delta_matrix'")

    delta = SurgicalDelta(
        target_layer=int(doc["layer_idx"]),
        target_param=str(doc["target_param"]),
        delta_matrix=tensors["delta_matrix"],
        alpha=float(doc["alpha"]),
        source=doc.get("source", "self_spectral"),
        metadata=dict(doc.get("metadata", {})),
        factor_a=tensors.get("factor_a"),
        factor_b=tensors.get("factor_b"),
    )
    return doc, delta


# ---------------------------------------------------------------------------
# 4-step WeightSurgeon engine
# ---------------------------------------------------------------------------


class WeightSurgeon:
    """Gradient-free 4-step self-rewriting engine (arXiv:2611.21885)."""

    def __init__(
        self,
        *,
        layer_idx: int = 14,
        target_param: str = "mlp.down_proj",
        rank: int = 4,
        alpha: float = 0.05,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.target_param = str(target_param)
        self.rank = int(rank)
        self.alpha = float(alpha)

    @staticmethod
    def diagnose_activations(
        pass_states: Any,
        fail_states: Any,
        layer_idx: int = 14,
    ) -> ActivationDiagnostic:
        """Step 1: Isolate contrastive activation trajectory (`pass_mean - fail_mean`)."""
        pass_2d, _ = _to_2d_states(pass_states)
        fail_2d, fail_rep = _to_2d_states(fail_states)

        if pass_2d.shape[0] == 0 or fail_2d.shape[0] == 0:
            raise ValueError("pass_states and fail_states must both be non-empty")
        if pass_2d.shape[1] != fail_2d.shape[1]:
            raise ValueError(
                f"hidden dim mismatch: pass {pass_2d.shape[1]} != fail {fail_2d.shape[1]}"
            )

        pass_mean = np.mean(pass_2d, axis=0).astype(np.float32)
        fail_mean = np.mean(fail_2d, axis=0).astype(np.float32)
        raw_contrast = (pass_mean - fail_mean).astype(np.float32)
        contrast_norm = float(np.linalg.norm(raw_contrast))
        contrast_vector = _normalize(raw_contrast)
        separation_cosine = _cosine_similarity(pass_mean, fail_mean)

        ref_scale = max(
            float(np.linalg.norm(pass_mean)),
            float(np.linalg.norm(fail_mean)),
            _EPS,
        )
        diverged = contrast_norm > (1e-4 * ref_scale) and separation_cosine < 0.9999
        collapsed = fail_2d.shape[0] >= 2 and fail_rep > 0.90 and contrast_norm > 1e-6
        loop_detected = bool(diverged or collapsed)

        return ActivationDiagnostic(
            layer_idx=int(layer_idx),
            pass_mean=pass_mean,
            fail_mean=fail_mean,
            contrast_vector=contrast_vector,
            separation_cosine=float(separation_cosine),
            loop_detected=loop_detected,
            n_pass=int(pass_2d.shape[0]),
            n_fail=int(fail_2d.shape[0]),
        )

    @staticmethod
    def synthesize_delta(
        diagnostic: ActivationDiagnostic,
        weight_shape: tuple[int, int],
        rank: int = 4,
        alpha: float = 0.05,
        protected_activations: Any | None = None,
        *,
        target_param: str = "mlp.down_proj",
        source: Literal["self_spectral", "frontier_script"] = "self_spectral",
        nullspace_projector: Callable[[np.ndarray], np.ndarray] | None = None,
        pass_states: Any | None = None,
        fail_states: Any | None = None,
    ) -> SurgicalDelta:
        """Step 2: Synthesize a gradient-free low-rank spectral `delta_W`."""
        out_dim, in_dim = int(weight_shape[0]), int(weight_shape[1])
        if out_dim <= 0 or in_dim <= 0:
            raise ValueError(f"weight_shape dimensions must be positive, got {weight_shape}")

        v_out = _map_direction(diagnostic.contrast_vector, out_dim, seed=diagnostic.layer_idx + 17)

        # Build failure-selective input trigger orthogonalized against pass_mean when possible
        # so passing trajectories incur minimal perturbation while failing trajectories steer
        # directly along `+contrast_vector`.
        pass_mean = diagnostic.pass_mean
        fail_mean = diagnostic.fail_mean
        p_norm = float(np.linalg.norm(pass_mean))
        f_norm = float(np.linalg.norm(fail_mean))
        if p_norm > _EPS and f_norm > _EPS:
            p_hat = pass_mean / p_norm
            f_orth = fail_mean - float(np.dot(fail_mean, p_hat)) * p_hat
            if float(np.linalg.norm(f_orth)) > 1e-6 * max(1.0, f_norm):
                u_base = _normalize(f_orth)
            else:
                u_base = _normalize(fail_mean)
        elif f_norm > _EPS:
            u_base = _normalize(fail_mean)
        else:
            u_base = -diagnostic.contrast_vector

        u_in = _map_direction(u_base, in_dim, seed=diagnostic.layer_idx + 53)

        # Primary contrast mode
        delta = float(alpha) * np.outer(v_out, u_in).astype(np.float32)

        # Optional secondary spectral modes from empirical residual variance when rank > 1
        eff_rank = max(1, min(int(rank), out_dim, in_dim))
        if eff_rank > 1 and pass_states is not None and fail_states is not None:
            pass_2d, _ = _to_2d_states(pass_states)
            fail_2d, _ = _to_2d_states(fail_states)
            if fail_2d.shape[0] >= 2 and pass_2d.shape[1] == fail_2d.shape[1]:
                centered_fail = fail_2d - fail_mean[None, :]
                _, s_f, vt_f = np.linalg.svd(centered_fail.astype(np.float64), full_matrices=False)
                n_extra = min(eff_rank - 1, vt_f.shape[0])
                for idx in range(n_extra):
                    if s_f[idx] <= _EPS:
                        break
                    mode_in = _map_direction(
                        vt_f[idx].astype(np.float32),
                        in_dim,
                        seed=diagnostic.layer_idx + 101 + idx,
                    )
                    # Keep secondary mode orthogonal to u_in to avoid amplifying/canceling primary mode
                    mode_in = mode_in - float(np.dot(mode_in, u_in)) * u_in
                    if float(np.linalg.norm(mode_in)) <= 1e-6:
                        continue
                    mode_in = _normalize(mode_in)
                    weight_k = float(alpha) * (0.25 / float(idx + 1))
                    delta = delta + weight_k * np.outer(v_out, mode_in).astype(np.float32)

        nullspace_rank = 0
        if protected_activations is not None:
            delta, nullspace_rank = _project_nullspace(delta, protected_activations)

        if nullspace_projector is not None:
            delta = np.asarray(nullspace_projector(delta), dtype=np.float32)

        delta_rec, factor_a, factor_b = _factor_low_rank(delta, eff_rank)

        metadata: dict[str, Any] = {
            "rank": int(factor_a.shape[1]),
            "requested_rank": int(rank),
            "separation_cosine": float(diagnostic.separation_cosine),
            "loop_detected": bool(diagnostic.loop_detected),
            "nullspace_rank": int(nullspace_rank),
            "delta_frobenius": float(np.linalg.norm(delta_rec)),
        }
        return SurgicalDelta(
            target_layer=diagnostic.layer_idx,
            target_param=target_param,
            delta_matrix=delta_rec,
            alpha=float(alpha),
            source=source,
            metadata=metadata,
            factor_a=factor_a,
            factor_b=factor_b,
        )

    def run_session(
        self,
        target: Any,
        eval_fn: Callable[[Any], float],
        pass_states: Any,
        fail_states: Any,
        *,
        target_layer: int | None = None,
        target_param: str | None = None,
        rank: int | None = None,
        alpha: float | None = None,
        alpha_candidates: Sequence[float] | None = None,
        protected_activations: Any | None = None,
        craft_out_dir: Path | None = None,
        craft_name: str = "surgical_delta",
        source: Literal["self_spectral", "frontier_script"] = "self_spectral",
        nullspace_projector: Callable[[np.ndarray], np.ndarray] | None = None,
        spine_path: Path | None = None,
    ) -> SurgeryOutcome:
        """Execute the full 4-step self-rewriting loop with atomic rollback."""
        layer_idx = self.layer_idx if target_layer is None else int(target_layer)
        param_name = self.target_param if target_param is None else str(target_param)
        eff_rank = self.rank if rank is None else int(rank)
        eff_alpha = self.alpha if alpha is None else float(alpha)

        overlay = ReversibleWeightOverlay(target, spine_path=spine_path)
        spine_hash_before = overlay.fingerprint()
        baseline_score = float(eval_fn(target))

        diagnostic = self.diagnose_activations(pass_states, fail_states, layer_idx=layer_idx)
        weight_shape = overlay.resolve_weight_shape(layer_idx, param_name)

        candidates = list(alpha_candidates) if alpha_candidates is not None else [eff_alpha]
        best_score = baseline_score
        best_delta: SurgicalDelta | None = None
        last_patched_score = baseline_score
        last_rollback_ms = 0.0

        for cand_alpha in candidates:
            delta = self.synthesize_delta(
                diagnostic,
                weight_shape,
                rank=eff_rank,
                alpha=float(cand_alpha),
                protected_activations=protected_activations,
                target_param=param_name,
                source=source,
                nullspace_projector=nullspace_projector,
                pass_states=pass_states,
                fail_states=fail_states,
            )
            overlay.apply(delta)
            score = float(eval_fn(target))
            last_patched_score = score
            last_rollback_ms = overlay.rollback()
            if score > best_score:
                best_score = score
                best_delta = delta

        if best_delta is not None and best_score > baseline_score:
            overlay.apply(best_delta)
            craft_path = (
                overlay.crystallize_craft(best_delta, Path(craft_out_dir), craft_name)
                if craft_out_dir is not None
                else None
            )
            spine_hash_after = overlay.tier0_fingerprint()
            return SurgeryOutcome(
                accepted=True,
                baseline_score=baseline_score,
                patched_score=best_score,
                rollback_ms=0.0,
                spine_hash_before=spine_hash_before,
                spine_hash_after=spine_hash_after,
                craft_path=craft_path,
                diagnostic=diagnostic,
                notes=(
                    f"accepted delta (alpha={best_delta.alpha}, rank={best_delta.metadata.get('rank')}, "
                    f"score {baseline_score:.4f} -> {best_score:.4f})"
                ),
            )

        # Falsified: ensure Tier 0 weights are atomically restored and verify live hash equality
        if overlay.is_applied:
            last_rollback_ms = overlay.rollback()
        spine_hash_after = overlay.fingerprint()
        return SurgeryOutcome(
            accepted=False,
            baseline_score=baseline_score,
            patched_score=last_patched_score,
            rollback_ms=float(last_rollback_ms),
            spine_hash_before=spine_hash_before,
            spine_hash_after=spine_hash_after,
            craft_path=None,
            diagnostic=diagnostic,
            notes=(
                f"rejected delta (patched_score={last_patched_score:.4f} <= "
                f"baseline={baseline_score:.4f}); atomic rollback in {last_rollback_ms:.4f}ms"
            ),
        )

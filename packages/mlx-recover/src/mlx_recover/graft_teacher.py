"""Stage A: Zero-GPU-Hour Teacher Surgery & Initialization for ``Soma-LT2-EGM``.

Converts an untied open-weight teacher checkpoint (e.g., Qwen3, Nemotron-H,
or DeepSeek) into a ``Prelude -> Weight-Tied Looped Core -> Coda`` topology:

- ``ties_merge_tensors``: Sign-resolved TIES merging across folded depth blocks
  without destructive sign cancellation.
- ``fold_teacher_layers``: Splits teacher blocks into untied Prelude and Coda
  caps plus a folded cyclic Core (``ties``, ``mean``, or ``svd_rank``).
- ``init_atom_embeddings_from_teacher``: Subword mean-pooling with optional SVD
  polar decorrelation for Typed Atom embeddings.
- ``graft_teacher_checkpoint``: Executes full surgery, attaches a zero-init
  Relativity EGM residual bridge (``egm.bridge_scale = 0.0``), and atomically
  writes ``grafted_lt2_egm.safetensors`` and ``graft_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import save_file

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime dependency
    mx = None


_VALID_FOLD_METHODS = frozenset({"ties", "mean", "svd_rank"})


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert a NumPy array or optional MLX array to a NumPy ndarray."""
    if mx is not None and isinstance(arr, mx.array):
        if arr.dtype == mx.bfloat16:
            arr = arr.astype(mx.float32)
        return np.asarray(arr)
    return np.asarray(arr)


def _resolve_floating_dtype(arrays: Sequence[np.ndarray]) -> np.dtype:
    """Pick a common floating dtype for merged outputs."""
    dtypes = [a.dtype for a in arrays]
    if all(np.issubdtype(dt, np.floating) for dt in dtypes):
        return np.result_type(*dtypes)
    return np.dtype(np.float32)


def _trim_by_magnitude(tensor: np.ndarray, trim_fraction: float) -> np.ndarray:
    """Zero out the smallest ``trim_fraction`` elements by magnitude."""
    if trim_fraction <= 0.0 or tensor.size <= 1:
        return tensor.copy()

    abs_vals = np.abs(tensor)
    flat_abs = abs_vals.ravel()
    if np.all(flat_abs == flat_abs[0]):
        return tensor.copy()

    k = int(np.floor(trim_fraction * flat_abs.size))
    if k <= 0:
        return tensor.copy()

    cutoff = float(np.partition(flat_abs, k - 1)[k - 1])
    if cutoff >= float(flat_abs.max()):
        return tensor.copy()

    mask = abs_vals > cutoff
    return np.where(mask, tensor, 0.0)


def ties_merge_tensors(
    tensors: list[np.ndarray],
    trim_fraction: float = 0.2,
) -> np.ndarray:
    """Merge tensors via sign-resolved TIES merging.

    Steps:
    1. Trim the smallest-magnitude ``trim_fraction`` weights per tensor.
    2. Elect the majority sign per coordinate by total signed magnitude
       (with sign-count tie-breaking).
    3. Average only the trimmed weights whose sign aligns with the elected
       sign, avoiding destructive minority sign cancellation.
    """
    if not tensors:
        raise ValueError("ties_merge_tensors requires at least one tensor")
    if not (0.0 <= trim_fraction < 1.0):
        raise ValueError(f"trim_fraction must be in [0.0, 1.0), got {trim_fraction}")

    arrs = [_to_numpy(t) for t in tensors]
    ref_shape = arrs[0].shape
    for idx, arr in enumerate(arrs[1:], start=1):
        if arr.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch in ties_merge_tensors at index {idx}: "
                f"{arr.shape} != {ref_shape}"
            )

    out_dtype = _resolve_floating_dtype(arrs)
    if len(arrs) == 1:
        return np.array(arrs[0], dtype=out_dtype, copy=True)

    compute_dtype = np.float64 if out_dtype == np.float64 else np.float32
    trimmed = np.stack(
        [_trim_by_magnitude(a.astype(compute_dtype, copy=False), trim_fraction) for a in arrs],
        axis=0,
    )

    signed_mass = np.sum(trimmed, axis=0)
    elected_sign = np.sign(signed_mass)

    # Tie-break exact zero mass using majority vote on nonzero trimmed signs.
    zero_mass = elected_sign == 0
    if np.any(zero_mass):
        vote_sign = np.sign(np.sum(np.sign(trimmed), axis=0))
        elected_sign = np.where(zero_mass, vote_sign, elected_sign)

    aligned_mask = (np.sign(trimmed) == elected_sign) & (elected_sign != 0)
    aligned_count = np.sum(aligned_mask, axis=0)
    aligned_sum = np.sum(np.where(aligned_mask, trimmed, 0.0), axis=0)

    merged = np.where(
        aligned_count > 0,
        aligned_sum / np.maximum(aligned_count, 1),
        0.0,
    )
    return merged.astype(out_dtype, copy=False)


def _svd_rank_merge_tensors(tensors: list[np.ndarray]) -> np.ndarray:
    """Fold depth-aligned tensors using their principal SVD consensus mode."""
    arrs = [_to_numpy(t) for t in tensors]
    out_dtype = _resolve_floating_dtype(arrs)
    if len(arrs) == 1:
        return np.array(arrs[0], dtype=out_dtype, copy=True)

    ref_shape = arrs[0].shape
    stacked = np.stack([a.astype(np.float64, copy=False).ravel() for a in arrs], axis=0)
    gram = stacked @ stacked.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    principal = eigvecs[:, -1]

    mean_weight = float(np.mean(principal))
    if abs(mean_weight) < 1e-8 or float(eigvals[-1]) <= 0.0:
        merged = np.mean(stacked, axis=0).reshape(ref_shape)
        return merged.astype(out_dtype, copy=False)

    # Combine along the top singular vector scaled to preserve identical-layer fixed points.
    weights = (principal * mean_weight) / float(np.mean(principal * principal) * len(arrs))
    merged = (weights @ stacked).reshape(ref_shape)
    return merged.astype(out_dtype, copy=False)


def _mean_merge_tensors(tensors: list[np.ndarray]) -> np.ndarray:
    """Element-wise arithmetic mean across depth-aligned tensors."""
    arrs = [_to_numpy(t) for t in tensors]
    out_dtype = _resolve_floating_dtype(arrs)
    if len(arrs) == 1:
        return np.array(arrs[0], dtype=out_dtype, copy=True)
    compute_dtype = np.float64 if out_dtype == np.float64 else np.float32
    stacked = np.stack([a.astype(compute_dtype, copy=False) for a in arrs], axis=0)
    return np.mean(stacked, axis=0).astype(out_dtype, copy=False)


def _merge_bucket_tensors(
    tensors: list[np.ndarray],
    method: str,
    trim_fraction: float,
) -> np.ndarray:
    if method == "ties":
        return ties_merge_tensors(tensors, trim_fraction=trim_fraction)
    if method == "mean":
        return _mean_merge_tensors(tensors)
    if method == "svd_rank":
        return _svd_rank_merge_tensors(tensors)
    raise ValueError(f"Unsupported fold method {method!r}; expected one of {sorted(_VALID_FOLD_METHODS)}")


def _count_layer_params(layers: Sequence[dict[str, np.ndarray]]) -> int:
    return sum(int(_to_numpy(v).size) for layer in layers for v in layer.values())


def fold_teacher_layers(
    teacher_layers: list[dict[str, np.ndarray]],
    *,
    prelude_count: int = 2,
    core_count: int = 4,
    coda_count: int = 2,
    method: str = "ties",
    trim_fraction: float = 0.2,
) -> dict[str, Any]:
    """Fold ``N`` untied teacher layers into Prelude + Tied Core + Coda blocks.

    Middle layers ``teacher_layers[prelude_count:-coda_count]`` are grouped
    cyclically by ``i % core_count`` and folded across depth into ``core_count``
    shared core layers.
    """
    if prelude_count < 0 or coda_count < 0 or core_count < 1:
        raise ValueError(
            f"Invalid layer counts: prelude={prelude_count}, core={core_count}, coda={coda_count}"
        )
    if method not in _VALID_FOLD_METHODS:
        raise ValueError(
            f"Unsupported fold method {method!r}; expected one of {sorted(_VALID_FOLD_METHODS)}"
        )

    num_layers = len(teacher_layers)
    min_layers = prelude_count + core_count + coda_count
    if num_layers < min_layers:
        raise ValueError(
            f"Need at least {min_layers} teacher layers "
            f"(prelude={prelude_count} + core={core_count} + coda={coda_count}), "
            f"got {num_layers}"
        )

    prelude = [
        {k: np.array(_to_numpy(v), copy=True) for k, v in layer.items()}
        for layer in teacher_layers[:prelude_count]
    ]
    coda_slice = teacher_layers[-coda_count:] if coda_count > 0 else []
    coda = [
        {k: np.array(_to_numpy(v), copy=True) for k, v in layer.items()}
        for layer in coda_slice
    ]
    middle = teacher_layers[prelude_count:] if coda_count == 0 else teacher_layers[prelude_count:-coda_count]

    buckets: list[list[dict[str, np.ndarray]]] = [[] for _ in range(core_count)]
    for idx, layer in enumerate(middle):
        buckets[idx % core_count].append(layer)

    core: list[dict[str, np.ndarray]] = []
    for slot, bucket in enumerate(buckets):
        ref_keys = list(bucket[0].keys())
        for layer in bucket[1:]:
            if set(layer.keys()) != set(ref_keys):
                raise ValueError(
                    f"Parameter key mismatch within core bucket {slot}: "
                    f"{sorted(layer.keys())} != {sorted(ref_keys)}"
                )
        folded_layer: dict[str, np.ndarray] = {}
        for key in ref_keys:
            ts = [_to_numpy(layer[key]) for layer in bucket]
            ref_shape = ts[0].shape
            for t in ts[1:]:
                if t.shape != ref_shape:
                    raise ValueError(
                        f"Shape mismatch for key {key!r} in core bucket {slot}: "
                        f"{t.shape} != {ref_shape}"
                    )
            folded_layer[key] = _merge_bucket_tensors(ts, method=method, trim_fraction=trim_fraction)
        core.append(folded_layer)

    teacher_params = _count_layer_params(teacher_layers)
    folded_params = _count_layer_params(prelude) + _count_layer_params(core) + _count_layer_params(coda)
    compression_ratio = float(teacher_params / max(folded_params, 1))

    return {
        "prelude": prelude,
        "core": core,
        "coda": coda,
        "stats": {
            "teacher_layers": num_layers,
            "prelude_layers": prelude_count,
            "core_layers": core_count,
            "coda_layers": coda_count,
            "folded_layers": prelude_count + core_count + coda_count,
            "middle_layers": len(middle),
            "fold_factor": float(len(middle) / core_count),
            "teacher_params": teacher_params,
            "folded_params": folded_params,
            "param_compression_ratio": compression_ratio,
            "method": method,
        },
    }


def init_atom_embeddings_from_teacher(
    atom_symbols: dict[int, str],
    teacher_embed: np.ndarray,
    teacher_encode_fn: Callable[[str], Sequence[int]],
    *,
    orthogonalize: bool = True,
) -> np.ndarray:
    """Initialize Typed Atom embeddings ``0..vocab_size-1`` from teacher subwords.

    Mean-pools the teacher's subword embeddings for each symbol, then optionally
    applies SVD polar decorrelation so atom vectors remain cleanly separated in
    the teacher's residual space.
    """
    if not atom_symbols:
        raise ValueError("atom_symbols must not be empty")

    embed_np = _to_numpy(teacher_embed)
    if embed_np.ndim != 2:
        raise ValueError(f"teacher_embed must be 2D (vocab, hidden), got {embed_np.shape}")

    teacher_vocab, hidden_dim = embed_np.shape
    vocab_size = len(atom_symbols)
    expected_ids = set(range(vocab_size))
    if set(atom_symbols.keys()) != expected_ids:
        raise ValueError(
            f"atom_symbols keys must be contiguous 0..{vocab_size - 1}, "
            f"got {sorted(atom_symbols.keys())}"
        )

    out_dtype = embed_np.dtype if np.issubdtype(embed_np.dtype, np.floating) else np.dtype(np.float32)
    pooled = np.zeros((vocab_size, hidden_dim), dtype=np.float64)

    for atom_id in range(vocab_size):
        symbol = atom_symbols[atom_id]
        token_ids = [int(tid) for tid in teacher_encode_fn(symbol)]
        if not token_ids:
            raise ValueError(f"teacher_encode_fn returned no tokens for atom {atom_id} ({symbol!r})")
        for tid in token_ids:
            if tid < 0 or tid >= teacher_vocab:
                raise ValueError(
                    f"Token ID {tid} for symbol {symbol!r} is out of bounds [0, {teacher_vocab})"
                )
        pooled[atom_id] = np.mean(embed_np[token_ids].astype(np.float64, copy=False), axis=0)

    if not orthogonalize or vocab_size <= 1:
        return pooled.astype(out_dtype, copy=False)

    norms = np.linalg.norm(pooled, axis=1)
    mean_norm = float(np.mean(norms))
    if mean_norm <= 1e-12:
        return pooled.astype(out_dtype, copy=False)

    u, _s, vt = np.linalg.svd(pooled, full_matrices=False)
    decorrelated = u @ vt

    # Scale polar factor to match the pooled teacher embedding norm.
    scale = mean_norm if vocab_size <= hidden_dim else mean_norm * float(np.sqrt(vocab_size / hidden_dim))
    result = decorrelated * scale
    return result.astype(out_dtype, copy=False)


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write bytes atomically using a temporary file in the target directory."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_save_safetensors(tensors: dict[str, np.ndarray], target: Path, metadata: dict[str, str]) -> None:
    """Save a safetensors checkpoint atomically via a temporary sibling file."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def graft_teacher_checkpoint(
    teacher_layers: list[dict[str, np.ndarray]],
    teacher_embed: np.ndarray,
    atom_symbols: dict[int, str],
    teacher_encode_fn: Callable[[str], Sequence[int]],
    out_dir: Path,
    *,
    method: str = "ties",
    prelude_count: int = 2,
    core_count: int = 4,
    coda_count: int = 2,
    orthogonalize: bool = True,
    trim_fraction: float = 0.2,
    lm_head: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute full Stage A teacher surgery and write ``Soma-LT2-EGM`` artifacts.

    Writes:
    - ``grafted_lt2_egm.safetensors`` containing ``embed.atom_embeddings``,
      ``prelude.{i}.*``, ``core.{i}.*``, ``coda.{i}.*``, optional
      ``lm_head.weight``, and zero-initialized ``egm.bridge_scale = 0.0``.
    - ``graft_manifest.json`` containing the checkpoint SHA-256 digest and
      exact compression statistics.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    folded = fold_teacher_layers(
        teacher_layers,
        prelude_count=prelude_count,
        core_count=core_count,
        coda_count=coda_count,
        method=method,
        trim_fraction=trim_fraction,
    )
    atom_embeddings = init_atom_embeddings_from_teacher(
        atom_symbols,
        teacher_embed,
        teacher_encode_fn,
        orthogonalize=orthogonalize,
    )

    tensors: dict[str, np.ndarray] = {
        "embed.atom_embeddings": atom_embeddings,
        "egm.bridge_scale": np.array(0.0, dtype=np.float32),
    }

    for stage_name in ("prelude", "core", "coda"):
        for layer_idx, layer_dict in enumerate(folded[stage_name]):
            for param_name, tensor in layer_dict.items():
                tensors[f"{stage_name}.{layer_idx}.{param_name}"] = _to_numpy(tensor)

    if lm_head is not None:
        tensors["lm_head.weight"] = _to_numpy(lm_head)

    ckpt_filename = "grafted_lt2_egm.safetensors"
    ckpt_path = out_path / ckpt_filename
    st_metadata = {
        "schema": "soma.graft/1.0",
        "architecture": "Soma-LT2-EGM",
        "method": method,
        "teacher_layers": str(folded["stats"]["teacher_layers"]),
        "folded_layers": str(folded["stats"]["folded_layers"]),
    }
    _atomic_save_safetensors(tensors, ckpt_path, metadata=st_metadata)

    sha256_digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    manifest: dict[str, Any] = {
        "schema": "soma.graft/1.0",
        "architecture": "Soma-LT2-EGM",
        "checkpoint_file": ckpt_filename,
        "sha256": sha256_digest,
        "method": method,
        "orthogonalize_atoms": orthogonalize,
        "structure": {
            "prelude_layers": prelude_count,
            "core_layers": core_count,
            "coda_layers": coda_count,
            "atom_vocab_size": int(atom_embeddings.shape[0]),
            "hidden_size": int(atom_embeddings.shape[1]),
        },
        "egm": {
            "bridge_scale": 0.0,
        },
        "compression": folded["stats"],
        "tensor_count": len(tensors),
        "tensor_keys": sorted(tensors.keys()),
    }

    manifest_path = out_path / "graft_manifest.json"
    _atomic_write_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest

"""Pure-MLX In-Place Test-Time Training (arXiv:2604.06169) drop-in fast-weight hooks.

Adapts any standard open Transformer (Qwen, Llama, Gemma, ``SomaScratchModel``)
as a drop-in continual learner without retraining from scratch by updating
ONLY the final MLP projection (``down_proj`` / ``W_down``) of upper layers via
chunk-wise Next-Token-Prediction-aligned updates:

- ``InPlaceDownProjHook``: snapshots frozen Tier-0 ``weight`` bytes and
  SHA-256 fingerprint (``tier0_hash``), maintains bounded fast-weight deltas
  (``W_eff = W_0 + delta_down``, ``||delta||_2 <= max_delta_norm``), and
  provides sub-millisecond atomic ``rollback()``.
- ``chunked_inplace_ttt_adapt``: splits token sequences into contiguous chunks,
  computes NTP cross-entropy loss with ``mx.value_and_grad`` strictly w.r.t.
  upper-layer ``down_proj`` deltas, applies bounded updates, and verifies that
  all non-target parameters remain 100% bit-identical.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten


def _array_bytes(arr: mx.array) -> bytes:
    """Return exact raw bytes of an evaluated MLX array across all dtypes."""
    mx.eval(arr)
    return memoryview(arr).tobytes()


def _snapshot_immutable_array(arr: mx.array) -> tuple[mx.array, bytes, str]:
    """Snapshot an MLX array into an independent evaluated copy, raw bytes, and SHA-256."""
    raw = _array_bytes(arr)
    copy_arr = mx.array(np.frombuffer(raw, dtype=np.uint8)).view(arr.dtype).reshape(arr.shape)
    mx.eval(copy_arr)
    digest = hashlib.sha256(raw).hexdigest()
    return copy_arr, raw, digest


def _extract_logits(model_output: Any) -> mx.array:
    """Extract logits ``mx.array`` from standard MLX / HF-style model outputs."""
    if isinstance(model_output, mx.array):
        return model_output
    if isinstance(model_output, (tuple, list)) and model_output:
        first = model_output[0]
        if isinstance(first, mx.array):
            return first
    if hasattr(model_output, "logits") and isinstance(model_output.logits, mx.array):
        return model_output.logits
    raise TypeError(
        f"Expected model forward pass to return mx.array logits (or tuple/object with logits), "
        f"got {type(model_output).__name__}"
    )


def _locate_layer_stack(model: nn.Module) -> list[nn.Module] | None:
    """Locate the ordered Transformer block list on ``model`` if present."""
    candidates: list[Any] = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(model, "h", None),
        getattr(model, "blocks", None),
    ]
    for stack in candidates:
        if isinstance(stack, (list, tuple)) and len(stack) > 0:
            return list(stack)
    return None


def _find_down_proj_in_block(block: nn.Module) -> list[nn.Module]:
    """Find MLP ``down_proj`` / ``W_down`` linear module(s) inside a Transformer block."""
    mlp = None
    for attr in ("mlp", "feed_forward", "ffn"):
        cand = getattr(block, attr, None)
        if isinstance(cand, nn.Module):
            mlp = cand
            break
    if mlp is None:
        return []

    for proj_name in ("down_proj", "w2"):
        proj = getattr(mlp, proj_name, None)
        if isinstance(proj, nn.Module) and isinstance(getattr(proj, "weight", None), mx.array):
            return [proj]

    # MoE MLP blocks (e.g. FineGrainedMoE or Mixtral-style experts / shared_experts)
    moe_projs: list[nn.Module] = []
    for group_attr in ("experts", "shared_experts", "shared_expert"):
        group = getattr(mlp, group_attr, None)
        if isinstance(group, nn.Module):
            group_items = [group]
        elif isinstance(group, (list, tuple)):
            group_items = list(group)
        else:
            group_items = []
        for expert in group_items:
            for proj_name in ("down_proj", "w2"):
                proj = getattr(expert, proj_name, None)
                if isinstance(proj, nn.Module) and isinstance(getattr(proj, "weight", None), mx.array):
                    moe_projs.append(proj)
                    break
    if moe_projs:
        return moe_projs

    for fallback_name in ("c_proj", "fc2"):
        proj = getattr(mlp, fallback_name, None)
        if isinstance(proj, nn.Module) and isinstance(getattr(proj, "weight", None), mx.array):
            return [proj]

    return []


@dataclass
class _TargetEntry:
    """Internal state for a single wrapped ``down_proj`` module."""

    name: str
    module: nn.Module
    w0: mx.array
    w0_bytes: bytes
    w0_hash: str
    zero_delta: mx.array
    delta: mx.array


class InPlaceDownProjHook:
    """Drop-in fast-weight hook over upper-layer MLP ``down_proj`` modules.

    Snapshots exact frozen Tier-0 ``weight`` bytes and computes a deterministic
    SHA-256 fingerprint (``tier0_hash``). During In-Place TTT adaptation, only
    the fast-weight deltas ``delta_down`` are updated such that
    ``W_eff = W_0 + delta_down`` with ``||delta||_2 <= max_delta_norm`` while
    ``W_0`` remains strictly immutable. ``rollback()`` restores bit-exact Tier-0
    weights in sub-millisecond time.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: Sequence[int | str | nn.Module] | int | Mapping[str, nn.Module] | None = None,
        *,
        max_delta_norm: float = 1.0,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an mlx.nn.Module, got {type(model).__name__}")
        if max_delta_norm <= 0.0 or not math.isfinite(float(max_delta_norm)):
            raise ValueError(f"max_delta_norm must be finite and > 0, got {max_delta_norm}")

        self.model = model
        self.max_delta_norm = float(max_delta_norm)

        module_to_name: dict[int, str] = {}
        name_to_module: dict[str, nn.Module] = {}
        for mod_name, mod in model.named_modules():
            module_to_name[id(mod)] = mod_name
            name_to_module[mod_name] = mod

        layer_stack = _locate_layer_stack(model)
        resolved_modules: list[tuple[str, nn.Module]] = []
        resolved_layer_indices: list[int] = []

        if target_layers is None:
            if layer_stack is not None:
                num_layers = len(layer_stack)
                default_indices = [0] if num_layers == 1 else list(range(num_layers // 2, num_layers))
                for idx in default_indices:
                    projs = _find_down_proj_in_block(layer_stack[idx])
                    if projs:
                        resolved_layer_indices.append(idx)
                        for p in projs:
                            resolved_modules.append((module_to_name.get(id(p), f"layers.{idx}.mlp.down_proj"), p))
            else:
                all_dp = [
                    (n, m)
                    for n, m in model.named_modules()
                    if (n.endswith(".down_proj") or n == "down_proj" or n.endswith(".w2") or n == "w2")
                    and isinstance(getattr(m, "weight", None), mx.array)
                ]
                if all_dp:
                    half = len(all_dp) // 2 if len(all_dp) > 1 else 0
                    resolved_modules.extend(all_dp[half:])
        elif isinstance(target_layers, Mapping):
            for k, mod in target_layers.items():
                if not isinstance(mod, nn.Module) or not isinstance(getattr(mod, "weight", None), mx.array):
                    raise ValueError(f"Target module {k!r} must be an nn.Module with an mx.array weight")
                resolved_modules.append((module_to_name.get(id(mod), str(k)), mod))
        else:
            items: list[int | str | nn.Module]
            if isinstance(target_layers, int):
                items = [target_layers]
            elif isinstance(target_layers, str):
                items = [target_layers]
            else:
                items = list(target_layers)

            if not items:
                raise ValueError("target_layers must not be empty")

            seen_ids: set[int] = set()
            for item in items:
                if isinstance(item, int):
                    if layer_stack is None:
                        raise ValueError("Cannot index target_layers by int when model has no layer stack")
                    num_layers = len(layer_stack)
                    idx = item if item >= 0 else num_layers + item
                    if not (0 <= idx < num_layers):
                        raise ValueError(f"Layer index {item} out of range for model with {num_layers} layers")
                    projs = _find_down_proj_in_block(layer_stack[idx])
                    if not projs:
                        raise ValueError(f"No down_proj / W_down module found in layer {idx}")
                    if idx not in resolved_layer_indices:
                        resolved_layer_indices.append(idx)
                    for p in projs:
                        if id(p) not in seen_ids:
                            seen_ids.add(id(p))
                            resolved_modules.append((module_to_name.get(id(p), f"layers.{idx}.mlp.down_proj"), p))
                elif isinstance(item, str):
                    mod = name_to_module.get(item)
                    if mod is None:
                        raise ValueError(f"Target module path {item!r} not found in model")
                    if not isinstance(getattr(mod, "weight", None), mx.array):
                        raise ValueError(f"Target module {item!r} does not have an mx.array weight")
                    if id(mod) not in seen_ids:
                        seen_ids.add(id(mod))
                        resolved_modules.append((item, mod))
                elif isinstance(item, nn.Module):
                    if not isinstance(getattr(item, "weight", None), mx.array):
                        raise ValueError(f"Target module {type(item).__name__} does not have an mx.array weight")
                    if id(item) not in seen_ids:
                        seen_ids.add(id(item))
                        resolved_modules.append((module_to_name.get(id(item), f"target_{len(resolved_modules)}"), item))
                else:
                    raise TypeError(f"Unsupported target_layers element type: {type(item).__name__}")

        if not resolved_modules:
            raise ValueError("No upper-layer down_proj / W_down modules found to wrap")

        self._targets: dict[str, _TargetEntry] = {}
        self._layer_indices: tuple[int, ...] = tuple(resolved_layer_indices)

        agg_hasher = hashlib.sha256()
        for name, mod in resolved_modules:
            w0, w0_bytes, w0_hash = _snapshot_immutable_array(mod.weight)
            zero_delta = mx.zeros(w0.shape, dtype=mx.float32)
            mx.eval(zero_delta)
            self._targets[name] = _TargetEntry(
                name=name,
                module=mod,
                w0=w0,
                w0_bytes=w0_bytes,
                w0_hash=w0_hash,
                zero_delta=zero_delta,
                delta=zero_delta,
            )
            agg_hasher.update(name.encode("utf-8"))
            agg_hasher.update(str(w0.shape).encode("utf-8"))
            agg_hasher.update(str(w0.dtype).encode("utf-8"))
            agg_hasher.update(w0_bytes)

        self._tier0_hash: str = agg_hasher.hexdigest()

    @property
    def target_layers(self) -> tuple[str, ...]:
        """Canonical module names of the wrapped ``down_proj`` layers."""
        return tuple(self._targets.keys())

    @property
    def layer_indices(self) -> tuple[int, ...]:
        """Resolved Transformer block indices when indexed by block layer."""
        return self._layer_indices

    @property
    def tier0_hash(self) -> str:
        """Aggregate SHA-256 fingerprint over all frozen Tier-0 ``down_proj`` weights."""
        return self._tier0_hash

    @property
    def tier0_hashes(self) -> dict[str, str]:
        """Per-target SHA-256 hex digest over frozen Tier-0 ``weight`` bytes."""
        return {name: entry.w0_hash for name, entry in self._targets.items()}

    @property
    def tier0_bytes(self) -> dict[str, bytes]:
        """Exact frozen Tier-0 ``weight`` bytes keyed by target module name."""
        return {name: entry.w0_bytes for name, entry in self._targets.items()}

    @property
    def w0(self) -> dict[str, mx.array]:
        """Immutable Tier-0 baseline weight arrays keyed by target module name."""
        return {name: entry.w0 for name, entry in self._targets.items()}

    @property
    def deltas(self) -> dict[str, mx.array]:
        """Current fast-weight delta tensors keyed by target module name."""
        return {name: entry.delta for name, entry in self._targets.items()}

    @property
    def target_weight_param_keys(self) -> set[str]:
        """Parameter tree keys (``<module_name>.weight``) owned by this hook."""
        return {f"{name}.weight" for name in self._targets}

    def delta_frob_norm(self) -> float:
        """Return total L2 / Frobenius norm across all wrapped ``down_proj`` deltas."""
        sq_terms = [mx.sum(entry.delta * entry.delta) for entry in self._targets.values()]
        total_sq = sq_terms[0] if len(sq_terms) == 1 else mx.add(*sq_terms) if len(sq_terms) == 2 else sum(sq_terms[1:], sq_terms[0])
        norm = mx.sqrt(total_sq)
        mx.eval(norm)
        return float(norm.item())

    def apply_delta_step(self, grads: Mapping[str, mx.array], lr: float) -> float:
        """Apply one bounded gradient step strictly to ``down_proj`` fast-weight deltas."""
        if lr <= 0.0 or not math.isfinite(float(lr)):
            raise ValueError(f"lr must be finite and > 0, got {lr}")

        updated: dict[str, mx.array] = {}
        sq_terms: list[mx.array] = []
        step_lr = float(lr)
        for name, entry in self._targets.items():
            g = grads[name].astype(mx.float32)
            d_new = entry.delta - step_lr * g
            updated[name] = d_new
            sq_terms.append(mx.sum(d_new * d_new))

        total_sq = sq_terms[0] if len(sq_terms) == 1 else sum(sq_terms[1:], sq_terms[0])
        total_norm = mx.sqrt(total_sq)
        scale = mx.minimum(
            mx.array(1.0, dtype=mx.float32),
            mx.array(self.max_delta_norm, dtype=mx.float32) / mx.maximum(total_norm, mx.array(1e-12, dtype=mx.float32)),
        )

        eval_list: list[mx.array] = []
        for name, entry in self._targets.items():
            bounded_delta = updated[name] * scale
            entry.delta = bounded_delta
            w_eff = entry.w0 + bounded_delta.astype(entry.w0.dtype)
            entry.module.weight = w_eff
            eval_list.append(bounded_delta)
            eval_list.append(w_eff)

        bounded_norm = total_norm * scale
        eval_list.append(bounded_norm)
        mx.eval(*eval_list)
        return float(bounded_norm.item())

    def sync_weights(self) -> None:
        """Materialize ``W_eff = W_0 + delta_down`` onto wrapped ``down_proj`` modules."""
        eval_list: list[mx.array] = []
        for entry in self._targets.values():
            w_eff = entry.w0 + entry.delta.astype(entry.w0.dtype)
            entry.module.weight = w_eff
            eval_list.append(w_eff)
        if eval_list:
            mx.eval(*eval_list)

    def rollback(self) -> float:
        """Atomically restore bit-exact Tier-0 ``W_0`` weights and return ``rollback_ms``."""
        t0 = time.perf_counter()
        for entry in self._targets.values():
            entry.module.weight = entry.w0
            entry.delta = entry.zero_delta
        rollback_ms = (time.perf_counter() - t0) * 1000.0
        return float(rollback_ms)

    def verify_tier0_integrity(self) -> bool:
        """Verify frozen Tier-0 ``W_0`` snapshots remain bit-identical to attachment time."""
        agg_hasher = hashlib.sha256()
        for name, entry in self._targets.items():
            raw = _array_bytes(entry.w0)
            if raw != entry.w0_bytes:
                return False
            agg_hasher.update(name.encode("utf-8"))
            agg_hasher.update(str(entry.w0.shape).encode("utf-8"))
            agg_hasher.update(str(entry.w0.dtype).encode("utf-8"))
            agg_hasher.update(raw)
        return agg_hasher.hexdigest() == self._tier0_hash

    def is_at_tier0(self) -> bool:
        """Return True iff live ``down_proj.weight`` bytes equal Tier-0 ``W_0`` bytes."""
        for entry in self._targets.values():
            if _array_bytes(entry.module.weight) != entry.w0_bytes:
                return False
        return True


def _snapshot_non_target_hashes(model: nn.Module, excluded_keys: set[str]) -> dict[str, str]:
    """Hash every parameter tensor outside ``excluded_keys`` for bit-exactness verification."""
    hashes: dict[str, str] = {}
    for key, param in tree_flatten(model.parameters()):
        if key in excluded_keys:
            continue
        hashes[key] = hashlib.sha256(_array_bytes(param)).hexdigest()
    return hashes


def chunked_inplace_ttt_adapt(
    model: nn.Module,
    hook: InPlaceDownProjHook,
    tokens: mx.array,
    *,
    chunk_size: int = 16,
    inner_steps: int = 2,
    lr: float = 5e-2,
) -> dict[str, Any]:
    """Adapt upper-layer ``down_proj`` fast weights via chunked NTP Test-Time Training.

    Splits ``tokens`` into contiguous chunks of ``chunk_size``. For each chunk,
    computes Next-Token-Prediction cross-entropy loss with ``mx.value_and_grad``
    strictly with respect to ``hook``'s upper-layer ``down_proj`` deltas (leaving
    attention, embeddings, ``gate_proj``, ``up_proj``, norms, ``lm_head``, and
    lower layers frozen), applies bounded gradient updates, and verifies
    non-target bit-identity.
    """
    if not isinstance(hook, InPlaceDownProjHook):
        raise TypeError(f"hook must be an InPlaceDownProjHook, got {type(hook).__name__}")
    if hook.model is not model:
        raise ValueError("hook is attached to a different model instance")
    if chunk_size < 2:
        raise ValueError(f"chunk_size must be >= 2 for next-token prediction, got {chunk_size}")
    if inner_steps < 1:
        raise ValueError(f"inner_steps must be >= 1, got {inner_steps}")
    if lr <= 0.0 or not math.isfinite(float(lr)):
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    if not isinstance(tokens, mx.array):
        raise TypeError(f"tokens must be an mx.array, got {type(tokens).__name__}")
    if tokens.ndim == 1:
        seq = tokens.reshape(1, tokens.shape[0])
    elif tokens.ndim == 2:
        seq = tokens
    else:
        raise ValueError(f"tokens must be 1D or 2D, got shape {tokens.shape}")

    seq_len = int(seq.shape[1])
    if seq_len < 2:
        raise ValueError(f"tokens sequence length must be >= 2, got {seq_len}")

    chunks: list[mx.array] = []
    for start in range(0, seq_len, int(chunk_size)):
        end = min(start + int(chunk_size), seq_len)
        if end - start >= 2:
            chunks.append(seq[:, start:end])

    if not chunks:
        raise ValueError(f"No valid NTP chunks of length >= 2 produced from seq_len={seq_len}")

    excluded_keys = hook.target_weight_param_keys
    pre_non_target_hashes = _snapshot_non_target_hashes(model, excluded_keys)

    targets = hook._targets

    def _ntp_loss(deltas: dict[str, mx.array], x_chunk: mx.array, y_chunk: mx.array) -> mx.array:
        for name, entry in targets.items():
            entry.module.weight = entry.w0 + deltas[name].astype(entry.w0.dtype)
        logits = _extract_logits(model(x_chunk))
        return nn.losses.cross_entropy(logits.astype(mx.float32), y_chunk, reduction="mean")

    loss_and_grad = mx.value_and_grad(_ntp_loss)

    chunk_pre_losses: list[float] = []
    chunk_post_losses: list[float] = []
    initial_ntp_loss: float | None = None

    try:
        for chunk in chunks:
            x_chunk = chunk[:, :-1]
            y_chunk = chunk[:, 1:]

            for step in range(int(inner_steps)):
                loss_val, grads = loss_and_grad(hook.deltas, x_chunk, y_chunk)
                mx.eval(loss_val, grads)
                loss_scalar = float(loss_val.item())
                if initial_ntp_loss is None:
                    initial_ntp_loss = loss_scalar
                if step == 0:
                    chunk_pre_losses.append(loss_scalar)
                hook.apply_delta_step(grads, lr=lr)

            post_loss = _ntp_loss(hook.deltas, x_chunk, y_chunk)
            mx.eval(post_loss)
            chunk_post_losses.append(float(post_loss.item()))
    finally:
        hook.sync_weights()

    post_non_target_hashes = _snapshot_non_target_hashes(model, excluded_keys)
    only_down_proj_modified = (
        pre_non_target_hashes == post_non_target_hashes and hook.verify_tier0_integrity()
    )

    assert initial_ntp_loss is not None
    final_ntp_loss = chunk_post_losses[-1]
    delta_norm = hook.delta_frob_norm()

    return {
        "initial_ntp_loss": float(initial_ntp_loss),
        "final_ntp_loss": float(final_ntp_loss),
        "chunks_processed": len(chunks),
        "delta_frob_norm": float(delta_norm),
        "only_down_proj_modified": bool(only_down_proj_modified),
        "chunk_losses": chunk_pre_losses,
        "chunk_post_losses": chunk_post_losses,
        "tier0_hash": hook.tier0_hash,
        "target_layers": hook.target_layers,
    }


__all__ = [
    "InPlaceDownProjHook",
    "chunked_inplace_ttt_adapt",
]

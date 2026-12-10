# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-invasive Residual-Stream Hooks for Live MLX Transformer Spine Models.

Provides:
- :class:`ResidualStreamTap`: Context-managed / attach-detach hook around any
  ``mlx_lm`` transformer model's mid-layer block (``model.model.layers[layer_idx]``)
  that captures real mid-layer hidden states ``h_mid``, optionally injects
  :class:`MlxFastWeightCortex` residual-stream modulation live during the
  forward pass, and scores ``h_mid`` directly with :class:`MlxWorldModelCritic`.
- :func:`run_live_residual_probe`: End-to-end live probe on a local MLX model
  comparing forward passes before and after a high-surprise fast-weight update.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from .critic import CriticPrediction
from .mlx_neural import MlxFastWeightCortex, MlxWorldModelCritic


def _resolve_layers(model: Any) -> Sequence[Any]:
    """Locate the mutable transformer block list on an ``mlx_lm`` or synthetic model."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        f"model of type {type(model).__name__} does not expose .model.layers or .layers"
    )


def _build_orthonormal_projection(
    d_model: int,
    d_cortex: int,
    seed: int,
) -> mx.array:
    """Build a deterministic norm-preserving ``(d_model, d_cortex)`` projection."""
    rng = np.random.default_rng(int(seed) + d_model * 1009 + d_cortex * 37)
    if d_model >= d_cortex:
        raw = rng.standard_normal((d_model, d_cortex))
        q, _ = np.linalg.qr(raw, mode="reduced")
        mat = q.astype(np.float32)
    else:
        raw = rng.standard_normal((d_cortex, d_model))
        q, _ = np.linalg.qr(raw, mode="reduced")
        mat = q.T.astype(np.float32)
    proj = mx.array(mat, dtype=mx.float32)
    mx.eval(proj)
    return proj


class _TappedLayerProxy:
    """Fallback proxy when a layer instance does not permit ``__class__`` reassignment."""

    def __init__(self, layer: Any, tap: ResidualStreamTap) -> None:
        self._layer = layer
        self._tap = tap

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self._layer(*args, **kwargs)
        return self._tap._process_layer_output(out)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)


class ResidualStreamTap:
    """Non-invasive mid-layer residual-stream tap for MLX transformer models.

    Wraps ``model.model.layers[layer_idx]`` (or ``model.layers[layer_idx]``)
    via a temporary dynamic subclass so ``isinstance`` checks, ``model.parameters()``,
    and KV-cache helpers remain untouched, and cleanly restores the original
    layer class/``__call__`` on :meth:`detach` or context-manager exit.
    """

    def __init__(
        self,
        model: Any,
        layer_idx: int | None = None,
        *,
        cortex: MlxFastWeightCortex | None = None,
        critic: MlxWorldModelCritic | None = None,
        inject_scale: float = 0.1,
        proj_seed: int = 0,
    ) -> None:
        self.model = model
        layers = _resolve_layers(model)
        n_layers = len(layers)
        if n_layers == 0:
            raise ValueError("model has zero transformer layers")

        idx = (n_layers // 2) if layer_idx is None else int(layer_idx)
        if idx < 0:
            idx += n_layers
        if not (0 <= idx < n_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range for {n_layers} layers")

        self.layer_idx: int = idx
        self.cortex: MlxFastWeightCortex | None = cortex
        self.critic: MlxWorldModelCritic | None = critic
        self.inject_scale: float = float(inject_scale)
        self.proj_seed: int = int(proj_seed)

        self.last_hidden: mx.array | None = None
        self.last_raw_hidden: mx.array | None = None
        self.call_count: int = 0

        self._attached: bool = False
        self._layer: Any = None
        self._orig_cls: type | None = None
        self._used_proxy: bool = False
        self._proj_cache: dict[tuple[int, int], mx.array] = {}

    @property
    def attached(self) -> bool:
        """Whether the tap is currently hooked into the target layer."""
        return self._attached

    # ------------------------------------------------------------ projections

    def _get_projection(self, d_model: int, d_cortex: int) -> mx.array:
        key = (d_model, d_cortex)
        proj = self._proj_cache.get(key)
        if proj is None:
            proj = _build_orthonormal_projection(d_model, d_cortex, self.proj_seed)
            self._proj_cache[key] = proj
        return proj

    def project_to_cortex(self, h: mx.array) -> mx.array:
        """Project a Spine hidden tensor ``(..., D)`` into ``cortex.dim``."""
        if self.cortex is None:
            raise RuntimeError("no cortex attached to ResidualStreamTap")
        h_f32 = h.astype(mx.float32) if h.dtype != mx.float32 else h
        d_model = int(h_f32.shape[-1])
        d_cortex = self.cortex.dim
        if d_model == d_cortex:
            return h_f32
        proj = self._get_projection(d_model, d_cortex)
        return h_f32 @ proj

    # ------------------------------------------------------------ hook logic

    def _apply_cortex(self, h_mid: mx.array) -> mx.array:
        if self.cortex is None or self.inject_scale <= 0.0:
            return h_mid

        orig_dtype = h_mid.dtype
        h_f32 = h_mid.astype(mx.float32) if orig_dtype != mx.float32 else h_mid
        d_model = int(h_f32.shape[-1])
        d_cortex = self.cortex.dim

        if d_model == d_cortex:
            out_f32 = self.cortex.inject_residual(h_f32, scale=self.inject_scale)
        else:
            proj = self._get_projection(d_model, d_cortex)
            h_proj = h_f32 @ proj
            h_proj_inj = self.cortex.inject_residual(h_proj, scale=self.inject_scale)
            delta_proj = h_proj_inj - h_proj
            delta_full = delta_proj @ mx.transpose(proj)
            out_f32 = h_f32 + delta_full

        if out_f32.dtype != orig_dtype:
            return out_f32.astype(orig_dtype)
        return out_f32

    def _process_layer_output(self, out: Any) -> Any:
        is_tuple = isinstance(out, tuple)
        h_mid = out[0] if is_tuple else out

        if not isinstance(h_mid, mx.array):
            return out

        self.last_raw_hidden = h_mid
        h_out = self._apply_cortex(h_mid)
        self.last_hidden = h_out
        self.call_count += 1

        if is_tuple:
            return (h_out, *out[1:])
        return h_out

    # ------------------------------------------------------------ lifecycle

    def attach(self) -> ResidualStreamTap:
        """Hook into ``model.model.layers[layer_idx]`` (idempotent)."""
        if self._attached:
            return self

        layers = _resolve_layers(self.model)
        layer = layers[self.layer_idx]
        orig_cls = type(layer)
        tap_ref = self

        try:
            class _TappedBlock(orig_cls):  # type: ignore[valid-type, misc]
                def __call__(self, *args: Any, **kwargs: Any) -> Any:
                    out = orig_cls.__call__(self, *args, **kwargs)
                    return tap_ref._process_layer_output(out)

            _TappedBlock.__name__ = f"_Tapped{orig_cls.__name__}"
            layer.__class__ = _TappedBlock
            self._used_proxy = False
        except TypeError:
            layers[self.layer_idx] = _TappedLayerProxy(layer, self)  # type: ignore[index]
            self._used_proxy = True

        self._layer = layer
        self._orig_cls = orig_cls
        self._attached = True
        return self

    def detach(self) -> None:
        """Restore the original layer class/``__call__`` cleanly (idempotent)."""
        if not self._attached:
            return

        if self._used_proxy:
            layers = _resolve_layers(self.model)
            layers[self.layer_idx] = self._layer  # type: ignore[index]
        elif self._layer is not None and self._orig_cls is not None:
            self._layer.__class__ = self._orig_cls

        self._layer = None
        self._orig_cls = None
        self._used_proxy = False
        self._attached = False

    def __enter__(self) -> ResidualStreamTap:
        return self.attach()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    # ------------------------------------------------------------ critic

    def score_with_critic(
        self,
        critic: MlxWorldModelCritic | None = None,
        *,
        h_ctx: mx.array | np.ndarray | None = None,
        h_act: mx.array | np.ndarray | None = None,
    ) -> CriticPrediction:
        """Score the captured mid-layer hidden state directly with an MLX critic."""
        active_critic = critic if critic is not None else self.critic
        if active_critic is None:
            raise ValueError("critic must be provided either to score_with_critic() or __init__()")

        target = h_act if h_act is not None else self.last_hidden
        if target is None:
            raise RuntimeError("no hidden state captured yet; run a forward pass while attached")

        ctx = h_ctx if h_ctx is not None else target
        result = active_critic.predict_hidden(ctx, target)
        if isinstance(result, list):
            return result[0]
        return result


def run_live_residual_probe(
    model_path: str | Path,
    prompt: str,
    *,
    layer_idx: int | None = None,
    cortex_dim: int = 64,
    inject_scale: float = 0.25,
    surprise: float = 1.0,
) -> dict[str, Any]:
    """Run a live before/after residual-stream probe on a real local MLX model.

    Loads ``model_path`` via ``mlx_lm.load``, runs a forward pass before and
    after a high-surprise :meth:`MlxFastWeightCortex.update_hidden`, and
    measures real ``h_mid`` shape, ``delta_norm``, ``logits_delta_norm``,
    ``critic_latency_ms``, and ``all_finite``.
    """
    import mlx_lm

    resolved_path = Path(model_path)
    model, tokenizer = mlx_lm.load(str(resolved_path))
    layers = _resolve_layers(model)
    num_layers = len(layers)

    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        token_ids = [0]
    input_ids = mx.array([token_ids], dtype=mx.int32)

    cortex = MlxFastWeightCortex(dim=cortex_dim)
    critic = MlxWorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=0)

    with ResidualStreamTap(
        model,
        layer_idx=layer_idx,
        cortex=cortex,
        critic=critic,
        inject_scale=inject_scale,
    ) as tap:
        # 1. Baseline forward pass (cortex M == 0)
        logits_before = model(input_ids)
        assert tap.last_hidden is not None
        h_before = tap.last_hidden
        mx.eval(logits_before, h_before)

        # 2. High-surprise fast-weight update driven by the real mid-layer state
        k_proj = tap.project_to_cortex(h_before)
        k_vec = mx.mean(k_proj.reshape(-1, cortex.dim), axis=0)
        # Construct a deterministic, non-collinear target vector with matched scale
        k_norm = mx.sqrt(mx.sum(k_vec * k_vec) + 1e-8)
        v_target = mx.roll(k_vec, shift=max(1, cortex.dim // 4)) * -1.0
        v_norm = mx.sqrt(mx.sum(v_target * v_target) + 1e-8)
        v_target = v_target * (k_norm / v_norm)
        mx.eval(k_vec, v_target)

        cortex.update_hidden(k_vec, v_target, surprise=surprise, lr=0.25)

        # 3. Modulated forward pass (live cortex.inject_residual inside layer)
        logits_after = model(input_ids)
        assert tap.last_hidden is not None
        h_after = tap.last_hidden
        mx.eval(logits_after, h_after)

        # 4. Score real h_mid directly with MlxWorldModelCritic (warm up projection cache,
        #    then time the steady-state critic forward pass)
        _ = tap.score_with_critic(critic, h_ctx=h_before)
        t0 = time.perf_counter()
        pred = tap.score_with_critic(critic, h_ctx=h_before)
        critic_latency_ms = (time.perf_counter() - t0) * 1000.0

        h_before_f32 = h_before.astype(mx.float32)
        h_after_f32 = h_after.astype(mx.float32)
        logits_before_f32 = logits_before.astype(mx.float32)
        logits_after_f32 = logits_after.astype(mx.float32)

        delta_h = h_after_f32 - h_before_f32
        delta_logits = logits_after_f32 - logits_before_f32
        delta_norm_arr = mx.sqrt(mx.sum(delta_h * delta_h))
        logits_delta_norm_arr = mx.sqrt(mx.sum(delta_logits * delta_logits))
        finite_arr = (
            mx.all(mx.isfinite(h_before_f32))
            & mx.all(mx.isfinite(h_after_f32))
            & mx.all(mx.isfinite(logits_before_f32))
            & mx.all(mx.isfinite(logits_after_f32))
        )
        mx.eval(delta_norm_arr, logits_delta_norm_arr, finite_arr)

        delta_norm = float(delta_norm_arr.item())
        logits_delta_norm = float(logits_delta_norm_arr.item())
        all_finite = bool(finite_arr.item()) and all(
            math.isfinite(x)
            for x in (
                delta_norm,
                logits_delta_norm,
                pred.pass_prob,
                pred.epistemic_surprise,
                pred.latent_norm,
                pred.score,
            )
        )

        return {
            "model_path": str(resolved_path),
            "layer_idx": tap.layer_idx,
            "num_layers": num_layers,
            "h_mid_shape": tuple(int(d) for d in h_after.shape),
            "h_mid_dtype": str(h_after.dtype),
            "delta_norm": delta_norm,
            "logits_delta_norm": logits_delta_norm,
            "critic_latency_ms": float(critic_latency_ms),
            "all_finite": all_finite,
            "cortex_dim": cortex.dim,
            "cortex_updates": cortex.updates,
            "inject_scale": float(inject_scale),
            "critic_prediction": {
                "pass_prob": pred.pass_prob,
                "failure_mode": pred.failure_mode,
                "epistemic_surprise": pred.epistemic_surprise,
                "latent_norm": pred.latent_norm,
                "score": pred.score,
            },
        }

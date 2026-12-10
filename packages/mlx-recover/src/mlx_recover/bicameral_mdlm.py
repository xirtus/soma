"""Megawave XIX-2: MLX Bidirectional GatedDeltaNet2 & 70/30 MDLM Distillation.

Provides pure-MLX components for bicameral causal + masked discrete diffusion
(MDLM) training on ``SomaLt2EgmModel``:

- ``MASK_ATOM_ID``: default mask token slot (``255``, unused raw-byte slot).
- ``BidirectionalDeltaNetWrapper``: zero-parameter wrapper around an existing
  ``GatedDeltaNet2Block`` supporting causal streaming (``bidirectional=False``)
  and linear O(N) forward/reverse denoising (``bidirectional=True``).
- ``apply_mdlm_mask``: stochastic discrete-diffusion corruption respecting
  ``boundary_lock`` positions.
- ``bicameral_70_30_loss``: joint 70% next-token causal + 30% masked MDLM
  denoising objective.
- ``BicameralMdlmTrainer``: composes ``MuonAdamWHybrid`` + ``WsdScheduler``
  for joint bicameral optimization.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from .mlx_muon import MuonAdamWHybrid, WsdScheduler
from .soma_spine_config import GatedDeltaNet2Block, SomaLt2EgmModel

MASK_ATOM_ID: int = 255


class BidirectionalDeltaNetWrapper(nn.Module):
    """Zero-parameter bidirectional wrapper over ``GatedDeltaNet2Block``.

    - ``bidirectional=False`` (Left-Brain causal streaming): delegates directly
      to ``self.block(x)`` with bit-identical output.
    - ``bidirectional=True`` (Right-Brain parallel denoising): runs forward and
      sequence-reversed passes and averages ``0.5 * (y_fwd + y_bwd)`` in
      linear O(N) time with zero additional parameters.
    """

    def __init__(self, block: GatedDeltaNet2Block) -> None:
        super().__init__()
        if not isinstance(block, GatedDeltaNet2Block):
            raise TypeError(
                f"BidirectionalDeltaNetWrapper expects GatedDeltaNet2Block, got {type(block).__name__}"
            )
        self.block = block

    def __call__(self, x: mx.array, bidirectional: bool = False) -> mx.array:
        if not bidirectional:
            return self.block(x)
        y_fwd = self.block(x)
        y_bwd = self.block(x[:, ::-1, :])[:, ::-1, :]
        return 0.5 * (y_fwd + y_bwd)


def apply_mdlm_mask(
    tokens: mx.array,
    mask_ratio: float,
    mask_token_id: int = MASK_ATOM_ID,
    boundary_lock: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Corrupt a fraction ``mask_ratio`` of non-boundary tokens with ``mask_token_id``.

    Positions where ``boundary_lock`` is ``True`` are never masked. When
    ``mask_ratio > 0`` and at least one eligible token exists in a row, at least
    one eligible token in that row is masked so MDLM loss remains well-defined.

    Returns ``(corrupted_tokens, mask_bool)``.
    """
    if not (0.0 <= float(mask_ratio) <= 1.0):
        raise ValueError(f"mask_ratio must lie in [0.0, 1.0], got {mask_ratio}")
    if int(mask_token_id) < 0:
        raise ValueError(f"mask_token_id must be >= 0, got {mask_token_id}")
    if tokens.ndim < 1:
        raise ValueError(f"tokens must have ndim >= 1, got shape {tokens.shape}")

    if boundary_lock is None:
        eligible = mx.ones(tokens.shape, dtype=mx.bool_)
    else:
        locked = mx.broadcast_to(boundary_lock.astype(mx.bool_), tokens.shape)
        eligible = mx.logical_not(locked)

    if mask_ratio == 0.0:
        return tokens, mx.zeros(tokens.shape, dtype=mx.bool_)

    # Non-eligible positions receive score 2.0 > 1.0 so they never fall below
    # mask_ratio and are never chosen by argmin fallback.
    rand = mx.random.uniform(shape=tokens.shape)
    rand_eligible = mx.where(eligible, rand, 2.0)
    mask_bool = mx.logical_and(eligible, rand_eligible < float(mask_ratio))

    has_eligible = mx.any(eligible, axis=-1, keepdims=True)
    has_masked = mx.any(mask_bool, axis=-1, keepdims=True)
    need_one = mx.logical_and(has_eligible, mx.logical_not(has_masked))

    min_idx = mx.argmin(rand_eligible, axis=-1, keepdims=True)
    seq_len = tokens.shape[-1]
    positions = mx.arange(seq_len, dtype=min_idx.dtype).reshape(
        (1,) * (tokens.ndim - 1) + (seq_len,)
    )
    fallback = mx.logical_and(
        need_one,
        mx.logical_and(positions == min_idx, eligible),
    )
    mask_bool = mx.logical_or(mask_bool, fallback)

    mask_fill = mx.full(tokens.shape, int(mask_token_id), dtype=tokens.dtype)
    corrupted_tokens = mx.where(mask_bool, mask_fill, tokens)
    return corrupted_tokens, mask_bool


def _forward_logits(
    model: nn.Module,
    tokens: mx.array,
    num_loops: int,
    rel_coords: mx.array | None,
) -> mx.array:
    if rel_coords is None:
        return model.forward_looped(tokens, num_loops=num_loops)["logits"]
    return model.forward_looped(
        tokens, rel_coords=rel_coords, num_loops=num_loops
    )["logits"]


def bicameral_70_30_loss(
    model: nn.Module,
    tokens: mx.array,
    *,
    mask_token_id: int = MASK_ATOM_ID,
    mask_ratio: float = 0.35,
    causal_weight: float = 0.70,
    mdlm_weight: float = 0.30,
    num_loops: int = 2,
    boundary_lock: mx.array | None = None,
    rel_coords: mx.array | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute joint 70% Causal + 30% MDLM masked denoising loss.

    Returns ``(total_loss, {"l_causal": l_causal, "l_mdlm": l_mdlm})``.
    """
    if tokens.ndim != 2 or tokens.shape[1] < 2:
        raise ValueError(
            f"tokens must be 2D (B, T) with T >= 2, got shape {tokens.shape}"
        )
    if causal_weight < 0.0 or mdlm_weight < 0.0:
        raise ValueError(
            f"loss weights must be >= 0, got causal_weight={causal_weight}, mdlm_weight={mdlm_weight}"
        )

    # Left-Brain causal next-token cross-entropy.
    causal_logits = _forward_logits(model, tokens, num_loops=num_loops, rel_coords=rel_coords)
    shift_logits = causal_logits[:, :-1, :].astype(mx.float32)
    shift_targets = tokens[:, 1:]
    l_causal = mx.mean(
        nn.losses.cross_entropy(shift_logits, shift_targets, reduction="none")
    )

    # Right-Brain masked discrete diffusion cross-entropy on masked tokens only.
    corrupted_tokens, mask_bool = apply_mdlm_mask(
        tokens,
        mask_ratio=mask_ratio,
        mask_token_id=mask_token_id,
        boundary_lock=boundary_lock,
    )
    mask_f = mask_bool.astype(mx.float32)
    mask_count = mx.sum(mask_f)

    if mask_ratio == 0.0:
        l_mdlm = mx.array(0.0, dtype=mx.float32)
    else:
        mdlm_logits = _forward_logits(
            model, corrupted_tokens, num_loops=num_loops, rel_coords=rel_coords
        ).astype(mx.float32)
        ce_mdlm = nn.losses.cross_entropy(mdlm_logits, tokens, reduction="none")
        l_mdlm = mx.sum(ce_mdlm * mask_f) / mx.maximum(mask_count, 1.0)

    total_loss = float(causal_weight) * l_causal + float(mdlm_weight) * l_mdlm
    return total_loss, {"l_causal": l_causal, "l_mdlm": l_mdlm}


class BicameralMdlmTrainer:
    """Joint 70% Causal + 30% MDLM trainer using MuonAdamWHybrid + WsdScheduler."""

    def __init__(
        self,
        model: SomaLt2EgmModel | None = None,
        *,
        total_steps: int = 100,
        peak_lr: float = 5e-3,
        min_lr: float = 5e-4,
        warmup_steps: int = 0,
        decay_steps: int = 0,
        mask_token_id: int = MASK_ATOM_ID,
        mask_ratio: float = 0.35,
        causal_weight: float = 0.70,
        mdlm_weight: float = 0.30,
        num_loops: int = 2,
        muon_lr_scale: float = 1.0,
        weight_decay: float = 0.0,
        grad_clip_norm: float | None = 1.0,
        scheduler: WsdScheduler | None = None,
        optimizer: MuonAdamWHybrid | None = None,
    ) -> None:
        self.model = model if model is not None else SomaLt2EgmModel("soma-lt2-tiny")
        if not hasattr(self.model, "forward_looped"):
            raise TypeError("model must expose forward_looped(tokens, num_loops=...)")

        vocab_size = getattr(getattr(self.model, "config", None), "vocab_size", None)
        if vocab_size is not None and not (0 <= int(mask_token_id) < int(vocab_size)):
            raise ValueError(
                f"mask_token_id ({mask_token_id}) must lie within [0, {vocab_size})"
            )

        self.total_steps = max(1, int(total_steps))
        self.mask_token_id = int(mask_token_id)
        self.mask_ratio = float(mask_ratio)
        self.causal_weight = float(causal_weight)
        self.mdlm_weight = float(mdlm_weight)
        self.num_loops = int(num_loops)
        self.grad_clip_norm = grad_clip_norm

        if scheduler is None:
            scheduler = WsdScheduler(
                peak_lr=peak_lr,
                total_steps=self.total_steps,
                warmup_steps=warmup_steps,
                decay_steps=decay_steps,
                min_lr=min_lr,
                decay_type="cosine",
            )
        self.scheduler = scheduler

        if optimizer is None:
            optimizer = MuonAdamWHybrid(
                lr=peak_lr,
                scheduler=self.scheduler,
                muon_lr_scale=muon_lr_scale,
                weight_decay=weight_decay,
            )
        self.optimizer = optimizer
        self._step = 0

    @property
    def current_step(self) -> int:
        return self._step

    def train_step(
        self,
        tokens: mx.array,
        *,
        step: int | None = None,
        boundary_lock: mx.array | None = None,
        rel_coords: mx.array | None = None,
        mask_ratio: float | None = None,
    ) -> dict[str, float | int]:
        """Run one joint 70% Causal + 30% MDLM optimization step."""
        active_step = self._step if step is None else int(step)
        active_mask_ratio = self.mask_ratio if mask_ratio is None else float(mask_ratio)

        def loss_fn(model: nn.Module) -> tuple[mx.array, dict[str, mx.array]]:
            return bicameral_70_30_loss(
                model,
                tokens,
                mask_token_id=self.mask_token_id,
                mask_ratio=active_mask_ratio,
                causal_weight=self.causal_weight,
                mdlm_weight=self.mdlm_weight,
                num_loops=self.num_loops,
                boundary_lock=boundary_lock,
                rel_coords=rel_coords,
            )

        value_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
        (total_loss, aux), grads = value_and_grad_fn(self.model)

        if self.grad_clip_norm is not None:
            grads, _ = optim.clip_grad_norm(grads, float(self.grad_clip_norm))

        lr_info = self.optimizer.step(self.model, grads, active_step)
        mx.eval(
            total_loss,
            aux["l_causal"],
            aux["l_mdlm"],
            self.model.parameters(),
            self.optimizer.state,
        )

        if step is None:
            self._step += 1
        else:
            self._step = max(self._step, active_step + 1)

        return {
            "step": active_step,
            "total_loss": float(total_loss.item()),
            "l_causal": float(aux["l_causal"].item()),
            "l_mdlm": float(aux["l_mdlm"].item()),
            "lr": float(lr_info["lr"]),
        }

    def train(
        self,
        batches: Iterable[Any],
        num_steps: int | None = None,
    ) -> list[dict[str, float | int]]:
        """Run joint training over ``batches`` (cycling if ``num_steps`` exceeds len)."""
        batch_list = list(batches)
        if not batch_list:
            raise ValueError("batches must not be empty")

        steps_to_run = len(batch_list) if num_steps is None else int(num_steps)
        if steps_to_run < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps_to_run}")

        history: list[dict[str, float | int]] = []
        for idx in range(steps_to_run):
            item = batch_list[idx % len(batch_list)]
            if isinstance(item, tuple):
                tokens, boundary_lock = item
            else:
                tokens, boundary_lock = item, None
            history.append(self.train_step(tokens, boundary_lock=boundary_lock))
        return history

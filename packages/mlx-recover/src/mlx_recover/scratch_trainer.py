"""End-to-end MLX training loop and sequence packing for the Tier 0 Soma Spine.

Combines:
- ``pack_sequences_block_diagonal``: variable-length packing with causal
  block-diagonal attention masks (zero cross-document attention leakage).
- ``EmaWeightTracker``: Exponential Moving Average weight tracker.
- ``SomaSpineTrainer``: gradient-accumulated training loop integrating
  ``MuonAdamWHybrid``, ``WsdScheduler``, optional ``MultiTokenPredictionHead``
  auxiliary loss, ``AuxLossFreeMoEBalancer`` bias updates, and
  ``EmaWeightTracker``.
"""

from __future__ import annotations

from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from mlx_recover.deepseek_blocks import (
    AuxLossFreeMoEBalancer,
    MultiTokenPredictionHead,
)
from mlx_recover.mlx_muon import MuonAdamWHybrid, WsdScheduler
from mlx_recover.scratch_arch import FineGrainedMoE, SomaScratchModel


def pack_sequences_block_diagonal(
    sequences: list[list[int]],
    block_size: int,
    pad_id: int = 0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack variable-length token sequences into ``(batch, block_size)`` blocks.

    Returns ``(tokens, attn_mask, loss_mask)``:
    - ``tokens``: ``int32`` tensor of shape ``(batch, block_size)``.
    - ``attn_mask``: ``float32`` causal block-diagonal additive mask of shape
      ``(batch, 1, block_size, block_size)`` with ``0.0`` for allowed positions
      and ``-inf`` for all cross-document, future, and cross-pad entries.
      Padding positions attend strictly to themselves (``i == j``) so softmax
      remains numerically finite.
    - ``loss_mask``: ``float32`` tensor of shape ``(batch, block_size)`` where
      ``loss_mask[:, t] == 1.0`` iff ``t > 0`` and position ``t`` belongs to the
      same non-pad document as ``t - 1``.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    chunks: list[list[int]] = []
    for seq in sequences:
        if not seq:
            continue
        for start in range(0, len(seq), block_size):
            chunks.append([int(tok) for tok in seq[start : start + block_size]])

    if not chunks:
        return (
            mx.zeros((0, block_size), dtype=mx.int32),
            mx.zeros((0, 1, block_size, block_size), dtype=mx.float32),
            mx.zeros((0, block_size), dtype=mx.float32),
        )

    # First-fit bin packing into fixed block_size rows to minimize pad waste.
    block_toks: list[list[int]] = []
    block_docs: list[list[int]] = []
    block_next_doc: list[int] = []

    for chunk in chunks:
        c_len = len(chunk)
        placed = False
        for b_idx in range(len(block_toks)):
            if len(block_toks[b_idx]) + c_len <= block_size:
                doc_id = block_next_doc[b_idx]
                block_next_doc[b_idx] = doc_id + 1
                block_toks[b_idx].extend(chunk)
                block_docs[b_idx].extend([doc_id] * c_len)
                placed = True
                break
        if not placed:
            block_toks.append(list(chunk))
            block_docs.append([1] * c_len)
            block_next_doc.append(2)

    for b_idx in range(len(block_toks)):
        pad_len = block_size - len(block_toks[b_idx])
        if pad_len > 0:
            block_toks[b_idx].extend([pad_id] * pad_len)
            block_docs[b_idx].extend([0] * pad_len)

    tokens = mx.array(block_toks, dtype=mx.int32)
    doc_ids = mx.array(block_docs, dtype=mx.int32)

    q_doc = doc_ids[:, None, :, None]
    k_doc = doc_ids[:, None, None, :]
    pos = mx.arange(block_size, dtype=mx.int32)
    causal = pos[None, None, :, None] >= pos[None, None, None, :]
    diag = pos[None, None, :, None] == pos[None, None, None, :]

    same_doc_causal = (q_doc > 0) & (q_doc == k_doc) & causal
    pad_self = (q_doc == 0) & diag
    allowed = same_doc_causal | pad_self
    attn_mask = mx.where(
        allowed,
        mx.array(0.0, dtype=mx.float32),
        mx.array(-mx.inf, dtype=mx.float32),
    )

    if block_size == 1:
        loss_mask = mx.zeros_like(doc_ids, dtype=mx.float32)
    else:
        valid_next = (doc_ids[:, 1:] > 0) & (doc_ids[:, 1:] == doc_ids[:, :-1])
        first_col = mx.zeros((doc_ids.shape[0], 1), dtype=mx.float32)
        loss_mask = mx.concatenate(
            [first_col, valid_next.astype(mx.float32)], axis=1
        )

    return tokens, attn_mask, loss_mask


class EmaWeightTracker:
    """Maintains an Exponential Moving Average shadow copy of model weights."""

    def __init__(self, decay: float = 0.995) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must be in [0.0, 1.0), got {decay}")
        self.decay = float(decay)
        self.shadow: dict[str, mx.array] = {}
        self.num_updates: int = 0

    def update(self, model: nn.Module) -> None:
        """Update shadow EMA weights from ``model.trainable_parameters()``."""
        one_minus_decay = 1.0 - self.decay
        for name, param in tree_flatten(model.trainable_parameters()):
            p_f32 = mx.stop_gradient(param.astype(mx.float32))
            if name not in self.shadow:
                self.shadow[name] = p_f32
            else:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + one_minus_decay * p_f32
                )
        if self.shadow:
            mx.eval(list(self.shadow.values()))
        self.num_updates += 1

    def apply_to(self, model: nn.Module) -> dict[str, mx.array]:
        """Copy EMA shadow weights into ``model`` and return a backup of live weights."""
        if not self.shadow:
            return {}
        backup: dict[str, mx.array] = {}
        updates: list[tuple[str, mx.array]] = []
        for name, param in tree_flatten(model.trainable_parameters()):
            backup[name] = param
            if name in self.shadow:
                updates.append((name, self.shadow[name].astype(param.dtype)))
        if updates:
            model.update(tree_unflatten(updates))
            mx.eval(model.parameters())
        return backup

    def restore(self, model: nn.Module, backup: dict[str, mx.array]) -> None:
        """Restore live weights saved by ``apply_to``."""
        if not backup:
            return
        updates = [
            (name, backup[name].astype(param.dtype))
            for name, param in tree_flatten(model.trainable_parameters())
            if name in backup
        ]
        if updates:
            model.update(tree_unflatten(updates))
            mx.eval(model.parameters())


class _SpineTrainModule(nn.Module):
    """Joint trainable module container for backbone and optional MTP head."""

    def __init__(
        self,
        model: SomaScratchModel,
        mtp_head: MultiTokenPredictionHead | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.mtp_head = mtp_head


class SomaSpineTrainer:
    """End-to-end MLX trainer for ``SomaScratchModel`` with DeepSeek primitives."""

    def __init__(
        self,
        model: SomaScratchModel,
        *,
        peak_lr: float = 3e-3,
        total_steps: int = 100,
        warmup_steps: int = 0,
        decay_steps: int = 0,
        min_lr: float = 0.0,
        muon_lr_scale: float = 1.0,
        weight_decay: float = 0.01,
        grad_accum_steps: int = 1,
        mtp_head: MultiTokenPredictionHead | None = None,
        mtp_steps: int = 0,
        mtp_loss_weight: float = 0.3,
        moe_gamma: float = 0.05,
        ema_decay: float = 0.995,
        use_ema: bool = True,
        scheduler: WsdScheduler | None = None,
        optimizer: MuonAdamWHybrid | None = None,
    ) -> None:
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

        self.model = model
        self.grad_accum_steps = grad_accum_steps
        self.mtp_loss_weight = float(mtp_loss_weight)

        if mtp_head is None and mtp_steps > 0:
            mtp_head = MultiTokenPredictionHead(
                dim=model.config.hidden_size,
                vocab_size=model.config.vocab_size,
                num_steps=mtp_steps,
                shared_tok_embeddings=model.tok_embeddings,
                shared_lm_head=model.lm_head,
                rms_norm_eps=model.config.rms_norm_eps,
            )
        self.mtp_head = mtp_head
        self.train_module = _SpineTrainModule(model, mtp_head)

        if scheduler is None:
            scheduler = WsdScheduler(
                peak_lr=peak_lr,
                total_steps=max(1, total_steps),
                warmup_steps=warmup_steps,
                decay_steps=decay_steps,
                min_lr=min_lr,
            )
        self.scheduler = scheduler

        if optimizer is None:
            optimizer = MuonAdamWHybrid(
                lr=peak_lr,
                scheduler=scheduler,
                muon_lr_scale=muon_lr_scale,
                weight_decay=weight_decay,
            )
        self.optimizer = optimizer

        self.moe_balancers: dict[int, AuxLossFreeMoEBalancer] = {}
        for idx, layer in enumerate(model.layers):
            if isinstance(layer.mlp, FineGrainedMoE):
                self.moe_balancers[idx] = AuxLossFreeMoEBalancer(
                    num_experts=layer.mlp.num_experts,
                    gamma=moe_gamma,
                )

        self.ema = EmaWeightTracker(decay=ema_decay) if use_ema else None
        self.global_step: int = 0

    def _forward_backbone(
        self,
        model: SomaScratchModel,
        tokens: mx.array,
        attn_mask: mx.array | str | None,
    ) -> tuple[mx.array, mx.array, dict[int, mx.array]]:
        """Forward pass through ``SomaScratchModel`` with AuxLossFree MoE routing."""
        h = model.tok_embeddings(tokens)
        expert_counts: dict[int, mx.array] = {}

        for idx, layer in enumerate(model.layers):
            h_attn = h + layer.attn(layer.attn_norm(h), mask=attn_mask)
            ffn_in = layer.ffn_norm(h_attn)

            if idx in self.moe_balancers and isinstance(layer.mlp, FineGrainedMoE):
                moe = layer.mlp
                balancer = self.moe_balancers[idx]
                bsz, seqlen, hid = ffn_in.shape
                x_flat = ffn_in.reshape(-1, hid)
                router_logits = moe.router(x_flat)
                top_idx, top_weights = balancer.route(
                    router_logits, moe.top_k, norm_topk_prob=moe.norm_topk_prob
                )
                expert_counts[idx] = balancer.compute_expert_counts(top_idx)

                routed_out = mx.zeros_like(x_flat)
                for e_idx, expert in enumerate(moe.experts):
                    gate_mask = top_idx == e_idx
                    weight_e = mx.sum(
                        mx.where(gate_mask, top_weights, 0.0), axis=-1, keepdims=True
                    )
                    routed_out = routed_out + expert(x_flat) * weight_e
                for shared in moe.shared_experts:
                    routed_out = routed_out + shared(x_flat)
                h = h_attn + routed_out.reshape(bsz, seqlen, hid)
            else:
                h = h_attn + layer.mlp(ffn_in)

        h_out = model.norm(h)
        if model.lm_head is not None:
            logits = model.lm_head(h_out)
        else:
            logits = model.tok_embeddings.as_linear(h_out)
        return logits, h_out, expert_counts

    def _compute_loss(
        self,
        train_module: _SpineTrainModule,
        tokens: mx.array,
        attn_mask: mx.array,
        loss_mask: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, dict[int, mx.array]]]:
        if tokens.shape[1] < 2:
            raise ValueError(
                f"Sequence length must be >= 2 for next-token training, got {tokens.shape[1]}"
            )
        x = tokens[:, :-1]
        y = tokens[:, 1:]
        m_attn = attn_mask[:, :, :-1, :-1]
        m_loss = loss_mask[:, 1:].astype(mx.float32)

        logits, h_out, expert_counts = self._forward_backbone(
            train_module.model, x, m_attn
        )
        ce_per_tok = nn.losses.cross_entropy(logits, y, reduction="none").astype(
            mx.float32
        )
        denom = mx.maximum(mx.sum(m_loss), 1.0)
        ce_loss = mx.sum(ce_per_tok * m_loss) / denom

        if train_module.mtp_head is not None:
            mtp_loss = train_module.mtp_head.mtp_loss(
                h_out, y, input_tokens=x, loss_mask=m_loss
            )
            total_loss = ce_loss + self.mtp_loss_weight * mtp_loss
        else:
            mtp_loss = mx.array(0.0, dtype=mx.float32)
            total_loss = ce_loss

        return total_loss, (ce_loss, mtp_loss, expert_counts)

    def _prepare_micro_batches(
        self,
        batch_or_list: (
            tuple[mx.array, mx.array, mx.array]
            | Sequence[tuple[mx.array, mx.array, mx.array]]
        ),
    ) -> list[tuple[mx.array, mx.array, mx.array]]:
        if (
            isinstance(batch_or_list, tuple)
            and len(batch_or_list) == 3
            and isinstance(batch_or_list[0], mx.array)
        ):
            tokens, attn_mask, loss_mask = batch_or_list
            bsz = tokens.shape[0]
            if self.grad_accum_steps > 1 and bsz >= self.grad_accum_steps:
                chunk = bsz // self.grad_accum_steps
                micros: list[tuple[mx.array, mx.array, mx.array]] = []
                for idx in range(self.grad_accum_steps):
                    start = idx * chunk
                    end = bsz if idx == self.grad_accum_steps - 1 else start + chunk
                    micros.append(
                        (tokens[start:end], attn_mask[start:end], loss_mask[start:end])
                    )
                return micros
            return [(tokens, attn_mask, loss_mask)]

        micros = list(batch_or_list)  # type: ignore[arg-type]
        if not micros:
            raise ValueError("micro_batches must be non-empty")
        return micros

    def train_step(
        self,
        batch_or_list: (
            tuple[mx.array, mx.array, mx.array]
            | Sequence[tuple[mx.array, mx.array, mx.array]]
        ),
    ) -> dict[str, float]:
        """Run one optimizer step with gradient accumulation, MoE bias update, and EMA."""
        micro_batches = self._prepare_micro_batches(batch_or_list)
        n_micro = float(len(micro_batches))

        loss_and_grad = nn.value_and_grad(self.train_module, self._compute_loss)

        accum_grads = None
        total_loss_acc = mx.array(0.0, dtype=mx.float32)
        ce_loss_acc = mx.array(0.0, dtype=mx.float32)
        mtp_loss_acc = mx.array(0.0, dtype=mx.float32)
        accum_counts: dict[int, mx.array] = {}

        for tokens, attn_mask, loss_mask in micro_batches:
            (loss, (ce_loss, mtp_loss, expert_counts)), grads = loss_and_grad(
                self.train_module, tokens, attn_mask, loss_mask
            )
            scaled_grads = tree_map(lambda g: g / n_micro, grads)
            accum_grads = (
                scaled_grads
                if accum_grads is None
                else tree_map(lambda a, b: a + b, accum_grads, scaled_grads)
            )
            total_loss_acc = total_loss_acc + loss / n_micro
            ce_loss_acc = ce_loss_acc + ce_loss / n_micro
            mtp_loss_acc = mtp_loss_acc + mtp_loss / n_micro

            for layer_idx, counts in expert_counts.items():
                accum_counts[layer_idx] = (
                    counts
                    if layer_idx not in accum_counts
                    else (accum_counts[layer_idx] + counts)
                )

        assert accum_grads is not None
        eval_targets = [
            total_loss_acc,
            ce_loss_acc,
            mtp_loss_acc,
            *accum_counts.values(),
            *(g for _, g in tree_flatten(accum_grads)),
        ]
        mx.eval(*eval_targets)

        lr_info = self.optimizer.step(
            self.train_module, accum_grads, self.global_step
        )
        mx.eval(self.train_module.parameters())

        for layer_idx, balancer in self.moe_balancers.items():
            if layer_idx in accum_counts:
                balancer.update_bias(accum_counts[layer_idx])
                mx.eval(balancer.bias)

        if self.ema is not None:
            self.ema.update(self.model)

        self.global_step += 1
        return {
            "step": float(self.global_step),
            "loss": float(total_loss_acc.item()),
            "ce_loss": float(ce_loss_acc.item()),
            "mtp_loss": float(mtp_loss_acc.item()),
            "lr": float(lr_info["lr"]),
        }

    def train(
        self,
        sequences: list[list[int]],
        block_size: int,
        steps: int,
        *,
        pad_id: int = 0,
        batch_size: int | None = None,
    ) -> list[dict[str, float]]:
        """Pack ``sequences`` with block-diagonal masks and run ``steps`` optimizer steps."""
        if block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {block_size}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        tokens, attn_mask, loss_mask = pack_sequences_block_diagonal(
            sequences, block_size=block_size, pad_id=pad_id
        )
        total_rows = tokens.shape[0]
        if total_rows == 0:
            raise ValueError("sequences produced zero packed blocks")

        eff_batch = total_rows if batch_size is None else min(batch_size, total_rows)
        history: list[dict[str, float]] = []
        cursor = 0

        for _ in range(steps):
            micro_batches: list[tuple[mx.array, mx.array, mx.array]] = []
            for _ in range(self.grad_accum_steps):
                indices = [(cursor + i) % total_rows for i in range(eff_batch)]
                cursor = (cursor + eff_batch) % total_rows
                idx_arr = mx.array(indices, dtype=mx.int32)
                micro_batches.append(
                    (tokens[idx_arr], attn_mask[idx_arr], loss_mask[idx_arr])
                )
            metrics = self.train_step(micro_batches)
            history.append(metrics)

        return history

    def apply_ema(self) -> dict[str, mx.array]:
        """Apply tracked EMA shadow weights to ``self.model``."""
        if self.ema is None:
            return {}
        return self.ema.apply_to(self.model)

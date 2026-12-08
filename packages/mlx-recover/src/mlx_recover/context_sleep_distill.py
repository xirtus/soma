"""Pure-MLX SLEEP On-Policy Context-to-Weight Distillation & Frozen-Teacher Anchor.

Implements:

- ``AnchorDriftError`` & ``FrozenTeacherAnchor`` (``arXiv:2610.05076``):
  immutable frozen reference snapshot with deterministic SHA-256 weight
  fingerprinting and fail-closed drift detection to prevent closed-loop
  self-writing collapse.
- ``LowRankCraftExpansion``: modular low-rank logit expansion head
  (``delta_logits = scale * (h @ A @ B)``) so Tier-0 Spine weights remain frozen
  while newly consolidated context knowledge lives in a ``.craft`` slot.
- ``ContextToWeightSleepDistiller`` (``SLEEP arXiv:2606.03979``): distills a
  context-conditioned ``FrozenTeacherAnchor`` into a zero-context
  ``LowRankCraftExpansion`` student with anchor KL regularization and
  ``MuonAdamWHybrid`` optimization.
"""

from __future__ import annotations

import hashlib
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from .mlx_muon import MuonAdamWHybrid


class AnchorDriftError(RuntimeError):
    """Raised fail-closed when any parameter of a ``FrozenTeacherAnchor`` changes."""


def _array_to_bytes(arr: mx.array) -> bytes:
    """Convert an evaluated MLX array to deterministic contiguous raw bytes."""
    if arr.dtype == mx.bfloat16:
        view = np.asarray(arr.view(mx.uint16))
    else:
        view = np.asarray(arr)
    return np.ascontiguousarray(view).tobytes()


def _normalize_token_batch(tokens: mx.array, name: str = "tokens") -> mx.array:
    """Normalize a 1D ``(T,)`` or 2D ``(B, T)`` token array to ``(B, T)``."""
    if not isinstance(tokens, mx.array):
        tokens = mx.array(tokens)
    if tokens.ndim == 1:
        tokens = tokens[None, :]
    elif tokens.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {tokens.shape}")
    if tokens.shape[0] < 1 or tokens.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tokens.shape}")
    return tokens.astype(mx.int32)


def _infer_model_dims(model: nn.Module) -> tuple[int, int]:
    """Infer ``(hidden_size, vocab_size)`` from ``SomaScratchModel`` or compatible modules."""
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "hidden_size") and hasattr(config, "vocab_size"):
        return int(config.hidden_size), int(config.vocab_size)

    tok_emb = getattr(model, "tok_embeddings", None)
    if tok_emb is not None and hasattr(tok_emb, "weight"):
        vocab_size, hidden_size = tok_emb.weight.shape
        return int(hidden_size), int(vocab_size)

    raise TypeError(
        f"Cannot infer (hidden_size, vocab_size) from {type(model).__name__}"
    )


def _base_logits_and_hidden(
    model: nn.Module,
    tokens: mx.array,
    mask: mx.array | str | None = None,
) -> tuple[mx.array, mx.array]:
    """Run frozen spine forward pass returning ``(base_logits, h_out)``."""
    if not (
        hasattr(model, "tok_embeddings")
        and hasattr(model, "layers")
        and hasattr(model, "norm")
    ):
        raise TypeError(
            f"Expected SomaScratchModel-compatible module, got {type(model).__name__}"
        )

    h = model.tok_embeddings(tokens)
    for layer in model.layers:
        h = layer(h, mask=mask)
    h_out = model.norm(h)

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        base_logits = lm_head(h_out)
    else:
        base_logits = model.tok_embeddings.as_linear(h_out)
    return base_logits, h_out


def _kl_divergence(
    p_logits: mx.array,
    q_logits: mx.array,
    *,
    temperature: float = 1.0,
) -> mx.array:
    """Compute mean ``KL(softmax(p_logits) || softmax(q_logits))`` over tokens."""
    t = float(temperature)
    p_scaled = p_logits.astype(mx.float32) / t
    q_scaled = q_logits.astype(mx.float32) / t
    log_p = nn.log_softmax(p_scaled, axis=-1)
    log_q = nn.log_softmax(q_scaled, axis=-1)
    p = mx.exp(log_p)
    kl_per_tok = mx.sum(p * (log_p - log_q), axis=-1)
    if t != 1.0:
        kl_per_tok = kl_per_tok * (t * t)
    return mx.maximum(mx.mean(kl_per_tok), 0.0)


class FrozenTeacherAnchor:
    """Immutable frozen teacher snapshot with deterministic SHA-256 weight verification.

    Guards against closed-loop self-writing collapse (``arXiv:2610.05076``) by
    verifying every parameter's name, shape, dtype, and raw bytes before and
    after sleep consolidation, and emitting replay logits strictly under
    ``mx.stop_gradient``.
    """

    def __init__(self, model: nn.Module) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"FrozenTeacherAnchor expects an nn.Module, got {type(model).__name__}"
            )
        self.model = model
        self.model.eval()
        self.model.freeze(recurse=True)
        params = [p for _, p in tree_flatten(self.model.parameters())]
        if params:
            mx.eval(*params)
        self._expected_fingerprint = self.fingerprint()

    def fingerprint(self) -> str:
        """Compute deterministic SHA-256 digest over all teacher model parameters."""
        flat = sorted(tree_flatten(self.model.parameters()), key=lambda item: item[0])
        if flat:
            mx.eval(*(p for _, p in flat))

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

    def assert_immutable(self) -> None:
        """Raise ``AnchorDriftError`` fail-closed if any teacher parameter changed."""
        current = self.fingerprint()
        if current != self._expected_fingerprint:
            raise AnchorDriftError(
                "FrozenTeacherAnchor parameter mutation detected: "
                f"expected {self._expected_fingerprint}, got {current}"
            )

    def context_logits(
        self,
        context_tokens: mx.array | None,
        query_tokens: mx.array,
    ) -> mx.array:
        """Return ``stop_gradient`` logits on ``query_tokens`` conditioned on ``context_tokens``."""
        self.assert_immutable()
        qry = _normalize_token_batch(query_tokens, name="query_tokens")

        if context_tokens is not None:
            if not isinstance(context_tokens, mx.array):
                context_tokens = mx.array(context_tokens)
            if context_tokens.ndim == 1:
                context_tokens = context_tokens[None, :]
            elif context_tokens.ndim != 2:
                raise ValueError(
                    f"context_tokens must be 1D or 2D, got shape {context_tokens.shape}"
                )
            ctx = context_tokens.astype(mx.int32)
            ctx_len = int(ctx.shape[1])
            if ctx_len > 0:
                if ctx.shape[0] == 1 and qry.shape[0] > 1:
                    ctx = mx.broadcast_to(ctx, (qry.shape[0], ctx_len))
                elif ctx.shape[0] != qry.shape[0]:
                    raise ValueError(
                        f"Batch mismatch between context_tokens {ctx.shape} and query_tokens {qry.shape}"
                    )
                full_tokens = mx.concatenate([ctx, qry], axis=1)
            else:
                full_tokens = qry
        else:
            ctx_len = 0
            full_tokens = qry

        full_logits = self.model(full_tokens)
        query_logits = full_logits[:, ctx_len:, :]
        return mx.stop_gradient(query_logits)


class LowRankCraftExpansion(nn.Module):
    """Modular low-rank logit expansion head for reversible ``.craft`` slot consolidation.

    Computes ``delta_logits = scale * ((h @ A) @ B)`` with ``B`` zero-initialized
    so Tier-0 Spine predictions are preserved identically before consolidation.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int = 16,
        scale: float = 1.0,
        *,
        alpha: float | None = None,
        init_std: float | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or vocab_size < 1 or rank < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), vocab_size ({vocab_size}), and rank ({rank}) must be >= 1"
            )
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank) if alpha is not None else float(scale)

        std = float(init_std) if init_std is not None else (1.0 / math.sqrt(self.hidden_size))
        self.A = (mx.random.normal((self.hidden_size, self.rank)) * std).astype(dtype)
        self.B = mx.zeros((self.rank, self.vocab_size), dtype=dtype)

    def __call__(self, h: mx.array) -> mx.array:
        return self.scale * ((h.astype(self.A.dtype) @ self.A) @ self.B)

    def to_craft_weights(self) -> dict[str, mx.array]:
        """Export ``.craft`` slot tensors for atomic persistence."""
        mx.eval(self.A, self.B)
        return {"A": self.A, "B": self.B}

    def load_craft_weights(self, weights: dict[str, mx.array]) -> None:
        """Load ``.craft`` slot tensors with shape validation."""
        a = weights["A"]
        b = weights["B"]
        if a.shape != (self.hidden_size, self.rank) or b.shape != (self.rank, self.vocab_size):
            raise ValueError(
                f"Craft weight shape mismatch: got A={a.shape}, B={b.shape}, "
                f"expected A={(self.hidden_size, self.rank)}, B={(self.rank, self.vocab_size)}"
            )
        self.A = a.astype(self.A.dtype)
        self.B = b.astype(self.B.dtype)


class ContextToWeightSleepDistiller:
    """SLEEP (``arXiv:2606.03979``) on-policy context-to-weight sleep distiller.

    Consolidates context-conditioned ``FrozenTeacherAnchor`` behavior into a
    zero-context ``LowRankCraftExpansion`` student using KL distillation plus
    bounded anchor KL regularization against the frozen base spine.
    """

    def __init__(
        self,
        base_model: nn.Module,
        teacher: FrozenTeacherAnchor | None = None,
        *,
        craft: LowRankCraftExpansion | None = None,
        rank: int = 16,
        craft_scale: float = 1.0,
        anchor_beta: float = 0.5,
        kl_mode: str = "reverse",
        temperature: float = 1.0,
    ) -> None:
        if kl_mode not in ("reverse", "forward"):
            raise ValueError(f"kl_mode must be 'reverse' or 'forward', got {kl_mode!r}")
        if anchor_beta < 0.0:
            raise ValueError(f"anchor_beta must be >= 0.0, got {anchor_beta}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature}")

        self.base_model = base_model
        self.base_model.eval()
        self.base_model.freeze(recurse=True)

        if teacher is None:
            self.teacher = FrozenTeacherAnchor(self.base_model)
        else:
            if not isinstance(teacher, FrozenTeacherAnchor):
                raise TypeError(
                    f"teacher must be FrozenTeacherAnchor, got {type(teacher).__name__}"
                )
            self.teacher = teacher

        hidden_size, vocab_size = _infer_model_dims(self.base_model)
        if craft is None:
            self.craft = LowRankCraftExpansion(
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                rank=rank,
                scale=craft_scale,
            )
        else:
            if not isinstance(craft, LowRankCraftExpansion):
                raise TypeError(
                    f"craft must be LowRankCraftExpansion, got {type(craft).__name__}"
                )
            if craft.hidden_size != hidden_size or craft.vocab_size != vocab_size:
                raise ValueError(
                    f"craft dims ({craft.hidden_size}, {craft.vocab_size}) do not match "
                    f"base_model dims ({hidden_size}, {vocab_size})"
                )
            self.craft = craft

        self.anchor_beta = float(anchor_beta)
        self.kl_mode = kl_mode
        self.temperature = float(temperature)

    def _distill_kl(self, student_logits: mx.array, teacher_logits: mx.array) -> mx.array:
        if self.kl_mode == "reverse":
            return _kl_divergence(
                student_logits, teacher_logits, temperature=self.temperature
            )
        return _kl_divergence(
            teacher_logits, student_logits, temperature=self.temperature
        )

    def student_logits(
        self,
        tokens: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        """Compute zero-context student logits ``base_logits + craft(h_out)``."""
        tok = _normalize_token_batch(tokens, name="tokens")
        base_logits, h_out = _base_logits_and_hidden(self.base_model, tok, mask=mask)
        return mx.stop_gradient(base_logits) + self.craft(mx.stop_gradient(h_out))

    def consolidate_context(
        self,
        context_tokens: mx.array | None,
        query_tokens: mx.array,
        *,
        anchor_tokens: mx.array | None = None,
        steps: int = 10,
        lr: float = 5e-2,
    ) -> dict[str, float | int | str]:
        """Distill ``context_tokens + query_tokens`` teacher logits into zero-context ``craft``.

        Verifies ``teacher.assert_immutable()`` before and after optimization,
        freezes Tier-0 Spine weights, and optimizes only ``self.craft`` with
        ``MuonAdamWHybrid``.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0.0, got {lr}")

        self.teacher.assert_immutable()
        teacher_hash_before = self.teacher.fingerprint()

        qry = _normalize_token_batch(query_tokens, name="query_tokens")
        teacher_logits = mx.stop_gradient(
            self.teacher.context_logits(context_tokens, qry)
        )

        base_q_logits, h_q = _base_logits_and_hidden(self.base_model, qry)
        base_q_logits = mx.stop_gradient(base_q_logits)
        h_q = mx.stop_gradient(h_q)

        has_anchor = anchor_tokens is not None
        if has_anchor:
            anc = _normalize_token_batch(anchor_tokens, name="anchor_tokens")
            base_a_logits, h_a = _base_logits_and_hidden(self.base_model, anc)
            base_a_logits = mx.stop_gradient(base_a_logits)
            h_a = mx.stop_gradient(h_a)
            mx.eval(teacher_logits, base_q_logits, h_q, base_a_logits, h_a)
        else:
            base_a_logits = None
            h_a = None
            mx.eval(teacher_logits, base_q_logits, h_q)

        kl_before_arr = self._distill_kl(base_q_logits + self.craft(h_q), teacher_logits)
        mx.eval(kl_before_arr)
        kl_before = float(kl_before_arr)

        optimizer = MuonAdamWHybrid(lr=lr)

        def loss_fn(craft_module: LowRankCraftExpansion) -> mx.array:
            student_q = base_q_logits + craft_module(h_q)
            loss = self._distill_kl(student_q, teacher_logits)
            if has_anchor and self.anchor_beta > 0.0:
                student_a = base_a_logits + craft_module(h_a)
                anchor_loss = _kl_divergence(
                    student_a, base_a_logits, temperature=self.temperature
                )
                loss = loss + self.anchor_beta * anchor_loss
            return loss

        value_and_grad = nn.value_and_grad(self.craft, loss_fn)
        for step_idx in range(steps):
            loss_val, grads = value_and_grad(self.craft)
            optimizer.step(self.craft, grads, step_idx)
            mx.eval(loss_val, self.craft.parameters())

        kl_after_arr = self._distill_kl(base_q_logits + self.craft(h_q), teacher_logits)
        if has_anchor:
            anchor_kl_arr = _kl_divergence(
                base_a_logits + self.craft(h_a),
                base_a_logits,
                temperature=self.temperature,
            )
            mx.eval(kl_after_arr, anchor_kl_arr)
            anchor_kl = float(anchor_kl_arr)
        else:
            mx.eval(kl_after_arr)
            anchor_kl = 0.0
        kl_after = float(kl_after_arr)

        self.teacher.assert_immutable()
        teacher_hash_after = self.teacher.fingerprint()

        return {
            "kl_before": kl_before,
            "kl_after": kl_after,
            "anchor_kl": anchor_kl,
            "teacher_hash_before": teacher_hash_before,
            "teacher_hash_after": teacher_hash_after,
            "steps": steps,
        }


__all__ = [
    "AnchorDriftError",
    "ContextToWeightSleepDistiller",
    "FrozenTeacherAnchor",
    "LowRankCraftExpansion",
]

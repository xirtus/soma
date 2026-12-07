"""DeepSeek architectural primitives for Tier 0 Spine & Tier 2A Conditional Memory.

Implements pure-MLX building blocks:
- ``sinkhorn_knopp_birkhoff``: Birkhoff polytope doubly stochastic projection.
- ``ManifoldHyperConnection`` (mHC): multi-lane residual stream with bounded
  read/write weights and doubly stochastic lane mixing.
- ``EngramMemoryTable``: O(1) hashed N-gram conditional memory with gated
  residual fusion.
- ``AuxLossFreeMoEBalancer``: dynamic per-expert routing bias updates with zero
  auxiliary loss gradient.
- ``MultiTokenPredictionHead`` (MTP): sequential k-step future token prediction
  and speculative drafting.
"""

from __future__ import annotations

from typing import Callable

import mlx.core as mx
import mlx.nn as nn

_HASH_PRIMES: tuple[int, ...] = (
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1315423911,
    2166136261,
    16777619,
)


def sinkhorn_knopp_birkhoff(logits: mx.array, iters: int = 8) -> mx.array:
    """Project a ``(k, k)`` (or batched ``(..., k, k)``) matrix onto the Birkhoff polytope.

    Uses log-space Sinkhorn-Knopp normalization so the resulting matrix is
    strictly non-negative and doubly stochastic (all rows and columns sum to
    ``1.0``).
    """
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError(
            f"sinkhorn_knopp_birkhoff expects square (..., k, k) matrix, got {logits.shape}"
        )
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")

    orig_dtype = logits.dtype
    log_p = logits.astype(mx.float32)
    log_p = log_p - mx.max(log_p, axis=(-2, -1), keepdims=True)

    for _ in range(iters):
        log_p = log_p - mx.logsumexp(log_p, axis=-1, keepdims=True)
        log_p = log_p - mx.logsumexp(log_p, axis=-2, keepdims=True)

    out = mx.exp(log_p)
    if orig_dtype in (mx.float16, mx.bfloat16, mx.float32):
        return out.astype(orig_dtype)
    return out


class ManifoldHyperConnection(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connection (mHC).

    Widens the residual stream into ``num_lanes`` (default ``4``: Spine,
    JEPA tap, Craft/Engram, Titans) and combines:
    - ``H_pre``: bounded sigmoid lane read weights in ``(0, 1)``.
    - ``H_post``: bounded sigmoid lane write weights in ``(0, 2)``.
    - ``H_res``: doubly stochastic ``(num_lanes, num_lanes)`` mixing matrix on
      the Birkhoff polytope (spectral norm bounded by ``1.0``).
    """

    def __init__(
        self,
        dim: int,
        num_lanes: int = 4,
        sinkhorn_iters: int = 20,
        alpha_init: float = 0.01,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if num_lanes < 1:
            raise ValueError(f"num_lanes must be >= 1, got {num_lanes}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")

        self.dim = dim
        self.num_lanes = num_lanes
        self.sinkhorn_iters = sinkhorn_iters

        flat_dim = num_lanes * dim
        self.norm = nn.RMSNorm(flat_dim, eps=rms_norm_eps)
        self.phi_pre = nn.Linear(flat_dim, num_lanes, bias=False)
        self.phi_post = nn.Linear(flat_dim, num_lanes, bias=False)
        self.phi_res = nn.Linear(flat_dim, num_lanes * num_lanes, bias=False)

        self.alpha_pre = mx.array(alpha_init, dtype=mx.float32)
        self.alpha_post = mx.array(alpha_init, dtype=mx.float32)
        self.alpha_res = mx.array(alpha_init, dtype=mx.float32)

        self.b_pre = mx.zeros((num_lanes,), dtype=mx.float32)
        self.b_post = mx.zeros((num_lanes,), dtype=mx.float32)
        self.b_res = mx.eye(num_lanes, dtype=mx.float32) * 4.0

    def widen(self, x: mx.array) -> mx.array:
        """Expand a single residual tensor ``(..., dim)`` into ``(..., num_lanes, dim)``."""
        return mx.repeat(mx.expand_dims(x, axis=-2), self.num_lanes, axis=-2)

    def collapse(self, x_lanes: mx.array) -> mx.array:
        """Collapse a multi-lane stream ``(..., num_lanes, dim)`` to ``(..., dim)``."""
        return mx.mean(x_lanes, axis=-2)

    def compute_mappings(
        self, x_lanes: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Compute bounded ``(H_pre, H_post, H_res)`` from ``x_lanes``."""
        if x_lanes.ndim < 2 or x_lanes.shape[-2:] != (self.num_lanes, self.dim):
            raise ValueError(
                f"Expected shape (..., {self.num_lanes}, {self.dim}), got {x_lanes.shape}"
            )
        prefix = x_lanes.shape[:-2]
        x_flat = x_lanes.reshape(*prefix, self.num_lanes * self.dim)
        x_norm = self.norm(x_flat)

        h_pre_logits = self.alpha_pre * self.phi_pre(x_norm) + self.b_pre
        h_post_logits = self.alpha_post * self.phi_post(x_norm) + self.b_post
        h_res_logits = (
            self.alpha_res * self.phi_res(x_norm)
        ).reshape(*prefix, self.num_lanes, self.num_lanes) + self.b_res

        h_pre = mx.sigmoid(h_pre_logits).astype(x_lanes.dtype)
        h_post = (2.0 * mx.sigmoid(h_post_logits)).astype(x_lanes.dtype)
        h_res = sinkhorn_knopp_birkhoff(
            h_res_logits, iters=self.sinkhorn_iters
        ).astype(x_lanes.dtype)
        return h_pre, h_post, h_res

    def read(self, x_lanes: mx.array) -> mx.array:
        """Aggregate lanes into a single sublayer input ``(..., dim)``."""
        h_pre, _, _ = self.compute_mappings(x_lanes)
        return mx.sum(mx.expand_dims(h_pre, axis=-1) * x_lanes, axis=-2)

    def mix(self, x_lanes: mx.array) -> mx.array:
        """Apply pure Birkhoff residual mixing ``H_res @ x_lanes``."""
        _, _, h_res = self.compute_mappings(x_lanes)
        return mx.matmul(h_res, x_lanes)

    def write(self, x_lanes: mx.array, layer_out: mx.array) -> mx.array:
        """Mix residual lanes via ``H_res`` and write ``layer_out`` via ``H_post``."""
        _, h_post, h_res = self.compute_mappings(x_lanes)
        mixed = mx.matmul(h_res, x_lanes)
        update = mx.expand_dims(h_post, axis=-1) * mx.expand_dims(layer_out, axis=-2)
        return mixed + update

    def __call__(
        self,
        x_lanes: mx.array,
        layer_fn_or_out: Callable[[mx.array], mx.array] | mx.array | None = None,
    ) -> mx.array:
        """Apply mHC transition on ``x_lanes``.

        - If ``layer_fn_or_out`` is callable: reads lane input, applies the
          callable, and writes its output back into the mixed lanes.
        - If ``layer_fn_or_out`` is an ``mx.array``: mixes lanes and writes that
          output into the lanes.
        - If ``None``: performs pure Birkhoff lane mixing ``H_res @ x_lanes``.
        """
        if layer_fn_or_out is None:
            return self.mix(x_lanes)
        if callable(layer_fn_or_out):
            h_pre, h_post, h_res = self.compute_mappings(x_lanes)
            h_in = mx.sum(mx.expand_dims(h_pre, axis=-1) * x_lanes, axis=-2)
            layer_out = layer_fn_or_out(h_in)
            mixed = mx.matmul(h_res, x_lanes)
            update = mx.expand_dims(h_post, axis=-1) * mx.expand_dims(
                layer_out, axis=-2
            )
            return mixed + update
        return self.write(x_lanes, layer_fn_or_out)


class EngramMemoryTable(nn.Module):
    """DeepSeek Engram O(1) hashed N-gram conditional memory with gated fusion."""

    def __init__(
        self,
        num_buckets: int,
        dim: int,
        ngram_sizes: tuple[int, ...] = (2, 3),
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if not ngram_sizes or any(n < 1 for n in ngram_sizes):
            raise ValueError(f"ngram_sizes must be non-empty positive ints, got {ngram_sizes}")

        self.num_buckets = num_buckets
        self.dim = dim
        self.ngram_sizes = tuple(ngram_sizes)

        self.tables = [nn.Embedding(num_buckets, dim) for _ in self.ngram_sizes]
        self.mem_norm = nn.RMSNorm(dim, eps=rms_norm_eps)
        self.query_norm = nn.RMSNorm(dim, eps=rms_norm_eps)
        self.key_proj = nn.Linear(dim, dim, bias=False)
        self.val_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim * 2, 1, bias=True)

    def hash_ngram(self, tokens: mx.array, n: int) -> mx.array:
        """Deterministically hash causal N-grams into ``[0, num_buckets)`` in O(1)."""
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        squeeze = tokens.ndim == 1
        toks = mx.expand_dims(tokens, axis=0) if squeeze else tokens
        if toks.ndim != 2:
            raise ValueError(f"tokens must be 1D or 2D, got shape {tokens.shape}")

        seq_len = toks.shape[1]
        padded = (
            mx.pad(toks, [(0, 0), (n - 1, 0)], constant_values=0)
            if n > 1
            else toks
        )
        one = mx.array(1, dtype=mx.uint32)
        buckets_u32 = mx.array(self.num_buckets, dtype=mx.uint32)
        acc = mx.zeros(toks.shape, dtype=mx.uint32)

        for offset in range(n):
            window_tok = padded[:, offset : offset + seq_len].astype(mx.uint32) + one
            prime = mx.array(
                _HASH_PRIMES[offset % len(_HASH_PRIMES)] + offset * 2,
                dtype=mx.uint32,
            )
            acc = acc ^ (window_tok * prime)

        bucket_ids = (acc % buckets_u32).astype(mx.int32)
        return bucket_ids[0] if squeeze else bucket_ids

    def lookup(self, tokens: mx.array) -> mx.array:
        """Retrieve normalized N-gram conditional memory embeddings for ``tokens``."""
        accum: mx.array | None = None
        for table, n in zip(self.tables, self.ngram_sizes):
            bucket_ids = self.hash_ngram(tokens, n)
            emb = table(bucket_ids)
            accum = emb if accum is None else (accum + emb)
        assert accum is not None
        mem = accum / float(len(self.ngram_sizes))
        return self.mem_norm(mem)

    def gate(self, h: mx.array, mem: mx.array) -> mx.array:
        """Compute bounded context-aware sigmoid gate in ``(0, 1)``."""
        q = self.query_norm(h)
        k = self.key_proj(mem)
        return mx.sigmoid(self.gate_proj(mx.concatenate([q, k], axis=-1)))

    def __call__(self, h: mx.array, tokens: mx.array) -> mx.array:
        """Fuse hashed N-gram memory into ``h`` via ``h + sigmoid(gate) * lookup``."""
        mem = self.lookup(tokens)
        g = self.gate(h, mem)
        return h + g * self.val_proj(mem)


class AuxLossFreeMoEBalancer:
    """DeepSeek-V3 auxiliary-loss-free MoE load balancer.

    Tracks per-expert token utilization counts and updates dynamic per-expert
    routing bias ``b_e += gamma * sign(target_load - actual_load)`` with zero
    auxiliary loss gradient interfering with the main objective.
    """

    def __init__(self, num_experts: int, gamma: float = 0.01) -> None:
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0.0, got {gamma}")
        self.num_experts = num_experts
        self.gamma = float(gamma)
        self.bias = mx.zeros((num_experts,), dtype=mx.float32)
        self.counts = mx.zeros((num_experts,), dtype=mx.float32)

    def route(
        self,
        router_logits: mx.array,
        top_k: int,
        norm_topk_prob: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Select top-k experts with stopped-gradient bias; weight via unbiased probs."""
        if not (1 <= top_k <= self.num_experts):
            raise ValueError(
                f"top_k ({top_k}) must be in [1, {self.num_experts}]"
            )
        logits_f32 = router_logits.astype(mx.float32)
        probs = mx.softmax(logits_f32, axis=-1)

        biased_logits = logits_f32 + mx.stop_gradient(self.bias)
        top_idx = mx.stop_gradient(
            mx.argpartition(-biased_logits, kth=top_k - 1, axis=-1)[..., :top_k]
        )
        top_weights = mx.take_along_axis(probs, top_idx, axis=-1)
        if norm_topk_prob:
            top_weights = top_weights / (
                mx.sum(top_weights, axis=-1, keepdims=True) + 1e-9
            )
        return top_idx, top_weights.astype(router_logits.dtype)

    def compute_expert_counts(self, top_idx: mx.array) -> mx.array:
        """Return float32 per-expert assignment counts from ``top_idx``."""
        flat_idx = top_idx.reshape(-1)
        expert_ids = mx.expand_dims(
            mx.arange(self.num_experts, dtype=flat_idx.dtype), axis=1
        )
        return mx.sum(
            (mx.expand_dims(flat_idx, axis=0) == expert_ids).astype(mx.float32),
            axis=1,
        )

    def record_usage(self, top_idx: mx.array) -> mx.array:
        """Accumulate per-expert token counts from ``top_idx`` and return step counts."""
        step_counts = self.compute_expert_counts(top_idx)
        self.counts = mx.stop_gradient(self.counts + step_counts)
        return step_counts

    def update_bias(self, expert_counts: mx.array | None = None) -> mx.array:
        """Update dynamic routing bias ``b_e += gamma * sign(target - actual)``."""
        load = (
            self.counts
            if expert_counts is None
            else expert_counts.astype(mx.float32)
        )
        target_load = mx.mean(load)
        delta = self.gamma * mx.sign(target_load - load)
        self.bias = mx.stop_gradient(self.bias + delta)
        if expert_counts is None:
            self.counts = mx.zeros((self.num_experts,), dtype=mx.float32)
        return self.bias


class _MtpFeedForwardBlock(nn.Module):
    """Lightweight pre-norm SwiGLU residual block for each MTP prediction depth."""

    def __init__(
        self, dim: int, intermediate_size: int, rms_norm_eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


class _SharedModuleRef:
    """Non-Module reference wrapper so shared weights are not duplicated in tree_flatten."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module


class MultiTokenPredictionHead(nn.Module):
    """DeepSeek Multi-Token Prediction (MTP) head.

    Sequentially predicts ``k`` future tokens (``t+1 .. t+k``) from trunk hidden
    states and shifted token embeddings. Exposes both ``mtp_loss`` for training
    and ``speculative_draft`` for fast Zebra/MLX inference.
    """

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        num_steps: int = 2,
        *,
        k: int | None = None,
        intermediate_size: int | None = None,
        rms_norm_eps: float = 1e-6,
        shared_tok_embeddings: nn.Embedding | None = None,
        shared_lm_head: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        steps = num_steps if k is None else k
        if dim < 1 or vocab_size < 1 or steps < 1:
            raise ValueError(
                f"dim ({dim}), vocab_size ({vocab_size}), num_steps ({steps}) must be >= 1"
            )

        self.dim = dim
        self.vocab_size = vocab_size
        self.num_steps = steps

        self._shared_embed = (
            _SharedModuleRef(shared_tok_embeddings)
            if shared_tok_embeddings is not None
            else None
        )
        self._shared_head = (
            _SharedModuleRef(shared_lm_head)
            if shared_lm_head is not None
            else None
        )
        self.tok_embeddings = (
            None
            if shared_tok_embeddings is not None
            else nn.Embedding(vocab_size, dim)
        )
        self.lm_head = (
            None
            if shared_lm_head is not None
            else nn.Linear(dim, vocab_size, bias=False)
        )

        ff_dim = intermediate_size if intermediate_size is not None else dim * 2
        self.h_norms = [nn.RMSNorm(dim, eps=rms_norm_eps) for _ in range(steps)]
        self.e_norms = [nn.RMSNorm(dim, eps=rms_norm_eps) for _ in range(steps)]
        self.projs = [nn.Linear(2 * dim, dim, bias=False) for _ in range(steps)]
        self.blocks = [
            _MtpFeedForwardBlock(dim, ff_dim, rms_norm_eps=rms_norm_eps)
            for _ in range(steps)
        ]
        self.out_norms = [nn.RMSNorm(dim, eps=rms_norm_eps) for _ in range(steps)]

    def _embed(self, tokens: mx.array) -> mx.array:
        if self._shared_embed is not None:
            return self._shared_embed.module(tokens)
        assert self.tok_embeddings is not None
        return self.tok_embeddings(tokens)

    def _project_logits(self, h: mx.array) -> mx.array:
        if self._shared_head is not None:
            return self._shared_head.module(h)
        if self.lm_head is not None:
            return self.lm_head(h)
        if self._shared_embed is not None:
            return self._shared_embed.module.as_linear(h)
        assert self.tok_embeddings is not None
        return self.tok_embeddings.as_linear(h)

    def step_forward(
        self,
        step_idx: int,
        h: mx.array,
        token_ids: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        """Run one sequential MTP depth step from hidden state + token embedding."""
        h_normed = self.h_norms[step_idx](h)
        if token_ids is None:
            e_normed = mx.zeros_like(h_normed)
        else:
            e_normed = self.e_norms[step_idx](self._embed(token_ids))
        fused = mx.concatenate([h_normed, e_normed], axis=-1)
        h_next = self.blocks[step_idx](self.projs[step_idx](fused))
        logits = self._project_logits(self.out_norms[step_idx](h_next))
        return h_next, logits

    def mtp_loss(
        self,
        hidden: mx.array,
        targets: mx.array,
        *,
        input_tokens: mx.array | None = None,
        loss_mask: mx.array | None = None,
    ) -> mx.array:
        """Compute sequential MTP cross-entropy loss across ``k`` future offsets.

        Args:
            hidden: Trunk hidden states of shape ``(batch, seq_len, dim)``.
            targets: Next-token targets of shape ``(batch, seq_len)`` where
                ``targets[:, t]`` corresponds to token ``t + 1``.
            input_tokens: Optional input tokens ``(batch, seq_len)`` at step ``0``.
            loss_mask: Optional mask ``(batch, seq_len)`` indicating valid
                within-document next-token transitions.
        """
        if hidden.ndim != 3 or targets.ndim != 2:
            raise ValueError(
                f"Expected hidden (B, T, D) and targets (B, T), got {hidden.shape} and {targets.shape}"
            )
        seq_len = targets.shape[1]
        if hidden.shape[1] != seq_len:
            raise ValueError(
                f"hidden seq_len ({hidden.shape[1]}) must match targets seq_len ({seq_len})"
            )

        cur_h = hidden
        step_mask = None if loss_mask is None else loss_mask.astype(mx.float32)
        total_loss = mx.array(0.0, dtype=mx.float32)
        active_steps = 0

        for step_idx in range(self.num_steps):
            if seq_len - step_idx < 1:
                break
            if step_idx == 0:
                cur_h, logits = self.step_forward(0, cur_h, input_tokens)
                step_targets = targets
            else:
                prev_h = cur_h[:, :-1, :]
                shifted_tok = targets[:, step_idx - 1 : -1]
                cur_h, logits = self.step_forward(step_idx, prev_h, shifted_tok)
                step_targets = targets[:, step_idx:]
                if step_mask is not None and loss_mask is not None:
                    step_mask = step_mask[:, :-1] * loss_mask[:, step_idx:].astype(
                        mx.float32
                    )

            ce = nn.losses.cross_entropy(logits, step_targets, reduction="none").astype(
                mx.float32
            )
            if step_mask is not None:
                denom = mx.maximum(mx.sum(step_mask), 1.0)
                step_loss = mx.sum(ce * step_mask) / denom
            else:
                step_loss = mx.mean(ce)

            total_loss = total_loss + step_loss
            active_steps += 1

        if active_steps == 0:
            return total_loss
        return total_loss / float(active_steps)

    def speculative_draft(
        self, hidden: mx.array, last_token: mx.array | int
    ) -> mx.array:
        """Greedily draft ``k`` speculative tokens ``(batch, k)`` from ``hidden``."""
        h_t = hidden[:, -1, :] if hidden.ndim == 3 else hidden
        if h_t.ndim != 2:
            raise ValueError(
                f"hidden must be (B, D) or (B, T, D), got {hidden.shape}"
            )
        batch = h_t.shape[0]

        if isinstance(last_token, int):
            tok = mx.full((batch,), last_token, dtype=mx.int32)
        elif last_token.ndim == 0:
            tok = mx.broadcast_to(last_token.astype(mx.int32), (batch,))
        elif last_token.ndim == 2:
            tok = last_token[:, -1].astype(mx.int32)
        else:
            tok = last_token.astype(mx.int32)

        drafted: list[mx.array] = []
        for step_idx in range(self.num_steps):
            h_t, logits = self.step_forward(step_idx, h_t, tok)
            tok = mx.argmax(logits, axis=-1).astype(mx.int32)
            drafted.append(tok)

        return mx.stack(drafted, axis=1)

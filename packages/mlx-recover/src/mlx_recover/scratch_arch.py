"""Native ``.soma`` MLX Transformer and Fine-Grained MoE scratch architecture.

Includes QK-Norm (for Muon training stability), RoPE, GQA, SwiGLU, optional
fine-grained top-k MoE with shared experts, and a native mid-layer residual
tap (``forward_with_h_mid``) for Tier 1 ``WorldModelCritic`` / ``RSI-JEPA``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass
class SomaScratchConfig:
    """Configuration for a from-scratch ``.soma`` Transformer or MoE model."""

    name: str = "soma-tiny-test"
    vocab_size: int = 256
    hidden_size: int = 64
    num_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    intermediate_size: int = 176
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    qk_norm: bool = True
    tie_word_embeddings: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 96
    num_shared_experts: int = 0
    norm_topk_prob: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.num_experts > 0 and not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}]"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @classmethod
    def from_preset(cls, name: str, **overrides) -> SomaScratchConfig:
        if name not in PRESETS:
            raise KeyError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
        return replace(PRESETS[name], **overrides)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, SomaScratchConfig] = {
    "soma-tiny-test": SomaScratchConfig(
        name="soma-tiny-test",
        vocab_size=256,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=176,
        max_position_embeddings=512,
        qk_norm=True,
        tie_word_embeddings=False,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=96,
        num_shared_experts=1,
    ),
    "soma-nano-64M": SomaScratchConfig(
        name="soma-nano-64M",
        vocab_size=6400,
        hidden_size=512,
        num_layers=8,
        num_attention_heads=8,
        num_key_value_heads=2,
        intermediate_size=4224,
        max_position_embeddings=2048,
        qk_norm=True,
        tie_word_embeddings=False,
        num_experts=0,
    ),
    "soma-moe-200M-A48M": SomaScratchConfig(
        name="soma-moe-200M-A48M",
        vocab_size=32768,
        hidden_size=768,
        num_layers=10,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=2048,
        max_position_embeddings=4096,
        qk_norm=True,
        tie_word_embeddings=True,
        num_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=408,
        num_shared_experts=1,
    ),
    "soma-1.7B": SomaScratchConfig(
        name="soma-1.7B",
        vocab_size=151936,
        hidden_size=2048,
        num_layers=24,
        num_attention_heads=16,
        num_key_value_heads=8,
        intermediate_size=7424,
        max_position_embeddings=8192,
        rope_theta=1000000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        num_experts=0,
    ),
}


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class FineGrainedMoE(nn.Module):
    """Fine-grained top-k Mixture-of-Experts with optional shared experts."""

    def __init__(self, config: SomaScratchConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        d = config.hidden_size
        d_moe = config.moe_intermediate_size
        self.router = nn.Linear(d, self.num_experts, bias=False)
        self.experts = [SwiGLU(d, d_moe) for _ in range(self.num_experts)]
        self.shared_experts = [
            SwiGLU(d, d_moe) for _ in range(config.num_shared_experts)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        batch, seq_len, hidden = x.shape
        x_flat = x.reshape(-1, hidden)

        router_logits = self.router(x_flat)
        probs = mx.softmax(router_logits.astype(mx.float32), axis=-1)

        top_idx = mx.stop_gradient(
            mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        )
        top_weights = mx.take_along_axis(probs, top_idx, axis=-1)
        if self.norm_topk_prob:
            top_weights = top_weights / (mx.sum(top_weights, axis=-1, keepdims=True) + 1e-9)
        top_weights = top_weights.astype(x.dtype)

        routed_out = self.dispatch(x_flat, top_idx, top_weights)

        for shared in self.shared_experts:
            routed_out = routed_out + shared(x_flat)

        return routed_out.reshape(batch, seq_len, hidden)

    def dispatch(
        self, x_flat: mx.array, top_idx: mx.array, top_weights: mx.array
    ) -> mx.array:
        """Run only the experts/tokens selected by ``top_idx``.

        ``x_flat`` has shape ``(N, D)``, ``top_idx``/``top_weights`` shape
        ``(N, K)``. Tokens are grouped by expert, each expert is evaluated only
        on its routed token subset, and weighted contributions are scattered
        back in a differentiable permutation. FLOPs and temporary activations
        scale with ``N * K`` selected assignments rather than ``N * E``.
        """
        n_tokens, hidden = x_flat.shape
        if n_tokens == 0:
            return mx.zeros_like(x_flat)
        k = top_idx.shape[-1]
        flat_idx = top_idx.reshape(-1)
        flat_weights = top_weights.reshape(-1)
        token_ids = mx.repeat(
            mx.arange(n_tokens, dtype=mx.int32), k, axis=0
        )
        order = mx.argsort(flat_idx, axis=0)
        sorted_tokens = mx.take(token_ids, order, axis=0)
        sorted_weights = mx.take(flat_weights, order, axis=0)
        x_sorted = mx.take(x_flat, sorted_tokens, axis=0)

        expert_ids = mx.arange(self.num_experts, dtype=flat_idx.dtype)
        counts = mx.sum(
            flat_idx[:, None] == expert_ids[None, :], axis=0
        )
        boundaries = mx.cumsum(counts, axis=0)
        x_parts = mx.split(x_sorted, boundaries[:-1], axis=0)
        w_parts = mx.split(sorted_weights[:, None], boundaries[:-1], axis=0)

        routed_parts: list[mx.array] = []
        for e_idx, expert in enumerate(self.experts):
            if x_parts[e_idx].shape[0] == 0:
                continue
            routed_parts.append(expert(x_parts[e_idx]) * w_parts[e_idx])
        if not routed_parts:
            return mx.zeros_like(x_flat)
        sorted_out = mx.concatenate(routed_parts, axis=0)
        inverse_order = mx.argsort(order, axis=0)
        unsorted_out = mx.take(sorted_out, inverse_order, axis=0)
        return mx.sum(unsorted_out.reshape(n_tokens, k, hidden), axis=1)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention with optional QK-Norm and RoPE."""

    def __init__(self, config: SomaScratchConfig) -> None:
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)

        self.q_norm = (
            nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm = (
            nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=config.rope_theta)

    def __call__(
        self, x: mx.array, mask: object = None
    ) -> mx.array:
        """Run GQA; accepts dense/symbolic masks or compact packed masks."""
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = self.rope(q)
        k = self.rope(k)

        if mask is not None and hasattr(mask, "apply_attention"):
            out = mask.apply_attention(q, k, v, scale=self.scale)
        else:
            attn_mask = "causal" if (mask is None and seq_len > 1) else mask
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=attn_mask
            )
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SomaTransformerBlock(nn.Module):
    """Pre-norm Transformer block with GQA + SwiGLU or Fine-Grained MoE."""

    def __init__(self, config: SomaScratchConfig) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            FineGrainedMoE(config)
            if config.is_moe
            else SwiGLU(config.hidden_size, config.intermediate_size)
        )

    def __call__(
        self, x: mx.array, mask: object = None
    ) -> mx.array:
        h = x + self.attn(self.attn_norm(x), mask=mask)
        return h + self.mlp(self.ffn_norm(h))


class SomaScratchModel(nn.Module):
    """From-scratch ``.soma`` Transformer / MoE model with native ``h_mid`` tap."""

    def __init__(self, config: SomaScratchConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [SomaTransformerBlock(config) for _ in range(config.num_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )

    def forward_with_h_mid(
        self, tokens: mx.array, mask: object = None
    ) -> tuple[mx.array, mx.array]:
        """Run forward pass and return ``(logits, h_mid)`` at layer ``L // 2``."""
        h = self.tok_embeddings(tokens)
        mid_tap_idx = max(1, len(self.layers) // 2) - 1
        h_mid = h

        for idx, layer in enumerate(self.layers):
            h = layer(h, mask=mask)
            if idx == mid_tap_idx:
                h_mid = h

        h_out = self.norm(h)
        if self.lm_head is not None:
            logits = self.lm_head(h_out)
        else:
            logits = self.tok_embeddings.as_linear(h_out)
        return logits, h_mid

    def __call__(
        self, tokens: mx.array, mask: object = None
    ) -> mx.array:
        logits, _ = self.forward_with_h_mid(tokens, mask=mask)
        return logits


def param_count(model: nn.Module) -> int:
    """Return total scalar parameter count for an MLX module."""
    return sum(p.size for _, p in tree_flatten(model.parameters()))


def estimate_config_params(config: SomaScratchConfig) -> tuple[int, int]:
    """Analytically estimate ``(total_params, active_params)`` from ``config``."""
    d = config.hidden_size
    head_dim = config.head_dim
    kv_dim = config.num_key_value_heads * head_dim

    embed_params = config.vocab_size * d
    head_params = 0 if config.tie_word_embeddings else embed_params

    attn_per_layer = 2 * (d * d) + 2 * (d * kv_dim)
    norm_per_layer = 2 * d + (2 * head_dim if config.qk_norm else 0)

    if config.is_moe:
        d_moe = config.moe_intermediate_size
        expert_params = 3 * d * d_moe
        router_params = d * config.num_experts
        ffn_total = router_params + (config.num_experts + config.num_shared_experts) * expert_params
        ffn_active = router_params + (config.num_experts_per_tok + config.num_shared_experts) * expert_params
    else:
        ffn_total = 3 * d * config.intermediate_size
        ffn_active = ffn_total

    total = embed_params + head_params + d + config.num_layers * (attn_per_layer + norm_per_layer + ffn_total)
    active = embed_params + head_params + d + config.num_layers * (attn_per_layer + norm_per_layer + ffn_active)
    return total, active


def estimate_memory_mb(
    config: SomaScratchConfig, bytes_per_param: float = 2.0
) -> float:
    """Estimate model weight footprint in MiB from ``config``."""
    total_params, _ = estimate_config_params(config)
    return (total_params * bytes_per_param) / (1024.0 * 1024.0)

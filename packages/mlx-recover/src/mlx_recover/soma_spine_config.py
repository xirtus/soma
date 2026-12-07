"""Soma-LT2-EGM Post-Transformer Looped Spine configuration and pure-MLX model.

Implements:
- ``SomaLt2EgmConfig`` and ``LT2_PRESETS`` (``soma-lt2-tiny``, ``soma-spine-9B-eff48B``).
- ``GatedDeltaNet2Block``: O(N) linear-time recurrent fast-weight state matrix
  with decoupled channel-wise erase/write gates and zero cross-loop KV cache.
- ``RelativityEgmBlock``: bidirectional gauge-invariant energy relaxation block
  over pairwise relative differences modulated by ``rel_coords``, with a
  zero-initialized output bridge for zero-shock teacher grafting.
- ``SomaLt2EgmModel``: Prelude -> Weight-Tied 4-Layer Looped Core (``L1``
  GatedDeltaNet2, ``L2`` RelativityEgmBlock, ``L3`` GatedDeltaNet2 + SwiGLU,
  ``L4`` Sparse/Local Attention) -> Coda.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .scratch_arch import SwiGLU


@dataclass
class SomaLt2EgmConfig:
    """Configuration for a Soma-LT2-EGM looped spine architecture."""

    name: str = "soma-lt2-tiny"
    d_model: int = 64
    vocab_size: int = 512
    prelude_layers: int = 1
    core_layers: int = 4
    coda_layers: int = 1
    egm_steps: int = 4
    max_loops: int = 8
    n_heads: int = 4
    d_ff: int | None = None
    window_size: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.core_layers != 4:
            raise ValueError(
                f"SomaLt2EgmModel requires core_layers=4 (L1..L4), got {self.core_layers}"
            )
        if self.prelude_layers < 0 or self.coda_layers < 0:
            raise ValueError("prelude_layers and coda_layers must be >= 0")
        if self.egm_steps < 1:
            raise ValueError(f"egm_steps must be >= 1, got {self.egm_steps}")
        if self.max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {self.max_loops}")
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def effective_depth(self, num_loops: int) -> int:
        return self.prelude_layers + self.core_layers * num_loops + self.coda_layers

    @classmethod
    def from_preset(cls, name: str, **overrides) -> SomaLt2EgmConfig:
        if name not in LT2_PRESETS:
            raise KeyError(
                f"Unknown preset {name!r}; available: {sorted(LT2_PRESETS)}"
            )
        return replace(LT2_PRESETS[name], **overrides)

    def to_dict(self) -> dict:
        return asdict(self)


LT2_PRESETS: dict[str, SomaLt2EgmConfig] = {
    "soma-lt2-tiny": SomaLt2EgmConfig(
        name="soma-lt2-tiny",
        d_model=64,
        vocab_size=512,
        prelude_layers=1,
        core_layers=4,
        coda_layers=1,
        egm_steps=4,
        max_loops=8,
        n_heads=4,
        d_ff=176,
        window_size=64,
    ),
    "soma-spine-9B-eff48B": SomaLt2EgmConfig(
        name="soma-spine-9B-eff48B",
        d_model=3072,
        vocab_size=4096,
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        egm_steps=8,
        max_loops=8,
        n_heads=24,
        d_ff=12288,
        window_size=512,
    ),
}


class GatedDeltaNet2Block(nn.Module):
    """Linear-time O(N) recurrent fast-weight block with decoupled erase/write gates.

    Updates the per-head fast-weight state ``S_t`` in ``(B, H, d_h, d_h)`` via:
    ``S_t = S_{t-1} * (1 - b_t) + w_t * (v_t ⊗ k_t)``
    where ``b_t = sigmoid(...)`` and ``w_t = sigmoid(...)`` are decoupled
    channel-wise erase and write gates, requiring zero extra KV cache across
    loop iterations.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.b_proj = nn.Linear(d_model, d_model, bias=True)
        self.w_proj = nn.Linear(d_model, d_model, bias=True)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        batch, seq_len, _ = x.shape
        h_in = self.norm(x)

        q = self.q_proj(h_in).reshape(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(h_in).reshape(batch, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(h_in).reshape(batch, seq_len, self.n_heads, self.head_dim)

        # L2-normalize q and k per head so outer products remain bounded.
        q = q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k / mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)

        b_gate = mx.sigmoid(self.b_proj(h_in)).reshape(
            batch, seq_len, self.n_heads, self.head_dim
        )
        w_gate = mx.sigmoid(self.w_proj(h_in)).reshape(
            batch, seq_len, self.n_heads, self.head_dim
        )
        out_gate = nn.silu(self.g_proj(h_in))

        state = mx.zeros(
            (batch, self.n_heads, self.head_dim, self.head_dim), dtype=mx.float32
        )
        outputs: list[mx.array] = []
        for t in range(seq_len):
            b_t = b_gate[:, t, :, :, None].astype(mx.float32)
            w_t = w_gate[:, t, :, :, None].astype(mx.float32)
            k_t = k[:, t, :, :].astype(mx.float32)
            v_t = v[:, t, :, :].astype(mx.float32)
            q_t = q[:, t, :, :].astype(mx.float32)

            outer = v_t[:, :, :, None] * k_t[:, :, None, :]
            state = state * (1.0 - b_t) + w_t * outer
            o_t = mx.sum(state * q_t[:, :, None, :], axis=-1)
            outputs.append(o_t)

        o = mx.stack(outputs, axis=1).reshape(batch, seq_len, self.d_model).astype(x.dtype)
        o = self.o_norm(o) * out_gate
        return x + self.o_proj(o)


class RelativityEgmBlock(nn.Module):
    """Bidirectional gauge-invariant energy relaxation block.

    Minimizes a pairwise gauge-invariant scalar energy ``E(u)`` over relative
    differences ``(u_i - u_j)`` weighted by symmetric couplings induced by
    relative coordinate differences ``|coord_i - coord_j|`` across
    ``egm_steps`` relaxation steps. A zero-initialized output bridge
    (``bridge_scale = mx.zeros((1,))``) guarantees exact identity at step 0.
    """

    def __init__(
        self,
        d_model: int,
        egm_steps: int = 4,
        metric_rank: int | None = None,
    ) -> None:
        super().__init__()
        if egm_steps < 1:
            raise ValueError(f"egm_steps must be >= 1, got {egm_steps}")
        self.d_model = d_model
        self.egm_steps = egm_steps
        rank = metric_rank if metric_rank is not None else min(d_model, 32)

        self.coord_scale = mx.ones((4,), dtype=mx.float32) * 0.25
        self.coord_proj1 = nn.Linear(4, 16, bias=True)
        self.coord_proj2 = nn.Linear(16, 1, bias=True)

        self.metric_diag = mx.zeros((d_model,), dtype=mx.float32)
        self.metric_factor = mx.random.normal((d_model, rank)) * (1.0 / math.sqrt(d_model))
        self.step_logit = mx.array(0.5, dtype=mx.float32)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.bridge_scale = mx.zeros((1,), dtype=mx.float32)

    def _default_coords(self, batch: int, seq_len: int) -> mx.array:
        pos = mx.arange(seq_len, dtype=mx.float32)
        zeros = mx.zeros_like(pos)
        base = mx.stack([zeros, pos * 4.0, zeros, pos], axis=-1)
        return mx.broadcast_to(base[None, :, :], (batch, seq_len, 4))

    def _coupling_matrix(
        self, batch: int, seq_len: int, rel_coords: mx.array | None
    ) -> mx.array:
        coords = (
            self._default_coords(batch, seq_len)
            if rel_coords is None
            else rel_coords.astype(mx.float32)
        )
        dc = mx.abs(coords[:, :, None, :] - coords[:, None, :, :])
        feat = mx.log1p(dc) * self.coord_scale
        raw = self.coord_proj2(nn.silu(self.coord_proj1(feat))).squeeze(-1)
        sym = 0.5 * (raw + raw.transpose(0, 2, 1))
        return nn.softplus(sym) + 1e-4

    def _apply_laplacian(self, u: mx.array, weights: mx.array) -> mx.array:
        deg = mx.sum(weights, axis=-1, keepdims=True)
        return deg * u - mx.matmul(weights, u)

    def _apply_metric(self, u: mx.array) -> mx.array:
        diag_m = nn.softplus(self.metric_diag) + 1e-3
        low_rank = mx.matmul(mx.matmul(u, self.metric_factor), self.metric_factor.T) / float(
            self.d_model
        )
        return u * diag_m + low_rank

    def _energy_from_weights(self, u: mx.array, weights: mx.array) -> mx.array:
        seq_len = max(u.shape[1], 1)
        # Center per-sequence gauge so constant shifts u -> u + c cancel cleanly.
        u_c = u - mx.mean(u, axis=1, keepdims=True)
        lu = self._apply_laplacian(u_c, weights)
        mlu = self._apply_metric(lu)
        per_batch = 0.5 * mx.sum(u_c * mlu, axis=(-2, -1)) / float(seq_len)
        return mx.mean(per_batch)

    def compute_energy(
        self, x: mx.array, rel_coords: mx.array | None = None
    ) -> mx.array:
        """Compute scalar gauge-invariant relational energy ``E(x)``."""
        batch, seq_len, _ = x.shape
        weights = self._coupling_matrix(batch, seq_len, rel_coords)
        return self._energy_from_weights(x.astype(mx.float32), weights)

    def relax_with_trace(
        self, x: mx.array, rel_coords: mx.array | None = None
    ) -> tuple[mx.array, list[mx.array]]:
        """Run ``egm_steps`` relaxation steps and return ``(x_settled, energies)``."""
        batch, seq_len, _ = x.shape
        weights = self._coupling_matrix(batch, seq_len, rel_coords)
        u = x.astype(mx.float32)
        energies: list[mx.array] = [self._energy_from_weights(u, weights)]
        denom = float(max(seq_len, 1))
        # Bounded step fraction in (0.4, 1.0) ensures strict quadratic descent.
        step_frac = 0.4 + 0.6 * mx.sigmoid(self.step_logit)

        for _ in range(self.egm_steps):
            u_c = u - mx.mean(u, axis=1, keepdims=True)
            grad = self._apply_metric(self._apply_laplacian(u_c, weights)) / denom
            h_grad = self._apply_metric(self._apply_laplacian(grad, weights)) / denom
            g_norm2 = mx.sum(grad * grad, axis=(-2, -1), keepdims=True)
            g_hg = mx.sum(grad * h_grad, axis=(-2, -1), keepdims=True)
            eta = step_frac * (g_norm2 / (g_hg + 1e-8))
            u = u - eta * grad
            energies.append(self._energy_from_weights(u, weights))

        delta = self.out_proj((u - x.astype(mx.float32)).astype(x.dtype))
        x_settled = x + self.bridge_scale.astype(x.dtype) * delta
        return x_settled, energies

    def __call__(
        self, x: mx.array, rel_coords: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        x_settled, energies = self.relax_with_trace(x, rel_coords=rel_coords)
        return x_settled, energies[-1]


class GatedDeltaNet2SwiGLUBlock(nn.Module):
    """L3 block combining ``GatedDeltaNet2Block`` with a pre-norm SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.gdn = GatedDeltaNet2Block(d_model, n_heads, rms_norm_eps=rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.gdn(x)
        return h + self.mlp(self.ffn_norm(h))


class SparseLocalAttentionBlock(nn.Module):
    """Causal local sliding-window attention with QK-Norm, RoPE, and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 64,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.attn_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

        self.ffn_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def _local_causal_mask(self, seq_len: int, dtype: mx.Dtype) -> mx.array | None:
        if seq_len <= 1:
            return None
        idx = mx.arange(seq_len)
        diff = idx[:, None] - idx[None, :]
        allowed = (diff >= 0) & (diff < self.window_size)
        return mx.where(allowed, 0.0, -1e9).astype(dtype)

    def __call__(self, x: mx.array) -> mx.array:
        batch, seq_len, d_model = x.shape
        h = self.attn_norm(x)

        q = self.q_proj(h).reshape(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(h).reshape(batch, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(h).reshape(batch, seq_len, self.n_heads, self.head_dim)

        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = self.rope(q)
        k = self.rope(k)

        mask = self._local_causal_mask(seq_len, q.dtype)
        attn_out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
        h_attn = x + self.o_proj(attn_out)
        return h_attn + self.mlp(self.ffn_norm(h_attn))


class SomaLt2EgmModel(nn.Module):
    """Soma-LT2-EGM: Prelude -> Weight-Tied 4-Layer Looped Core -> Coda."""

    def __init__(self, config: SomaLt2EgmConfig | str = "soma-lt2-tiny") -> None:
        super().__init__()
        if isinstance(config, str):
            config = SomaLt2EgmConfig.from_preset(config)
        self.config = config
        d = config.d_model
        d_ff = config.d_ff if config.d_ff is not None else 4 * d

        self.tok_embeddings = nn.Embedding(config.vocab_size, d)

        self.prelude = [
            SparseLocalAttentionBlock(
                d,
                config.n_heads,
                d_ff,
                window_size=config.window_size,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_theta,
            )
            for _ in range(config.prelude_layers)
        ]

        # Weight-tied 4-layer core: L1, L2, L3, L4.
        self.core_l1 = GatedDeltaNet2Block(
            d, config.n_heads, rms_norm_eps=config.rms_norm_eps
        )
        self.core_l2 = RelativityEgmBlock(d, egm_steps=config.egm_steps)
        self.core_l3 = GatedDeltaNet2SwiGLUBlock(
            d, config.n_heads, d_ff, rms_norm_eps=config.rms_norm_eps
        )
        self.core_l4 = SparseLocalAttentionBlock(
            d,
            config.n_heads,
            d_ff,
            window_size=config.window_size,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
        )

        self.coda = [
            SparseLocalAttentionBlock(
                d,
                config.n_heads,
                d_ff,
                window_size=config.window_size,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_theta,
            )
            for _ in range(config.coda_layers)
        ]

        self.norm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else nn.Linear(d, config.vocab_size, bias=False)
        )

    def _project_logits(self, h_norm: mx.array) -> mx.array:
        if self.lm_head is not None:
            return self.lm_head(h_norm)
        return self.tok_embeddings.as_linear(h_norm)

    def forward_looped(
        self,
        tokens: mx.array,
        rel_coords: mx.array | None = None,
        num_loops: int = 4,
        return_all_loops: bool = False,
    ) -> dict:
        """Run Prelude -> ``num_loops`` weight-tied core iterations -> Coda.

        Returns a dictionary containing:
        - ``logits``: final vocabulary logits ``(B, T, vocab_size)``
        - ``h_mid``: mid-loop residual tap ``(B, T, d_model)``
        - ``loop_logits``: list of per-loop ILSD logits (only when ``return_all_loops=True``)
        - ``egm_energy``: scalar final EGM energy
        - ``effective_depth``: ``prelude + 4 * num_loops + coda``
        """
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")

        h = self.tok_embeddings(tokens)
        for layer in self.prelude:
            h = layer(h)

        mid_loop_idx = max(0, (num_loops // 2) - 1)
        h_mid = h
        egm_energy = mx.array(0.0, dtype=mx.float32)
        loop_logits: list[mx.array] = []

        for loop_idx in range(num_loops):
            h = self.core_l1(h)
            h, egm_energy = self.core_l2(h, rel_coords=rel_coords)
            h = self.core_l3(h)
            h = self.core_l4(h)

            if loop_idx == mid_loop_idx:
                h_mid = h
            if return_all_loops:
                loop_logits.append(self._project_logits(self.norm(h)))

        for layer in self.coda:
            h = layer(h)

        logits = self._project_logits(self.norm(h))
        result: dict = {
            "logits": logits,
            "h_mid": h_mid,
            "egm_energy": egm_energy,
            "effective_depth": (
                self.config.prelude_layers
                + 4 * num_loops
                + self.config.coda_layers
            ),
        }
        if return_all_loops:
            result["loop_logits"] = loop_logits
        return result

    def __call__(
        self,
        tokens: mx.array,
        rel_coords: mx.array | None = None,
        num_loops: int = 4,
    ) -> mx.array:
        return self.forward_looped(
            tokens, rel_coords=rel_coords, num_loops=num_loops
        )["logits"]


def count_parameters(model: nn.Module) -> int:
    """Return total scalar parameter count for an MLX module."""
    return sum(p.size for _, p in tree_flatten(model.parameters()))

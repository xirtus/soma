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
        *,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)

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

        if seq_len == 0:
            return x
        # Chunked parallel form of the recurrence:
        # S_t = diag(a_t) S_{t-1} + u_t k_t^T, o_t = S_t q_t,
        # with a_t = 1 - b_t and u_t = w_t * v_t. Within each chunk of size
        # C, decay ratios are evaluated via cumulative log-decay (`O(C^2)`
        # per chunk), and the chunk-to-chunk state is carried in `O(d^2)`.
        # This avoids an `O(T)` Python unroll and any `T x T` tensor.
        state = mx.zeros(
            (batch, self.n_heads, self.head_dim, self.head_dim), dtype=mx.float32
        )
        outputs: list[mx.array] = []
        chunk_size = self.chunk_size
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            q_c = q[:, start:end, :, :].astype(mx.float32).transpose(0, 2, 1, 3)
            k_c = k[:, start:end, :, :].astype(mx.float32).transpose(0, 2, 1, 3)
            v_c = v[:, start:end, :, :].astype(mx.float32).transpose(0, 2, 1, 3)
            b_c = b_gate[:, start:end, :, :].astype(mx.float32).transpose(0, 2, 1, 3)
            w_c = w_gate[:, start:end, :, :].astype(mx.float32).transpose(0, 2, 1, 3)
            chunk_len = q_c.shape[2]

            decay = mx.maximum(1.0 - b_c, 1e-10)
            log_c = mx.cumsum(mx.log(decay), axis=2)
            c = mx.exp(log_c)

            # Contribution of the incoming chunk state.
            o_inter = c * mx.matmul(q_c, state.swapaxes(-1, -2))

            # Intra-chunk causal contribution using relative decay ratios.
            scores = mx.matmul(q_c, k_c.swapaxes(-1, -2))
            tok = mx.arange(chunk_len, dtype=mx.int32)
            causal = tok[:, None] >= tok[None, :]
            log_diff = log_c[:, :, :, None, :] - log_c[:, :, None, :, :]
            log_diff = mx.where(causal[None, None, :, :, None], log_diff, 0.0)
            pair_decay = mx.where(
                causal[None, None, :, :, None],
                mx.exp(mx.minimum(log_diff, 0.0)),
                0.0,
            )
            u = w_c * v_c
            weighted = pair_decay * u[:, :, None, :, :]
            intra = mx.sum(weighted * scores[:, :, :, :, None], axis=-2)
            outputs.append(o_inter + intra)

            # Exact chunk-end state for the next chunk.
            log_ratio_end = mx.minimum(log_c[:, :, -1:, :] - log_c, 0.0)
            u_end = mx.exp(log_ratio_end) * u
            state = (
                mx.expand_dims(c[:, :, -1, :], -1) * state
                + mx.matmul(u_end.swapaxes(-1, -2), k_c)
            )

        o = (
            mx.concatenate(outputs, axis=2)
            .transpose(0, 2, 1, 3)
            .reshape(batch, seq_len, self.d_model)
            .astype(x.dtype)
        )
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
        *,
        causal: bool = False,
        coupling_window: int | None = 64,
    ) -> None:
        super().__init__()
        if egm_steps < 1:
            raise ValueError(f"egm_steps must be >= 1, got {egm_steps}")
        if coupling_window is not None and coupling_window < 1:
            raise ValueError(
                f"coupling_window must be >= 1 or None, got {coupling_window}"
            )
        self.d_model = d_model
        self.egm_steps = egm_steps
        self.causal = bool(causal)
        self.coupling_window = (
            None if coupling_window is None else int(coupling_window)
        )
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

    def _pair_raw(self, dc: mx.array) -> mx.array:
        feat = mx.log1p(dc) * self.coord_scale
        return self.coord_proj2(nn.silu(self.coord_proj1(feat))).squeeze(-1)

    def _coupling_matrix(
        self, batch: int, seq_len: int, rel_coords: mx.array | None
    ) -> mx.array:
        """Return the full dense coupling matrix (legacy/debug helper).

        Model forwards use :meth:`prepare_couplings`, which is banded for
        sequences longer than ``coupling_window + 1``.
        """
        coords = (
            self._default_coords(batch, seq_len)
            if rel_coords is None
            else rel_coords.astype(mx.float32)
        )
        dc = mx.abs(coords[:, :, None, :] - coords[:, None, :, :])
        raw = self._pair_raw(dc)
        sym = 0.5 * (raw + raw.transpose(0, 2, 1))
        weights = nn.softplus(sym) + 1e-4
        if self.causal:
            idx = mx.arange(seq_len)
            allowed = idx[None, :] <= idx[:, None]
            weights = mx.where(
                allowed[None, :, :], weights, mx.array(0.0, dtype=weights.dtype)
            )
        return weights

    def _prepare_couplings(
        self, batch: int, seq_len: int, rel_coords: mx.array | None
    ) -> dict:
        """Build dense (explicit window=None) or bounded block-band couplings."""
        window = self.coupling_window
        if window is None:
            return {
                "mode": "dense",
                "seq_len": seq_len,
                "weights": self._coupling_matrix(batch, seq_len, rel_coords),
            }
        coords = (
            self._default_coords(batch, seq_len)
            if rel_coords is None
            else rel_coords.astype(mx.float32)
        )
        block_size = max(1, min(window, 32, seq_len))
        nblocks = (seq_len + block_size - 1) // block_size
        padded_len = nblocks * block_size
        pad_len = padded_len - seq_len
        coords_p = (
            mx.pad(coords, [(0, 0), (0, pad_len), (0, 0)])
            if pad_len > 0
            else coords
        )
        coords_blocks = coords_p.reshape(batch, nblocks, block_size, 4)
        valid = (
            mx.arange(padded_len, dtype=mx.int32) < seq_len
        ).reshape(1, nblocks, block_size)
        valid_f = valid.astype(mx.float32)

        dc = mx.abs(
            coords_blocks[:, :, :, None, :] - coords_blocks[:, :, None, :, :]
        )
        raw = self._pair_raw(dc)
        sym = 0.5 * (raw + raw.swapaxes(-1, -2))
        main = nn.softplus(sym) + 1e-4
        if self.causal:
            idx = mx.arange(block_size, dtype=mx.int32)
            allowed = idx[None, :] <= idx[:, None]
            main = mx.where(
                allowed[None, None, :, :],
                main,
                mx.array(0.0, dtype=main.dtype),
            )
        main = main * valid_f[:, :, :, None] * valid_f[:, :, None, :]

        neighbors: list[tuple[int, mx.array]] = []
        max_offset = 1 + (window - 1) // block_size
        a = mx.arange(block_size, dtype=mx.int32)[:, None]
        b = mx.arange(block_size, dtype=mx.int32)[None, :]
        for offset in range(1, max_offset + 1):
            if nblocks <= offset:
                break
            row_coords = coords_blocks[:, offset:, :, :]
            col_coords = coords_blocks[:, :-offset, :, :]
            dc = mx.abs(
                row_coords[:, :, :, None, :] - col_coords[:, :, None, :, :]
            )
            weights = nn.softplus(self._pair_raw(dc)) + 1e-4
            dist = offset * block_size + a - b
            allowed = dist <= window
            weights = mx.where(
                allowed[None, None, :, :],
                weights,
                mx.array(0.0, dtype=weights.dtype),
            )
            row_valid = valid_f[:, offset:, :]
            col_valid = valid_f[:, :-offset, :]
            weights = (
                weights
                * row_valid[:, :, :, None]
                * col_valid[:, :, None, :]
            )
            neighbors.append((offset, weights))
        return {
            "mode": "block",
            "seq_len": seq_len,
            "block_size": block_size,
            "nblocks": nblocks,
            "pad_len": pad_len,
            "main": main,
            "neighbors": neighbors,
        }

    def prepare_couplings(
        self,
        batch: int,
        seq_len: int,
        rel_coords: mx.array | None = None,
    ) -> dict:
        """Prepare couplings once for reuse across looped core iterations."""
        return self._prepare_couplings(batch, seq_len, rel_coords)

    def _gauge_center(self, u: mx.array) -> mx.array:
        """Remove the constant-shift gauge; prefix-causal in autoregressive mode."""
        if not self.causal:
            return u - mx.mean(u, axis=1, keepdims=True)
        seq_len = u.shape[1]
        idx = mx.arange(seq_len, dtype=u.dtype)
        prefix_sum = mx.cumsum(u, axis=1)
        return u - prefix_sum / (idx + 1)[None, :, None]

    def _apply_laplacian(self, u: mx.array, couplings) -> mx.array:
        if isinstance(couplings, dict):
            if couplings.get("mode") == "block":
                return self._apply_block_laplacian(u, couplings)
            couplings = couplings["weights"]
        deg = mx.sum(couplings, axis=-1, keepdims=True)
        return deg * u - mx.matmul(couplings, u)

    def _apply_block_laplacian(self, u: mx.array, couplings: dict) -> mx.array:
        batch, seq_len, dim = u.shape
        nblocks = couplings["nblocks"]
        block_size = couplings["block_size"]
        pad_len = couplings["pad_len"]
        u_padded = (
            mx.pad(u, [(0, 0), (0, pad_len), (0, 0)])
            if pad_len > 0
            else u
        )
        u_blocks = u_padded.reshape(batch, nblocks, block_size, dim)
        main = couplings["main"]
        neighbor_sum = mx.matmul(main, u_blocks)
        row_sum = mx.sum(main, axis=-1, keepdims=True)
        for offset, lower in couplings["neighbors"]:
            low_contrib = mx.matmul(lower, u_blocks[:, :-offset])
            low_row_sum = mx.sum(lower, axis=-1, keepdims=True)
            neighbor_sum = neighbor_sum + mx.concatenate(
                [mx.zeros((batch, offset, block_size, dim), dtype=u.dtype), low_contrib],
                axis=1,
            )
            row_sum = row_sum + mx.concatenate(
                [
                    mx.zeros((batch, offset, block_size, 1), dtype=row_sum.dtype),
                    low_row_sum,
                ],
                axis=1,
            )
            if not self.causal:
                upper = lower.swapaxes(-1, -2)
                up_contrib = mx.matmul(upper, u_blocks[:, offset:])
                up_row_sum = mx.sum(upper, axis=-1, keepdims=True)
                neighbor_sum = neighbor_sum + mx.concatenate(
                    [
                        up_contrib,
                        mx.zeros((batch, offset, block_size, dim), dtype=u.dtype),
                    ],
                    axis=1,
                )
                row_sum = row_sum + mx.concatenate(
                    [
                        up_row_sum,
                        mx.zeros((batch, offset, block_size, 1), dtype=row_sum.dtype),
                    ],
                    axis=1,
                )
        out = row_sum * u_blocks - neighbor_sum
        out = out.reshape(batch, nblocks * block_size, dim)
        if pad_len > 0:
            out = out[:, :seq_len, :]
        return out

    def _apply_metric(self, u: mx.array) -> mx.array:
        diag_m = nn.softplus(self.metric_diag) + 1e-3
        low_rank = mx.matmul(mx.matmul(u, self.metric_factor), self.metric_factor.T) / float(
            self.d_model
        )
        return u * diag_m + low_rank

    def _energy_from_weights(self, u: mx.array, weights) -> mx.array:
        seq_len = max(u.shape[1], 1)
        # Center per-sequence gauge so constant shifts u -> u + c cancel cleanly.
        u_c = self._gauge_center(u)
        lu = self._apply_laplacian(u_c, weights)
        mlu = self._apply_metric(lu)
        per_batch = 0.5 * mx.sum(u_c * mlu, axis=(-2, -1)) / float(seq_len)
        return mx.mean(per_batch)

    def _energy_and_metric_laplacian(
        self, u: mx.array, couplings
    ) -> tuple[mx.array, mx.array]:
        seq_len = max(u.shape[1], 1)
        u_c = self._gauge_center(u)
        mlu = self._apply_metric(self._apply_laplacian(u_c, couplings))
        per_batch = 0.5 * mx.sum(u_c * mlu, axis=(-2, -1)) / float(seq_len)
        return mx.mean(per_batch), mlu

    def compute_energy(
        self,
        x: mx.array,
        rel_coords: mx.array | None = None,
        *,
        couplings: dict | None = None,
    ) -> mx.array:
        """Compute scalar gauge-invariant relational energy ``E(x)``."""
        batch, seq_len, _ = x.shape
        if couplings is None:
            couplings = self._prepare_couplings(batch, seq_len, rel_coords)
        return self._energy_from_weights(x.astype(mx.float32), couplings)

    def relax_with_trace(
        self,
        x: mx.array,
        rel_coords: mx.array | None = None,
        *,
        couplings: dict | None = None,
    ) -> tuple[mx.array, list[mx.array]]:
        """Run ``egm_steps`` relaxation steps and return ``(x_settled, energies)``."""
        batch, seq_len, _ = x.shape
        if couplings is None:
            couplings = self._prepare_couplings(batch, seq_len, rel_coords)
        u = x.astype(mx.float32)
        energy, mlu = self._energy_and_metric_laplacian(u, couplings)
        energies: list[mx.array] = [energy]
        denom = float(max(seq_len, 1))
        # Bounded step fraction in (0.4, 1.0) ensures strict quadratic descent.
        step_frac = 0.4 + 0.6 * mx.sigmoid(self.step_logit)

        for _ in range(self.egm_steps):
            grad = mlu / denom
            h_grad = (
                self._apply_metric(self._apply_laplacian(grad, couplings)) / denom
            )
            if self.causal:
                # Per-token step size keeps each update independent of future tokens.
                g_norm2 = mx.sum(grad * grad, axis=-1, keepdims=True)
                g_hg = mx.sum(grad * h_grad, axis=-1, keepdims=True)
            else:
                g_norm2 = mx.sum(grad * grad, axis=(-2, -1), keepdims=True)
                g_hg = mx.sum(grad * h_grad, axis=(-2, -1), keepdims=True)
            eta = step_frac * (g_norm2 / (g_hg + 1e-8))
            u = u - eta * grad
            energy, mlu = self._energy_and_metric_laplacian(u, couplings)
            energies.append(energy)

        delta = self.out_proj((u - x.astype(mx.float32)).astype(x.dtype))
        x_settled = x + self.bridge_scale.astype(x.dtype) * delta
        return x_settled, energies

    def __call__(
        self,
        x: mx.array,
        rel_coords: mx.array | None = None,
        *,
        couplings: dict | None = None,
    ) -> tuple[mx.array, mx.array]:
        x_settled, energies = self.relax_with_trace(
            x, rel_coords=rel_coords, couplings=couplings
        )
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
        """Dense sliding-window mask helper (small/debug only).

        Forward passes use :meth:`_windowed_attention`, which is chunked and
        never builds a ``(seq_len, seq_len)`` mask.
        """
        if seq_len <= 1:
            return None
        idx = mx.arange(seq_len)
        diff = idx[:, None] - idx[None, :]
        allowed = (diff >= 0) & (diff < self.window_size)
        return mx.where(allowed, 0.0, -1e9).astype(dtype)

    def _windowed_attention(
        self, q: mx.array, k: mx.array, v: mx.array
    ) -> mx.array:
        """Chunked causal sliding-window SDPA with O(T*W) mask memory."""
        seq_len = q.shape[2]
        if seq_len <= 1:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=None
            )
        window = int(self.window_size)
        if window >= seq_len:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal"
            )
        chunk = max(1, min(64, window, seq_len))
        outs: list[mx.array] = []
        for start in range(0, seq_len, chunk):
            end = min(start + chunk, seq_len)
            k_start = max(0, start - (window - 1))
            q_chunk = q[:, :, start:end, :]
            k_chunk = k[:, :, k_start:end, :]
            v_chunk = v[:, :, k_start:end, :]
            q_pos = mx.arange(start, end, dtype=mx.int32)[:, None]
            k_pos = mx.arange(k_start, end, dtype=mx.int32)[None, :]
            diff = q_pos - k_pos
            allowed = (diff >= 0) & (diff < window)
            mask = mx.where(allowed, 0.0, -1e9).astype(q.dtype)
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    q_chunk, k_chunk, v_chunk, scale=self.scale, mask=mask
                )
            )
        return mx.concatenate(outs, axis=2)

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

        attn_out = self._windowed_attention(q, k, v)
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
        self.core_l2 = RelativityEgmBlock(
            d,
            egm_steps=config.egm_steps,
            causal=True,
            coupling_window=min(config.window_size, 64),
        )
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

        # Couplings depend only on coordinates/sequence geometry, not on the
        # current hidden state; prepare them once and reuse across core loops.
        egm_couplings = self.core_l2.prepare_couplings(
            int(h.shape[0]), int(h.shape[1]), rel_coords
        )

        mid_loop_idx = max(0, (num_loops // 2) - 1)
        h_mid = h
        egm_energy = mx.array(0.0, dtype=mx.float32)
        loop_logits: list[mx.array] = []

        for loop_idx in range(num_loops):
            h = self.core_l1(h)
            h, egm_energy = self.core_l2(
                h, rel_coords=rel_coords, couplings=egm_couplings
            )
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

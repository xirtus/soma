"""Tests for Pure-MLX In-Place Test-Time Training (arXiv:2604.06169) down_proj hooks."""

from __future__ import annotations

import hashlib

import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from mlx_recover.inplace_ttt import (  # noqa: E402
    InPlaceDownProjHook,
    chunked_inplace_ttt_adapt,
)
from mlx_recover.scratch_arch import (  # noqa: E402
    PRESETS,
    SomaScratchConfig,
    SomaScratchModel,
)


def _param_sha256_map(model: nn.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, param in tree_flatten(model.parameters()):
        mx.eval(param)
        out[key] = hashlib.sha256(memoryview(param).tobytes()).hexdigest()
    return out


def _dense_tiny_model(seed: int = 17) -> SomaScratchModel:
    mx.random.seed(seed)
    cfg = SomaScratchConfig.from_preset(
        "soma-tiny-test",
        num_experts=0,
        num_shared_experts=0,
    )
    model = SomaScratchModel(cfg)
    mx.eval(model.parameters())
    return model


def test_inplace_hook_attaches_dense_soma_tiny_and_snapshots_tier0():
    model = _dense_tiny_model(seed=11)
    hook = InPlaceDownProjHook(model, max_delta_norm=1.0)

    # Upper half of 2 layers is layer 1 only; lower layer 0 remains untouched.
    assert hook.layer_indices == (1,)
    assert hook.target_layers == ("layers.1.mlp.down_proj",)
    assert len(hook.tier0_hash) == 64
    assert hook.is_at_tier0() is True
    assert hook.verify_tier0_integrity() is True
    assert hook.delta_frob_norm() == pytest.approx(0.0)

    expected_bytes = memoryview(model.layers[1].mlp.down_proj.weight).tobytes()
    assert hook.tier0_bytes["layers.1.mlp.down_proj"] == expected_bytes
    assert (
        hook.tier0_hashes["layers.1.mlp.down_proj"]
        == hashlib.sha256(expected_bytes).hexdigest()
    )


def test_chunked_inplace_ttt_adapt_decreases_loss_preserves_other_params_and_rolls_back():
    model = _dense_tiny_model(seed=42)
    hook = InPlaceDownProjHook(model, max_delta_norm=2.0)

    pre_hashes = _param_sha256_map(model)
    motif = mx.array([[5, 19, 37, 61, 83, 107, 131, 157, 179, 199, 211, 227, 239, 241, 13, 29]])
    tokens = mx.concatenate([motif] * 4, axis=1)  # (1, 64) -> 4 contiguous chunks of 16
    pre_logits = model(tokens)
    mx.eval(pre_logits)
    pre_logits_bytes = memoryview(pre_logits).tobytes()

    stats = chunked_inplace_ttt_adapt(
        model,
        hook,
        tokens,
        chunk_size=16,
        inner_steps=2,
        lr=5e-2,
    )

    assert stats["chunks_processed"] == 4
    assert stats["only_down_proj_modified"] is True
    assert stats["final_ntp_loss"] < stats["initial_ntp_loss"]
    assert 0.0 < stats["delta_frob_norm"] <= 2.0 + 1e-5

    # Online NTP loss strictly decreases across sequential chunks.
    chunk_losses = stats["chunk_losses"]
    assert len(chunk_losses) == 4
    assert all(a > b for a, b in zip(chunk_losses, chunk_losses[1:]))

    # Every non-target parameter must be 100% bit-identical; only layers.1.mlp.down_proj changed.
    post_hashes = _param_sha256_map(model)
    changed_keys = [k for k in pre_hashes if pre_hashes[k] != post_hashes[k]]
    assert changed_keys == ["layers.1.mlp.down_proj.weight"]

    # Frozen Tier-0 snapshot remains immutable inside the hook.
    assert hook.verify_tier0_integrity() is True
    assert hook.is_at_tier0() is False

    # Atomic rollback restores bit-exact Tier-0 weights and logits in < 5 ms.
    rollback_ms = hook.rollback()
    assert rollback_ms < 5.0
    assert rollback_ms < 1.0
    assert hook.is_at_tier0() is True
    assert hook.delta_frob_norm() == pytest.approx(0.0)

    restored_hashes = _param_sha256_map(model)
    assert restored_hashes == pre_hashes

    restored_logits = model(tokens)
    mx.eval(restored_logits)
    assert memoryview(restored_logits).tobytes() == pre_logits_bytes


def test_inplace_hook_enforces_l2_norm_bound():
    model = _dense_tiny_model(seed=99)
    tight_bound = 0.05
    hook = InPlaceDownProjHook(model, target_layers=[1], max_delta_norm=tight_bound)

    motif = mx.array([[3, 11, 23, 47, 71, 97, 113, 139] * 2])
    tokens = mx.concatenate([motif] * 3, axis=1)

    stats = chunked_inplace_ttt_adapt(
        model,
        hook,
        tokens,
        chunk_size=16,
        inner_steps=4,
        lr=2e-1,
    )

    assert stats["only_down_proj_modified"] is True
    assert stats["delta_frob_norm"] <= tight_bound + 1e-6
    assert hook.delta_frob_norm() <= tight_bound + 1e-6
    assert stats["delta_frob_norm"] == pytest.approx(tight_bound, abs=1e-4)

    assert hook.rollback() < 5.0
    assert hook.is_at_tier0() is True


class _QwenLikeMlp(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _QwenLikeBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden)
        self.self_attn = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = nn.RMSNorm(hidden)
        self.mlp = _QwenLikeMlp(hidden, inter)

    def __call__(self, x: mx.array) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x))
        return h + self.mlp(self.post_attention_layernorm(h))


class _QwenLikeBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_QwenLikeBlock(hidden, inter) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(hidden)

    def __call__(self, tokens: mx.array) -> mx.array:
        h = self.embed_tokens(tokens)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _QwenLikeForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, inter: int = 96, num_layers: int = 4) -> None:
        super().__init__()
        self.model = _QwenLikeBackbone(vocab, hidden, inter, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.lm_head(self.model(tokens))


def test_drop_in_qwen_llama_layout_and_bfloat16_rollback():
    mx.random.seed(123)
    qwen_model = _QwenLikeForCausalLM(vocab=128, hidden=32, inter=96, num_layers=4)
    qwen_model.apply(lambda x: x.astype(mx.bfloat16))
    mx.eval(qwen_model.parameters())

    hook = InPlaceDownProjHook(qwen_model, target_layers=[-2, -1], max_delta_norm=1.5)
    assert hook.layer_indices == (2, 3)
    assert hook.target_layers == (
        "model.layers.2.mlp.down_proj",
        "model.layers.3.mlp.down_proj",
    )

    pre_hashes = _param_sha256_map(qwen_model)
    tokens = mx.concatenate([mx.array([[1, 7, 15, 31, 63, 42, 19, 8] * 2])] * 3, axis=1)

    stats = chunked_inplace_ttt_adapt(
        qwen_model,
        hook,
        tokens,
        chunk_size=16,
        inner_steps=2,
        lr=5e-2,
    )

    assert stats["chunks_processed"] == 3
    assert stats["only_down_proj_modified"] is True
    assert stats["final_ntp_loss"] < stats["initial_ntp_loss"]

    post_hashes = _param_sha256_map(qwen_model)
    changed = sorted(k for k in pre_hashes if pre_hashes[k] != post_hashes[k])
    assert changed == [
        "model.layers.2.mlp.down_proj.weight",
        "model.layers.3.mlp.down_proj.weight",
    ]
    assert qwen_model.model.layers[3].mlp.down_proj.weight.dtype == mx.bfloat16

    assert hook.rollback() < 5.0
    assert _param_sha256_map(qwen_model) == pre_hashes


def test_moe_soma_tiny_preset_upper_down_proj_hook():
    mx.random.seed(21)
    model = SomaScratchModel(PRESETS["soma-tiny-test"])
    mx.eval(model.parameters())

    hook = InPlaceDownProjHook(model, max_delta_norm=1.0)
    assert len(hook.target_layers) == 5  # 4 routed experts + 1 shared expert in layer 1
    assert all("layers.1.mlp." in name and name.endswith(".down_proj") for name in hook.target_layers)

    pre_hashes = _param_sha256_map(model)
    tokens = mx.array(list(range(1, 33)))  # 1D tokens normalized to (1, 32)
    stats = chunked_inplace_ttt_adapt(model, hook, tokens, chunk_size=16, inner_steps=2, lr=5e-2)

    assert stats["chunks_processed"] == 2
    assert stats["only_down_proj_modified"] is True
    assert stats["final_ntp_loss"] < stats["initial_ntp_loss"]
    assert hook.rollback() < 5.0
    assert _param_sha256_map(model) == pre_hashes


def test_validation_errors():
    model = _dense_tiny_model(seed=5)

    with pytest.raises(ValueError):
        InPlaceDownProjHook(model, max_delta_norm=0.0)
    with pytest.raises(ValueError):
        InPlaceDownProjHook(model, target_layers=[99])
    with pytest.raises(ValueError):
        InPlaceDownProjHook(model, target_layers=[])

    hook = InPlaceDownProjHook(model)
    tokens = mx.zeros((1, 16), dtype=mx.int32)

    with pytest.raises(ValueError):
        chunked_inplace_ttt_adapt(model, hook, tokens, chunk_size=1)
    with pytest.raises(ValueError):
        chunked_inplace_ttt_adapt(model, hook, tokens, inner_steps=0)
    with pytest.raises(ValueError):
        chunked_inplace_ttt_adapt(model, hook, tokens, lr=-1e-2)
    with pytest.raises(ValueError):
        chunked_inplace_ttt_adapt(model, hook, mx.zeros((1, 1), dtype=mx.int32))

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for non-invasive MLX residual-stream hooks (soma.mlx_hooks)."""
from __future__ import annotations

import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from soma.critic import FAILURE_MODES, CriticPrediction
from soma.mlx_hooks import ResidualStreamTap, run_live_residual_probe
from soma.mlx_neural import MlxFastWeightCortex, MlxWorldModelCritic

REAL_MODEL_PATH = Path("/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords")


class _TinyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def __call__(self, x: mx.array, mask: mx.array | None = None, cache=None) -> mx.array:
        return x + self.fc2(nn.gelu(self.fc1(self.norm(x))))


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [_TinyBlock(dim) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(dim)

    def __call__(self, input_ids: mx.array) -> mx.array:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TinyMlxLmModel(nn.Module):
    """Minimal mlx_lm-compatible wrapper exposing ``model.model.layers``."""

    def __init__(self, vocab_size: int = 64, dim: int = 48, num_layers: int = 4) -> None:
        super().__init__()
        mx.random.seed(42)
        self.model = _TinyInnerModel(vocab_size, dim, num_layers)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        mx.eval(self.parameters())

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lm_head(self.model(input_ids))


# ======================================================================
# Fast CI tests on synthetic MLX transformer
# ======================================================================


def test_synthetic_tap_capture_and_clean_detach() -> None:
    model = _TinyMlxLmModel(vocab_size=64, dim=48, num_layers=4)
    input_ids = mx.array([[1, 5, 9, 13, 21]], dtype=mx.int32)

    target_layer = model.model.layers[2]
    orig_cls = type(target_layer)
    orig_param_keys = [k for k, _ in tree_flatten(model.parameters())]

    baseline_logits = model(input_ids)
    mx.eval(baseline_logits)

    with ResidualStreamTap(model, layer_idx=2) as tap:
        assert tap.attached is True
        assert tap.layer_idx == 2
        assert isinstance(model.model.layers[2], orig_cls)
        assert [k for k, _ in tree_flatten(model.parameters())] == orig_param_keys

        logits = model(input_ids)
        mx.eval(logits, tap.last_hidden)

        assert tap.last_hidden is not None
        assert tuple(tap.last_hidden.shape) == (1, 5, 48)
        assert bool(mx.all(mx.isfinite(tap.last_hidden)).item())
        assert tap.call_count == 1
        assert float(mx.max(mx.abs(logits - baseline_logits)).item()) == 0.0

    # Clean restoration after context exit
    assert tap.attached is False
    assert type(model.model.layers[2]) is orig_cls
    assert model.model.layers[2] is target_layer

    # Subsequent forward pass should not update tap
    _ = model(input_ids)
    assert tap.call_count == 1


def test_synthetic_tap_restores_on_exception() -> None:
    model = _TinyMlxLmModel(vocab_size=32, dim=32, num_layers=4)
    orig_cls = type(model.model.layers[2])

    with pytest.raises(RuntimeError, match="boom"):
        with ResidualStreamTap(model) as tap:
            assert tap.layer_idx == 2
            assert tap.attached is True
            raise RuntimeError("boom")

    assert tap.attached is False
    assert type(model.model.layers[2]) is orig_cls


@pytest.mark.parametrize("cortex_dim", [48, 16, 64])
def test_synthetic_live_cortex_injection_all_dims(cortex_dim: int) -> None:
    """Verify exact-dim (D==d), down-projected (D>d), and up-projected (D<d) injection."""
    model = _TinyMlxLmModel(vocab_size=64, dim=48, num_layers=4)
    input_ids = mx.array([[2, 7, 11, 19]], dtype=mx.int32)
    cortex = MlxFastWeightCortex(dim=cortex_dim)
    critic = MlxWorldModelCritic(feat_dim=64, latent_dim=16, hidden_dim=32, seed=0)

    baseline_logits = model(input_ids)
    mx.eval(baseline_logits)

    with ResidualStreamTap(
        model,
        layer_idx=2,
        cortex=cortex,
        critic=critic,
        inject_scale=0.3,
    ) as tap:
        # Before fast-weight update (M == 0): zero distortion
        logits_before = model(input_ids)
        assert tap.last_hidden is not None
        h_before = tap.last_hidden
        mx.eval(logits_before, h_before)
        assert float(mx.max(mx.abs(logits_before - baseline_logits)).item()) < 1e-5

        # High-surprise update in cortex space
        k_proj = tap.project_to_cortex(h_before)
        k_vec = mx.mean(k_proj.reshape(-1, cortex.dim), axis=0)
        v_target = -mx.roll(k_vec, shift=1)
        cortex.update_hidden(k_vec, v_target, surprise=1.0, lr=0.3)

        # After update: live residual injection shifts h_mid and output logits
        logits_after = model(input_ids)
        assert tap.last_hidden is not None
        h_after = tap.last_hidden
        mx.eval(logits_after, h_after)

        assert bool(mx.all(mx.isfinite(h_after)).item())
        assert bool(mx.all(mx.isfinite(logits_after)).item())

        delta_h = float(mx.sqrt(mx.sum((h_after - h_before) ** 2)).item())
        delta_logits = float(mx.sqrt(mx.sum((logits_after - logits_before) ** 2)).item())
        assert delta_h > 1e-4
        assert delta_logits > 1e-4

        # Direct critic scoring on real h_mid
        pred = tap.score_with_critic(critic, h_ctx=h_before)
        assert isinstance(pred, CriticPrediction)
        assert 0.0 <= pred.pass_prob <= 1.0
        assert pred.failure_mode in FAILURE_MODES
        assert math.isfinite(pred.score)

    # After detach: exact baseline restored
    restored_logits = model(input_ids)
    mx.eval(restored_logits)
    assert float(mx.max(mx.abs(restored_logits - baseline_logits)).item()) == 0.0


# ======================================================================
# Real-weights forward-pass tests on Qwen3-0.6B-4bit-fnords
# ======================================================================


@pytest.mark.skipif(
    not REAL_MODEL_PATH.is_dir(),
    reason=f"real MLX model directory not found: {REAL_MODEL_PATH}",
)
def test_real_qwen3_residual_stream_tap_and_detach() -> None:
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(REAL_MODEL_PATH))
    mid_idx = len(model.model.layers) // 2
    orig_layer = model.model.layers[mid_idx]
    orig_cls = type(orig_layer)

    prompt = "Compute the exact ABI layout for #[repr(C)] struct S { f0: u8, f1: u64 }."
    input_ids = mx.array([tokenizer.encode(prompt)], dtype=mx.int32)

    baseline_logits = model(input_ids)
    mx.eval(baseline_logits)

    cortex = MlxFastWeightCortex(dim=64)
    critic = MlxWorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=0)

    tap = ResidualStreamTap(
        model,
        layer_idx=mid_idx,
        cortex=cortex,
        critic=critic,
        inject_scale=0.25,
    )
    tap.attach()
    try:
        logits_before = model(input_ids)
        assert tap.last_hidden is not None
        h_before = tap.last_hidden
        mx.eval(logits_before, h_before)

        assert h_before.ndim == 3
        assert h_before.shape[0] == 1
        assert h_before.shape[2] == 1024
        assert bool(mx.all(mx.isfinite(h_before.astype(mx.float32))).item())

        # High-surprise update
        k_proj = tap.project_to_cortex(h_before)
        k_vec = mx.mean(k_proj.reshape(-1, cortex.dim), axis=0)
        v_target = -mx.roll(k_vec, shift=16)
        cortex.update_hidden(k_vec, v_target, surprise=1.0, lr=0.25)

        logits_after = model(input_ids)
        assert tap.last_hidden is not None
        h_after = tap.last_hidden
        mx.eval(logits_after, h_after)

        assert bool(mx.all(mx.isfinite(h_after.astype(mx.float32))).item())
        assert bool(mx.all(mx.isfinite(logits_after.astype(mx.float32))).item())

        delta_h = float(
            mx.sqrt(mx.sum((h_after.astype(mx.float32) - h_before.astype(mx.float32)) ** 2)).item()
        )
        delta_logits = float(
            mx.sqrt(
                mx.sum(
                    (logits_after.astype(mx.float32) - logits_before.astype(mx.float32)) ** 2
                )
            ).item()
        )
        assert delta_h > 0.0
        assert delta_logits > 0.0

        # Critic latency directly on real h_mid (< 10 ms)
        _ = tap.score_with_critic(critic, h_ctx=h_before)
        t0 = time.perf_counter()
        pred = tap.score_with_critic(critic, h_ctx=h_before)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert isinstance(pred, CriticPrediction)
        assert math.isfinite(pred.score)
        assert elapsed_ms < 10.0, f"critic latency {elapsed_ms:.3f} ms exceeded 10 ms"
    finally:
        tap.detach()

    # Original layer cleanly restored
    assert tap.attached is False
    assert model.model.layers[mid_idx] is orig_layer
    assert type(model.model.layers[mid_idx]) is orig_cls

    restored_logits = model(input_ids)
    mx.eval(restored_logits)
    max_diff = float(
        mx.max(
            mx.abs(restored_logits.astype(mx.float32) - baseline_logits.astype(mx.float32))
        ).item()
    )
    assert max_diff == 0.0


@pytest.mark.skipif(
    not REAL_MODEL_PATH.is_dir(),
    reason=f"real MLX model directory not found: {REAL_MODEL_PATH}",
)
def test_run_live_residual_probe_real_qwen3() -> None:
    report = run_live_residual_probe(
        REAL_MODEL_PATH,
        "Explain Rust #[repr(C)] struct alignment and tail padding rules.",
    )
    assert report["num_layers"] == 28
    assert report["layer_idx"] == 14
    assert len(report["h_mid_shape"]) == 3
    assert report["h_mid_shape"][0] == 1
    assert report["h_mid_shape"][2] == 1024
    assert report["delta_norm"] > 0.0
    assert report["logits_delta_norm"] > 0.0
    assert report["critic_latency_ms"] < 10.0
    assert report["all_finite"] is True
    assert report["cortex_updates"] == 1

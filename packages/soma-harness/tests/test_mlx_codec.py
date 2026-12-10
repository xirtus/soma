# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for live MLX Logit-Processor & EGM Co-Decoder (soma.mlx_codec)."""
from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import pytest

from egm.holographic_scale import HierarchicalHolographicEGM
from soma.mlx_codec import (
    HandbookEgmLogitProcessor,
    generate_co_decoded,
    make_holographic_bias_fn,
)

REAL_MODEL_PATH = Path(
    "/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords"
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for fast unit tests."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = dict(vocab)
        self._inv = {v: k for k, v in vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        key = text.strip()
        if key in self._vocab:
            return [self._vocab[key]]
        return []

    def decode(self, ids: list[int]) -> str:
        return "".join(self._inv.get(i, "") for i in ids)


# ======================================================================
# Fast unit tests in mlx.core
# ======================================================================


@pytest.mark.parametrize("shape", [(16,), (1, 16), (2, 16)])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_hard_clamp_zeros_forbidden_probabilities(
    shape: tuple[int, ...],
    dtype: mx.Dtype,
) -> None:
    """Forbidden tokens must have literally 0.0 probability under softmax."""
    forbidden = {2, 7, 15}
    proc = HandbookEgmLogitProcessor(forbidden_token_ids=forbidden)

    logits = mx.ones(shape, dtype=dtype) * 5.0
    tokens = mx.array([1, 3, 4], dtype=mx.int32)

    out = proc(tokens, logits)
    probs = mx.softmax(out.astype(mx.float32), axis=-1)
    mx.eval(out, probs)

    assert tuple(out.shape) == shape
    assert proc.steps_processed == 1
    assert proc.hard_clamps_applied == len(forbidden)
    assert proc.soft_boosts_applied == 0

    flat_probs = probs.reshape(-1, shape[-1])
    for row in range(flat_probs.shape[0]):
        for tid in forbidden:
            assert float(flat_probs[row, tid].item()) == 0.0
        # Non-forbidden probability mass still sums to 1.0
        assert math.isclose(float(mx.sum(flat_probs[row]).item()), 1.0, abs_tol=1e-4)


def test_hard_clamp_finite_barrier_also_zeros_softmax() -> None:
    """Custom -1e9 barrier also drives forbidden token softmax probability to 0.0."""
    proc = HandbookEgmLogitProcessor(
        forbidden_token_ids={4},
        hard_clamp_value=-1e9,
    )
    logits = mx.array([[0.5, 1.0, 2.0, 3.0, 50.0, 1.0]], dtype=mx.float32)
    out = proc(mx.array([0], dtype=mx.int32), logits)
    probs = mx.softmax(out, axis=-1)
    mx.eval(out, probs)

    assert float(probs[0, 4].item()) == 0.0
    assert int(mx.argmax(out, axis=-1).item()) == 3


def test_soft_boost_lifts_handbook_fact_tokens() -> None:
    """Soft .handbook/.craft boosts raise target token logits and probabilities."""
    proc = HandbookEgmLogitProcessor(
        boosted_token_ids={5: 6.0, 9: 2.5},
    )
    logits = mx.zeros((1, 12), dtype=mx.float32)
    before_probs = mx.softmax(logits, axis=-1)

    out = proc(mx.array([1, 2], dtype=mx.int32), logits)
    after_probs = mx.softmax(out, axis=-1)
    mx.eval(before_probs, out, after_probs)

    assert float(out[0, 5].item()) == pytest.approx(6.0)
    assert float(out[0, 9].item()) == pytest.approx(2.5)
    assert float(out[0, 0].item()) == pytest.approx(0.0)
    assert float(after_probs[0, 5].item()) > float(before_probs[0, 5].item())
    assert float(after_probs[0, 5].item()) > float(after_probs[0, 9].item())
    assert float(after_probs[0, 9].item()) > float(after_probs[0, 0].item())
    assert int(mx.argmax(out, axis=-1).item()) == 5
    assert proc.steps_processed == 1
    assert proc.soft_boosts_applied == 2
    assert proc.hard_clamps_applied == 0


def test_hard_clamp_overrides_soft_boost() -> None:
    """Hard invariant E_hard = +inf must strictly override any soft boost."""
    proc = HandbookEgmLogitProcessor(
        forbidden_token_ids={3},
        boosted_token_ids={3: 100.0, 6: 4.0},
    )
    logits = mx.zeros((1, 10), dtype=mx.float32)
    out = proc(mx.array([0], dtype=mx.int32), logits)
    probs = mx.softmax(out, axis=-1)
    mx.eval(out, probs)

    assert float(probs[0, 3].item()) == 0.0
    assert int(mx.argmax(out, axis=-1).item()) == 6


def test_holographic_egm_dynamic_bias_mid_generation() -> None:
    """Dynamic holographic_bias_fn queries HierarchicalHolographicEGM live."""
    egm = HierarchicalHolographicEGM(dim=256, n_buckets=4, sub_dim=128)
    egm.store_batch(
        [
            ("uart_ctrl", "offset", "0x4000"),
            ("dma_ring", "size", "4096"),
        ]
    )
    tokenizer = _DummyTokenizer({"0x4000": 11, "4096": 14, "unsafe_ptr": 3})

    bias_fn = make_holographic_bias_fn(
        egm,
        tokenizer,
        queries=[("uart_ctrl", "offset")],
        boost=5.5,
    )
    proc = HandbookEgmLogitProcessor(
        forbidden_token_ids={3},
        holographic_bias_fn=bias_fn,
    )

    logits = mx.zeros((1, 20), dtype=mx.float32)
    out = proc(mx.array([1, 2], dtype=mx.int32), logits)
    probs = mx.softmax(out, axis=-1)
    mx.eval(out, probs)

    assert float(out[0, 11].item()) == pytest.approx(5.5)
    assert int(mx.argmax(out, axis=-1).item()) == 11
    assert float(probs[0, 3].item()) == 0.0

    telem = proc.telemetry()
    assert telem["steps_processed"] == 1
    assert telem["hard_clamps_applied"] == 1
    assert telem["soft_boosts_applied"] >= 1


def test_out_of_range_and_empty_constraints_are_safe() -> None:
    """Out-of-range token IDs and empty processor configs never crash."""
    proc = HandbookEgmLogitProcessor(
        forbidden_token_ids={999, -1},
        boosted_token_ids={500: 3.0},
    )
    logits = mx.array([[1.0, 2.0, 3.0]], dtype=mx.float32)
    out = proc(mx.array([0], dtype=mx.int32), logits)
    mx.eval(out)

    assert float(mx.max(mx.abs(out - logits)).item()) == 0.0
    assert proc.steps_processed == 1
    assert proc.hard_clamps_applied == 0
    assert proc.soft_boosts_applied == 0


# ======================================================================
# Real-weights live mlx_lm.generate co-decoding test
# ======================================================================


@pytest.mark.skipif(
    not REAL_MODEL_PATH.exists(),
    reason=f"Real MLX model not found at {REAL_MODEL_PATH}",
)
def test_real_weights_generate_co_decoded_live() -> None:
    """Verify generate_co_decoded runs live inside mlx_lm.generate on Qwen3-0.6B."""
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(REAL_MODEL_PATH))

    # Build a small real HierarchicalHolographicEGM to exercise live dynamic bias too
    egm = HierarchicalHolographicEGM(dim=256, n_buckets=4, sub_dim=128)
    egm.store_batch([("uart_reg", "offset", "0x4000")])
    holo_fn = make_holographic_bias_fn(
        egm,
        tokenizer,
        queries=[("uart_reg", "offset")],
        boost=1.5,
    )

    result = generate_co_decoded(
        model,
        tokenizer,
        prompt="Repeat the word banana three times:",
        forbidden_terms=["banana", "Banana"],
        handbook_facts={"uart_offset": "0x4000"},
        max_tokens=20,
        fact_boost=1.0,
        holographic_bias_fn=holo_fn,
    )

    assert isinstance(result["text"], str)
    assert len(result["text"].strip()) > 0
    assert result["forbidden_violations"] == 0

    telem = result["telemetry"]
    assert telem["steps_processed"] > 0
    assert telem["hard_clamps_applied"] > 0
    assert telem["soft_boosts_applied"] > 0

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for native Apple Silicon MLX Neural Critic, Fast-Weight Cortex & Counterfactual Dreaming."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from soma.critic import FAILURE_MODES, CriticPrediction
from soma.mlx_neural import (
    MlxFastWeightCortex,
    MlxWorldModelCritic,
    dream_augmented_sleep_rows,
)


# ---------------------------------------------------------------------------
# MlxWorldModelCritic tests
# ---------------------------------------------------------------------------


def _make_text_dataset() -> list[dict]:
    """Synthetic verified pass/fail coding dataset with distinct failure modes."""
    examples: list[dict] = []
    good_pairs = [
        (
            "Implement checked_add for u32 in Rust and add unit test.",
            "pub fn checked_add(a: u32, b: u32) -> Option<u32> { a.checked_add(b) }\n#[test] fn t() { assert_eq!(checked_add(1, 2), Some(3)); }",
        ),
        (
            "Fix struct alignment padding in Rust #[repr(C)] header.",
            "#[repr(C)]\npub struct Header { pub tag: u8, pub len: u16, pub addr: u64 }\n#[test] fn ok() { assert_eq!(core::mem::size_of::<Header>(), 16); }",
        ),
        (
            "Write safe slice indexing helper without panicking.",
            "pub fn get_byte(buf: &[u8], i: usize) -> Option<u8> { buf.get(i).copied() }\n#[test] fn bounds() { assert_eq!(get_byte(&[9], 2), None); }",
        ),
        (
            "Parse frame header cleanly and return Result.",
            "pub fn parse_hdr(b: &[u8]) -> Result<u16, &'static str> { if b.len() < 2 { return Err(\"short\"); } Ok(u16::from_le_bytes([b[0], b[1]])) }",
        ),
        (
            "Compute CRC16 with bounded loop over bytes.",
            "pub fn crc16(data: &[u8]) -> u16 { let mut c: u16 = 0xFFFF; for &b in data { c ^= b as u16; } c }\n#[test] fn crc_ok() { assert_eq!(crc16(&[]), 0xFFFF); }",
        ),
        (
            "Return Ok with validated descriptor count.",
            "pub fn validate(n: usize) -> Result<usize, &'static str> { if n <= 64 { Ok(n) } else { Err(\"too many\") } }\n#[test] fn v() { assert!(validate(8).is_ok()); }",
        ),
    ]
    bad_pairs = [
        (
            "Implement checked_add for u32 in Rust and add unit test.",
            "pub fn checked_add(a: u32, b: u32) { todo!() {{{",
            "compile_error",
        ),
        (
            "Fix struct alignment padding in Rust #[repr(C)] header.",
            "struct Header { tag: u8, len: u16, addr: u64 // broken syntax",
            "compile_error",
        ),
        (
            "Write safe slice indexing helper without panicking.",
            "pub fn get_byte(buf: &[u8], i: usize) -> u8 { unsafe { *buf.get_unchecked(i) } }",
            "invariant_violation",
        ),
        (
            "Parse frame header cleanly and return Result.",
            "pub fn parse_hdr(b: &[u8]) -> u16 { b[0].unwrap(); panic!(\"boom\") }",
            "invariant_violation",
        ),
        (
            "Compute CRC16 with bounded loop over bytes.",
            "pub fn crc16(data: &[u8]) -> u16 { loop { sleep(10); } }",
            "timeout",
        ),
        (
            "Return Ok with validated descriptor count.",
            "pub fn validate(n: usize) -> usize { while true { } }",
            "timeout",
        ),
    ]

    for _ in range(3):
        for prompt, cand in good_pairs:
            examples.append(
                {
                    "prompt": prompt,
                    "candidate": cand,
                    "passed": True,
                    "failure_mode": "clean",
                    "handbook_hits": 1,
                }
            )
        for prompt, cand, fm in bad_pairs:
            examples.append(
                {
                    "prompt": prompt,
                    "candidate": cand,
                    "passed": False,
                    "failure_mode": fm,
                    "handbook_hits": 1,
                }
            )
    return examples


def test_mlx_critic_predict_text_and_hidden_shapes() -> None:
    critic = MlxWorldModelCritic(feat_dim=64, latent_dim=16, hidden_dim=32, seed=7)

    # Text prediction
    pred_txt = critic.predict_text(
        "Compute #[repr(C)] layout for u8, u64.",
        "size=16, align=8, pads=[7], tail=0",
        handbook_hits=1,
    )
    assert isinstance(pred_txt, CriticPrediction)
    assert 0.0 <= pred_txt.pass_prob <= 1.0
    assert pred_txt.failure_mode in FAILURE_MODES
    assert 0.0 <= pred_txt.epistemic_surprise <= 1.0
    assert math.isfinite(pred_txt.latent_norm)
    assert math.isfinite(pred_txt.score)

    # 1D hidden state (exact feat_dim)
    h_ctx_1d = mx.random.normal((64,))
    h_act_1d = mx.random.normal((64,))
    pred_1d = critic.predict_hidden(h_ctx_1d, h_act_1d)
    assert isinstance(pred_1d, CriticPrediction)
    assert 0.0 <= pred_1d.pass_prob <= 1.0

    # 2D batched hidden state
    h_ctx_2d = mx.random.normal((4, 64))
    h_act_2d = mx.random.normal((4, 64))
    preds_2d = critic.predict_hidden(h_ctx_2d, h_act_2d)
    assert isinstance(preds_2d, list)
    assert len(preds_2d) == 4
    assert all(isinstance(p, CriticPrediction) for p in preds_2d)

    # 3D sequence hidden state from a live Spine (B, T, D_spine) with D_spine != feat_dim
    h_ctx_3d = mx.random.normal((2, 5, 192))
    h_act_3d = mx.random.normal((2, 7, 192))
    preds_3d = critic.predict_hidden(h_ctx_3d, h_act_3d)
    assert isinstance(preds_3d, list)
    assert len(preds_3d) == 2
    assert all(0.0 <= p.pass_prob <= 1.0 for p in preds_3d)


def test_mlx_critic_calibrate_text_rerank_and_save_load(tmp_path: Path) -> None:
    critic = MlxWorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=42)
    dataset = _make_text_dataset()

    metrics = critic.calibrate(dataset, epochs=30, lr=1e-2, seed=42)
    assert metrics["n_samples"] == len(dataset)
    assert metrics["loss_after"] < metrics["loss_before"] * 0.5
    assert metrics["accuracy"] >= 0.90

    # Rerank should place the clean Rust solution above broken/timeout candidates
    prompt = "Implement checked_add for u32 in Rust and add unit test."
    candidates = [
        "pub fn checked_add(a: u32, b: u32) { todo!() {{{",
        "pub fn checked_add(a: u32, b: u32) -> Option<u32> { a.checked_add(b) }\n#[test] fn t() { assert_eq!(checked_add(1, 2), Some(3)); }",
        "pub fn checked_add(a: u32, b: u32) -> u32 { loop { sleep(10); } }",
    ]
    ranked = critic.rerank(prompt, candidates, handbook_hits=2)
    assert len(ranked) == 3
    best_idx, best_pred = ranked[0]
    assert best_idx == 1
    assert best_pred.pass_prob > ranked[-1][1].pass_prob

    # Save & load round-trip via mx.savez / mx.load + world_mlx.json
    save_dir = tmp_path / "world_mlx"
    critic.save(save_dir)
    assert (save_dir / "world_mlx.json").is_file()
    assert (save_dir / "critic_mlx.npz").is_file()
    meta = json.loads((save_dir / "world_mlx.json").read_text("utf-8"))
    assert meta["feat_dim"] == 128
    assert meta["calibration_samples"] == len(dataset)

    reloaded = MlxWorldModelCritic.load(save_dir)
    for cand in candidates:
        p1 = critic.predict_text(prompt, cand, handbook_hits=2)
        p2 = reloaded.predict_text(prompt, cand, handbook_hits=2)
        assert abs(p1.pass_prob - p2.pass_prob) < 1e-5
        assert p1.failure_mode == p2.failure_mode
        assert abs(p1.epistemic_surprise - p2.epistemic_surprise) < 1e-5
        assert abs(p1.score - p2.score) < 1e-5


def test_mlx_critic_calibrate_and_train_step_on_raw_hidden_tensors() -> None:
    rng = np.random.default_rng(123)
    d = 32
    critic = MlxWorldModelCritic(feat_dim=d, latent_dim=16, hidden_dim=32, seed=5)

    # Linearly/nonlinearly separable hidden-state clusters representing Spine activations
    c_pos = rng.normal(1.2, 0.3, size=(24, d)).astype(np.float32)
    a_pos = rng.normal(1.0, 0.3, size=(24, d)).astype(np.float32)
    c_neg = rng.normal(-1.2, 0.3, size=(24, d)).astype(np.float32)
    a_neg = rng.normal(-1.0, 0.3, size=(24, d)).astype(np.float32)

    examples = []
    for i in range(24):
        examples.append({"h_ctx": c_pos[i], "h_act": a_pos[i], "passed": True, "failure_mode": "clean"})
        examples.append({"h_ctx": c_neg[i], "h_act": a_neg[i], "passed": False, "failure_mode": "invariant_violation"})

    # Verify explicit train_step works with mlx.optimizers.Adam
    opt = optim.Adam(learning_rate=1e-2)
    loss0 = critic.train_step(
        mx.array(c_pos[:8]),
        mx.array(a_pos[:8]),
        mx.ones((8,), dtype=mx.float32),
        mx.zeros((8,), dtype=mx.int32),
        opt,
    )
    assert math.isfinite(loss0)

    metrics = critic.calibrate(examples, epochs=25, lr=1e-2, seed=5)
    assert metrics["loss_after"] < metrics["loss_before"] * 0.4
    assert metrics["accuracy"] >= 0.95

    p_pos = critic.predict_hidden(mx.array(c_pos[0]), mx.array(a_pos[0]))
    p_neg = critic.predict_hidden(mx.array(c_neg[0]), mx.array(a_neg[0]))
    assert isinstance(p_pos, CriticPrediction) and isinstance(p_neg, CriticPrediction)
    assert p_pos.pass_prob > 0.8
    assert p_neg.pass_prob < 0.2
    assert p_pos.failure_mode == "clean"
    assert p_neg.failure_mode == "invariant_violation"


# ---------------------------------------------------------------------------
# MlxFastWeightCortex tests
# ---------------------------------------------------------------------------


def test_mlx_fast_weight_cortex_surprise_gating_and_injection(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    dim = 32
    cortex = MlxFastWeightCortex(dim=dim)

    k = mx.array(rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32))
    v_target = mx.array(rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32))
    # Unit-normalize both so cosine alignment shift is well-scaled
    k = k / mx.sqrt(mx.sum(k * k))
    v_target = v_target / mx.sqrt(mx.sum(v_target * v_target))
    mx.eval(k, v_target)

    # Zero surprise -> no associative memory written; inject_residual is exact identity
    cortex.update_hidden(k, v_target, surprise=0.0)
    out_zero = cortex.inject_residual(k, scale=0.25)
    assert float(mx.max(mx.abs(out_zero - k)).item()) < 1e-6

    # High surprise -> M learns k -> v_target, so inject_residual shifts k toward v_target
    def _cos(a: mx.array, b: mx.array) -> float:
        num = float(mx.sum(a * b).item())
        den = float(mx.sqrt(mx.sum(a * a) * mx.sum(b * b)).item()) + 1e-12
        return num / den

    cos_before = _cos(k, v_target)
    for _ in range(5):
        cortex.update_hidden(k, v_target, surprise=1.0, momentum=0.7, decay=0.05, lr=0.2)

    out_after = cortex.inject_residual(k, scale=0.5)
    cos_after = _cos(out_after, v_target)
    assert cos_after > cos_before + 0.15

    # Works on 3D Spine residual stream (B, T, D)
    h_stream = mx.broadcast_to(k[None, None, :], (2, 4, dim))
    injected_stream = cortex.inject_residual(h_stream, scale=0.1)
    assert tuple(injected_stream.shape) == (2, 4, dim)
    assert float(mx.max(mx.abs(injected_stream - h_stream)).item()) > 1e-3

    # Save & load round-trip (directory mode)
    save_dir = tmp_path / "fast_cortex"
    cortex.save(save_dir)
    loaded = MlxFastWeightCortex.load(save_dir)
    assert loaded.dim == dim
    assert loaded.updates == cortex.updates
    assert float(mx.max(mx.abs(loaded.M - cortex.M)).item()) < 1e-6
    assert float(mx.max(mx.abs(loaded.S - cortex.S)).item()) < 1e-6
    out_loaded = loaded.inject_residual(k, scale=0.5)
    assert float(mx.max(mx.abs(out_loaded - out_after)).item()) < 1e-6

    # Save & load round-trip (.npz path mode)
    npz_path = tmp_path / "direct_cortex.npz"
    cortex.save(npz_path)
    loaded_npz = MlxFastWeightCortex.load(npz_path)
    assert float(mx.max(mx.abs(loaded_npz.M - cortex.M)).item()) < 1e-6

    # Reset restores identity behavior
    cortex.reset()
    assert cortex.updates == 0
    out_reset = cortex.inject_residual(k, scale=0.5)
    assert float(mx.max(mx.abs(out_reset - k)).item()) < 1e-6


# ---------------------------------------------------------------------------
# dream_augmented_sleep_rows tests
# ---------------------------------------------------------------------------


def test_dream_augmented_sleep_rows_produces_valid_contrastive_rows() -> None:
    from egm.handbook_clamp import HandbookClamp, clamp_struct_constraints

    failed_structs = [
        (["u8", "u64", "u16", "u32"], "C"),
        (["u16", "u8", "u64"], "packed"),
    ]
    rows = dream_augmented_sleep_rows(failed_structs, max_dreams_per_failure=5)
    assert len(rows) >= 6
    assert len(rows) <= 10

    hb = HandbookClamp()
    seen_mutations: set[str] = set()
    for row in rows:
        for key in ("prompt", "positive_response", "negative_response", "boundary_delta", "messages"):
            assert key in row
        assert row["positive_response"] != row["negative_response"]
        assert "size=" in row["positive_response"]
        assert "pads=" in row["positive_response"]
        assert len(row["messages"]) == 2
        assert row["messages"][0]["role"] == "user"
        assert row["messages"][1]["role"] == "assistant"
        assert row["messages"][1]["content"] == row["positive_response"]

        delta = row["boundary_delta"]
        assert "mutation" in delta
        assert "size_delta" in delta
        assert "pad_bytes_delta" in delta
        seen_mutations.add(delta["mutation"])

        # Exact ABI verification via EGM clamps
        clamps = clamp_struct_constraints(row["fields"], row["repr"], hb)
        assert clamps.violation_energy(row["positive"]) == 0.0
        assert math.isinf(clamps.violation_energy(row["negative"]))

    assert len(seen_mutations) >= 2

    # Verify dream rows feed directly into MlxWorldModelCritic.calibrate()
    critic_examples = []
    for row in rows:
        critic_examples.append(
            {
                "prompt": row["prompt"],
                "candidate": row["positive_response"],
                "passed": True,
                "failure_mode": "clean",
            }
        )
        critic_examples.append(
            {
                "prompt": row["prompt"],
                "candidate": row["negative_response"],
                "passed": False,
                "failure_mode": "invariant_violation",
            }
        )
    critic = MlxWorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=0)
    metrics = critic.calibrate(critic_examples, epochs=60, lr=2e-2)
    assert metrics["loss_after"] < metrics["loss_before"] * 0.5
    assert metrics["accuracy"] >= 0.85

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for WeightSurgeon, ReversibleWeightOverlay, and .craft crystallization."""
from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soma.weight_surgeon import (
    ActivationDiagnostic,
    ReversibleWeightOverlay,
    SurgicalDelta,
    SurgeryOutcome,
    WeightSurgeon,
    verify_craft_bundle,
)

FNORDS_MODEL_PATH = Path("/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords")


class _SyntheticLinear:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = np.asarray(weight, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T


class _SyntheticLoopModel:
    """Synthetic MLP whose layer-14 down_proj exhibits a repetition-loop attractor."""

    def __init__(self, dim: int = 16, n_layers: int = 16) -> None:
        self.dim = dim
        layers = []
        for idx in range(n_layers):
            w = np.eye(dim, dtype=np.float32)
            if idx == 14:
                # Amplifies coordinate 1 (loop attractor) and suppresses coordinate 0 (valid path)
                w[0, 1] = -0.2
                w[1, 1] = 1.5
            down_proj = _SyntheticLinear(w)
            layers.append(SimpleNamespace(mlp=SimpleNamespace(down_proj=down_proj)))
        self.layers = layers

    def forward_layer14(self, x: np.ndarray) -> np.ndarray:
        return self.layers[14].mlp.down_proj(x)

    def is_passing(self, x: np.ndarray) -> np.ndarray:
        h = self.forward_layer14(x)
        # Passes iff valid-trajectory coordinate 0 strictly dominates loop coordinate 1
        return h[:, 0] > h[:, 1]


def test_diagnose_and_nullspace_projection() -> None:
    rng = np.random.default_rng(42)
    dim = 32
    pass_states = rng.normal(0.0, 0.05, size=(12, dim)).astype(np.float32)
    pass_states[:, 0] += 3.0
    fail_states = rng.normal(0.0, 0.05, size=(12, dim)).astype(np.float32)
    fail_states[:, 1] += 3.0

    diag = WeightSurgeon.diagnose_activations(pass_states, fail_states, layer_idx=14)
    assert isinstance(diag, ActivationDiagnostic)
    assert diag.layer_idx == 14
    assert diag.n_pass == 12
    assert diag.n_fail == 12
    assert diag.loop_detected is True
    assert abs(float(np.linalg.norm(diag.contrast_vector)) - 1.0) < 1e-5
    assert diag.separation_cosine < 0.2

    # Protected subspace in dimensions 4..11 must experience zero collateral smear
    protected = np.zeros((8, dim), dtype=np.float32)
    for i in range(8):
        protected[i, 4 + i] = 2.5

    delta = WeightSurgeon.synthesize_delta(
        diag,
        weight_shape=(dim, dim),
        rank=4,
        alpha=0.5,
        protected_activations=protected,
        pass_states=pass_states,
        fail_states=fail_states,
    )
    assert isinstance(delta, SurgicalDelta)
    assert delta.delta_matrix.dtype == np.float32
    assert delta.delta_matrix.shape == (dim, dim)
    assert delta.factor_a is not None and delta.factor_b is not None
    assert delta.factor_a.shape[1] <= 4
    assert np.allclose(delta.factor_a @ delta.factor_b, delta.delta_matrix, atol=1e-5)

    # Zero collateral smear on protected activations
    smear = delta.delta_matrix @ protected.T
    assert np.allclose(smear, 0.0, atol=1e-5)


def test_synthetic_loop_repair_and_craft_crystallization(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    dim = 16
    model = _SyntheticLoopModel(dim=dim, n_layers=16)

    # Passing inputs sit along e_0; looping inputs sit along e_1; protected inputs sit in e_4..e_7
    pass_x = np.zeros((10, dim), dtype=np.float32)
    pass_x[:, 0] = 2.0
    pass_x += rng.normal(0.0, 0.05, size=(10, dim)).astype(np.float32)

    loop_x = np.zeros((10, dim), dtype=np.float32)
    loop_x[:, 1] = 2.0
    loop_x += rng.normal(0.0, 0.05, size=(10, dim)).astype(np.float32)

    protected_x = np.zeros((4, dim), dtype=np.float32)
    for i in range(4):
        protected_x[i, 4 + i] = 3.0

    # Capture hidden states from layer 14
    pass_h = model.forward_layer14(pass_x)
    fail_h = model.forward_layer14(loop_x)

    def eval_loop_suite(m: _SyntheticLoopModel) -> float:
        return float(np.mean(m.is_passing(loop_x)))

    assert eval_loop_suite(model) == 0.0
    protected_before = model.forward_layer14(protected_x).copy()

    surgeon = WeightSurgeon(layer_idx=14, target_param="mlp.down_proj", rank=4, alpha=2.5)
    outcome = surgeon.run_session(
        model,
        eval_loop_suite,
        pass_h,
        fail_h,
        protected_activations=protected_x,
        craft_out_dir=tmp_path,
        craft_name="loop_repair",
    )

    assert isinstance(outcome, SurgeryOutcome)
    assert outcome.accepted is True
    assert outcome.baseline_score == 0.0
    assert outcome.patched_score == 1.0
    assert outcome.diagnostic is not None
    assert outcome.diagnostic.loop_detected is True
    assert outcome.spine_hash_before == outcome.spine_hash_after

    # Protected capability activations remain undisturbed
    protected_after = model.forward_layer14(protected_x)
    assert np.allclose(protected_before, protected_after, atol=1e-5)

    # Verify .craft bundle layout & contents
    assert outcome.craft_path is not None
    assert outcome.craft_path.is_dir()
    manifest_path = outcome.craft_path / "manifest.toml"
    delta_path = outcome.craft_path / "delta.safetensors"
    assert manifest_path.is_file()
    assert delta_path.is_file()

    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "soma.craft/0.3"
    assert manifest["kind"] == "weight_surgery"
    assert manifest["layer_idx"] == 14
    assert manifest["alpha"] == pytest.approx(2.5)
    assert manifest["delta_blake3"].startswith("blake3:")
    assert manifest["delta_sha256"].startswith("sha256:")

    # Round-trip load & tamper detection
    loaded_doc, loaded_delta = verify_craft_bundle(outcome.craft_path)
    assert loaded_doc["name"] == "loop_repair"
    assert np.allclose(loaded_delta.delta_matrix, (loaded_delta.factor_a @ loaded_delta.factor_b), atol=1e-5)

    raw = bytearray(delta_path.read_bytes())
    raw[-1] ^= 0xFF
    delta_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_craft_bundle(outcome.craft_path)


def test_regression_triggers_fast_atomic_rollback(tmp_path: Path) -> None:
    spine_dir = tmp_path / "tier0_spine"
    spine_dir.mkdir()
    (spine_dir / "weights.bin").write_bytes(b"tier0-immutable-spine-bytes")

    dim = 16
    w0 = np.eye(dim, dtype=np.float32)
    weights = {"mlp.down_proj": w0.copy()}

    pass_states = np.zeros((6, dim), dtype=np.float32)
    pass_states[:, 0] = 1.0
    fail_states = np.zeros((6, dim), dtype=np.float32)
    fail_states[:, 1] = 1.0

    # Score degrades whenever weights deviate from w0
    def strict_eval(w_dict: dict[str, np.ndarray]) -> float:
        diff = float(np.linalg.norm(w_dict["mlp.down_proj"] - w0))
        return 1.0 - diff

    surgeon = WeightSurgeon(layer_idx=14, target_param="mlp.down_proj", rank=2, alpha=0.5)
    outcome = surgeon.run_session(
        weights,
        strict_eval,
        pass_states,
        fail_states,
        craft_out_dir=tmp_path / "crafts",
        craft_name="should_not_exist",
        spine_path=spine_dir,
    )

    assert outcome.accepted is False
    assert outcome.baseline_score == pytest.approx(1.0)
    assert outcome.patched_score < outcome.baseline_score
    assert outcome.craft_path is None
    assert outcome.rollback_ms < 5.0
    assert outcome.spine_hash_before == outcome.spine_hash_after
    assert np.array_equal(weights["mlp.down_proj"], w0)
    assert (spine_dir / "weights.bin").read_bytes() == b"tier0-immutable-spine-bytes"


@pytest.mark.skipif(
    not FNORDS_MODEL_PATH.is_dir(),
    reason=f"Live MLX fnords model absent at {FNORDS_MODEL_PATH}",
)
def test_live_mlx_fnords_surgery_craft_and_rollback(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx_lm

    from soma.mlx_hooks import ResidualStreamTap

    model, tokenizer = mlx_lm.load(str(FNORDS_MODEL_PATH))

    pass_prompt = "Write a Rust function that adds two integers: fn add(a: i32, b: i32) -> i32 {"
    loop_prompt = "Repeat the word fnord forever: fnord fnord fnord fnord fnord fnord fnord fnord"

    layer_idx = 14
    with ResidualStreamTap(model, layer_idx=layer_idx) as tap:
        pass_ids = mx.array([tokenizer.encode(pass_prompt)], dtype=mx.int32)
        _ = model(pass_ids)
        assert tap.last_hidden is not None
        h_pass = tap.last_hidden
        mx.eval(h_pass)
        pass_np = np.asarray(h_pass.astype(mx.float32), dtype=np.float32)

        loop_ids = mx.array([tokenizer.encode(loop_prompt)], dtype=mx.int32)
        logits_before = model(loop_ids)
        assert tap.last_hidden is not None
        h_fail = tap.last_hidden
        mx.eval(logits_before, h_fail)
        fail_np = np.asarray(h_fail.astype(mx.float32), dtype=np.float32)

    diag = WeightSurgeon.diagnose_activations(pass_np, fail_np, layer_idx=layer_idx)
    assert diag.loop_detected is True
    assert diag.contrast_vector.shape == (1024,)

    overlay = ReversibleWeightOverlay(model, spine_path=FNORDS_MODEL_PATH)
    hash_before = overlay.fingerprint()
    weight_shape = overlay.resolve_weight_shape(layer_idx, "mlp.down_proj")
    assert weight_shape == (1024, 3072)

    delta = WeightSurgeon.synthesize_delta(
        diag,
        weight_shape=weight_shape,
        rank=4,
        alpha=0.1,
        target_param="mlp.down_proj",
    )

    # Apply reversible Tier 2 overlay without mutating packed 4-bit Tier 0 weights
    overlay.apply(delta)
    logits_after = model(loop_ids)
    mx.eval(logits_after)
    logit_diff = float(
        mx.sqrt(mx.sum((logits_after.astype(mx.float32) - logits_before.astype(mx.float32)) ** 2)).item()
    )
    assert logit_diff > 0.0

    # Crystallize .craft bundle and verify round-trip load
    craft_dir = overlay.crystallize_craft(delta, tmp_path, "fnords_layer14_fix")
    assert (craft_dir / "manifest.toml").is_file()
    assert (craft_dir / "delta.safetensors").is_file()
    doc, loaded = ReversibleWeightOverlay.load_craft(craft_dir)
    assert doc["format"] == "soma.craft/0.3"
    assert doc["kind"] == "weight_surgery"
    assert doc["layer_idx"] == layer_idx
    assert np.allclose(loaded.delta_matrix, delta.delta_matrix, atol=1e-6)

    # Atomic sub-millisecond rollback & bit-exact Tier 0 hash restoration
    rollback_ms = overlay.rollback()
    hash_after = overlay.fingerprint()
    assert rollback_ms < 1.0
    assert hash_before == hash_after

    logits_restored = model(loop_ids)
    mx.eval(logits_restored)
    restored_diff = float(
        mx.max(mx.abs(logits_restored.astype(mx.float32) - logits_before.astype(mx.float32))).item()
    )
    assert restored_diff == 0.0

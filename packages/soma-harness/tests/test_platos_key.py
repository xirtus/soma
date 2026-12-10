# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Plato's Key cross-Spine alignment (soma.platos_key)."""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from soma.platos_key import DEFAULT_ANCHOR_PROMPTS, PlatosKey

SOURCE_SPINE_DIR = Path("/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords")
TARGET_SPINE_DIR = Path("/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-1.7B-4bit-fnords")
BOTH_SPINES_PRESENT = SOURCE_SPINE_DIR.is_dir() and TARGET_SPINE_DIR.is_dir()


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    a_n = np.linalg.norm(a_f, axis=-1, keepdims=True)
    b_n = np.linalg.norm(b_f, axis=-1, keepdims=True)
    return float(np.mean(np.sum(a_f * b_f, axis=-1) / np.maximum(a_n * b_n, 1e-12)[:, 0]))


def test_default_anchor_prompts_count_and_uniqueness() -> None:
    assert len(DEFAULT_ANCHOR_PROMPTS) == 24
    assert len(set(DEFAULT_ANCHOR_PROMPTS)) == 24
    assert all(isinstance(p, str) and len(p.strip()) > 10 for p in DEFAULT_ANCHOR_PROMPTS)


@pytest.mark.parametrize("flip_reflection", [False, True])
def test_same_dim_orthogonal_procrustes_recovery(flip_reflection: bool) -> None:
    """Recovers an exact rotated and reflected space with >0.999 cosine similarity."""
    rng = np.random.default_rng(7)
    dim = 64
    n_train = 160
    n_test = 40

    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    if flip_reflection:
        # One of (q, q_flipped) is guaranteed to be a reflection (det = -1) in O(D).
        q[:, 0] *= -1.0

    src_offset = rng.standard_normal(dim) * 0.5
    tgt_offset = rng.standard_normal(dim) * 0.8

    x_all = rng.standard_normal((n_train + n_test, dim)) + src_offset
    y_all = (x_all - src_offset) @ q + tgt_offset

    key = PlatosKey.fit(
        x_all[:n_train],
        y_all[:n_train],
        source_spine="spine-v1-64",
        target_spine="spine-v2-64",
        method="auto",
    )

    assert key.method == "procrustes"
    assert key.source_dim == dim
    assert key.target_dim == dim
    assert key.weight.dtype == np.float32
    assert key.train_cosine > 0.999
    assert key.val_cosine > 0.999

    # Weight matrix is orthogonal and norm-preserving on centered inputs.
    w64 = key.weight.astype(np.float64)
    assert np.allclose(w64.T @ w64, np.eye(dim), atol=1e-4)

    translated_test = key.translate(x_all[n_train:])
    assert translated_test.dtype == np.float32
    assert translated_test.shape == (n_test, dim)
    assert _cosine_mean(translated_test, y_all[n_train:]) > 0.999

    centered_in = x_all[n_train:] - key.source_mean
    centered_out = translated_test - key.target_mean
    assert np.allclose(
        np.linalg.norm(centered_out, axis=-1),
        np.linalg.norm(centered_in, axis=-1),
        rtol=1e-4,
    )


def test_cross_dim_ridge_alignment_and_roundtrip(tmp_path: Path) -> None:
    """Fits 1024 -> 2048 ridge alignment (>0.95 held-out cosine) and bit-exact save/load."""
    rng = np.random.default_rng(42)
    source_dim = 1024
    target_dim = 2048
    n_train = 1400
    n_test = 128

    true_proj = rng.standard_normal((source_dim, target_dim)) / np.sqrt(source_dim)
    src_mean_true = rng.standard_normal(source_dim) * 0.25
    tgt_mean_true = rng.standard_normal(target_dim) * 0.40

    x_train = rng.standard_normal((n_train, source_dim)) + src_mean_true
    y_train = (
        (x_train - src_mean_true) @ true_proj
        + tgt_mean_true
        + rng.standard_normal((n_train, target_dim)) * 0.03
    )

    x_test = rng.standard_normal((n_test, source_dim)) + src_mean_true
    y_test = (
        (x_test - src_mean_true) @ true_proj
        + tgt_mean_true
        + rng.standard_normal((n_test, target_dim)) * 0.03
    )

    key = PlatosKey.fit(
        x_train,
        y_train,
        source_spine="Qwen3-0.6B-4bit-fnords",
        target_spine="Qwen3-1.7B-4bit-fnords",
        method="auto",
        ridge_lambda=1e-2,
    )

    assert key.method == "ridge"
    assert key.source_dim == source_dim
    assert key.target_dim == target_dim
    assert key.val_cosine > 0.95

    pred_test = key.translate(x_test)
    assert pred_test.shape == (n_test, target_dim)
    assert _cosine_mean(pred_test, y_test) > 0.95

    # Check 1D and 3D translation shapes plus organ/JEPA/VSA bundle translation.
    assert key.translate(x_test[0]).shape == (target_dim,)
    assert key.translate(x_test[:8].reshape(2, 4, source_dim)).shape == (2, 4, target_dim)

    bundle = {
        "jepa_latents": x_test[:6].astype(np.float32),
        "vsa_prototype": x_test[0].astype(np.float32),
        "auxiliary_bias": np.ones((16,), dtype=np.float32),
    }
    translated_bundle = key.translate_organ_bundle(bundle)
    assert translated_bundle["jepa_latents"].shape == (6, target_dim)
    assert translated_bundle["vsa_prototype"].shape == (target_dim,)
    assert np.array_equal(translated_bundle["auxiliary_bias"], bundle["auxiliary_bias"])
    assert np.allclose(translated_bundle["vsa_prototype"], pred_test[0], atol=1e-5)

    # Save / load round-trip bit-exact equality.
    out_dir = tmp_path / "platos_key_1024_2048"
    saved_dir = key.save(out_dir)
    assert saved_dir == out_dir
    assert (out_dir / "platos_key.safetensors").is_file()
    assert (out_dir / "manifest.toml").is_file()

    manifest = tomllib.loads((out_dir / "manifest.toml").read_text(encoding="utf-8"))
    assert manifest["format"] == "soma.platos_key/0.1"
    assert manifest["source_spine"] == "Qwen3-0.6B-4bit-fnords"
    assert manifest["target_spine"] == "Qwen3-1.7B-4bit-fnords"
    assert manifest["source_dim"] == source_dim
    assert manifest["target_dim"] == target_dim
    assert len(manifest["weights_sha256"]) == 64

    loaded = PlatosKey.load(out_dir)
    assert loaded.source_spine == key.source_spine
    assert loaded.target_spine == key.target_spine
    assert loaded.source_dim == key.source_dim
    assert loaded.target_dim == key.target_dim
    assert loaded.method == key.method
    assert loaded.train_cosine == pytest.approx(key.train_cosine, rel=0.0, abs=1e-12)
    assert loaded.val_cosine == pytest.approx(key.val_cosine, rel=0.0, abs=1e-12)
    assert np.array_equal(loaded.weight, key.weight)
    assert np.array_equal(loaded.source_mean, key.source_mean)
    assert np.array_equal(loaded.target_mean, key.target_mean)
    assert np.array_equal(loaded.translate(x_test), pred_test)

    # Corrupting weights triggers SHA-256 verification failure.
    weights_bytes = bytearray((out_dir / "platos_key.safetensors").read_bytes())
    weights_bytes[-1] ^= 0xFF
    (out_dir / "platos_key.safetensors").write_bytes(bytes(weights_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PlatosKey.load(out_dir)


def test_dual_ridge_matches_primal_when_n_less_than_dim() -> None:
    """Dual Woodbury ridge solution matches primal ridge when n_anchors < source_dim."""
    rng = np.random.default_rng(123)
    n_anchors = 24
    source_dim = 128
    target_dim = 256

    x = rng.standard_normal((n_anchors, source_dim))
    proj = rng.standard_normal((source_dim, target_dim)) / np.sqrt(source_dim)
    y = x @ proj

    key = PlatosKey.fit(
        x,
        y,
        source_spine="small-src",
        target_spine="small-tgt",
        method="ridge",
        ridge_lambda=1e-2,
        val_fraction=0.0,
    )

    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    w_primal = np.linalg.solve(xc.T @ xc + 1e-2 * np.eye(source_dim), xc.T @ yc)
    assert np.allclose(key.weight, w_primal.astype(np.float32), atol=1e-4)


@pytest.mark.skipif(
    not BOTH_SPINES_PRESENT,
    reason="local Qwen3-0.6B-4bit-fnords and Qwen3-1.7B-4bit-fnords Spines not present",
)
def test_live_cross_spine_qwen3_alignment(tmp_path: Path) -> None:
    """Extracts live h_mid on DEFAULT_ANCHOR_PROMPTS from Qwen3-0.6B and Qwen3-1.7B."""
    import mlx.core as mx
    import mlx_lm

    from soma.mlx_hooks import ResidualStreamTap

    def _extract_h_mid(model_dir: Path) -> np.ndarray:
        model, tokenizer = mlx_lm.load(str(model_dir))
        vectors: list[np.ndarray] = []
        with ResidualStreamTap(model) as tap:
            for prompt in DEFAULT_ANCHOR_PROMPTS:
                token_ids = tokenizer.encode(prompt)
                if not token_ids:
                    token_ids = [0]
                input_ids = mx.array([token_ids], dtype=mx.int32)
                _ = model(input_ids)
                assert tap.last_hidden is not None
                pooled = mx.mean(tap.last_hidden.astype(mx.float32)[0], axis=0)
                mx.eval(pooled)
                vectors.append(np.array(pooled, dtype=np.float32))
        return np.stack(vectors, axis=0)

    src_h_mid = _extract_h_mid(SOURCE_SPINE_DIR)
    tgt_h_mid = _extract_h_mid(TARGET_SPINE_DIR)

    assert src_h_mid.shape == (24, 1024)
    assert tgt_h_mid.shape == (24, 2048)

    # Fit on first 18 prompts and evaluate held-out alignment on last 6 prompts vs random baseline.
    split = 18
    cv_key = PlatosKey.fit(
        src_h_mid[:split],
        tgt_h_mid[:split],
        source_spine="Qwen3-0.6B-4bit-fnords",
        target_spine="Qwen3-1.7B-4bit-fnords",
        method="auto",
        ridge_lambda=1e-2,
        val_fraction=0.0,
    )
    assert cv_key.method == "ridge"

    val_src = src_h_mid[split:]
    val_tgt = tgt_h_mid[split:]
    val_pred = cv_key.translate(val_src)
    heldout_cosine = _cosine_mean(val_pred, val_tgt)

    # Compare against both a pure random linear projection and a mean-shifted random projection.
    rng = np.random.default_rng(0)
    rand_weight = rng.standard_normal((1024, 2048)).astype(np.float32)
    rand_weight *= float(np.linalg.norm(cv_key.weight) / np.linalg.norm(rand_weight))
    rand_linear_pred = val_src @ rand_weight
    rand_shifted_pred = ((val_src - cv_key.source_mean) @ rand_weight) + cv_key.target_mean

    random_linear_cosine = _cosine_mean(rand_linear_pred, val_tgt)
    random_shifted_cosine = _cosine_mean(rand_shifted_pred, val_tgt)

    # Verify centered geometry alignment (subtracting Spine mean direction) and total cosine.
    centered_heldout = _cosine_mean(val_pred - cv_key.target_mean, val_tgt - cv_key.target_mean)
    centered_random = _cosine_mean(rand_shifted_pred - cv_key.target_mean, val_tgt - cv_key.target_mean)

    assert heldout_cosine > random_linear_cosine + 0.50
    assert heldout_cosine > random_shifted_cosine
    assert heldout_cosine > 0.95
    assert centered_heldout > centered_random + 0.15
    assert centered_heldout > 0.20

    # Fit full 24-prompt key and verify save/load round-trip bit-exactness.
    full_key = PlatosKey.fit(
        src_h_mid,
        tgt_h_mid,
        source_spine="Qwen3-0.6B-4bit-fnords",
        target_spine="Qwen3-1.7B-4bit-fnords",
        method="auto",
        ridge_lambda=1e-2,
    )
    assert full_key.val_cosine > 0.90
    assert full_key.train_cosine > 0.95

    key_dir = tmp_path / "qwen3_06b_to_17b_key"
    full_key.save(key_dir)
    reloaded = PlatosKey.load(key_dir)
    assert np.array_equal(reloaded.weight, full_key.weight)
    assert np.array_equal(reloaded.source_mean, full_key.source_mean)
    assert np.array_equal(reloaded.target_mean, full_key.target_mean)
    assert np.array_equal(reloaded.translate(val_src), full_key.translate(val_src))

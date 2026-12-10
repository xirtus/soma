"""Tests for Stage A Zero-GPU-Hour Teacher Surgery (``graft_teacher``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from mlx_recover.graft_teacher import (
    fold_teacher_layers,
    graft_teacher_checkpoint,
    init_atom_embeddings_from_teacher,
    ties_merge_tensors,
)


def _make_synthetic_teacher(
    num_layers: int = 24,
    hidden_size: int = 32,
    inter_size: int = 64,
    seed: int = 42,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    layers: list[dict[str, np.ndarray]] = []
    for layer_idx in range(num_layers):
        scale = 0.05 * (1.0 + 0.02 * layer_idx)
        layers.append(
            {
                "attn.q_proj.weight": rng.normal(0.0, scale, (hidden_size, hidden_size)).astype(np.float32),
                "attn.k_proj.weight": rng.normal(0.0, scale, (hidden_size, hidden_size)).astype(np.float32),
                "attn.v_proj.weight": rng.normal(0.0, scale, (hidden_size, hidden_size)).astype(np.float32),
                "attn.o_proj.weight": rng.normal(0.0, scale, (hidden_size, hidden_size)).astype(np.float32),
                "mlp.gate_proj.weight": rng.normal(0.0, scale, (inter_size, hidden_size)).astype(np.float32),
                "mlp.up_proj.weight": rng.normal(0.0, scale, (inter_size, hidden_size)).astype(np.float32),
                "mlp.down_proj.weight": rng.normal(0.0, scale, (hidden_size, inter_size)).astype(np.float32),
                "input_layernorm.weight": np.ones((hidden_size,), dtype=np.float32),
            }
        )
    return layers


def test_ties_merge_preserves_majority_sign_and_rejects_minority_cancellation() -> None:
    # 3 tensors agree on majority sign per coordinate, 1 tensor injects opposing minority noise,
    # plus tiny noisy coordinates that should be trimmed away.
    t0 = np.array([[2.0, -3.0, 0.01, 4.0, 1.5]], dtype=np.float32)
    t1 = np.array([[2.4, -2.6, -2.0, 3.6, 1.7]], dtype=np.float32)
    t2 = np.array([[1.6, -3.4, -2.2, 4.4, 1.3]], dtype=np.float32)
    t3 = np.array([[-1.9, 2.5, -1.8, -3.8, -1.2]], dtype=np.float32)

    merged = ties_merge_tensors([t0, t1, t2, t3], trim_fraction=0.2)

    assert merged.shape == t0.shape
    assert merged.dtype == np.float32

    # Coordinate 0: majority sign is +, aligned values [2.0, 2.4, 1.6] -> mean 2.0 (t3=-1.9 rejected).
    assert np.isclose(merged[0, 0], 2.0, atol=1e-5)
    # Coordinate 1: majority sign is -, aligned values [-3.0, -2.6, -3.4] -> mean -3.0 (t3=+2.5 rejected).
    assert np.isclose(merged[0, 1], -3.0, atol=1e-5)
    # Coordinate 2: t0's tiny 0.01 is trimmed (bottom 20% of 5 elements); aligned [-2.0, -2.2, -1.8] -> -2.0.
    assert np.isclose(merged[0, 2], -2.0, atol=1e-5)
    # Coordinate 3: majority sign is +, aligned [4.0, 3.6, 4.4] -> 4.0.
    assert np.isclose(merged[0, 3], 4.0, atol=1e-5)
    # Coordinate 4: majority sign is +, aligned [1.5, 1.7, 1.3] -> 1.5.
    assert np.isclose(merged[0, 4], 1.5, atol=1e-5)

    # Naive mean would suffer severe cancellation (e.g., coord 0 would be 1.025 instead of 2.0).
    naive_mean = np.mean(np.stack([t0, t1, t2, t3], axis=0), axis=0)
    assert abs(merged[0, 0]) > abs(naive_mean[0, 0]) * 1.5


def test_fold_teacher_layers_24_to_2_4_2_compression_and_shapes() -> None:
    teacher_layers = _make_synthetic_teacher(num_layers=24, hidden_size=32, inter_size=64)

    for method in ("ties", "mean", "svd_rank"):
        folded = fold_teacher_layers(
            teacher_layers,
            prelude_count=2,
            core_count=4,
            coda_count=2,
            method=method,
        )

        assert len(folded["prelude"]) == 2
        assert len(folded["core"]) == 4
        assert len(folded["coda"]) == 2

        stats = folded["stats"]
        assert stats["teacher_layers"] == 24
        assert stats["folded_layers"] == 8
        assert stats["middle_layers"] == 20
        assert stats["fold_factor"] == pytest.approx(5.0)
        assert stats["param_compression_ratio"] == pytest.approx(3.0)
        assert stats["param_compression_ratio"] > 2.5

        # Prelude and Coda preserve exact weights of teacher boundary layers.
        for i in range(2):
            for key, arr in teacher_layers[i].items():
                assert np.array_equal(folded["prelude"][i][key], arr)
        for i in range(2):
            for key, arr in teacher_layers[22 + i].items():
                assert np.array_equal(folded["coda"][i][key], arr)

        # Core preserves exact tensor keys and shapes.
        ref_layer = teacher_layers[0]
        for core_layer in folded["core"]:
            assert set(core_layer.keys()) == set(ref_layer.keys())
            for key, ref_arr in ref_layer.items():
                assert core_layer[key].shape == ref_arr.shape
                assert np.all(np.isfinite(core_layer[key]))


def test_init_atom_embeddings_from_teacher_multi_subword_and_decorrelation() -> None:
    rng = np.random.default_rng(123)
    teacher_vocab = 64
    hidden_dim = 16
    teacher_embed = rng.normal(0.0, 0.5, (teacher_vocab, hidden_dim)).astype(np.float32)

    subword_table: dict[str, list[int]] = {
        "usize": [3, 17],
        "CR3": [8, 29, 41],
        "0x1000": [1, 12, 24, 55],
        "mov": [5],
        "ret": [9, 14],
    }
    atom_symbols = {idx: sym for idx, sym in enumerate(subword_table.keys())}

    def encode_fn(symbol: str) -> list[int]:
        return subword_table[symbol]

    # Exact subword mean-pooling without orthogonalization.
    pooled = init_atom_embeddings_from_teacher(
        atom_symbols,
        teacher_embed,
        encode_fn,
        orthogonalize=False,
    )
    assert pooled.shape == (len(atom_symbols), hidden_dim)
    assert pooled.dtype == np.float32
    for atom_id, sym in atom_symbols.items():
        expected = np.mean(teacher_embed[subword_table[sym]], axis=0)
        assert np.allclose(pooled[atom_id], expected, atol=1e-6)

    # With SVD polar decorrelation: atoms are mutually orthogonal and scale-matched.
    decorrelated = init_atom_embeddings_from_teacher(
        atom_symbols,
        teacher_embed,
        encode_fn,
        orthogonalize=True,
    )
    assert decorrelated.shape == (len(atom_symbols), hidden_dim)
    norms = np.linalg.norm(decorrelated, axis=1)
    unit_rows = decorrelated / norms[:, None]
    cosine_gram = unit_rows @ unit_rows.T
    assert np.allclose(cosine_gram, np.eye(len(atom_symbols)), atol=1e-5)

    # Even when vocab_size > hidden_dim, embeddings remain finite and non-degenerate.
    many_atoms = {i: f"sym_{i}" for i in range(hidden_dim * 2)}
    many_embed = init_atom_embeddings_from_teacher(
        many_atoms,
        teacher_embed,
        lambda s: [int(s.split("_")[1]) % teacher_vocab, (int(s.split("_")[1]) * 7 + 3) % teacher_vocab],
        orthogonalize=True,
    )
    assert many_embed.shape == (hidden_dim * 2, hidden_dim)
    assert np.all(np.isfinite(many_embed))
    assert np.all(np.linalg.norm(many_embed, axis=1) > 0.05)


def test_graft_teacher_checkpoint_writes_valid_safetensors_and_manifest(tmp_path: Path) -> None:
    teacher_layers = _make_synthetic_teacher(num_layers=24, hidden_size=24, inter_size=48, seed=9)
    rng = np.random.default_rng(99)
    teacher_embed = rng.normal(0.0, 0.25, (100, 24)).astype(np.float32)

    subword_map = {
        "usize": [4, 19],
        "CR3": [11, 22, 33],
        "0x1000": [2, 15, 28, 77],
        "SYS_EXIT": [6, 31, 64],
    }
    atom_symbols = {i: sym for i, sym in enumerate(subword_map.keys())}

    out_dir = tmp_path / "graft_out"
    manifest = graft_teacher_checkpoint(
        teacher_layers,
        teacher_embed,
        atom_symbols,
        lambda sym: subword_map[sym],
        out_dir,
        method="ties",
    )

    ckpt_path = out_dir / "grafted_lt2_egm.safetensors"
    manifest_path = out_dir / "graft_manifest.json"
    assert ckpt_path.is_file()
    assert manifest_path.is_file()

    # Check manifest contents and SHA-256 digest.
    loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded_manifest == manifest
    assert manifest["architecture"] == "Soma-LT2-EGM"
    assert manifest["checkpoint_file"] == "grafted_lt2_egm.safetensors"
    expected_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert manifest["sha256"] == expected_sha
    assert manifest["egm"]["bridge_scale"] == 0.0
    assert manifest["compression"]["teacher_layers"] == 24
    assert manifest["compression"]["fold_factor"] == pytest.approx(5.0)
    assert manifest["compression"]["param_compression_ratio"] > 2.5

    # Load safetensors and inspect tensors.
    tensors = load_file(str(ckpt_path))
    assert "egm.bridge_scale" in tensors
    assert float(tensors["egm.bridge_scale"].item()) == 0.0
    assert tensors["embed.atom_embeddings"].shape == (len(atom_symbols), 24)

    for idx in range(2):
        assert f"prelude.{idx}.attn.q_proj.weight" in tensors
        assert f"coda.{idx}.attn.q_proj.weight" in tensors
    for idx in range(4):
        assert f"core.{idx}.attn.q_proj.weight" in tensors
        assert tensors[f"core.{idx}.attn.q_proj.weight"].shape == (24, 24)
    assert "core.4.attn.q_proj.weight" not in tensors


def test_graft_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one tensor"):
        ties_merge_tensors([])

    with pytest.raises(ValueError, match="trim_fraction"):
        ties_merge_tensors([np.ones((2, 2), dtype=np.float32)], trim_fraction=1.0)

    with pytest.raises(ValueError, match="Shape mismatch"):
        ties_merge_tensors([np.ones((2, 2)), np.ones((2, 3))])

    small_teacher = _make_synthetic_teacher(num_layers=6, hidden_size=8, inter_size=16)
    with pytest.raises(ValueError, match="Need at least 8 teacher layers"):
        fold_teacher_layers(small_teacher, prelude_count=2, core_count=4, coda_count=2)

    with pytest.raises(ValueError, match="contiguous"):
        init_atom_embeddings_from_teacher(
            {0: "usize", 2: "CR3"},
            np.ones((10, 8), dtype=np.float32),
            lambda s: [0],
        )

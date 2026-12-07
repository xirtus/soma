# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for soma.jepa_pack (soma.craft/0.3 kind = "predictor" packaging & verification)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import soma_contract as sc
from soma.jepa_pack import export_predictor_craft, load_predictor_craft


BASE_HASH = "blake3:" + "a" * 64
BASE_FAMILY = "blake3:" + "b" * 64


def _sample_weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    return {
        "predictor.proj.weight": rng.standard_normal((16, 32)).astype(np.float32),
        "predictor.proj.bias": rng.standard_normal((16,)).astype(np.float32),
        "predictor.head.weight": rng.standard_normal((8, 16)).astype(np.float16),
    }


def test_export_predictor_craft_valid_v03(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa-critic@0.1.0.craft"
    weights = _sample_weights()

    returned = export_predictor_craft(
        weights,
        out_dir,
        name="jepa-critic",
        version="0.1.0",
        base_model_id="mlx-community/Qwen3-0.6B-4bit",
        base_hash=BASE_HASH,
        base_family=BASE_FAMILY,
        description="JEPA latent state predictor",
    )
    assert returned == out_dir
    assert (out_dir / "craft.toml").is_file()
    assert (out_dir / "predictor" / "weights.safetensors").is_file()

    doc = sc.verify_craft_dir(out_dir, base_hash=BASE_HASH, allow_draft=True)
    assert doc["schema"] == "soma.craft/0.3"
    assert doc["kind"] == "predictor"
    assert doc["name"] == "jepa-critic"
    assert doc["version"] == "0.1.0"
    assert doc["base"]["model_id"] == "mlx-community/Qwen3-0.6B-4bit"
    assert doc["base"]["hash"] == BASE_HASH
    assert doc["base"]["family"] == BASE_FAMILY
    assert doc["runtime"] == {"id": "soma-rs-jepa", "version": "1"}
    assert doc["router"]["domains"] == ["rust", "systems"]
    assert doc["router"]["keywords"] == ["critic", "jepa", "predict"]
    assert [f["path"] for f in doc["files"]] == ["predictor/weights.safetensors"]
    assert doc["files"][0]["role"] == "weights"
    assert doc["files"][0]["hash"].startswith("blake3:")


def test_load_predictor_craft_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa-critic@0.1.0.craft"
    weights = _sample_weights()
    export_predictor_craft(
        weights,
        out_dir,
        name="jepa-critic",
        version="0.1.0",
        base_model_id="mlx-community/Qwen3-0.6B-4bit",
        base_hash=BASE_HASH,
    )

    doc, loaded = load_predictor_craft(out_dir, base_hash=BASE_HASH)
    assert doc["kind"] == "predictor"
    assert set(loaded.keys()) == set(weights.keys())
    for k, expected in weights.items():
        assert loaded[k].dtype == expected.dtype
        assert loaded[k].shape == expected.shape
        np.testing.assert_array_equal(loaded[k], expected)


def test_load_predictor_craft_catches_1byte_tamper(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa-critic@0.1.0.craft"
    export_predictor_craft(
        _sample_weights(),
        out_dir,
        name="jepa-critic",
        version="0.1.0",
        base_model_id="mlx-community/Qwen3-0.6B-4bit",
        base_hash=BASE_HASH,
    )

    weights_file = out_dir / "predictor" / "weights.safetensors"
    raw = bytearray(weights_file.read_bytes())
    raw[-1] ^= 0x01
    weights_file.write_bytes(bytes(raw))

    with pytest.raises(sc.ContractError, match="content does not match craft.toml"):
        load_predictor_craft(out_dir, base_hash=BASE_HASH)


def test_load_predictor_craft_rejects_wrong_base_hash(tmp_path: Path) -> None:
    out_dir = tmp_path / "jepa-critic@0.1.0.craft"
    export_predictor_craft(
        _sample_weights(),
        out_dir,
        name="jepa-critic",
        version="0.1.0",
        base_model_id="mlx-community/Qwen3-0.6B-4bit",
        base_hash=BASE_HASH,
    )

    wrong_base = "blake3:" + "f" * 64
    with pytest.raises(sc.ContractError, match="built for base"):
        load_predictor_craft(out_dir, base_hash=wrong_base)

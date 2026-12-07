# SPDX-License-Identifier: GPL-3.0-or-later
"""Packaging and verification for soma.craft/0.3 kind = "predictor" crafts."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

import soma_contract as sc

from .util import now


def export_predictor_craft(
    weights: dict[str, np.ndarray],
    out_dir: Path,
    *,
    name: str,
    version: str,
    base_model_id: str,
    base_hash: str,
    base_family: str | None = None,
    runtime_id: str = "soma-rs-jepa",
    runtime_version: str = "1",
    domains: Sequence[str] = ("rust", "systems"),
    keywords: Sequence[str] = ("critic", "jepa", "predict"),
    description: str = "",
) -> Path:
    """Package predictor weights as a verified soma.craft/0.3 kind = "predictor" directory.

    Writes ``predictor/weights.safetensors`` (data-only safetensors, zero pickle)
    and ``craft.toml`` with BLAKE3 file hashes, then verifies the directory via
    ``soma_contract.verify_craft_dir(..., allow_draft=True)``.
    """
    out_path = Path(out_dir)
    predictor_dir = out_path / "predictor"
    predictor_dir.mkdir(parents=True, exist_ok=True)

    tensors = {k: np.ascontiguousarray(np.asarray(v)) for k, v in weights.items()}
    weights_path = predictor_dir / "weights.safetensors"
    save_safetensors(tensors, str(weights_path))

    files = sc.build_craft_files(out_path)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"

    base: dict[str, Any] = {
        "model_id": base_model_id,
        "hash": base_hash,
    }
    if base_family is not None:
        base["family"] = base_family

    craft_doc: dict[str, Any] = {
        "schema": "soma.craft/0.3",
        "name": name,
        "version": version,
        "kind": "predictor",
        "description": description,
        "license": "Apache-2.0",
        "created_at": now(),
        "base": base,
        "runtime": {
            "id": runtime_id,
            "version": runtime_version,
        },
        "files": files,
    }

    router: dict[str, Any] = {}
    if domains:
        router["domains"] = list(domains)
    if keywords:
        router["keywords"] = list(keywords)
    if router:
        craft_doc["router"] = router

    (out_path / "craft.toml").write_text(tomli_w.dumps(craft_doc), encoding="utf-8")
    sc.verify_craft_dir(out_path, base_hash=base_hash, allow_draft=True)
    return out_path


def load_predictor_craft(
    craft_dir: Path,
    *,
    base_hash: str | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Verify a soma.craft/0.3 predictor craft and load its safetensors weights."""
    craft_path = Path(craft_dir)
    doc = sc.verify_craft_dir(craft_path, base_hash=base_hash, allow_draft=True)
    if doc.get("kind") != "predictor":
        raise sc.ContractError(f"{craft_path.name}: expected kind 'predictor', got {doc.get('kind')!r}")

    weight_files = [
        f["path"]
        for f in doc["files"]
        if f["path"].endswith(".safetensors") and f.get("role", "weights") == "weights"
    ]
    if not weight_files:
        raise sc.ContractError(f"{craft_path.name}: no .safetensors weight files declared in craft.toml")

    weights: dict[str, np.ndarray] = {}
    for rel in weight_files:
        weights.update(load_safetensors(str(craft_path / rel)))
    return doc, weights

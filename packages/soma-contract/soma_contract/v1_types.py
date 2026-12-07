# SPDX-License-Identifier: Apache-2.0
"""Soma Contract v1.0 schema validation, canonical hashing, and Merkle lineage root.

Implements validation and deterministic RFC 8785 + BLAKE3 hashing for the four
v1.0 document kinds without modifying any frozen v0.1/v0.2 contract modules:
- ``world_model`` (``soma.world_model/1.0``)
- ``epigenetics`` (``soma.epigenetics/1.0``)
- ``rsi_ledger`` (``soma.rsi_ledger/1.0``)
- ``lineage`` (``soma.lineage/1.0``)
"""
from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema

from .core import ContractError, canonical_json, content_hash, hash_bytes

V1_VERSION = "1.0"
V1_KINDS: tuple[str, ...] = ("world_model", "epigenetics", "rsi_ledger", "lineage")

# (low, high, is_int) bounds matching soma.epigenetics.GENE_SPECS
EPIGENETIC_GENE_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "replay_ratio": (0.05, 0.80, False),
    "surprise_threshold": (0.10, 0.95, False),
    "counterfactual_ratio": (0.00, 0.60, False),
    "best_of_n": (1, 16, True),
    "lora_lr": (1e-6, 5e-4, False),
    "egm_steps": (8, 128, True),
}

_SCHEMA_CACHE: dict[str, dict[str, Any]] = {}


def load_v1_schema(kind: str) -> dict[str, Any]:
    """Load the JSON Schema Draft 2020-12 definition for a v1.0 document kind."""
    if kind not in V1_KINDS:
        raise ContractError(f"unknown v1.0 document kind: {kind!r} (expected one of {', '.join(V1_KINDS)})")
    if kind not in _SCHEMA_CACHE:
        text = resources.files("soma_contract").joinpath(f"schemas/v1.0/{kind}.schema.json").read_text("utf-8")
        _SCHEMA_CACHE[kind] = json.loads(text)
    return _SCHEMA_CACHE[kind]


def canonical_json_v1(doc: dict[str, Any]) -> str:
    """RFC 8785 canonical JSON string for a v1.0 document (dropping top-level ``signature``)."""
    unsigned = {k: v for k, v in doc.items() if k != "signature"}
    return canonical_json(unsigned).decode("utf-8")


def canonical_hash_v1(doc: dict[str, Any]) -> str:
    """Content hash of a v1.0 document: RFC 8785 canonical JSON + BLAKE3 (dropping ``signature``)."""
    return content_hash(doc)


def lineage_merkle_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """Exact subset of fields hashed by ``compute_lineage_merkle_root``."""
    required = ("bundle", "spine_hash", "active_epoch", "epochs", "crafts")
    missing = [k for k in required if k not in doc]
    if missing:
        raise ContractError(f"lineage document missing required merkle payload fields: {', '.join(missing)}")
    return {
        "bundle": doc["bundle"],
        "spine_hash": doc["spine_hash"],
        "active_epoch": doc["active_epoch"],
        "epochs": doc["epochs"],
        "crafts": doc["crafts"],
    }


def compute_lineage_merkle_root(doc: dict[str, Any]) -> str:
    """Deterministic BLAKE3 over RFC 8785 canonical JSON of ``{bundle, spine_hash, active_epoch, epochs, crafts}``.

    Drops ``merkle_root``, ``signature``, ``schema``, and any optional metadata so Python
    and Rust ``soma-core`` produce the exact same byte-for-byte digest.
    """
    return hash_bytes(canonical_json(lineage_merkle_payload(doc)))


# ---------------------------------------------------------------- semantic validators


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_epigenetics_semantics(doc: dict[str, Any]) -> None:
    if not _is_finite_number(doc["fitness_gain_per_min"]):
        raise ContractError("invalid epigenetics: fitness_gain_per_min must be a finite number")
    genes = doc["genes"]
    for name, (low, high, is_int) in EPIGENETIC_GENE_BOUNDS.items():
        if name not in genes:
            raise ContractError(f"invalid epigenetics: missing required gene {name!r}")
        val = genes[name]
        if is_int:
            if not isinstance(val, int) or isinstance(val, bool):
                raise ContractError(f"invalid epigenetics: gene {name!r} must be an integer")
        elif not _is_finite_number(val):
            raise ContractError(f"invalid epigenetics: gene {name!r} must be a finite number")
        if val < low or val > high:
            raise ContractError(f"invalid epigenetics: gene {name!r}={val} outside bounds [{low}, {high}]")


def _validate_rsi_ledger_semantics(doc: dict[str, Any]) -> None:
    for field in ("predicted_dev_delta", "actual_dev_score", "actual_locked_score", "calibration_error"):
        if not _is_finite_number(doc[field]):
            raise ContractError(f"invalid rsi_ledger: {field} must be a finite number")
    if "actual_dev_delta" in doc and not _is_finite_number(doc["actual_dev_delta"]):
        raise ContractError("invalid rsi_ledger: actual_dev_delta must be a finite number")
    if doc["accepted"] and doc["status"] != "accepted":
        raise ContractError("invalid rsi_ledger: accepted=true requires status='accepted'")
    if not doc["accepted"] and doc["status"] == "accepted":
        raise ContractError("invalid rsi_ledger: status='accepted' requires accepted=true")


def _validate_lineage_semantics(doc: dict[str, Any]) -> None:
    epochs = doc["epochs"]
    epoch_by_num: dict[int, dict[str, Any]] = {}
    for entry in epochs:
        num = entry["epoch"]
        if num in epoch_by_num:
            raise ContractError(f"invalid lineage: duplicate epoch {num}")
        epoch_by_num[num] = entry

    if epochs and doc["active_epoch"] not in epoch_by_num:
        raise ContractError(f"invalid lineage: active_epoch {doc['active_epoch']} not present in epochs")

    # 1. Verify parent/parent_hash presence, self-loops, parent existence, and parent_hash linkage
    for entry in epochs:
        num = entry["epoch"]
        parent = entry.get("parent")
        parent_hash = entry.get("parent_hash")
        if (parent is None) != (parent_hash is None):
            raise ContractError(f"invalid lineage: epoch {num} must set both parent and parent_hash or neither")
        if parent is not None:
            if parent == num:
                raise ContractError(f"invalid lineage: cycle detected at epoch {num} (self-parent)")
            if parent not in epoch_by_num:
                raise ContractError(f"invalid lineage: epoch {num} references missing parent epoch {parent}")
            expected_parent_hash = epoch_by_num[parent]["hash"]
            if parent_hash != expected_parent_hash:
                raise ContractError(
                    f"invalid lineage: epoch {num} parent_hash {parent_hash} != epoch {parent} hash {expected_parent_hash}"
                )

    # 2. Verify epoch parent graph is acyclic
    for start in epoch_by_num:
        visited: set[int] = set()
        cur: int | None = start
        while cur is not None:
            if cur in visited:
                raise ContractError(f"invalid lineage: cycle detected in epoch ancestry involving epoch {cur}")
            visited.add(cur)
            cur = epoch_by_num[cur].get("parent")

    # 3. Verify craft graph has unique hashes and is acyclic
    crafts = doc["crafts"]
    craft_parents: dict[str, list[str]] = {}
    for c in crafts:
        ch = c["hash"]
        if ch in craft_parents:
            raise ContractError(f"invalid lineage: duplicate craft hash {ch}")
        craft_parents[ch] = list(c["parents"])

    # 0 = unvisited, 1 = visiting, 2 = done
    color: dict[str, int] = {}

    def _dfs_craft(node: str) -> None:
        color[node] = 1
        for parent_h in craft_parents.get(node, ()):
            st = color.get(parent_h, 0)
            if st == 1:
                raise ContractError(f"invalid lineage: cycle detected in craft ancestry involving {parent_h}")
            if st == 0 and parent_h in craft_parents:
                _dfs_craft(parent_h)
        color[node] = 2

    for ch in craft_parents:
        if color.get(ch, 0) == 0:
            _dfs_craft(ch)

    # 4. Verify deterministic Merkle root
    expected_root = compute_lineage_merkle_root(doc)
    if doc["merkle_root"] != expected_root:
        raise ContractError(
            f"invalid lineage: merkle_root {doc['merkle_root']} != computed {expected_root}"
        )


def validate_v1(doc: dict[str, Any], kind: str) -> None:
    """Validate ``doc`` against ``schemas/v1.0/{kind}.schema.json`` and v1.0 semantic rules.

    Raises ``ContractError`` on any schema or semantic violation.
    """
    if kind not in V1_KINDS:
        raise ContractError(f"unknown v1.0 document kind: {kind!r}")
    if not isinstance(doc, dict):
        raise ContractError(f"invalid {kind}: document must be a JSON object")

    expected_schema = f"soma.{kind}/{V1_VERSION}"
    actual_schema = doc.get("schema")
    if actual_schema != expected_schema:
        raise ContractError(
            f"invalid {kind}: bad schema version {actual_schema!r} (expected {expected_schema!r})"
        )

    validator = jsonschema.Draft202012Validator(load_v1_schema(kind))
    errs = sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))
    if errs:
        msg = "; ".join(f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errs[:8])
        raise ContractError(f"invalid {kind}: {msg}")

    if kind == "epigenetics":
        _validate_epigenetics_semantics(doc)
    elif kind == "rsi_ledger":
        _validate_rsi_ledger_semantics(doc)
    elif kind == "lineage":
        _validate_lineage_semantics(doc)


# ---------------------------------------------------------------- golden test vector generator


def _det_blake3(label: str) -> str:
    return hash_bytes(label.encode("utf-8"))


def _det_sha256_hex(label: str) -> str:
    import hashlib

    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def build_v1_golden_vectors() -> dict[str, Any]:
    """Deterministically build the cross-language v1.0 golden test vectors (Python & Rust)."""
    world_model_doc: dict[str, Any] = {
        "schema": "soma.world_model/1.0",
        "backend": "mlx",
        "feat_dim": 64,
        "latent_dim": 32,
        "weights_sha256": _det_sha256_hex("soma-v1-golden-world-model-weights"),
        "calibration_runs": 12,
        "calibration_samples": 480,
        "created_at": "2026-12-07T00:00:00Z",
    }

    epigenetics_doc: dict[str, Any] = {
        "schema": "soma.epigenetics/1.0",
        "genes": {
            "replay_ratio": 0.25,
            "surprise_threshold": 0.5,
            "counterfactual_ratio": 0.2,
            "best_of_n": 4,
            "lora_lr": 0.0001,
            "egm_steps": 32,
        },
        "fitness_gain_per_min": 0.0145,
        "epoch": 3,
        "updated_at": "2026-12-07T00:05:00Z",
    }

    rsi_ledger_doc: dict[str, Any] = {
        "schema": "soma.rsi_ledger/1.0",
        "iteration": 7,
        "status": "accepted",
        "failure_mode_targeted": "tool_call_argument_truncation",
        "hypothesis": "Increase JSON schema constraint weighting during nightly replay",
        "predicted_dev_delta": 0.045,
        "actual_dev_score": 0.892,
        "actual_locked_score": 0.884,
        "calibration_error": 0.006,
        "accepted": True,
        "ts": "2026-12-07T00:10:00Z",
    }

    spine_h = _det_blake3("soma-v1-golden-spine")
    ep0_h = _det_blake3("soma-v1-golden-epoch-0")
    ep1_h = _det_blake3("soma-v1-golden-epoch-1")
    ep2_h = _det_blake3("soma-v1-golden-epoch-2")
    craft_a_h = _det_blake3("soma-v1-golden-craft-rust-nostd-0.1.0")
    craft_b_h = _det_blake3("soma-v1-golden-craft-rust-nostd-0.2.0")

    lineage_doc: dict[str, Any] = {
        "schema": "soma.lineage/1.0",
        "bundle": "soma-alpha",
        "spine_hash": spine_h,
        "active_epoch": 2,
        "epochs": [
            {
                "epoch": 0,
                "hash": ep0_h,
                "parent": None,
                "parent_hash": None,
            },
            {
                "epoch": 1,
                "hash": ep1_h,
                "parent": 0,
                "parent_hash": ep0_h,
            },
            {
                "epoch": 2,
                "hash": ep2_h,
                "parent": 1,
                "parent_hash": ep1_h,
            },
        ],
        "crafts": [
            {
                "name": "rust-nostd",
                "version": "0.1.0",
                "hash": craft_a_h,
                "parents": [],
            },
            {
                "name": "rust-nostd",
                "version": "0.2.0",
                "hash": craft_b_h,
                "parents": [craft_a_h],
            },
        ],
        "merkle_root": "",
    }
    lineage_doc["merkle_root"] = compute_lineage_merkle_root(lineage_doc)

    valid_docs = {
        "world_model": world_model_doc,
        "epigenetics": epigenetics_doc,
        "rsi_ledger": rsi_ledger_doc,
        "lineage": lineage_doc,
    }

    valid_vectors: dict[str, Any] = {}
    for kind, doc in valid_docs.items():
        validate_v1(doc, kind)
        entry: dict[str, Any] = {
            "kind": kind,
            "doc": doc,
            "canonical_json": canonical_json_v1(doc),
            "content_hash": canonical_hash_v1(doc),
        }
        if kind == "lineage":
            entry["merkle_payload_canonical_json"] = canonical_json(lineage_merkle_payload(doc)).decode("utf-8")
            entry["merkle_root"] = doc["merkle_root"]
        valid_vectors[kind] = entry

    # Negative / fail-closed vectors
    bad_schema_doc = dict(world_model_doc, schema="soma.world_model/0.9")

    missing_field_doc = {k: v for k, v in rsi_ledger_doc.items() if k != "hypothesis"}

    bad_gene_doc = {
        **epigenetics_doc,
        "genes": {**epigenetics_doc["genes"], "replay_ratio": 0.99},
    }

    broken_parent_doc = {
        **lineage_doc,
        "epochs": [
            dict(lineage_doc["epochs"][0]),
            {
                "epoch": 1,
                "hash": ep1_h,
                "parent": 0,
                "parent_hash": _det_blake3("tampered-parent-hash"),
            },
            dict(lineage_doc["epochs"][2]),
        ],
    }
    broken_parent_doc["merkle_root"] = compute_lineage_merkle_root(broken_parent_doc)

    cycle_epoch_doc = {
        **lineage_doc,
        "active_epoch": 1,
        "epochs": [
            {
                "epoch": 0,
                "hash": ep0_h,
                "parent": 1,
                "parent_hash": ep1_h,
            },
            {
                "epoch": 1,
                "hash": ep1_h,
                "parent": 0,
                "parent_hash": ep0_h,
            },
        ],
    }
    cycle_epoch_doc["merkle_root"] = compute_lineage_merkle_root(cycle_epoch_doc)

    cycle_craft_doc = {
        **lineage_doc,
        "crafts": [
            {
                "name": "rust-nostd",
                "version": "0.1.0",
                "hash": craft_a_h,
                "parents": [craft_b_h],
            },
            {
                "name": "rust-nostd",
                "version": "0.2.0",
                "hash": craft_b_h,
                "parents": [craft_a_h],
            },
        ],
    }
    cycle_craft_doc["merkle_root"] = compute_lineage_merkle_root(cycle_craft_doc)

    bad_merkle_doc = {
        **lineage_doc,
        "merkle_root": _det_blake3("wrong-merkle-root"),
    }

    invalid_vectors: list[dict[str, Any]] = [
        {
            "name": "bad_schema_version",
            "kind": "world_model",
            "error_kind": "bad_schema_version",
            "doc": bad_schema_doc,
        },
        {
            "name": "missing_required_field",
            "kind": "rsi_ledger",
            "error_kind": "missing_required_field",
            "doc": missing_field_doc,
        },
        {
            "name": "epigenetics_gene_out_of_bounds",
            "kind": "epigenetics",
            "error_kind": "gene_out_of_bounds",
            "doc": bad_gene_doc,
        },
        {
            "name": "lineage_broken_parent_hash",
            "kind": "lineage",
            "error_kind": "lineage_broken_parent_hash",
            "doc": broken_parent_doc,
        },
        {
            "name": "lineage_cycle",
            "kind": "lineage",
            "error_kind": "lineage_cycle",
            "doc": cycle_epoch_doc,
        },
        {
            "name": "lineage_craft_cycle",
            "kind": "lineage",
            "error_kind": "lineage_cycle",
            "doc": cycle_craft_doc,
        },
        {
            "name": "lineage_merkle_root_mismatch",
            "kind": "lineage",
            "error_kind": "lineage_merkle_root_mismatch",
            "doc": bad_merkle_doc,
        },
    ]

    return {
        "version": V1_VERSION,
        "valid": valid_vectors,
        "invalid": invalid_vectors,
    }


def write_v1_golden_vectors(path: str | Path) -> dict[str, Any]:
    """Generate and write ``v1_golden.json`` deterministically."""
    data = build_v1_golden_vectors()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data

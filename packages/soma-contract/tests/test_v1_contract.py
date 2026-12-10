# SPDX-License-Identifier: Apache-2.0
"""Tests for Soma Contract v1.0 schemas, semantic validation, and cross-language golden vectors."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma_contract.core import ContractError, canonical_json
from soma_contract.v1_types import (
    V1_KINDS,
    build_v1_golden_vectors,
    canonical_hash_v1,
    canonical_json_v1,
    compute_lineage_merkle_root,
    lineage_merkle_payload,
    validate_v1,
)

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "vectors" / "v1_golden.json"


def _load_golden() -> dict:
    assert GOLDEN_PATH.is_file(), f"missing golden vectors file: {GOLDEN_PATH}"
    return json.loads(GOLDEN_PATH.read_text("utf-8"))


def test_v1_golden_file_is_deterministic():
    on_disk = _load_golden()
    regenerated = build_v1_golden_vectors()
    assert on_disk == regenerated


@pytest.mark.parametrize("kind", V1_KINDS)
def test_v1_golden_valid_vectors(kind: str):
    golden = _load_golden()
    assert kind in golden["valid"], f"missing valid vector for {kind}"
    entry = golden["valid"][kind]
    doc = entry["doc"]

    # Must validate cleanly
    validate_v1(doc, kind)

    # Canonical JSON & BLAKE3 content hash must match byte-for-byte
    assert canonical_json_v1(doc) == entry["canonical_json"]
    assert canonical_hash_v1(doc) == entry["content_hash"]
    assert entry["content_hash"].startswith("blake3:")
    assert len(entry["content_hash"]) == 7 + 64

    # Lineage Merkle root must match byte-for-byte
    if kind == "lineage":
        computed_root = compute_lineage_merkle_root(doc)
        assert computed_root == entry["merkle_root"]
        assert doc["merkle_root"] == entry["merkle_root"]
        assert canonical_json(lineage_merkle_payload(doc)).decode("utf-8") == entry["merkle_payload_canonical_json"]


@pytest.mark.parametrize("kind", V1_KINDS)
def test_v1_hash_ignores_signature_and_key_order(kind: str):
    golden = _load_golden()
    doc = golden["valid"][kind]["doc"]
    expected_hash = golden["valid"][kind]["content_hash"]

    # Reversed key order must produce identical hash
    reversed_doc = dict(reversed(list(doc.items())))
    assert canonical_hash_v1(reversed_doc) == expected_hash

    # Adding an Ed25519 signature must not alter content_hash or merkle_root
    signed_doc = {
        **reversed_doc,
        "signature": {
            "alg": "ed25519",
            "public_key": "ed25519:" + "a" * 64,
            "value": "b" * 128,
        },
    }
    validate_v1(signed_doc, kind)
    assert canonical_hash_v1(signed_doc) == expected_hash
    if kind == "lineage":
        assert compute_lineage_merkle_root(signed_doc) == golden["valid"]["lineage"]["merkle_root"]


def test_v1_golden_invalid_vectors_rejected():
    golden = _load_golden()
    invalid_list = golden["invalid"]
    assert len(invalid_list) >= 4

    seen_names = set()
    for item in invalid_list:
        name = item["name"]
        kind = item["kind"]
        error_kind = item["error_kind"]
        doc = item["doc"]
        seen_names.add(name)

        with pytest.raises(ContractError) as exc_info:
            validate_v1(doc, kind)

        msg = str(exc_info.value).lower()
        if error_kind == "bad_schema_version":
            assert "schema" in msg
        elif error_kind == "missing_required_field":
            assert "required" in msg
        elif error_kind == "gene_out_of_bounds":
            assert "maximum" in msg or "minimum" in msg or "bounds" in msg
        elif error_kind == "lineage_broken_parent_hash":
            assert "parent_hash" in msg
        elif error_kind == "lineage_cycle":
            assert "cycle" in msg
        elif error_kind == "lineage_merkle_root_mismatch":
            assert "merkle_root" in msg

    for required_neg in (
        "bad_schema_version",
        "missing_required_field",
        "lineage_broken_parent_hash",
        "lineage_cycle",
    ):
        assert required_neg in seen_names


def test_v1_semantic_edge_cases():
    golden = _load_golden()

    # Unknown kind is rejected
    with pytest.raises(ContractError):
        validate_v1({}, "nonexistent")

    # RSI ledger status/accepted contradiction is rejected
    rsi = dict(golden["valid"]["rsi_ledger"]["doc"], accepted=True, status="rejected")
    with pytest.raises(ContractError, match="accepted"):
        validate_v1(rsi, "rsi_ledger")

    # Epigenetics bool for integer gene is rejected
    epi = dict(golden["valid"]["epigenetics"]["doc"])
    epi["genes"] = dict(epi["genes"], best_of_n=True)
    with pytest.raises(ContractError):
        validate_v1(epi, "epigenetics")

    # Lineage genesis epoch omitting parent & parent_hash is valid
    lin = dict(golden["valid"]["lineage"]["doc"])
    ep0 = {"epoch": 0, "hash": lin["epochs"][0]["hash"]}
    lin["epochs"] = [ep0, *lin["epochs"][1:]]
    lin["merkle_root"] = compute_lineage_merkle_root(lin)
    validate_v1(lin, "lineage")

    # Lineage with parent set but parent_hash missing is rejected
    lin_half = dict(lin)
    lin_half["epochs"] = [
        ep0,
        {"epoch": 1, "hash": lin["epochs"][1]["hash"], "parent": 0},
        lin["epochs"][2],
    ]
    lin_half["merkle_root"] = compute_lineage_merkle_root(lin_half)
    with pytest.raises(ContractError, match="parent_hash"):
        validate_v1(lin_half, "lineage")

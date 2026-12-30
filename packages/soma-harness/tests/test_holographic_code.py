# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 27 tests for Compositional Holographic Codebase Memory (`soma.holographic_code`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import soma_contract as sc

from egm.organ import load_organ_gguf
from soma.holographic_code import HolographicCodebaseMemory

SOMA_CORE_SRC = Path(__file__).resolve().parents[3] / "crates" / "soma-core" / "src"
TEST_BASE_HASH = "blake3:" + ("a" * 64)


def test_compile_soma_core_exact_recall_and_footprint() -> None:
    assert SOMA_CORE_SRC.is_dir(), f"expected real Rust crate at {SOMA_CORE_SRC}"

    mem = HolographicCodebaseMemory()
    stats = mem.compile_repo(SOMA_CORE_SRC, max_files=150, n_buckets=16, sub_dim=512)

    required = {
        "n_files",
        "n_nodes",
        "n_triples",
        "memory_bytes",
        "compression_ratio",
        "recall_sample",
        "raw_edges_total",
        "retained_triples",
        "dropped_edges",
        "dropped_edges_by_relation",
        "retention_rate_by_relation",
        "raw_edge_recall_sample",
    }
    assert required.issubset(stats.keys())
    assert stats["n_files"] >= 10
    assert stats["n_nodes"] >= 100
    assert stats["n_triples"] >= 300
    assert stats["memory_bytes"] < 32 * 1024
    assert stats["compression_ratio"] > 10.0
    assert stats["recall_sample"] >= 0.95

    # Edges collapsed by the one-target-per-(src, rel) projection are reported.
    assert stats["raw_edges_total"] > stats["retained_triples"]
    assert stats["retained_triples"] == len(mem.triples)
    assert stats["dropped_edges"] == stats["raw_edges_total"] - stats["retained_triples"]
    assert stats["dropped_edges_by_relation"]["depends_on"] > 0
    for rel, rate in stats["retention_rate_by_relation"].items():
        assert 0.0 <= rate <= 1.0, rel
    # Unpruned graph recall is lower than the retained-subset recall.
    assert stats["raw_edge_recall_sample"] < stats["recall_sample"]

    # Verify all three relation types are represented in the compiled triples.
    rels = {rel for _, rel, _ in mem.triples}
    assert {"defined_in", "depends_on", "relates_to"}.issubset(rels)

    # Full-dataset exact recall via query_batch.
    queries = [(src, rel) for src, rel, _ in mem.triples]
    expected = [dst for _, _, dst in mem.triples]
    results = mem.query_batch(queries)
    assert len(results) == len(mem.triples)

    hits = sum(1 for (pred, _, _), exp in zip(results, expected) if pred == exp)
    exact_recall = hits / len(mem.triples)
    assert exact_recall >= 0.95

    # Verify single-query `query_relation` across each relation kind.
    for target_rel in ("defined_in", "depends_on", "relates_to"):
        sample_triple = next(t for t in mem.triples if t[1] == target_rel)
        pred, conf, energy = mem.query_relation(sample_triple[0], sample_triple[1])
        assert pred == sample_triple[2]
        assert conf > 0.5
        assert isinstance(energy, float)


def test_export_holographic_codebase_organ_verified(tmp_path: Path) -> None:
    mem = HolographicCodebaseMemory()
    stats = mem.compile_repo(SOMA_CORE_SRC, max_files=150, n_buckets=16, sub_dim=512)

    out_dir = tmp_path / "soma-core-holographic.craft"
    craft_dir = mem.export_organ(
        out_dir,
        name="soma-core-holographic",
        version="0.1.0",
        base_model_id="qwen3-4b-test",
        base_hash=TEST_BASE_HASH,
    )

    assert craft_dir == out_dir
    doc = sc.verify_craft_dir(craft_dir, base_hash=TEST_BASE_HASH)
    assert doc["schema"] == "soma.craft/0.2"
    assert doc["kind"] == "organ"
    assert doc["organ"]["architecture"] == "egm"
    assert doc["organ"]["format"] == "gguf"
    assert doc["organ"]["verifier"] == "holographic_codebase"

    gguf_path = craft_dir / doc["organ"]["weights"]
    assert gguf_path.is_file()

    meta, tensors = load_organ_gguf(gguf_path)
    assert meta["general.architecture"] == "egm"
    assert meta["egm.holographic.n_buckets"] == 16
    assert meta["egm.holographic.sub_dim"] == 512
    assert meta["egm.holographic.n_triples"] == stats["n_triples"]
    assert len(json.loads(meta["egm.holographic.targets"])) > 0
    assert "holographic_H" in tensors
    assert tensors["holographic_H"].shape == (16, 512)

    # GGUF metadata reflects the actual serialized tensor dtype and byte sizes.
    assert tensors["holographic_H"].dtype == "float32"
    assert meta["egm.holographic.storage_dtype"] == "float32"
    assert meta["egm.holographic.source_storage_dtype"] == "float16"
    assert meta["egm.holographic.memory_bytes"] == tensors["holographic_H"].nbytes
    assert meta["egm.holographic.memory_bytes"] == 16 * 512 * 4
    assert meta["egm.holographic.targets_bytes"] == len(
        meta["egm.holographic.targets"].encode("utf-8")
    )
    assert meta["egm.holographic.gguf_bytes"] == gguf_path.stat().st_size
    assert meta["egm.holographic.raw_edges_total"] == stats["raw_edges_total"]
    assert meta["egm.holographic.dropped_edges"] == stats["dropped_edges"]
    assert mem.summary["exported_storage_dtype"] == "float32"
    assert mem.summary["gguf_bytes"] == gguf_path.stat().st_size


def test_query_before_compile_raises() -> None:
    mem = HolographicCodebaseMemory()
    with pytest.raises(RuntimeError):
        mem.query_relation("Bundle", "defined_in")
    with pytest.raises(RuntimeError):
        mem.query_batch([("Bundle", "defined_in")])

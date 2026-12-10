# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import pytest

from soma.bundle import BundleError
from soma.code_world import CodebaseWorldIndexer
from soma.handbook import Handbook
from soma.plasticity import RelationalGraph

REPO_ROOT = Path(__file__).resolve().parents[3]
RUST_CORE_SRC = REPO_ROOT / "crates" / "soma-core" / "src"
PY_HARNESS_SRC = REPO_ROOT / "packages" / "soma-harness" / "soma"


def test_index_real_rust_crate_builds_relational_graph():
    indexer = CodebaseWorldIndexer()
    graph = indexer.build_relational_graph(RUST_CORE_SRC, max_files=50)

    assert isinstance(graph, RelationalGraph)
    kinds = {n["kind"] for n in graph.nodes.values()}
    assert {"file", "struct", "entity"}.issubset(kinds)

    rels = {e["rel"] for e in graph.edges}
    assert {"depends_on", "relates_to"}.issubset(rels)

    labels = {n["label"] for n in graph.nodes.values()}
    # Real Rust structs/traits/enums/functions from crates/soma-core/src
    assert "Handbook" in labels
    assert "Bundle" in labels
    assert "Fs" in labels
    assert "Value" in labels
    assert "tree_hash" in labels
    assert "parse_json" in labels
    assert "handbook.rs" in labels
    assert "bundle.rs" in labels

    # Cross-file dependency: handbook.rs imports from bundle.rs and value.rs
    dep_edges = {(e["src"], e["dst"]) for e in graph.edges if e["rel"] == "depends_on"}
    assert ("file:handbook.rs", "file:bundle.rs") in dep_edges
    assert ("file:handbook.rs", "file:value.rs") in dep_edges


def test_index_real_python_package_builds_relational_graph():
    indexer = CodebaseWorldIndexer()
    graph = indexer.build_relational_graph(PY_HARNESS_SRC, max_files=50)

    kinds = {n["kind"] for n in graph.nodes.values()}
    assert {"file", "struct", "entity", "register"}.issubset(kinds)

    labels = {n["label"] for n in graph.nodes.values()}
    assert "RelationalGraph" in labels
    assert "FastWeightScratchpad" in labels
    assert "Handbook" in labels
    assert "CodebaseWorldIndexer" in labels
    assert "NODE_KINDS" in labels
    assert "atomic_write" in labels
    assert "RelationalGraph.propagate_tension" in labels

    dep_edges = {(e["src"], e["dst"]) for e in graph.edges if e["rel"] == "depends_on"}
    assert ("file:code_world.py", "file:plasticity.py") in dep_edges
    assert ("file:code_world.py", "file:util.py") in dep_edges


def test_query_impact_subgraph_isolates_affected_neighborhood():
    indexer = CodebaseWorldIndexer()
    rust_graph = indexer.build_relational_graph(RUST_CORE_SRC, max_files=50)

    # Snapshot original energies to verify query_impact_subgraph is non-mutating.
    before_energies = {nid: n["energy"] for nid, n in rust_graph.nodes.items()}

    impact = indexer.query_impact_subgraph(rust_graph, "Handbook", hops=2)
    assert impact["changed_symbol"] == "Handbook"
    assert impact["seed_nodes"]
    assert any(sid.endswith("::Handbook") for sid in impact["seed_nodes"])
    assert impact["impacted_count"] > len(impact["seed_nodes"])
    assert impact["impacted_count"] < impact["total_graph_nodes"]
    assert impact["reduction_ratio"] > 0.0
    assert impact["edges"]
    assert "Active relational tensions:" in impact["context"]

    # Seed has energy 1.0; propagated neighbors have strictly lower positive energy.
    energies_by_id = {n["id"]: n["energy"] for n in impact["nodes"]}
    for sid in impact["seed_nodes"]:
        assert energies_by_id[sid] == pytest.approx(1.0)
    neighbor_energies = [
        n["energy"] for n in impact["nodes"] if n["id"] not in impact["seed_nodes"]
    ]
    assert neighbor_energies
    assert all(0.0 < e < 1.0 for e in neighbor_energies)

    # Original graph was not mutated.
    assert {nid: n["energy"] for nid, n in rust_graph.nodes.items()} == before_energies

    # Unknown symbol returns empty subgraph cleanly.
    empty = indexer.query_impact_subgraph(rust_graph, "NonExistentSymbolXYZ", hops=2)
    assert empty["seed_nodes"] == []
    assert empty["nodes"] == []
    assert empty["impacted_count"] == 0


def test_export_symbol_handbook_rust_and_python_blake3_verified(tmp_path: Path):
    indexer = CodebaseWorldIndexer()

    rust_res = indexer.export_symbol_handbook(
        RUST_CORE_SRC, tmp_path / "rust_out", name="soma-core-symbols"
    )
    assert rust_res["hash"].startswith("blake3:")
    assert rust_res["file_count"] > 0
    assert rust_res["struct_count"] > 0
    assert rust_res["function_count"] > 0

    rust_hb = Handbook(rust_res["name"], Path(rust_res["path"]), expect_hash=rust_res["hash"])
    assert rust_hb.get("symbols.structs.Handbook.file") == "handbook.rs"
    assert rust_hb.get("symbols.structs.Bundle.file") == "bundle.rs"
    assert rust_hb.get("symbols.structs.Fs.kind") == "trait"
    assert rust_hb.get("symbols.functions.tree_hash.file") == "bundle.rs"
    assert rust_hb.get("symbols.files.handbook_rs.path") == "handbook.rs"
    assert rust_hb.search("Handbook")

    py_res = indexer.export_symbol_handbook(
        PY_HARNESS_SRC, tmp_path / "py_out", name="soma-harness-symbols"
    )
    assert py_res["hash"].startswith("blake3:")
    py_hb = Handbook(py_res["name"], Path(py_res["path"]), expect_hash=py_res["hash"])
    assert py_hb.get("symbols.structs.RelationalGraph.file") == "plasticity.py"
    assert py_hb.get("symbols.structs.RelationalGraph.methods.propagate_tension.file") == "plasticity.py"
    assert isinstance(py_hb.get("symbols.structs.RelationalGraph.methods.propagate_tension.line"), int)
    assert py_hb.get("symbols.constants.NODE_KINDS.file") == "plasticity.py"
    assert py_hb.get("symbols.functions.atomic_write.file") == "util.py"

    # Tampering with symbols.json breaks BLAKE3 verification.
    sym_file = Path(py_res["symbols_path"])
    sym_file.write_text(sym_file.read_text("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(BundleError):
        Handbook(py_res["name"], Path(py_res["path"]), expect_hash=py_res["hash"])


def test_indexer_skips_ignored_directories(tmp_path: Path):
    (tmp_path / "good.py").write_text("class RealSymbol:\n    pass\n", encoding="utf-8")
    for skip in (".git", "target", "__pycache__", ".venv"):
        d = tmp_path / skip
        d.mkdir()
        (d / "ignored.py").write_text("class ShouldNotAppear:\n    pass\n", encoding="utf-8")
        (d / "ignored.rs").write_text("pub struct IgnoredRust {}\n", encoding="utf-8")

    indexer = CodebaseWorldIndexer()
    graph = indexer.build_relational_graph(tmp_path)
    labels = {n["label"] for n in graph.nodes.values()}
    assert "RealSymbol" in labels
    assert "ShouldNotAppear" not in labels
    assert "IgnoredRust" not in labels

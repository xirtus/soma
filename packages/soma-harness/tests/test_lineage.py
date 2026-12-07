# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from safetensors.numpy import save_file as save_safetensors

import soma_contract as sc
from soma import Bundle
from soma.crossover import crossover_crafts
from soma.epigenetics import DEFAULT_GENES
from soma.lineage import LINEAGE_SCHEMA, LineageGraph
from soma.search_rsi import attach_epigenetic_lineage


# ------------------------------------------------------------------ helpers


def _make_base(seed: bytes = b"frozen-base-v1") -> dict:
    return {
        "model_id": "test/base-4bit",
        "hash": sc.hash_bytes(seed),
        "quantization": "mlx-4bit",
    }


def _make_lora_craft(
    craft_dir: Path,
    *,
    name: str,
    version: str,
    base: dict,
    tensors: dict[str, np.ndarray],
    domains: list[str],
    keywords: list[str],
    target_modules: list[str] | None = None,
    epigenetics_genes: dict | None = None,
) -> Path:
    adapters_dir = craft_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, str(adapters_dir / "adapters.safetensors"))

    files = sc.build_craft_files(craft_dir)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"

    doc: dict = {
        "schema": "soma.craft/0.2",
        "name": name,
        "version": version,
        "kind": "lora",
        "license": "Apache-2.0",
        "created_at": "2026-12-06T20:00:00Z",
        "base": dict(base),
        "adapter": {
            "format": "mlx-lora",
            "rank": 8,
            "alpha": 16.0,
            "target_modules": target_modules or ["q_proj", "v_proj"],
            "fused": False,
        },
        "router": {
            "domains": domains,
            "keywords": keywords,
        },
        "files": files,
        "provenance": {
            "method": "lora-sft",
            "tool": "test-lineage",
        },
    }
    if epigenetics_genes is not None:
        doc = attach_epigenetic_lineage(doc, epigenetics_genes)

    (craft_dir / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
    sc.verify_craft_dir(craft_dir, base_hash=base["hash"])
    return craft_dir


def _make_passing_receipt(craft_dir: Path, base: dict, *, baseline: float = 0.50, candidate: float = 0.72) -> dict:
    doc = sc.load(craft_dir / "craft.toml", "craft")
    return {
        "schema": "soma.receipt/0.1",
        "subject": {
            "kind": "craft",
            "name": doc["name"],
            "version": doc["version"],
            "hash": sc.content_hash(doc),
        },
        "base": dict(base),
        "suite": {
            "id": "lineage-suite",
            "version": "0.1.0",
            "hash": sc.hash_bytes(b"lineage-suite-v1"),
            "visibility": "public",
        },
        "attestation": {"level": "self", "verifier_id": "test-verifier"},
        "results": {
            "primary_metric": "pass_rate",
            "baseline": {"pass_rate": baseline},
            "candidate": {"pass_rate": candidate},
        },
        "gate": {
            "passed": True,
            "policy": {"min_delta": 0.05, "max_regression": 0.0},
        },
        "issued_at": "2026-12-06T21:00:00Z",
    }


def _make_handbook(bundle: Bundle, name: str, version: str, content: str) -> dict:
    rel = f"handbooks/{name}@{version}.handbook"
    hb_dir = bundle.root / rel
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "guide.md").write_text(content, encoding="utf-8")
    return {
        "name": name,
        "version": version,
        "hash": sc.tree_hash(hb_dir),
        "path": rel,
        "mount": "always",
    }


def _build_phylogenetic_bundle(tmp_path: Path) -> tuple[Bundle, dict[str, str]]:
    """Build a 3-epoch bundle with two parent crafts, handbooks, receipts, and a Wave 7 crossover offspring."""
    base = _make_base()
    bundle = Bundle.init(tmp_path / "organism.soma", name="phylogenetic-organism", base=base)
    rng = np.random.default_rng(36)

    tensors_a = {
        "layers.0.self_attn.q_proj.lora_a": rng.standard_normal((8, 16)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.standard_normal((16, 8)).astype(np.float32),
    }
    tensors_b = {
        "layers.0.self_attn.q_proj.lora_a": rng.standard_normal((8, 16)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.standard_normal((16, 8)).astype(np.float32),
    }

    work = tmp_path / "work"
    work.mkdir()

    # Epoch 1: Parent A + handbook rust-guide
    craft_a_dir = _make_lora_craft(
        work / "rust-nostd.craft",
        name="rust-nostd",
        version="0.1.0",
        base=base,
        tensors=tensors_a,
        domains=["rust"],
        keywords=["borrow", "nostd"],
        target_modules=["q_proj", "v_proj"],
    )
    doc_a, staged_a = bundle.stage_craft(craft_a_dir)
    hash_a = sc.content_hash(doc_a)
    hb_rust = _make_handbook(bundle, "rust-guide", "0.1.0", "# Rust no_std notes\n")
    cand1 = bundle.propose(
        add_crafts=[{"name": doc_a["name"], "version": doc_a["version"], "hash": hash_a}],
        add_handbooks=[hb_rust],
        reason="epoch 1: add rust-nostd parent craft",
    )
    bundle.promote(
        cand1,
        receipts=[_make_passing_receipt(craft_a_dir, base, baseline=0.50, candidate=0.72)],
        staged_crafts=[staged_a],
        scores={"rust": 0.72, "python": 0.50},
    )

    # Epoch 2: Parent B added alongside Parent A
    craft_b_dir = _make_lora_craft(
        work / "python-async.craft",
        name="python-async",
        version="0.1.0",
        base=base,
        tensors=tensors_b,
        domains=["python"],
        keywords=["asyncio", "typing"],
        target_modules=["q_proj", "o_proj"],
    )
    doc_b, staged_b = bundle.stage_craft(craft_b_dir)
    hash_b = sc.content_hash(doc_b)
    cand2 = bundle.propose(
        add_crafts=[{"name": doc_b["name"], "version": doc_b["version"], "hash": hash_b}],
        reason="epoch 2: add python-async parent craft",
    )
    bundle.promote(
        cand2,
        receipts=[_make_passing_receipt(craft_b_dir, base, baseline=0.50, candidate=0.78)],
        staged_crafts=[staged_b],
        scores={"rust": 0.72, "python": 0.78},
    )

    # Epoch 3: Wave 7 crossover_crafts offspring + [ext.epigenetics], replacing rust-nostd & swapping handbook
    offspring_dir = crossover_crafts(
        bundle.root / "crafts" / "rust-nostd@0.1.0.craft",
        bundle.root / "crafts" / "python-async@0.1.0.craft",
        work / "hybrid-ties.craft",
        name="hybrid-ties",
        version="0.1.0",
        method="ties",
        density=0.6,
    )
    # Attach [ext.epigenetics] metadata to the crossover craft and re-verify
    off_doc = tomllib.loads((offspring_dir / "craft.toml").read_text("utf-8"))
    epi_genes = dict(DEFAULT_GENES, replay_ratio=0.45, best_of_n=8, egm_steps=64)
    off_doc = attach_epigenetic_lineage(
        off_doc,
        {
            "generation": 2,
            "epoch": 3,
            "best_gain_per_minute": 0.045,
            "genes": epi_genes,
        },
    )
    (offspring_dir / "craft.toml").write_text(tomli_w.dumps(off_doc), encoding="utf-8")
    sc.verify_craft_dir(offspring_dir, base_hash=base["hash"])

    doc_off, staged_off = bundle.stage_craft(offspring_dir)
    hash_off = sc.content_hash(doc_off)
    hb_hybrid = _make_handbook(bundle, "hybrid-guide", "0.1.0", "# Hybrid Rust + Python guide\n")
    cand3 = bundle.propose(
        add_crafts=[{"name": doc_off["name"], "version": doc_off["version"], "hash": hash_off}],
        remove_crafts=["rust-nostd"],
        add_handbooks=[hb_hybrid],
        remove_handbooks=["rust-guide"],
        reason="epoch 3: promote crossover offspring with epigenetics",
    )
    bundle.promote(
        cand3,
        receipts=[_make_passing_receipt(offspring_dir, base, baseline=0.75, candidate=0.86)],
        staged_crafts=[staged_off],
        scores={"rust": 0.85, "python": 0.86},
    )

    return bundle, {
        "parent_a": hash_a,
        "parent_b": hash_b,
        "offspring": hash_off,
    }


# ------------------------------------------------------------------ tests


def test_build_and_verify_valid_lineage(tmp_path: Path):
    bundle, hashes = _build_phylogenetic_bundle(tmp_path)
    graph = LineageGraph.build_from_bundle(bundle)

    assert sorted(graph.epochs.keys()) == [0, 1, 2, 3]
    assert hashes["parent_a"] in graph.crafts
    assert hashes["parent_b"] in graph.crafts
    assert hashes["offspring"] in graph.crafts
    assert len(graph.receipts) == 3

    # Verify [ext.epigenetics] was parsed on the crossover offspring
    off_node = graph.crafts[hashes["offspring"]]
    assert off_node.provenance["method"] == "merge"
    assert off_node.epigenetics is not None
    assert off_node.epigenetics["generation"] == 2
    assert off_node.epigenetics["genes"]["replay_ratio"] == pytest.approx(0.45)
    assert off_node.epigenetics["genes"]["best_of_n"] == 8

    ok, errors = graph.verify_acyclic_and_linked()
    assert ok is True
    assert errors == []


def test_verify_catches_broken_parent_hash_and_cycles(tmp_path: Path):
    bundle, _ = _build_phylogenetic_bundle(tmp_path)

    # 1. Tamper with epoch 2's parent_hash
    ep2_path = bundle.epoch_path(2)
    ep2_doc = tomllib.loads(ep2_path.read_text("utf-8"))
    ep2_doc["parent_hash"] = sc.hash_bytes(b"corrupted-parent-hash")
    ep2_path.write_text(tomli_w.dumps(ep2_doc), encoding="utf-8")

    graph_broken = LineageGraph.build_from_bundle(bundle)
    ok, errors = graph_broken.verify_acyclic_and_linked()
    assert ok is False
    assert any("epoch 2" in e and "parent_hash mismatch" in e for e in errors)

    # 2. Inject an epoch cycle (epoch 1 -> parent 2, epoch 2 -> parent 1)
    ep1_path = bundle.epoch_path(1)
    ep1_doc = tomllib.loads(ep1_path.read_text("utf-8"))
    ep1_doc["parent"] = 2
    ep1_doc["parent_hash"] = sc.content_hash(ep2_doc)
    ep1_path.write_text(tomli_w.dumps(ep1_doc), encoding="utf-8")

    graph_cycle = LineageGraph.build_from_bundle(bundle)
    ok_c, errors_c = graph_cycle.verify_acyclic_and_linked()
    assert ok_c is False
    assert any("cycle" in e for e in errors_c)


def test_trace_craft_ancestry_parents_and_rebased_from(tmp_path: Path):
    bundle, hashes = _build_phylogenetic_bundle(tmp_path)

    # Add a rebased descendant craft referencing the crossover offspring via provenance.rebased_from
    old_base_hash = bundle.active()["spine"]["hash"]
    new_base = _make_base(b"frozen-base-v2")
    rebased_dir = bundle.root / "crafts" / "hybrid-rebased@0.2.0.craft"
    adapters_dir = rebased_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        {"layers.0.self_attn.q_proj.lora_a": np.ones((8, 16), dtype=np.float32)},
        str(adapters_dir / "adapters.safetensors"),
    )
    files = sc.build_craft_files(rebased_dir)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"
    rebased_doc = {
        "schema": "soma.craft/0.2",
        "name": "hybrid-rebased",
        "version": "0.2.0",
        "kind": "lora",
        "license": "Apache-2.0",
        "created_at": "2026-12-06T21:30:00Z",
        "base": new_base,
        "adapter": {
            "format": "mlx-lora",
            "rank": 8,
            "alpha": 16.0,
            "target_modules": ["q_proj", "v_proj"],
            "fused": False,
        },
        "files": files,
        "provenance": {
            "method": "rebase",
            "rebased_from": {
                "craft": hashes["offspring"],
                "base": old_base_hash,
            },
            "tool": "soma-rebase 0.1.0",
        },
    }
    (rebased_dir / "craft.toml").write_text(tomli_w.dumps(rebased_doc), encoding="utf-8")
    sc.verify_craft_dir(rebased_dir, base_hash=new_base["hash"])
    rebased_hash = sc.content_hash(rebased_doc)

    graph = LineageGraph.build_from_bundle(bundle)

    # Direct ancestry of crossover offspring returns both parents at depth 1
    off_ancestry = graph.trace_craft_ancestry(hashes["offspring"])
    assert len(off_ancestry) == 2
    assert {a["hash"] for a in off_ancestry} == {hashes["parent_a"], hashes["parent_b"]}
    assert {a["name"] for a in off_ancestry} == {"rust-nostd", "python-async"}
    assert all(a["depth"] == 1 and a["relation"] == "parent" and a["in_bundle"] is True for a in off_ancestry)

    # Recursive ancestry of rebased craft walks rebased_from (depth 1) -> both merge parents (depth 2)
    reb_ancestry = graph.trace_craft_ancestry(rebased_hash)
    assert len(reb_ancestry) == 3
    by_hash = {a["hash"]: a for a in reb_ancestry}
    assert by_hash[hashes["offspring"]]["depth"] == 1
    assert by_hash[hashes["offspring"]]["relation"] == "rebased_from"
    assert by_hash[hashes["offspring"]]["epigenetics"]["generation"] == 2
    assert by_hash[hashes["parent_a"]]["depth"] == 2
    assert by_hash[hashes["parent_b"]]["depth"] == 2

    # Genesis craft has empty ancestry
    assert graph.trace_craft_ancestry(hashes["parent_a"]) == []


def test_diff_epochs_crafts_handbooks_and_scores(tmp_path: Path):
    bundle, hashes = _build_phylogenetic_bundle(tmp_path)
    graph = LineageGraph.build_from_bundle(bundle)

    # Epoch 1 -> Epoch 2: added python-async, no removals, python score +0.28
    d12 = graph.diff_epochs(1, 2)
    assert [c["hash"] for c in d12["added_crafts"]] == [hashes["parent_b"]]
    assert d12["removed_crafts"] == []
    assert d12["added_handbooks"] == []
    assert d12["removed_handbooks"] == []
    assert d12["score_deltas"] == {"python": pytest.approx(0.28), "rust": pytest.approx(0.0)}

    # Epoch 2 -> Epoch 3: added hybrid-ties, removed rust-nostd, swapped handbook, both scores up
    d23 = graph.diff_epochs(2, 3)
    assert [c["hash"] for c in d23["added_crafts"]] == [hashes["offspring"]]
    assert [c["hash"] for c in d23["removed_crafts"]] == [hashes["parent_a"]]
    assert [h["name"] for h in d23["added_handbooks"]] == ["hybrid-guide"]
    assert [h["name"] for h in d23["removed_handbooks"]] == ["rust-guide"]
    assert d23["score_deltas"] == {
        "python": pytest.approx(0.08),
        "rust": pytest.approx(0.13),
    }

    with pytest.raises(KeyError):
        graph.diff_epochs(0, 99)


def test_export_merkle_provenance_deterministic_blake3(tmp_path: Path):
    bundle, _ = _build_phylogenetic_bundle(tmp_path)
    graph_a = LineageGraph.build_from_bundle(bundle)
    graph_b = LineageGraph.build_from_bundle(bundle)

    out_path = tmp_path / "provenance" / "merkle.json"
    doc_a = graph_a.export_merkle_provenance(out_path=out_path)
    doc_b = graph_b.export_merkle_provenance()

    assert doc_a["schema"] == LINEAGE_SCHEMA
    assert doc_a["merkle_root"].startswith("blake3:")
    assert len(doc_a["merkle_root"]) == len("blake3:") + 64
    assert doc_a == doc_b
    assert doc_a["merkle_root"] == doc_b["merkle_root"]

    # Independently recompute top-level BLAKE3 digest over canonical JSON payload
    payload = {k: v for k, v in doc_a.items() if k != "merkle_root"}
    assert sc.content_hash(payload) == doc_a["merkle_root"]

    # Verify written file round-trips identically
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text("utf-8"))
    assert loaded == doc_a
    assert loaded["verification"] == {"valid": True, "errors": []}

    # Mutating the bundle's history changes the Merkle root deterministically
    cand4 = bundle.propose(reason="epoch 4: metadata checkpoint")
    bundle.promote(cand4, require_receipt=False, scores={"rust": 0.87, "python": 0.88})
    doc_c = LineageGraph.build_from_bundle(bundle).export_merkle_provenance()
    assert doc_c["merkle_root"] != doc_a["merkle_root"]
    assert doc_c["merkle_roots"]["epochs"] != doc_a["merkle_roots"]["epochs"]

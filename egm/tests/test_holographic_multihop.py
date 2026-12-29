"""Tests for Wave 26: Multi-Hop Holographic Graph Reasoning & Analogical Settling."""
from __future__ import annotations

import numpy as np
import pytest

from egm.holographic import hrr_bind
from egm.holographic_multihop import HolographicMultiHopReasoner, benchmark_multihop
from egm.holographic_scale import HierarchicalHolographicEGM


def test_3hop_compositional_recall_200_chains_600_triples() -> None:
    reasoner = HolographicMultiHopReasoner(dim=1024, n_buckets=16, sub_dim=512)
    metrics = reasoner.benchmark_multihop(n_chains=200, hops=3)

    assert metrics["n_chains"] == 200
    assert metrics["hops"] == 3
    assert metrics["n_triples"] == 600
    assert metrics["memory_bytes"] == 16_384  # fixed-size (16, 512) float16 tensor

    assert metrics["recall_1hop"] >= 0.95, (
        f"expected >= 95% 1-hop recall, got {metrics['recall_1hop']:.2%}"
    )
    assert metrics["recall_2hop"] >= 0.95, (
        f"expected >= 95% 2-hop recall, got {metrics['recall_2hop']:.2%}"
    )
    assert metrics["recall_3hop"] >= 0.95, (
        f"expected >= 95% 3-hop exact end-to-end recall, got {metrics['recall_3hop']:.2%}"
    )
    assert metrics["end_to_end_recall"] == metrics["recall_3hop"]
    assert metrics["mean_min_confidence"] > 0.95
    assert metrics["chains_per_sec"] > 0.0
    assert metrics["hops_per_sec"] > 0.0

    # Report pure additive HRR vs supervised refinement, raw vs settled, and
    # sequential multi-batch retention.
    assert metrics["refine_true"]["refine"] is True
    assert metrics["refine_false"]["refine"] is False
    assert metrics["refine_true"]["end_to_end_recall"] == metrics["recall_3hop"]
    assert metrics["refine_false"]["end_to_end_recall"] < metrics["recall_3hop"]
    assert 0.0 <= metrics["refine_false"]["raw_end_to_end_recall"] <= 1.0
    assert metrics["settled_delta"] == pytest.approx(
        metrics["recall_3hop"] - metrics["raw_recall_3hop"]
    )
    retention = metrics["multi_batch_retention"]
    assert retention["refine"] is True
    assert retention["batch1_recall"] >= 0.95
    assert retention["batch2_recall"] >= 0.95
    assert retention["combined_recall"] >= 0.95

    # Verify single query_path API contract matches stored chains
    single = reasoner.query_path(
        "chain_0000_e0", ["hop_rel_00", "hop_rel_01", "hop_rel_02"]
    )
    assert set(single.keys()) == {
        "start",
        "relations",
        "path",
        "final_entity",
        "min_confidence",
        "total_energy",
    }
    assert single["start"] == "chain_0000_e0"
    assert single["relations"] == ["hop_rel_00", "hop_rel_01", "hop_rel_02"]
    assert len(single["path"]) == 3
    assert [ent for ent, _, _ in single["path"]] == [
        "chain_0000_e1",
        "chain_0000_e2",
        "chain_0000_e3",
    ]
    assert single["final_entity"] == "chain_0000_e3"
    assert single["min_confidence"] > 0.95
    assert np.isfinite(single["total_energy"])
    assert all(
        isinstance(ent, str) and np.isfinite(conf) and np.isfinite(energy)
        for ent, conf, energy in single["path"]
    )


def test_handbook_hop_level_clamping() -> None:
    mem = HierarchicalHolographicEGM(dim=1024, n_buckets=16, sub_dim=512)
    reasoner = HolographicMultiHopReasoner(mem)

    triples = [
        # Primary 3-hop chain: alice -> team_alpha -> project_atlas -> budget_high
        ("alice", "member_of", "team_alpha"),
        ("team_alpha", "owns", "project_atlas"),
        ("project_atlas", "tier", "budget_high"),
        # Alternate branch reachable if hop 1 is clamped to team_beta
        ("team_beta", "owns", "project_beacon"),
        ("project_beacon", "tier", "budget_low"),
        # Distractors
        ("bob", "member_of", "team_beta"),
        ("carol", "member_of", "team_gamma"),
        ("team_gamma", "owns", "project_comet"),
        ("project_comet", "tier", "budget_mid"),
    ]
    reasoner.store_batch(triples)

    rels = ["member_of", "owns", "tier"]

    # Unclamped 3-hop reasoning follows primary chain
    unclamped = reasoner.query_path("alice", rels)
    assert [e for e, _, _ in unclamped["path"]] == [
        "team_alpha",
        "project_atlas",
        "budget_high",
    ]
    assert unclamped["final_entity"] == "budget_high"

    # Clamp intermediate hop 0 (first hop) to exclude team_alpha and allow only team_beta;
    # subsequent hops (unclamped) must then follow team_beta -> project_beacon -> budget_low!
    clamped_hop1 = reasoner.query_path(
        "alice",
        rels,
        clamps_per_hop=[{"team_beta"}, None, None],
    )
    assert clamped_hop1["path"][0][0] == "team_beta"
    assert clamped_hop1["path"][1][0] == "project_beacon"
    assert clamped_hop1["path"][2][0] == "budget_low"
    assert clamped_hop1["final_entity"] == "budget_low"

    # Clamp intermediate hop 1 (second hop) to forbid project_atlas and force project_comet;
    # hop 2 then resolves project_comet --tier--> budget_mid
    clamped_hop2 = reasoner.query_path(
        "alice",
        rels,
        clamps_per_hop=[None, {"project_comet", "project_beacon"}, None],
    )
    assert clamped_hop2["path"][0][0] == "team_alpha"
    assert clamped_hop2["path"][1][0] in {"project_comet", "project_beacon"}
    assert clamped_hop2["path"][1][0] != "project_atlas"
    expected_final = (
        "budget_mid" if clamped_hop2["path"][1][0] == "project_comet" else "budget_low"
    )
    assert clamped_hop2["final_entity"] == expected_final

    # Clamp final hop directly to a restricted allowed set
    clamped_final = reasoner.query_path(
        "alice",
        rels,
        clamps_per_hop=[None, None, {"budget_low", "budget_mid"}],
    )
    assert clamped_final["final_entity"] in {"budget_low", "budget_mid"}
    assert clamped_final["final_entity"] != "budget_high"

    # Mismatched clamps_per_hop length raises ValueError
    with pytest.raises(ValueError, match="clamps_per_hop length"):
        reasoner.query_path("alice", rels, clamps_per_hop=[None, None])


def test_solve_analogy_exact_and_noisy_cleanup() -> None:
    reasoner = HolographicMultiHopReasoner(dim=1024, n_buckets=16, sub_dim=512)

    # Construct unitary HRR relational analogies:
    #   v_queen = v_king  (*) v_female_of
    #   v_woman = v_man   (*) v_female_of
    #   v_paris = v_france (*) v_capital_of
    #   v_tokyo = v_japan  (*) v_capital_of
    #   v_berlin = v_germany (*) v_capital_of
    reasoner.bind_concept("queen", "king", "rel_female_of")
    reasoner.bind_concept("woman", "man", "rel_female_of")
    reasoner.bind_concept("actress", "actor", "rel_female_of")

    reasoner.bind_concept("paris", "france", "rel_capital_of")
    reasoner.bind_concept("tokyo", "japan", "rel_capital_of")
    reasoner.bind_concept("berlin", "germany", "rel_capital_of")

    distractors = [f"distractor_{i:03d}" for i in range(64)]
    codebook = [
        "king",
        "queen",
        "man",
        "woman",
        "actor",
        "actress",
        "france",
        "paris",
        "japan",
        "tokyo",
        "germany",
        "berlin",
        *distractors,
    ]

    # Exact relational analogies
    pred, conf = reasoner.solve_analogy("king", "queen", "man", codebook=codebook)
    assert pred == "woman"
    assert conf > 0.99

    pred, conf = reasoner.solve_analogy("king", "queen", "actor", codebook=codebook)
    assert pred == "actress"
    assert conf > 0.99

    pred, conf = reasoner.solve_analogy("france", "paris", "japan", codebook=codebook)
    assert pred == "tokyo"
    assert conf > 0.99

    pred, conf = reasoner.solve_analogy("tokyo", "japan", "berlin", codebook=codebook)
    assert pred == "germany"
    assert conf > 0.99

    # Identity analogy: A : A :: C : C
    pred, conf = reasoner.solve_analogy("king", "king", "japan", codebook=codebook)
    assert pred == "japan"
    assert conf > 0.99

    # Noisy observation cleaned up by Modern Hopfield settling
    rng = np.random.default_rng(42)
    clean_rome = hrr_bind(
        reasoner.vector("italy").astype(np.float64),
        reasoner.vector("rel_capital_of").astype(np.float64),
    )
    reasoner.register_vector("rome", clean_rome)
    noisy_paris = reasoner.vector("paris").astype(np.float64) + 0.35 * rng.normal(
        size=reasoner.memory.sub_dim
    ) / np.sqrt(reasoner.memory.sub_dim)
    noisy_paris /= np.linalg.norm(noisy_paris)
    reasoner.register_vector("paris_noisy", noisy_paris)

    pred, conf = reasoner.solve_analogy(
        "france", "paris_noisy", "italy", codebook=[*codebook, "rome"]
    )
    assert pred == "rome"
    assert conf > 0.99

    # Default codebook (without explicit codebook argument) resolves registered symbols
    pred_default, conf_default = reasoner.solve_analogy("france", "paris", "italy")
    assert pred_default == "rome"
    assert conf_default > 0.99


def test_module_level_benchmark_multihop_wrapper() -> None:
    metrics = benchmark_multihop(n_chains=40, hops=3)
    assert metrics["n_chains"] == 40
    assert metrics["n_triples"] == 120
    assert metrics["recall_1hop"] >= 0.95
    assert metrics["recall_2hop"] >= 0.95
    assert metrics["recall_3hop"] >= 0.95

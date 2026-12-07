# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Whole-Organism Tier-Routed Curriculum & Meta-Plasticity Orchestrator."""
from __future__ import annotations

import json

import numpy as np
import pytest

from soma.soma_organism_trainer import (
    DEFAULT_TITANS_HYPERPARAMS,
    ORGANISM_TRAINING_MATRIX,
    TIER_IDS,
    TierSpec,
    TitansHyperparams,
    TitansMetaPlasticityTrainer,
    WholeOrganismTrainingPlan,
    build_organism_training_plan,
    generate_synthetic_surprise_episodes,
    route_dataset_to_tier,
)


def test_organism_training_matrix_covers_all_five_tiers() -> None:
    assert tuple(ORGANISM_TRAINING_MATRIX.keys()) == TIER_IDS
    assert len(ORGANISM_TRAINING_MATRIX) == 5

    for tier_id, spec in ORGANISM_TRAINING_MATRIX.items():
        assert isinstance(spec, TierSpec)
        assert spec.tier_id == tier_id
        assert spec.objective
        assert spec.optimizer
        assert len(spec.data_modalities) >= 3
        assert spec.artifact_output
        assert spec.update_cadence

    assert "Muon+AdamW" in ORGANISM_TRAINING_MATRIX["tier0_spine"].optimizer
    assert "MTP" in ORGANISM_TRAINING_MATRIX["tier0_spine"].objective
    assert "STE 4-bit QAT" in ORGANISM_TRAINING_MATRIX["tier0_spine"].objective

    assert "Joint LLM-JEPA" in ORGANISM_TRAINING_MATRIX["tier1_jepa"].optimizer
    assert "SIGReg" in ORGANISM_TRAINING_MATRIX["tier1_jepa"].optimizer
    assert "EMA" in ORGANISM_TRAINING_MATRIX["tier1_jepa"].optimizer

    assert "Engram" in ORGANISM_TRAINING_MATRIX["tier2a_engram_memory"].objective
    assert "VSA" in ORGANISM_TRAINING_MATRIX["tier2a_engram_memory"].objective

    assert "CISPO" in ORGANISM_TRAINING_MATRIX["tier2b_skill_craft"].optimizer
    assert "Dynamic Frontier" in ORGANISM_TRAINING_MATRIX["tier2b_skill_craft"].optimizer
    assert "LoRA+/DoRA" in ORGANISM_TRAINING_MATRIX["tier2b_skill_craft"].optimizer
    assert "WeightSurgeon" in ORGANISM_TRAINING_MATRIX["tier2b_skill_craft"].optimizer

    assert "Meta-Trained Fast-Weight Rule" in ORGANISM_TRAINING_MATRIX["tier3_titans_plasticity"].optimizer
    assert "QR-SOAP" in ORGANISM_TRAINING_MATRIX["tier3_titans_plasticity"].optimizer

    with pytest.raises(ValueError):
        TierSpec(
            tier_id="tier99_unknown",
            objective="none",
            optimizer="none",
            data_modalities=("none",),
            artifact_output="none",
            update_cadence="never",
        )


def test_route_dataset_to_tier_routes_all_five_modalities() -> None:
    # Tier 0: broad prose / code / math / liquid reasoning
    assert route_dataset_to_tier({"prompt": "Prove sqrt(2) is irrational", "math": "proof"}) == "tier0_spine"
    assert route_dataset_to_tier({"code": "fn main() {}", "language": "rust"}) == "tier0_spine"
    assert route_dataset_to_tier({"text": "General liquid reasoning passage."}) == "tier0_spine"

    # Tier 1: execution transition tuples (state_before, action, state_after, outcome)
    assert (
        route_dataset_to_tier(
            {
                "state_before": {"cwd": "/tmp", "tests_passing": 10},
                "action": "apply_patch",
                "state_after": {"cwd": "/tmp", "tests_passing": 12},
                "outcome": "improved",
            }
        )
        == "tier1_jepa"
    )

    # Tier 2A: conditional Engram / .organ / .handbook static memory
    assert (
        route_dataset_to_tier({"fact_triple": ("NVMe_CAP", "offset", "0x0000")})
        == "tier2a_engram_memory"
    )
    assert (
        route_dataset_to_tier({"reference_doc": "POSIX mmap specification", "text": "mmap details"})
        == "tier2a_engram_memory"
    )
    assert (
        route_dataset_to_tier({"register_map": {"CR3": "0x1000"}, "api_spec": "SexOS MMU"})
        == "tier2a_engram_memory"
    )
    assert (
        route_dataset_to_tier({"historical_text": "RFC 791 IPv4 header layout"})
        == "tier2a_engram_memory"
    )

    # Tier 2B: specialist verifier-gated skill crafts (.craft)
    assert (
        route_dataset_to_tier({"bpy_script": "bpy.ops.mesh.primitive_cube_add()", "verifier_spec": "iou>=0.9"})
        == "tier2b_skill_craft"
    )
    assert (
        route_dataset_to_tier({"patch": "--- a/mm.rs\n+++ b/mm.rs", "verifier_spec": "cargo test"})
        == "tier2b_skill_craft"
    )
    assert (
        route_dataset_to_tier({"modality": "bobbin_shader", "code": "fn fragment() {}"})
        == "tier2b_skill_craft"
    )

    # Tier 3: live plasticity & surprise replay episodes
    assert (
        route_dataset_to_tier(
            {
                "episode_turns": [{"context": "oom panic", "lesson": "cap arena", "surprise": 0.85}],
                "surprise_score": 0.85,
            }
        )
        == "tier3_titans_plasticity"
    )
    assert route_dataset_to_tier({"surprise_score": 0.72, "text": "unexpected verifier fail"}) == "tier3_titans_plasticity"

    with pytest.raises(TypeError):
        route_dataset_to_tier(["not", "a", "dict"])  # type: ignore[arg-type]


def test_build_organism_training_plan_manifest_non_overlapping() -> None:
    mixed_records = [
        {"id": "r0", "text": "Derive Euler-Lagrange equation.", "modality": "math"},
        {"id": "r1", "code": "def quicksort(xs): return xs", "modality": "code"},
        {
            "id": "r2",
            "state_before": "build_red",
            "action": "fix_borrow_checker",
            "state_after": "build_green",
            "outcome": "pass",
        },
        {"id": "r3", "fact_triple": ("M4", "l2_cache_line", "128B")},
        {"id": "r4", "api_spec": "Metal4 compute pipeline descriptor"},
        {"id": "r5", "bpy_script": "import bpy; bpy.ops.render.render()", "verifier_spec": "clip>=0.85"},
        {"id": "r6", "patch": "@@ -1,2 +1,2 @@\n-old\n+new"},
        {
            "id": "r7",
            "episode_turns": [{"key": "dma_timeout", "value": "flush_ring", "surprise": 0.9}],
            "surprise_score": 0.9,
        },
    ]

    manifest = build_organism_training_plan(mixed_records, metadata={"run_id": "sleep_001"})

    # Serializes cleanly to JSON for fnords / soma sleep
    encoded = json.dumps(manifest)
    decoded = json.loads(encoded)

    assert decoded["schema_version"] == "soma.organism_training_plan.v1"
    assert decoded["total_records"] == len(mixed_records)
    assert decoded["routed_records"] == len(mixed_records)
    assert decoded["non_overlapping"] is True
    assert decoded["tier_order"] == list(TIER_IDS)
    assert decoded["metadata"]["run_id"] == "sleep_001"

    expected_counts = {
        "tier0_spine": 2,
        "tier1_jepa": 1,
        "tier2a_engram_memory": 2,
        "tier2b_skill_craft": 2,
        "tier3_titans_plasticity": 1,
    }
    assert decoded["routing_summary"] == expected_counts

    seen_ids: list[str] = []
    for tier_id in TIER_IDS:
        tier_entry = decoded["tiers"][tier_id]
        spec = ORGANISM_TRAINING_MATRIX[tier_id]
        assert tier_entry["optimizer"] == spec.optimizer
        assert tier_entry["objective"] == spec.objective
        assert tier_entry["artifact_output"] == spec.artifact_output
        assert tier_entry["record_count"] == expected_counts[tier_id]
        assert tier_entry["recommended_recipe"]["optimizer"] == spec.optimizer
        seen_ids.extend(rec["id"] for rec in tier_entry["records"])

    assert sorted(seen_ids) == sorted(r["id"] for r in mixed_records)
    assert len(decoded["fnords_targets"]) == 5

    # Empty input handling
    empty_plan = WholeOrganismTrainingPlan.from_records([]).to_dict()
    assert empty_plan["total_records"] == 0
    assert empty_plan["non_overlapping"] is True
    assert empty_plan["fnords_targets"] == []


def test_titans_meta_plasticity_improves_heldout_recall_and_adapts_in_3_turns() -> None:
    train_episodes = generate_synthetic_surprise_episodes(
        n_episodes=10, support_turns=3, dim=16, distractor_turns=1, seed=11
    )
    heldout_episodes = generate_synthetic_surprise_episodes(
        n_episodes=8, support_turns=3, dim=16, distractor_turns=1, seed=99
    )

    trainer = TitansMetaPlasticityTrainer(dim=16, initial_params=DEFAULT_TITANS_HYPERPARAMS)
    baseline_eval = trainer.evaluate_episodes(heldout_episodes, DEFAULT_TITANS_HYPERPARAMS)

    summary = trainer.meta_train(
        train_episodes,
        validation_episodes=heldout_episodes,
        steps=20,
        seed=42,
    )

    assert summary["final_val_recall"] > baseline_eval["recall_score"] + 0.20
    assert summary["improvement"] > 0.20

    speed = trainer.compare_adaptation_speed(heldout_episodes, max_turns=3)
    assert speed["meta_adapts_faster_in_k_turns"] is True
    turn3 = speed["curve"][-1]
    assert turn3["turns"] == 3
    assert turn3["meta_recall"] > turn3["baseline_recall"] + 0.20
    assert speed["meta_final"]["top1_accuracy"] > speed["baseline_final"]["top1_accuracy"]


def test_titans_atomic_rollback_on_recall_regression() -> None:
    episodes = generate_synthetic_surprise_episodes(
        n_episodes=6, support_turns=3, dim=16, distractor_turns=1, seed=5
    )
    good_params = TitansHyperparams(eta=0.55, theta=0.85, alpha_decay=0.05, surprise_threshold=0.35)
    trainer = TitansMetaPlasticityTrainer(dim=16, initial_params=good_params)
    pre_recall = trainer.evaluate_episodes(episodes)["recall_score"]

    # Deliberately terrible candidate (tiny step, huge decay, high threshold)
    regressing_params = TitansHyperparams(eta=0.0, theta=0.01, alpha_decay=0.88, surprise_threshold=0.95)
    outcome = trainer.apply_candidate_with_rollback(episodes, regressing_params)

    assert outcome["accepted"] is False
    assert outcome["rolled_back"] is True
    assert trainer.rollback_count == 1
    assert trainer.params == good_params
    assert outcome["active_recall"] == pytest.approx(pre_recall)
    assert outcome["candidate_recall"] < pre_recall


def test_titans_text_episodes_and_qr_soap_consolidation() -> None:
    text_episodes = [
        {
            "support_turns": [
                {"context": "nvme timeout queue full", "lesson": "increase queue depth and flush", "surprise": 0.85},
                {"context": "glsl shadow acne bias", "lesson": "slope scaled depth bias", "surprise": 0.78},
                {"context": "rust borrow lifetime split", "lesson": "split struct fields", "surprise": 0.81},
            ],
            "query_turns": [
                {"query": "nvme queue timeout", "target": "increase queue depth and flush"},
                {"query": "glsl shadow acne", "target": "slope scaled depth bias"},
                {"query": "rust lifetime split", "target": "split struct fields"},
            ],
        }
    ]
    trainer = TitansMetaPlasticityTrainer(
        dim=32,
        initial_params=TitansHyperparams(eta=0.5, theta=0.8, alpha_decay=0.05, surprise_threshold=0.35),
    )
    res = trainer.run_episode(text_episodes[0])
    assert res["admitted_turns"] == 3
    assert res["top1_accuracy"] == pytest.approx(1.0)
    assert res["recall_score"] > 0.75

    slow_w = np.eye(32, dtype=np.float64)
    consolidated = trainer.one_sided_qr_soap_consolidate(res["M"], slow_w, rank=4, blend=0.25)
    assert consolidated["consolidated_weight"].shape == (32, 32)
    assert consolidated["q_basis"].shape == (32, 4)
    # Q columns are orthonormal
    qtq = consolidated["q_basis"].T @ consolidated["q_basis"]
    assert np.allclose(qtq, np.eye(4), atol=1e-6)
    assert consolidated["update_frobenius_norm"] > 0.0

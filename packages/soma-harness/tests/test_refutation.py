# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 14: Orthogonal Fast-Weight Unlearning & Scientific Refutation Loop."""
from __future__ import annotations

import json

import numpy as np
import pytest

import soma_contract as sc
from soma.crystallize import CrystallizedFact, IntuitionCrystallizer
from soma.handbook import Handbook
from soma.plasticity import FastWeightScratchpad, PlasticityStore
from soma.refutation import ScientificRefutationEngine, orthogonal_unlearn


# ---------------------------------------------------------------------------
# 1. orthogonal_unlearn: subspace projection & orthogonal preservation
# ---------------------------------------------------------------------------


def test_orthogonal_unlearn_zeroes_subspace_and_preserves_orthogonal_lesson():
    pad = FastWeightScratchpad(dim=128)

    unlearn_keys = [
        "sysv.registers.rdi.width",
        "abi.align.u64",
    ]

    # Populate fast weights and momentum on the keys to be unlearned
    for _ in range(4):
        pad.update(
            unlearn_keys[0],
            "rdi width is 64 bits on x86_64",
            surprise=0.9,
            decay=0.02,
        )
        pad.update(
            unlearn_keys[1],
            "u64 alignment is 8 bytes",
            surprise=0.85,
            decay=0.02,
        )

    # Build the exact orthonormal basis Q for the unlearned keys
    K = np.column_stack([pad.embed(k) for k in unlearn_keys])
    Q, _ = np.linalg.qr(K)

    # Construct an unrelated lesson vector strictly orthogonal to span(Q)
    raw_other = pad.embed("dma ring buffer wraparound burst descriptor tail")
    k_orth = raw_other - Q @ (Q.T @ raw_other)
    k_orth /= np.linalg.norm(k_orth)
    assert abs(float(np.linalg.norm(Q.T @ k_orth))) < 1e-12

    # Inject associative memory + momentum along the orthogonal lesson direction
    # using the same Titans auto-associative outer-product structure
    pad.S += 0.45 * np.outer(k_orth, k_orth)
    pad.M += 0.85 * np.outer(k_orth, k_orth)

    orth_assoc_before = float(k_orth @ pad.M @ k_orth)
    orth_vec_norm_before = float(np.linalg.norm(pad.M @ k_orth))
    assert orth_assoc_before > 0.5
    assert float(np.linalg.norm(pad.M @ Q, ord="fro")) > 0.1
    assert float(np.linalg.norm(pad.S @ Q, ord="fro")) > 0.05

    stats = orthogonal_unlearn(pad, unlearn_keys)

    assert stats["unlearned_dim"] == 2
    assert stats["before_subspace_norm"] > 0.1
    assert stats["after_subspace_norm"] < 1e-6
    assert stats["preserved_orthogonal_norm"] > 0.5

    # Verify both M and S are annihilated on the unlearned subspace
    assert float(np.linalg.norm(pad.M @ Q, ord="fro")) < 1e-6
    assert float(np.linalg.norm(pad.S @ Q, ord="fro")) < 1e-6

    # Verify > 99% preservation of the orthogonal unrelated lesson's associative weight
    orth_assoc_after = float(k_orth @ pad.M @ k_orth)
    orth_vec_norm_after = float(np.linalg.norm(pad.M @ k_orth))
    assert orth_assoc_after / orth_assoc_before > 0.99
    assert orth_vec_norm_after / orth_vec_norm_before > 0.99


def test_orthogonal_unlearn_handles_duplicates_and_empty_keys():
    pad = FastWeightScratchpad(dim=64)
    pad.update("abi.stack.red_zone", "red zone is 128 bytes", surprise=0.8)
    m_norm_initial = float(np.linalg.norm(pad.M, ord="fro"))

    # Empty key list is a no-op
    empty_stats = orthogonal_unlearn(pad, [])
    assert empty_stats["unlearned_dim"] == 0
    assert empty_stats["before_subspace_norm"] == 0.0
    assert empty_stats["after_subspace_norm"] == 0.0
    assert empty_stats["preserved_orthogonal_norm"] == pytest.approx(m_norm_initial)

    # Duplicate keys collapse to rank 1 via SVD
    dup_stats = orthogonal_unlearn(pad, ["abi.stack.red_zone", "abi.stack.red_zone"])
    assert dup_stats["unlearned_dim"] == 1
    assert dup_stats["before_subspace_norm"] > 0.0
    assert dup_stats["after_subspace_norm"] < 1e-6


# ---------------------------------------------------------------------------
# 2. ScientificRefutationEngine: confirm, refute, demote, and rollback safety
# ---------------------------------------------------------------------------


def _seed_crystallized_handbook(bundle):
    cryst = IntuitionCrystallizer(bundle, min_support=3)
    facts = [
        CrystallizedFact(
            key="sysv.registers.rdi.width", value=64, support_count=5, consistency=1.0
        ),
        CrystallizedFact(
            key="abi.stack.red_zone", value=128, support_count=4, consistency=1.0
        ),
        CrystallizedFact(
            key="abi.align.u64", value=8, support_count=3, consistency=1.0
        ),
    ]
    return cryst.crystallize_handbook(facts, name="abi_laws", version="0.1.0")


def test_refutation_engine_confirms_matching_observation_without_demotion(bundle):
    orig_ref = _seed_crystallized_handbook(bundle)
    plasticity = PlasticityStore(bundle.root / "plasticity")
    engine = ScientificRefutationEngine(bundle, plasticity)

    res = engine.check_and_refute(
        "abi_laws",
        "abi.stack.red_zone",
        128,
        verifier="clang_abi_probe",
        evidence="x86_64-linux-gnu sysv check",
    )

    assert res["refuted"] is False
    assert res["status"] == "confirmed"
    assert res["value"] == 128

    # No tension raised, no replay recorded, no revised handbook created
    assert plasticity.graph.nodes == {}
    assert plasticity.read_surprise_replay() == []
    assert not (bundle.root / "handbooks" / "abi_laws-rev1.handbook").exists()

    # Original handbook hash is unchanged
    orig_dir = bundle.root / orig_ref["path"]
    assert sc.tree_hash(orig_dir) == orig_ref["hash"]


def test_refutation_engine_contradiction_raises_tension_and_emits_verified_revision(bundle):
    orig_ref = _seed_crystallized_handbook(bundle)
    orig_dir = bundle.root / orig_ref["path"]
    orig_hash = orig_ref["hash"]
    orig_rules_text = (orig_dir / "rules.json").read_text("utf-8")

    plasticity = PlasticityStore(bundle.root / "plasticity")
    engine = ScientificRefutationEngine(bundle, plasticity)

    # Reality shifts: kernel / win64 / -mno-red-zone build reports red_zone == 0
    res = engine.check_and_refute(
        "abi_laws",
        "abi.stack.red_zone",
        0,
        verifier="abi_probe_v2",
        evidence="compiled with -mno-red-zone under kernel target",
    )

    assert res["refuted"] is True
    assert res["old_value"] == 128
    assert res["observed_value"] == 0
    assert res["tension_node_id"] == "law:abi_laws:abi.stack.red_zone"
    assert res["counterfactual_seed"]["key"] == "abi.stack.red_zone"
    assert res["counterfactual_seed"]["old_value"] == 128
    assert res["counterfactual_seed"]["observed_value"] == 0
    assert res["counterfactual_seed"]["verifier"] == "abi_probe_v2"

    # 1. RelationalGraph epistemic tension raised and persisted
    node = plasticity.graph.nodes[res["tension_node_id"]]
    assert node["kind"] == "invariant"
    assert node["energy"] == pytest.approx(0.95)
    reloaded_plasticity = PlasticityStore.load(bundle.root / "plasticity")
    assert reloaded_plasticity.graph.nodes[res["tension_node_id"]]["energy"] == pytest.approx(0.95)

    # 2. Refutation episode logged to surprise_replay.jsonl
    replay = reloaded_plasticity.read_surprise_replay()
    assert len(replay) == 1
    assert replay[0]["passed"] is False
    assert replay[0]["surprise"] == pytest.approx(0.95)
    assert replay[0]["failure_mode"] == "law_refutation"

    # 3. Revised handbook exists, is BLAKE3-verified, demotes contradicted key,
    #    keeps unrelated laws, and logs refutation in refutations.json
    rev_ref = res["revised_handbook_ref"]
    assert rev_ref["name"] == "abi_laws-rev1"
    rev_dir = bundle.root / rev_ref["path"]
    assert rev_dir == bundle.root / "handbooks" / "abi_laws-rev1.handbook"
    assert rev_ref["hash"] == sc.tree_hash(rev_dir)
    assert rev_ref["hash"] != orig_hash

    rev_hb = Handbook(rev_ref["name"], rev_dir, expect_hash=rev_ref["hash"])
    assert rev_hb.get("rules.abi.stack.red_zone") is None
    assert rev_hb.get("rules.sysv.registers.rdi.width") == 64
    assert rev_hb.get("rules.abi.align.u64") == 8

    refutations = json.loads((rev_dir / "refutations.json").read_text("utf-8"))
    assert len(refutations) == 1
    entry = refutations[0]
    assert entry["key"] == "abi.stack.red_zone"
    assert entry["old_value"] == 128
    assert entry["observed_value"] == 0
    assert entry["verifier"] == "abi_probe_v2"
    assert entry["evidence"] == "compiled with -mno-red-zone under kernel target"
    assert "ts" in entry and entry["ts"]

    # 4. Original handbook is completely untouched (1 ms rollbackable!)
    assert sc.tree_hash(orig_dir) == orig_hash
    assert (orig_dir / "rules.json").read_text("utf-8") == orig_rules_text
    assert not (orig_dir / "refutations.json").exists()
    orig_hb = Handbook("abi_laws", orig_dir, expect_hash=orig_hash)
    assert orig_hb.get("rules.abi.stack.red_zone") == 128

    # 5. A second refutation against abi_laws emits abi_laws-rev2
    res2 = engine.check_and_refute(
        "abi_laws",
        "rules.abi.align.u64",
        4,
        verifier="abi_probe_i386",
        evidence="32-bit target alignment",
    )
    assert res2["refuted"] is True
    assert res2["revised_handbook_ref"]["name"] == "abi_laws-rev2"
    rev2_dir = bundle.root / res2["revised_handbook_ref"]["path"]
    assert res2["revised_handbook_ref"]["hash"] == sc.tree_hash(rev2_dir)
    assert sc.tree_hash(orig_dir) == orig_hash

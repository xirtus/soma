# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 9: Intuition-to-Law Crystallizer (soma.crystallize)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import soma_contract as sc
from soma.crystallize import CrystallizedFact, IntuitionCrystallizer
from soma.handbook import Handbook, load_handbooks
from soma.plasticity import PlasticityStore


# ---------------------------------------------------------------------------
# 1. mine_invariant_facts: strict 100% consistency & min_support gating
# ---------------------------------------------------------------------------


def test_mine_invariant_facts_strict_consistency_and_support(bundle):
    cryst = IntuitionCrystallizer(bundle, min_support=3)

    observations = [
        # Consistent fact with support == 4 (>= 3) -> MUST be kept
        {"key": "sysv.registers.rdi.width", "value": 64, "passed": True},
        {"key": "sysv.registers.rdi.width", "value": 64, "passed": True},
        {"key": "sysv.registers.rdi.width", "value": 64, "passed": True},
        {"key": "sysv.registers.rdi.width", "value": 64, "passed": True},
        # Failed observation on the same key should be ignored (not counted)
        {"key": "sysv.registers.rdi.width", "value": 32, "passed": False},
        # Consistent structured fact with support == 3 -> MUST be kept
        {"key": "abi.callee_saved", "value": ["rbx", "rbp", "r12"], "passed": True},
        {"key": "abi.callee_saved", "value": ["rbx", "rbp", "r12"], "passed": True},
        {"key": "abi.callee_saved", "value": ["rbx", "rbp", "r12"], "passed": True},
        # Contradictory passing observations (3 vs 1) -> MUST be rejected
        {"key": "abi.stack.red_zone", "value": 128, "passed": True},
        {"key": "abi.stack.red_zone", "value": 128, "passed": True},
        {"key": "abi.stack.red_zone", "value": 128, "passed": True},
        {"key": "abi.stack.red_zone", "value": 0, "passed": True},
        # Low-support fact (2 passing < min_support=3) -> MUST be rejected
        {"key": "abi.align.u128", "value": 16, "passed": True},
        {"key": "abi.align.u128", "value": 16, "passed": True},
        # Only failed observations -> MUST be rejected
        {"key": "abi.broken.flag", "value": True, "passed": False},
        {"key": "abi.broken.flag", "value": True, "passed": False},
        {"key": "abi.broken.flag", "value": True, "passed": False},
        # bool vs int type contradiction (True vs 1) -> MUST be rejected
        {"key": "abi.strict_bool", "value": True, "passed": True},
        {"key": "abi.strict_bool", "value": True, "passed": True},
        {"key": "abi.strict_bool", "value": 1, "passed": True},
    ]

    facts = cryst.mine_invariant_facts(observations)
    by_key = {f.key: f for f in facts}

    assert set(by_key) == {"sysv.registers.rdi.width", "abi.callee_saved"}

    rdi = by_key["sysv.registers.rdi.width"]
    assert rdi.value == 64
    assert rdi.support_count == 4
    assert rdi.consistency == 1.0

    callee = by_key["abi.callee_saved"]
    assert callee.value == ["rbx", "rbp", "r12"]
    assert callee.support_count == 3
    assert callee.consistency == 1.0


def test_crystallized_fact_rejects_non_unit_consistency():
    with pytest.raises(ValueError, match="consistency == 1.0"):
        CrystallizedFact(key="a.b", value=1, support_count=3, consistency=0.95)


# ---------------------------------------------------------------------------
# 2. crystallize_handbook: BLAKE3 verification, exact lookup & epoch flip
# ---------------------------------------------------------------------------


def test_crystallize_handbook_blake3_and_exact_lookup(bundle):
    cryst = IntuitionCrystallizer(bundle, min_support=3)

    facts = [
        CrystallizedFact(key="sysv.registers.rdi.width", value=64, support_count=5, consistency=1.0),
        CrystallizedFact(key="sysv.registers.rax.role", value="return", support_count=4, consistency=1.0),
        CrystallizedFact(key="rules.abi.align.u64", value=8, support_count=3, consistency=1.0),
        CrystallizedFact(key="page_size", value=4096, support_count=6, consistency=1.0),
    ]

    ref = cryst.crystallize_handbook(facts, name="crystallized", version="0.1.0")

    hb_dir = bundle.root / ref["path"]
    assert hb_dir == bundle.root / "handbooks" / "crystallized.handbook"
    assert (hb_dir / "rules.json").is_file()
    assert (hb_dir / "provenance.json").is_file()

    # Exact BLAKE3 tree hash check
    assert ref["name"] == "crystallized"
    assert ref["version"] == "0.1.0"
    assert ref["hash"] == sc.tree_hash(hb_dir)

    # Provenance records support counts & timestamps
    prov = json.loads((hb_dir / "provenance.json").read_text("utf-8"))
    assert prov["fact_count"] == len(facts)
    assert prov["facts"]["sysv.registers.rdi.width"]["support_count"] == 5
    assert prov["facts"]["sysv.registers.rdi.width"]["consistency"] == 1.0
    assert "crystallized_at" in prov["facts"]["sysv.registers.rdi.width"]

    # Direct Handbook load with hash verification and 100% dotted-key recall
    hb = Handbook("crystallized", hb_dir, expect_hash=ref["hash"])
    assert hb.get("rules.sysv.registers.rdi.width") == 64
    assert hb.get("rules.sysv.registers.rax.role") == "return"
    assert hb.get("rules.abi.align.u64") == 8
    assert hb.get("rules.page_size") == 4096

    # Ready for an atomic epoch flip in Bundle
    cand = bundle.propose(add_handbooks=[ref], reason="crystallize verified invariants")
    promoted = bundle.promote(cand, require_receipt=False)
    assert promoted["epoch"] == 1
    assert bundle.verify()["epoch"] == 1

    loaded_hbs = load_handbooks(bundle)
    assert len(loaded_hbs) == 1
    assert loaded_hbs[0].get("rules.sysv.registers.rdi.width") == 64


# ---------------------------------------------------------------------------
# 3. crystallize_organ: MetaTopologySynthesizer -> verified soma.craft/0.2
# ---------------------------------------------------------------------------


def test_crystallize_organ_verified_gguf_craft(bundle, tmp_path):
    cryst = IntuitionCrystallizer(bundle, min_support=3)

    # Repeatedly-verified relational observations (valid & invalid capability/lock transitions)
    relational_observations = [
        ("kernel", "acquires", "spinlock", True),
        ("kernel", "acquires", "spinlock", True),
        ("kernel", "acquires", "spinlock", True),
        ("driver", "reads", "mmio_reg", True),
        ("driver", "reads", "mmio_reg", True),
        ("driver", "writes", "mmio_reg", True),
        ("user", "calls", "syscall", True),
        ("user", "calls", "syscall", True),
        # Invalid relational tuples
        ("user", "acquires", "spinlock", False),
        ("user", "acquires", "spinlock", False),
        ("user", "writes", "mmio_reg", False),
        ("user", "reads", "mmio_reg", False),
        ("spinlock", "calls", "syscall", False),
        ("mmio_reg", "acquires", "kernel", False),
        # Contradictory noise tuple -> should be filtered out safely
        ("driver", "calls", "syscall", True),
        ("driver", "calls", "syscall", False),
    ]

    out_dir = tmp_path / "organs" / "kernel-laws.craft"
    result = cryst.crystallize_organ(
        relational_observations,
        out_dir,
        name="kernel-laws",
        version="0.1.0",
        domains=("systems", "kernel"),
        steps=160,
        seed=7,
    )

    expected_base_hash = bundle.active()["spine"]["hash"]
    assert result["name"] == "kernel-laws"
    assert result["version"] == "0.1.0"
    assert result["kind"] == "organ"
    assert result["base_hash"] == expected_base_hash
    assert Path(result["path"]) == out_dir

    # Verified via soma_contract.verify_craft_dir against active spine hash
    verified_doc = sc.verify_craft_dir(out_dir, base_hash=expected_base_hash)
    assert verified_doc["schema"] == "soma.craft/0.2"
    assert verified_doc["kind"] == "organ"
    assert verified_doc["base"]["hash"] == expected_base_hash
    assert sc.content_hash(verified_doc) == result["hash"]

    # GGUF weights exist and synthesizer achieved clean separation
    gguf_files = list((out_dir / "organ").glob("*.gguf"))
    assert len(gguf_files) == 1
    assert result["calibration"]["auroc"] >= 0.95


# ---------------------------------------------------------------------------
# 4. prune_crystallized_fast_weights: reclaim slots, keep non-crystallized
# ---------------------------------------------------------------------------


def test_prune_crystallized_fast_weights_preserves_uncrystallized(bundle):
    cryst = IntuitionCrystallizer(bundle, min_support=3)
    plasticity = PlasticityStore(bundle.root / "plasticity")

    # Add two lessons corresponding to facts that will be crystallized
    plasticity.scratchpad.update(
        "checking sysv.registers.rdi.width during ABI codegen",
        "sysv.registers.rdi.width is always 64 bits on x86_64",
        surprise=0.85,
    )
    plasticity.scratchpad.update(
        "alignment check for abi.align.u64",
        "abi.align.u64 must be 8 bytes in repr(C)",
        surprise=0.80,
    )
    # Add two unrelated / still-tentative lessons that must NOT be pruned
    plasticity.scratchpad.update(
        "DMA ring buffer wraparound bug under burst load",
        "Check head/tail modulo power-of-two mask before advancing descriptor",
        surprise=0.90,
    )
    plasticity.scratchpad.update(
        "checking sysv.registers.rdi.width_ext speculative extension",
        "Keep speculative width_ext note until verified",
        surprise=0.70,
    )
    plasticity.save()
    assert len(plasticity.scratchpad.notes) == 4

    facts = [
        CrystallizedFact(key="sysv.registers.rdi.width", value=64, support_count=4, consistency=1.0),
        CrystallizedFact(key="rules.abi.align.u64", value=8, support_count=3, consistency=1.0),
    ]

    pruned = cryst.prune_crystallized_fast_weights(plasticity, facts)
    assert pruned == 2
    assert len(plasticity.scratchpad.notes) == 2

    remaining_lessons = {n["lesson"] for n in plasticity.scratchpad.notes}
    assert remaining_lessons == {
        "Check head/tail modulo power-of-two mask before advancing descriptor",
        "Keep speculative width_ext note until verified",
    }

    # Verify persistence on disk
    reloaded = PlasticityStore.load(bundle.root / "plasticity")
    assert len(reloaded.scratchpad.notes) == 2
    assert {n["lesson"] for n in reloaded.scratchpad.notes} == remaining_lessons

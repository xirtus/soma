# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Megawave XIII-4 SpecMiningOrgan & verifiable spec crystallization."""
from __future__ import annotations

from pathlib import Path
import tomllib

import pytest

from soma.spec_synthesizer import (
    PropertyInvariant,
    RatificationError,
    SpecMiningOrgan,
    SpecProposal,
)


ELF_INTENT = (
    "Align ELF64 section offsets to 8-byte alignment, non-negative, "
    "and monotonic without OOB"
)


def test_mine_elf64_intent_synthesizes_invariants_and_card() -> None:
    organ = SpecMiningOrgan()
    proposal = organ.mine_spec_from_intent(ELF_INTENT, proposal_id="elf64-align")

    assert proposal.proposal_id == "elf64-align"
    assert proposal.status == "pending"
    assert proposal.ratified_by is None
    assert len(proposal.digest) == 64

    kinds = {inv.kind for inv in proposal.invariants}
    assert {"alignment", "non_negative", "monotonic", "no_oob"}.issubset(kinds)

    align_invs = [inv for inv in proposal.invariants if inv.kind == "alignment"]
    assert len(align_invs) == 1
    assert align_invs[0].params["align"] == 8
    assert "8" in align_invs[0].handbook_rule

    # Boundary fuzz inputs must cover negative probes and 8-byte alignment edges.
    for boundary in (-1, 0, 1, 7, 8, 9, 15, 16, 4096):
        assert boundary in proposal.fuzz_inputs

    card_from_prop = proposal.render_ratification_card()
    card_from_organ = organ.render_ratification_card(proposal)
    assert card_from_prop == card_from_organ
    assert "elf64-align" in card_from_prop
    assert "PENDING" in card_from_prop
    assert "alignment" in card_from_prop
    assert "non_negative" in card_from_prop
    assert "monotonic" in card_from_prop
    assert "no_oob" in card_from_prop
    assert len(card_from_prop.splitlines()) <= 25


def test_crystallize_fails_closed_on_pending_and_rejected(tmp_path: Path) -> None:
    organ = SpecMiningOrgan()
    pending = organ.mine_spec_from_intent(ELF_INTENT)

    pending_dir = tmp_path / "pending_out"
    with pytest.raises(RatificationError, match="fail-closed"):
        organ.crystallize_verifier(pending, pending_dir)
    assert not (pending_dir / "ratified_handbook.toml").exists()

    rejected = organ.reject_proposal(pending, reason="needs tighter upper bound")
    assert rejected.status == "rejected"
    assert rejected.rejection_reason == "needs tighter upper bound"

    rejected_dir = tmp_path / "rejected_out"
    with pytest.raises(RatificationError, match="fail-closed"):
        organ.crystallize_verifier(rejected, rejected_dir)
    assert not (rejected_dir / "ratified_handbook.toml").exists()

    with pytest.raises(RatificationError):
        organ.ratify_proposal(rejected, approver="human")


def test_crystallize_succeeds_on_ratified_and_writes_toml(tmp_path: Path) -> None:
    organ = SpecMiningOrgan()
    proposal = organ.mine_spec_from_intent(ELF_INTENT, proposal_id="elf64-ratified")
    ratified = organ.ratify_proposal(proposal, approver="parent-agent")

    assert ratified.status == "ratified"
    assert ratified.ratified_by == "parent-agent"

    out_dir = tmp_path / "crystallized"
    bundle = organ.crystallize_verifier(ratified, out_dir)

    handbook_path = Path(bundle["handbook_path"])
    assert handbook_path.name == "ratified_handbook.toml"
    assert handbook_path.exists()
    assert callable(bundle["check_candidate"])
    assert bundle["invariant_count"] == len(ratified.invariants)

    parsed = tomllib.loads(handbook_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "soma.spec_handbook/0.1"
    assert parsed["proposal_id"] == "elf64-ratified"
    assert parsed["status"] == "ratified"
    assert parsed["ratified_by"] == "parent-agent"
    assert parsed["digest"] == ratified.digest
    assert parsed["fuzz_inputs"] == ratified.fuzz_inputs
    assert "alignment_8" in parsed["invariants"]
    assert parsed["invariants"]["alignment_8"]["params"]["align"] == 8
    assert "non_negative" in parsed["invariants"]
    assert "monotonic" in parsed["invariants"]


def test_crystallized_verifier_passes_compliant_and_catches_bugs(tmp_path: Path) -> None:
    organ = SpecMiningOrgan()
    proposal = organ.mine_spec_from_intent(ELF_INTENT)
    organ.ratify_proposal(proposal, approver="human")
    verifier = organ.crystallize_verifier(proposal, tmp_path / "verifiers")
    check_candidate = verifier["check_candidate"]

    def compliant_align8(offset: int) -> int:
        clamped = 0 if offset < 0 else offset
        return ((clamped + 7) // 8) * 8

    ok_res = check_candidate(compliant_align8)
    assert ok_res["passed"] is True
    assert ok_res["passed_count"] == len(proposal.invariants)
    assert ok_res["failed_invariants"] == []
    assert ok_res["failures"] == []

    def buggy_unaligned(offset: int) -> int:
        return 0 if offset < 0 else offset

    unaligned_res = check_candidate(buggy_unaligned)
    assert unaligned_res["passed"] is False
    assert "alignment_8" in unaligned_res["failed_invariants"]

    def buggy_negative(offset: int) -> int:
        return ((offset + 7) // 8) * 8

    negative_res = check_candidate(buggy_negative)
    assert negative_res["passed"] is False
    assert "non_negative" in negative_res["failed_invariants"]

    def buggy_non_monotonic(offset: int) -> int:
        return 16 if offset <= 0 else 8

    mono_res = check_candidate(buggy_non_monotonic)
    assert mono_res["passed"] is False
    assert "monotonic" in mono_res["failed_invariants"]

    def buggy_oob(offset: int) -> int:
        table = [0, 8, 16]
        return table[offset]

    oob_res = check_candidate(buggy_oob)
    assert oob_res["passed"] is False
    assert "no_oob" in oob_res["failed_invariants"]


def test_bounds_idempotent_and_page_alignment_mining(tmp_path: Path) -> None:
    organ = SpecMiningOrgan()
    prop = organ.mine_spec_from_intent(
        "Clamp value in range [0, 255] with 4096-byte page alignment optional? No: "
        "Clamp byte score in range [0, 255] and canonicalize idempotently"
    )
    # Test explicit bounds + idempotent without extra 4096 alignment noise
    prop_bounds = organ.mine_spec_from_intent(
        "Clamp byte score in range [0, 255] and canonicalize idempotently"
    )
    kinds = {inv.kind for inv in prop_bounds.invariants}
    assert {"bounds", "idempotent"}.issubset(kinds)
    assert -1 in prop_bounds.fuzz_inputs
    assert 0 in prop_bounds.fuzz_inputs
    assert 255 in prop_bounds.fuzz_inputs
    assert 256 in prop_bounds.fuzz_inputs

    organ.ratify_proposal(prop_bounds, approver="human")
    check = organ.crystallize_verifier(prop_bounds, tmp_path / "bounds")["check_candidate"]

    assert check(lambda x: max(0, min(255, x)))["passed"] is True
    assert check(lambda x: x + 1)["passed"] is False

    prop_page = organ.mine_spec_from_intent("Align buffer sizes to 4096-byte boundary")
    align_invs = [inv for inv in prop_page.invariants if inv.kind == "alignment"]
    assert align_invs[0].params["align"] == 4096
    assert 4095 in prop_page.fuzz_inputs
    assert 4096 in prop_page.fuzz_inputs
    assert 4097 in prop_page.fuzz_inputs

    # Ambiguous intent falls back to a custom invariant rather than empty invariants.
    prop_vague = organ.mine_spec_from_intent("Transform input payload deterministically")
    assert len(prop_vague.invariants) == 1
    assert prop_vague.invariants[0].kind == "custom"
    assert prop.invariants  # non-empty


def test_tampered_proposal_digest_fails_closed(tmp_path: Path) -> None:
    organ = SpecMiningOrgan()
    proposal = organ.mine_spec_from_intent(ELF_INTENT)
    # Mutate invariants after digest generation -> ratification must fail closed.
    proposal.invariants.append(
        PropertyInvariant(
            invariant_id="injected",
            description="Injected constraint",
            kind="custom",
        )
    )
    with pytest.raises(RatificationError, match="digest mismatch"):
        organ.ratify_proposal(proposal, approver="human")

    # Even if status is manually forced to ratified, crystallize_verifier still rejects.
    forced = SpecProposal(
        proposal_id="forced",
        task_description="tampered",
        invariants=proposal.invariants,
        fuzz_inputs=proposal.fuzz_inputs,
        status="ratified",
        ratified_by="attacker",
        digest="0" * 64,
    )
    with pytest.raises(RatificationError, match="digest integrity"):
        organ.crystallize_verifier(forced, tmp_path / "tampered")

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 33: Zone-of-Proximal-Development (ZPD) Adaptive Curriculum Generator."""
from __future__ import annotations

import math

import pytest

from egm.handbook_clamp import clamp_struct_constraints
from soma.curriculum import (
    BUILT_IN_DOMAINS,
    CurriculumTask,
    ZpdCurriculumGenerator,
    compute_protocol_frame,
    compute_struct_layout,
    evaluate_mmio_chain,
    verify_curriculum_task,
)


def test_zpd_escalates_on_high_pass_rate_and_clamps_at_max() -> None:
    gen = ZpdCurriculumGenerator(initial_difficulty=3)
    assert gen.current_difficulty("struct-layout") == 3

    # 5/6 = 0.8333 > 0.75 -> escalate 3 -> 4
    res = gen.record_outcomes("struct-layout", 3, [True, True, True, True, True, False])
    assert res["domain"] == "struct-layout"
    assert res["prev_difficulty"] == 3
    assert res["new_difficulty"] == 4
    assert res["recent_pass_rate"] == pytest.approx(5 / 6)
    assert res["action"] == "escalate"
    assert gen.current_difficulty("struct-layout") == 4

    # Subsequent batch uses escalated difficulty
    batch = gen.next_batch("struct-layout", n=4, seed=7)
    assert len(batch) == 4
    assert all(t.difficulty == 4 for t in batch)

    # Clamping at max difficulty (10)
    capped = gen.record_outcomes("struct-layout", 10, [True] * 6)
    assert capped["prev_difficulty"] == 10
    assert capped["new_difficulty"] == 10
    assert capped["recent_pass_rate"] == pytest.approx(1.0)
    assert capped["action"] == "hold"


def test_zpd_eases_on_low_pass_rate_and_clamps_at_min() -> None:
    gen = ZpdCurriculumGenerator(initial_difficulty=5)

    # 2/6 = 0.3333 < 0.45 -> ease 5 -> 4
    res = gen.record_outcomes("protocol-frame", 5, [True, False, False, True, False, False])
    assert res["domain"] == "protocol-frame"
    assert res["prev_difficulty"] == 5
    assert res["new_difficulty"] == 4
    assert res["recent_pass_rate"] == pytest.approx(2 / 6)
    assert res["action"] == "ease"
    assert gen.current_difficulty("protocol-frame") == 4

    # Subsequent batch uses eased difficulty
    batch = gen.next_batch("protocol-frame", n=3, seed=11)
    assert all(t.difficulty == 4 for t in batch)

    # Clamping at min difficulty (1)
    floored = gen.record_outcomes("protocol-frame", 1, [False] * 6)
    assert floored["prev_difficulty"] == 1
    assert floored["new_difficulty"] == 1
    assert floored["recent_pass_rate"] == pytest.approx(0.0)
    assert floored["action"] == "hold"


def test_zpd_holds_stable_inside_band() -> None:
    gen = ZpdCurriculumGenerator(initial_difficulty=4)

    # Exactly target pass rate 0.60 (6/10) -> hold
    r_mid = gen.record_outcomes("mmio-invariants", 4, [True] * 6 + [False] * 4)
    assert r_mid["prev_difficulty"] == 4
    assert r_mid["new_difficulty"] == 4
    assert r_mid["recent_pass_rate"] == pytest.approx(0.60)
    assert r_mid["action"] == "hold"

    # Boundary 0.45 (9/20) -> hold
    gen_lo = ZpdCurriculumGenerator(initial_difficulty=4, window=20)
    r_lo = gen_lo.record_outcomes("mmio-invariants", 4, [True] * 9 + [False] * 11)
    assert r_lo["recent_pass_rate"] == pytest.approx(0.45)
    assert r_lo["new_difficulty"] == 4
    assert r_lo["action"] == "hold"

    # Boundary 0.75 (15/20) -> hold
    gen_hi = ZpdCurriculumGenerator(initial_difficulty=4, window=20)
    r_hi = gen_hi.record_outcomes("mmio-invariants", 4, [True] * 15 + [False] * 5)
    assert r_hi["recent_pass_rate"] == pytest.approx(0.75)
    assert r_hi["new_difficulty"] == 4
    assert r_hi["action"] == "hold"


def test_rolling_window_and_domain_isolation() -> None:
    gen = ZpdCurriculumGenerator(initial_difficulty=4, window=4)

    # Start with 2/4 = 0.50 -> hold
    r1 = gen.record_outcomes("struct-layout", 4, [True, False, True, False])
    assert r1["action"] == "hold"
    assert gen.rolling_pass_rate("struct-layout", 4) == pytest.approx(0.50)

    # Push 4 Trues: rolling window (size 4) becomes 4/4 = 1.0 -> escalate 4 -> 5
    r2 = gen.record_outcomes("struct-layout", 4, [True, True, True, True])
    assert r2["recent_pass_rate"] == pytest.approx(1.0)
    assert r2["new_difficulty"] == 5
    assert r2["action"] == "escalate"

    # Other domains remain unaffected
    assert gen.current_difficulty("protocol-frame") == 4
    assert gen.current_difficulty("mmio-invariants") == 4
    assert gen.rolling_pass_rate("protocol-frame", 4) is None


@pytest.mark.parametrize("domain", BUILT_IN_DOMAINS)
def test_determinism_by_seed(domain: str) -> None:
    g1 = ZpdCurriculumGenerator(initial_difficulty=6)
    g2 = ZpdCurriculumGenerator(initial_difficulty=6)

    b1 = g1.next_batch(domain, n=6, seed=12345)
    b2 = g2.next_batch(domain, n=6, seed=12345)
    b1_repeat = g1.next_batch(domain, n=6, seed=12345)
    b_diff = g1.next_batch(domain, n=6, seed=99999)

    assert b1 == b2
    assert b1 == b1_repeat
    assert [t.task_id for t in b1] != [t.task_id for t in b_diff]
    assert [t.seed for t in b1] != [t.seed for t in b_diff]
    for task in b1:
        assert isinstance(task, CurriculumTask)
        assert task.domain == domain
        assert task.difficulty == 6
        assert task.prompt
        assert isinstance(task.spec, dict)
        assert isinstance(task.ground_truth, dict)


def test_struct_layout_scaling_and_handbook_clamp_ground_truth() -> None:
    gen = ZpdCurriculumGenerator()
    seen_reprs_high: set[str] = set()

    for d in range(1, 11):
        batch = gen.next_batch("struct-layout", n=6, seed=42, difficulty=d)
        assert len(batch) == 6
        for task in batch:
            assert task.difficulty == d
            assert task.spec["field_count"] == 2 + d
            assert len(task.spec["field_types"]) == 2 + d
            assert verify_curriculum_task(task)
            assert gen.verify_task(task, task.ground_truth)

            # Direct verification via egm.handbook_clamp.clamp_struct_constraints
            clamps = clamp_struct_constraints(
                task.spec["field_types"], repr_name=task.spec["repr"]
            )
            gt = task.ground_truth
            assert gt["pads"] == list(clamps.exact_pads)
            assert gt["tail"] == clamps.exact_tail
            assert gt["align"] == clamps.exact_align
            assert gt["size"] == clamps.exact_size
            assert clamps.violation_energy(gt) == 0.0

            # Perturbed candidate must violate hard clamp (+inf energy)
            wrong = dict(gt)
            wrong["tail"] = (gt["tail"] + 1) % 8
            assert math.isinf(clamps.violation_energy(wrong))
            assert not gen.verify_task(task, wrong)

            if d >= 7:
                seen_reprs_high.add(task.spec["repr"])

    assert len(seen_reprs_high) >= 2


def test_protocol_frame_scaling_and_exact_ground_truth() -> None:
    gen = ZpdCurriculumGenerator()
    low_batch = gen.next_batch("protocol-frame", n=4, seed=10, difficulty=1)
    high_batch = gen.next_batch("protocol-frame", n=4, seed=10, difficulty=10)

    assert all(t.spec["payload_len"] == 6 for t in low_batch)
    assert all(t.spec["checksum_algo"] in ("sum8", "xor8") for t in low_batch)
    assert all(t.spec["tlvs"] == [] for t in low_batch)

    assert all(t.spec["payload_len"] == 24 for t in high_batch)
    assert all(t.spec["checksum_algo"] == "crc32" for t in high_batch)
    assert all(len(t.spec["tlvs"]) == 4 for t in high_batch)
    assert all(t.spec["pad_to"] == 8 for t in high_batch)

    for d in range(1, 11):
        for task in gen.next_batch("protocol-frame", n=3, seed=77, difficulty=d):
            recomputed = compute_protocol_frame(task.spec)
            assert task.ground_truth == recomputed
            assert verify_curriculum_task(task)
            # Frame hex decodes cleanly and matches total_frame_len
            raw = bytes.fromhex(task.ground_truth["frame_hex"])
            assert len(raw) == task.ground_truth["total_frame_len"]
            assert raw.endswith(bytes.fromhex(task.ground_truth["checksum_hex"]))


def test_mmio_invariants_scaling_and_exact_ground_truth() -> None:
    gen = ZpdCurriculumGenerator()
    saw_safe = False
    saw_fault = False

    for d in range(1, 11):
        batch = gen.next_batch("mmio-invariants", n=6, seed=31, difficulty=d)
        for task in batch:
            assert task.spec["chain_depth"] == 2 + d
            assert len(task.spec["operations"]) == 2 + d
            assert (task.spec["dma"] is not None) == (d >= 6)
            recomputed = evaluate_mmio_chain(task.spec)
            assert task.ground_truth == recomputed
            assert verify_curriculum_task(task)
            if task.ground_truth["safe"]:
                saw_safe = True
                assert task.ground_truth["violation_count"] == 0
                assert task.ground_truth["first_violation_step"] is None
            else:
                saw_fault = True
                assert task.ground_truth["violation_count"] >= 1
                assert task.ground_truth["first_violation_step"] is not None

    assert saw_safe and saw_fault


def test_unknown_domain_and_invalid_init_raise() -> None:
    gen = ZpdCurriculumGenerator()
    with pytest.raises(ValueError, match="unknown curriculum domain"):
        gen.next_batch("nonexistent-domain")

    with pytest.raises(ValueError):
        ZpdCurriculumGenerator(initial_difficulty=0)

    with pytest.raises(ValueError):
        ZpdCurriculumGenerator(lower_bound=0.80, target_pass_rate=0.60, upper_bound=0.75)

    # compute_struct_layout sanity
    sample = compute_struct_layout({"field_types": ["u8", "u32"], "repr": "C"})
    assert sample["pads"] == [0, 3]
    assert sample["offsets"] == [0, 4]
    assert sample["size"] == 8

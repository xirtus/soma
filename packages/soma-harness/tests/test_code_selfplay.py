# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Adversarial Self-Play Code Curriculum (soma.code_selfplay)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.code_selfplay import (
    SelfPlayCurriculum,
    SelfPlayTask,
    inject_code_mutation,
)

RUST_FULL_SNIPPET = """\
#[repr(C)]
pub struct RingHeader {
    pub head: u64,
    pub tail: u32,
    pub flags: u32,
}

const PAGE_ALIGN: usize = 4096;
const IRQ_MASK: u32 = 0x1000;

pub fn push_slot(buf: &mut [u8], idx: usize, lock_a: &Mutex<u64>, lock_b: &Mutex<u64>) -> bool {
    if idx < buf.len() {
        let _a = lock_a.lock().unwrap();
        let _b = lock_b.lock().unwrap();
        let aligned = (idx + 8) & !(PAGE_ALIGN - 1);
        buf[idx] = (aligned as u32 & IRQ_MASK) as u8;
        return true;
    }
    false
}
"""

PYTHON_FULL_SNIPPET = """\
import ctypes
import threading

PAGE_SIZE = 4096
STATUS_MASK = 0x1000

class PacketHeader(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("length", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
    ]

def process_packet(buf: bytearray, idx: int, lock_a: threading.Lock, lock_b: threading.Lock) -> bool:
    if idx < len(buf):
        lock_a.acquire()
        lock_b.acquire()
        try:
            aligned = (idx + 8) & ~(PAGE_SIZE - 1)
            buf[idx] = (aligned & STATUS_MASK) & 0xFF
            return True
        finally:
            lock_b.release()
            lock_a.release()
    return False
"""


def test_level1_boundary_comparison_and_alignment_mutations() -> None:
    rust_cmp = "pub fn bounded(idx: usize, len: usize) -> Vec<u8> {\n    if idx < len { return vec![1]; }\n    vec![]\n}\n"
    mutated, kinds = inject_code_mutation(rust_cmp, difficulty=1, seed=0)
    assert mutated != rust_cmp
    assert kinds == ["boundary_comparison_flip"]
    assert "if idx <= len" in mutated
    # Ensure Rust return arrow and generic brackets stay intact.
    assert "-> Vec<u8>" in mutated

    align_only = "const STRIDE: usize = 8;\nconst PAGE: usize = 4096;\n"
    seen_outputs: set[str] = set()
    for s in range(12):
        m, k = inject_code_mutation(align_only, difficulty=1, seed=s)
        assert m != align_only
        assert k == ["alignment_constant_shift"]
        seen_outputs.add(m)
    assert any("= 4;" in out for out in seen_outputs)
    assert any("= 2048;" in out for out in seen_outputs)


def test_level2_abi_struct_and_register_mask_mutations() -> None:
    repr_code = "#[repr(C)]\npub struct Frame {\n    pub base: u64,\n    pub tag: u32,\n}\n"
    seen_kinds: set[str] = set()
    for s in range(20):
        m, k = inject_code_mutation(repr_code, difficulty=2, seed=s)
        assert m != repr_code
        assert len(k) == 1
        seen_kinds.add(k[0])
        if k[0] == "abi_repr_break":
            assert "#[repr(packed)]" in m
        elif k[0] == "abi_field_reorder":
            assert m.index("pub tag: u32") < m.index("pub base: u64")
    assert "abi_repr_break" in seen_kinds
    assert "abi_field_reorder" in seen_kinds

    reg_code = "const CTRL_REG: u32 = 0x1000;\n"
    m_reg, k_reg = inject_code_mutation(reg_code, difficulty=2, seed=0)
    assert m_reg != reg_code
    assert k_reg == ["register_mask_invert"]
    assert "0x1004" in m_reg


def test_level3_lock_order_swap_and_guard_bypass() -> None:
    lock_code = (
        "fn transfer(a: &Mutex<u32>, b: &Mutex<u32>) {\n"
        "    let _g1 = a.lock().unwrap();\n"
        "    let _g2 = b.lock().unwrap();\n"
        "}\n"
    )
    m_lock, k_lock = inject_code_mutation(lock_code, difficulty=3, seed=0)
    assert m_lock != lock_code
    assert k_lock == ["lock_order_swap"]
    assert m_lock.index("b.lock()") < m_lock.index("a.lock()")

    guard_code = (
        "fn read_at(buf: &[u8], idx: usize, len: usize) -> u8 {\n"
        "    if idx < len {\n"
        "        return buf[idx];\n"
        "    }\n"
        "    0\n"
        "}\n"
    )
    m_guard, k_guard = inject_code_mutation(guard_code, difficulty=3, seed=0)
    assert m_guard != guard_code
    assert k_guard == ["guard_bypass"]
    assert "if true {" in m_guard


def test_level4_compound_multi_invariant_applies_multiple_orthogonal_faults() -> None:
    for snippet in (RUST_FULL_SNIPPET, PYTHON_FULL_SNIPPET):
        for seed in (0, 3, 7):
            mutated, kinds = inject_code_mutation(snippet, difficulty=4, seed=seed)
            assert mutated != snippet
            assert len(kinds) >= 2
            assert len(set(kinds)) >= 2


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        inject_code_mutation("x = 1", difficulty=5)
    with pytest.raises(ValueError):
        inject_code_mutation("   ", difficulty=1)


def test_curriculum_batch_generation_and_adaptation_and_refinery(tmp_path: Path) -> None:
    snippets = [
        ("kernel/ring.rs", RUST_FULL_SNIPPET),
        ("net/packet.py", PYTHON_FULL_SNIPPET),
    ]
    refinery_path = tmp_path / ".soma" / "refinery" / "hard_wins.jsonl"
    curriculum = SelfPlayCurriculum()
    assert curriculum.current_difficulty == 1

    # Level 1 wins should NOT be written to refinery_jsonl.
    batch_l1 = curriculum.generate_batch(snippets, batch_size=10, seed=11)
    assert len(batch_l1) == 10
    assert all(isinstance(t, SelfPlayTask) for t in batch_l1)
    assert all(t.difficulty == 1 for t in batch_l1)
    assert all(t.broken_code != t.reference_code for t in batch_l1)
    assert {t.language for t in batch_l1} == {"rust", "python"}

    # 8/10 = 80% <= 85% -> must stay at difficulty 1.
    for idx, task in enumerate(batch_l1):
        res = curriculum.record_outcome(
            task,
            solved=(idx < 8),
            verified_fix=task.reference_code if idx < 8 else None,
            refinery_jsonl=refinery_path,
        )
        assert res["hard_win_recorded"] is False
    assert curriculum.current_difficulty == 1
    assert not refinery_path.exists()
    assert curriculum.hard_wins == []

    # [False] + [True]*9 -> 9/10 = 90% > 85% -> escalates difficulty 1 -> 2 on the 10th call.
    batch_l1b = curriculum.generate_batch(snippets, batch_size=10, seed=29)
    for idx, task in enumerate(batch_l1b):
        res = curriculum.record_outcome(
            task,
            solved=(idx >= 1),
            verified_fix=task.reference_code if idx >= 1 else None,
            refinery_jsonl=refinery_path,
        )
    assert res["transition"] == "escalated"
    assert curriculum.current_difficulty == 2
    assert not refinery_path.exists()

    # At difficulty 2: 10/10 solved -> escalates 2 -> 3 AND emits 10 hard wins.
    batch_l2 = curriculum.generate_batch(snippets, batch_size=10, seed=41)
    assert all(t.difficulty == 2 for t in batch_l2)
    for task in batch_l2:
        res = curriculum.record_outcome(
            task,
            solved=True,
            verified_fix=task.reference_code,
            refinery_jsonl=refinery_path,
        )
        assert res["hard_win_recorded"] is True
        assert res["refinery_written"] is True
    assert res["transition"] == "escalated"
    assert curriculum.current_difficulty == 3
    assert len(curriculum.hard_wins) == 10

    # At difficulty 3: 3/10 = 30% (not < 30%) -> stays at difficulty 3.
    batch_l3 = curriculum.generate_batch(snippets, batch_size=10, seed=53)
    assert all(t.difficulty == 3 for t in batch_l3)
    for idx, task in enumerate(batch_l3):
        res = curriculum.record_outcome(
            task,
            solved=(idx < 3),
            verified_fix=task.reference_code if idx < 3 else None,
            refinery_jsonl=refinery_path,
        )
    assert res["transition"] == "steady"
    assert curriculum.current_difficulty == 3
    assert len(curriculum.hard_wins) == 13

    # Next failure shifts rolling window to 2/10 = 20% < 30% -> drops 3 -> 2.
    batch_l3b = curriculum.generate_batch(snippets, batch_size=1, seed=67)
    res_drop = curriculum.record_outcome(
        batch_l3b[0],
        solved=False,
        verified_fix=None,
        refinery_jsonl=refinery_path,
    )
    assert res_drop["transition"] == "deescalated"
    assert curriculum.current_difficulty == 2
    assert len(curriculum.hard_wins) == 13

    # Verify refinery JSONL contents contain exact triplets.
    lines = refinery_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 13
    for line in lines:
        rec = json.loads(line)
        assert set(["broken_code", "verified_fix", "mutation_kinds", "difficulty"]).issubset(
            rec.keys()
        )
        assert rec["difficulty"] >= 2
        assert rec["broken_code"] != rec["verified_fix"]
        assert len(rec["mutation_kinds"]) >= 1


def test_curriculum_bounds_and_python_with_locks() -> None:
    py_with_lock = (
        "def update(lock_a, lock_b, buf, idx):\n"
        "    with lock_a:\n"
        "        with lock_b:\n"
        "            if idx < len(buf):\n"
        "                buf[idx] = 1\n"
    )
    mutated, kinds = inject_code_mutation(py_with_lock, difficulty=3, seed=0)
    assert mutated != py_with_lock
    assert kinds[0] in ("lock_order_swap", "guard_bypass")

    # Floor at difficulty 1 and cap at difficulty 4.
    c_low = SelfPlayCurriculum(current_difficulty=1)
    tasks_low = c_low.generate_batch([("a.py", py_with_lock)], batch_size=10, seed=1)
    for t in tasks_low:
        c_low.record_outcome(t, solved=False)
    assert c_low.current_difficulty == 1

    c_high = SelfPlayCurriculum(current_difficulty=4)
    tasks_high = c_high.generate_batch([("k.rs", RUST_FULL_SNIPPET)], batch_size=10, seed=2)
    for t in tasks_high:
        c_high.record_outcome(t, solved=True, verified_fix=t.reference_code)
    assert c_high.current_difficulty == 4
    assert len(c_high.hard_wins) == 10

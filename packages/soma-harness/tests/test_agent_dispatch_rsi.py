# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from soma.agent_dispatch_rsi import (
    AdaptiveVerifierCalibrator,
    EprMemoryGate,
    EpisodicMemory,
    KvFetchCacheManager,
    OracleDiscScheduler,
    ReversibleActionSandbox,
    classify_task,
    compute_tree_hash,
)
from soma.anthropic_bridge import MonthlyBudgetGuard


def test_kvfetch_4bit_roundtrip_eviction_and_monotone_prefetch() -> None:
    rng = np.random.default_rng(42)
    cache = KvFetchCacheManager(hot_capacity=4, lookahead=2)

    vectors: dict[int, np.ndarray] = {
        pos: rng.normal(0.0, 1.0, size=128).astype(np.float32) for pos in range(10)
    }
    for pos, vec in vectors.items():
        cache.put(pos, vec)

    # Hot capacity is 4, so positions 0..5 were evicted to cold_tier and 6..9 remain hot.
    assert set(cache.hot_slots.keys()) == {6, 7, 8, 9}
    assert set(cache.cold_tier.keys()) == {0, 1, 2, 3, 4, 5}
    assert cache.evictions == 6

    for pos in range(6):
        packed, scale = cache.cold_tier[pos]
        assert packed.dtype == np.uint8
        assert packed.size == 64  # 128 elements packed at 4 bits each
        assert isinstance(scale, float)
        restored = cache.dequantize_4bit(packed, scale, vectors[pos].shape)
        fidelity = cache.cosine_fidelity(vectors[pos], restored)
        assert fidelity > 0.98

    assert cache.mean_reconstruction_fidelity is not None
    assert cache.mean_reconstruction_fidelity > 0.98

    # Read position 0 (cold hit -> promotes 0 into hot_slots, ptr_t becomes 0)
    v0 = cache.read(0)
    assert v0 is not None
    assert cache.cosine_fidelity(vectors[0], v0) > 0.98
    assert cache.ptr_t == 0
    assert cache.cold_hits == 1

    # Read position 1 (pos == ptr_t + 1 -> triggers prefetch_successors(1, lookahead=2))
    v1 = cache.read(1)
    assert v1 is not None
    assert cache.cosine_fidelity(vectors[1], v1) > 0.98
    assert cache.ptr_t == 1
    assert cache.prefetch_triggers == 1
    assert cache.prefetched_spans >= 2
    assert 2 in cache.hot_slots
    assert 3 in cache.hot_slots

    # Subsequent sequential reads at 2 and 3 hit hot_slots directly via prefetch
    hot_before = cache.hot_hits
    cold_before = cache.cold_hits
    v2 = cache.read(2)
    v3 = cache.read(3)
    assert v2 is not None and v3 is not None
    assert cache.cosine_fidelity(vectors[2], v2) > 0.98
    assert cache.cosine_fidelity(vectors[3], v3) > 0.98
    assert cache.hot_hits == hot_before + 2
    assert cache.cold_hits == cold_before
    assert cache.prefetch_hits >= 2
    assert cache.ptr_t == 3

    # Backward jump keeps monotone pointer ptr_t non-decreasing
    assert cache.read(0) is not None
    assert cache.ptr_t == 3

    # Odd-length & zero vectors round-trip cleanly
    odd_vec = rng.normal(0.0, 1.0, size=65).astype(np.float32)
    assert cache.measure_quantization_fidelity(odd_vec) > 0.98
    zero_vec = np.zeros(32, dtype=np.float32)
    assert cache.measure_quantization_fidelity(zero_vec) == pytest.approx(1.0)


def test_calibrator_task_classification_and_delayed_feedback() -> None:
    assert classify_task("Refactor the python pytest module and fix import bug") == "code"
    assert classify_task("Prove the matrix eigenvalue theorem and solve equation") == "math"
    assert classify_task("Click the browser window in vegavis and inspect desktop") == "os_action"
    assert classify_task("Summarize the quarterly roadmap narrative") == "general"

    calibrator = AdaptiveVerifierCalibrator(ema_alpha=0.5)
    calibrator.register_dispatch("req-1", "local_zebra", "code")
    cal_after_fail = calibrator.record_feedback(None, None, passed=False, latency_ms=200.0, request_id="req-1")
    assert cal_after_fail.samples == 1
    assert cal_after_fail.verified_passes == 0
    assert cal_after_fail.accuracy_ema < 0.80

    cal_after_pass = calibrator.record_feedback("local_zebra", "code", passed=True, latency_ms=100.0)
    assert cal_after_pass.samples == 2
    assert cal_after_pass.verified_passes == 1
    acc, lat = calibrator.predict("local_zebra", "code")
    assert 0.0 < acc < 1.0
    assert lat > 0.0


def test_oracle_disc_scheduler_local_cloud_and_budget_exhausted_fallback(tmp_path: Path) -> None:
    guard = MonthlyBudgetGuard(
        tmp_path / "budget.json",
        monthly_cap_usd=200.0,
        clock=lambda: datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc),
    )
    calibrator = AdaptiveVerifierCalibrator(
        default_accuracy={"local_zebra": 0.85, "claude-sonnet-4-5": 0.90},
        default_latency_ms={"local_zebra": 50.0, "claude-sonnet-4-5": 800.0},
    )
    scheduler = OracleDiscScheduler(
        local_kv_budget_bytes=1024,
        budget_guard=guard,
        calibrator=calibrator,
        accuracy_delta_threshold=0.20,
        wait_penalty_per_sec=0.25,
    )

    # 1. Local preference when KV budget has headroom
    d1 = scheduler.schedule("r1", "Write python unit tests", kv_bytes_needed=600)
    assert d1.route == "local"
    assert d1.endpoint == "local_zebra"
    assert d1.queued is False
    assert scheduler.reserved_kv_bytes == 600
    assert scheduler.available_kv_bytes == 424

    # 2. Cloud diversion when local KV budget would saturate (600 + 600 > 1024)
    d2 = scheduler.schedule(
        "r2",
        "Debug python shader code",
        kv_bytes_needed=600,
        estimated_input_tokens=1000,
        estimated_output_tokens=1000,
    )
    assert d2.route == "cloud"
    assert d2.endpoint == "claude-sonnet-4-5"
    assert d2.queued is False
    assert d2.reason == "local_kv_budget_saturated"
    assert scheduler.reserved_kv_bytes == 600

    # 3. Exhaust the $200/mo MonthlyBudgetGuard and verify fallback to local_queue
    guard.record_usage("claude-sonnet-4-5", 10_000_000, 11_333_333, is_batch=False)
    assert guard.get_month_summary()["remaining_usd"] < 0.01

    d3 = scheduler.schedule(
        "r3",
        "Solve differential equation",
        kv_bytes_needed=500,
        estimated_input_tokens=2000,
        estimated_output_tokens=2000,
    )
    assert d3.route == "local_queue"
    assert d3.endpoint == "local_zebra"
    assert d3.queued is True
    assert d3.reason == "monthly_budget_exhausted_local_queue_fallback"
    assert scheduler.queued_request_ids == ["r3"]

    # 4. Releasing r1 frees KV budget and admits queued r3 automatically
    admitted = scheduler.release("r1")
    assert admitted == ["r3"]
    assert scheduler.queued_request_ids == []
    assert scheduler.reserved_kv_bytes == 500


def test_reversible_action_sandbox_fork_mutate_and_bit_exact_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "vegavis_ws"
    ws.mkdir()
    (ws / "main.py").write_text("print('v1')\n", encoding="utf-8")
    (ws / ".env").write_text("MODE=dev\n", encoding="utf-8")
    sub = ws / "assets"
    sub.mkdir()
    (sub / "blob.bin").write_bytes(b"\x00\xff\x10\x20\x30")
    os.symlink("main.py", ws / "entry.py")

    sandbox = ReversibleActionSandbox(ws)
    try:
        initial_hash = sandbox.fork("b1")
        assert len(initial_hash) == 64

        # Mutate, add, and delete files in the live workspace
        (ws / "main.py").write_text("print('corrupted')\n", encoding="utf-8")
        (ws / "injected.txt").write_text("unwanted", encoding="utf-8")
        (ws / "empty_dir").mkdir()
        (sub / "blob.bin").unlink()
        (ws / "entry.py").unlink()
        assert compute_tree_hash(ws) != initial_hash

        # Sub-second rollback restores bit-exact SHA-256 tree state
        t0 = time.perf_counter()
        restored_hash = sandbox.rollback("b1")
        elapsed = time.perf_counter() - t0

        assert elapsed < 1.0
        assert restored_hash == initial_hash
        assert compute_tree_hash(ws) == initial_hash
        assert (ws / "main.py").read_text(encoding="utf-8") == "print('v1')\n"
        assert (sub / "blob.bin").read_bytes() == b"\x00\xff\x10\x20\x30"
        assert not (ws / "injected.txt").exists()
        assert not (ws / "empty_dir").exists()
        assert (ws / "entry.py").is_symlink()
        assert os.readlink(ws / "entry.py") == "main.py"

        # Verify commit accepts mutations and removes branch snapshot
        (ws / "main.py").write_text("print('v2')\n", encoding="utf-8")
        committed_hash = sandbox.commit("b1")
        assert committed_hash != initial_hash
        assert sandbox.list_branches() == []
    finally:
        sandbox.cleanup()


def test_reversible_action_sandbox_portable_copytree_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "linux_ws"
    ws.mkdir()
    (ws / "config.json").write_text('{"ok": true}\n', encoding="utf-8")

    monkeypatch.setattr("soma.agent_dispatch_rsi.sys.platform", "linux")
    sandbox = ReversibleActionSandbox(ws)
    try:
        h0 = sandbox.fork("linux_branch")
        assert sandbox.list_branches()[0].backend == "copytree"
        (ws / "config.json").write_text('{"ok": false}\n', encoding="utf-8")
        (ws / "extra.txt").write_text("temp", encoding="utf-8")
        h1 = sandbox.rollback("linux_branch")
        assert h1 == h0
        assert (ws / "config.json").read_text(encoding="utf-8") == '{"ok": true}\n'
        assert not (ws / "extra.txt").exists()
    finally:
        sandbox.cleanup()


def test_epr_memory_gate_filters_contradictions_and_recovers() -> None:
    now_ts = 1_700_000_000.0
    gate = EprMemoryGate(
        default_ttl_seconds=3600.0,
        min_confidence=0.3,
        current_verifier_epoch=5,
        clock=lambda: now_ts,
    )

    m_consistent = EpisodicMemory(
        memory_id="mem-ok",
        content="Harness test suite is green on commit abc",
        claims={"tests_passing": True, "branch": "main"},
        timestamp=now_ts - 60.0,
        confidence=0.95,
        verifier_epoch=5,
    )
    m_contradicted = EpisodicMemory(
        memory_id="mem-bad",
        content="Harness test suite failed on commit abc",
        claims={"tests_passing": False, "branch": "main"},
        timestamp=now_ts - 30.0,
        confidence=0.90,
        verifier_epoch=5,
    )
    m_stale = EpisodicMemory(
        memory_id="mem-stale",
        content="Old build artifact location",
        claims={"branch": "main"},
        timestamp=now_ts - 7200.0,
        confidence=0.90,
        verifier_epoch=5,
    )
    m_old_epoch = EpisodicMemory(
        memory_id="mem-old-epoch",
        content="Prior verifier epoch assumption",
        claims={"branch": "main"},
        timestamp=now_ts - 10.0,
        confidence=0.90,
        verifier_epoch=3,
    )

    ground_truth = {"tests_passing": True, "branch": "main"}
    result = gate.gate(
        [m_consistent, m_contradicted, m_stale, m_old_epoch],
        ground_truth=ground_truth,
    )

    assert result.admitted_ids == ["mem-ok"]
    assert set(result.quarantined_ids) == {"mem-bad", "mem-stale", "mem-old-epoch"}

    by_id = {q.memory.memory_id: q for q in result.quarantined}
    assert by_id["mem-bad"].stage == "propagation"
    assert by_id["mem-bad"].reason_code == "contradicted_invariant"
    assert by_id["mem-bad"].invariant_key == "tests_passing"
    assert by_id["mem-bad"].expected is True
    assert by_id["mem-bad"].observed is False

    assert by_id["mem-stale"].stage == "entry"
    assert by_id["mem-stale"].reason_code == "stale_memory"

    assert by_id["mem-old-epoch"].stage == "entry"
    assert by_id["mem-old-epoch"].reason_code == "stale_verifier_epoch"

    # Recovery: if ground truth later flips to tests_passing=False, mem-bad becomes valid
    recovered = gate.recover({"tests_passing": False, "branch": "main"})
    assert [m.memory_id for m in recovered] == ["mem-bad"]
    assert "mem-bad" not in gate.quarantine

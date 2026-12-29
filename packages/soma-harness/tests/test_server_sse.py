# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 22: Live SSE Epistemic Event Bus & Adaptive Compute Middleware."""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import pytest

from soma.critic import WorldModelCritic
from soma.epistemic_stream import AdaptiveComputeGovernor, EpistemicLedger
from soma.orchestrator import Soma
from soma.server_sse import (
    AdaptiveLivingController,
    EpistemicEventBus,
    SubscriberLimitError,
)


def _build_calibrated_critic() -> WorldModelCritic:
    """Create a deterministically calibrated WorldModelCritic distinguishing clean vs broken Rust."""
    critic = WorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=42)

    clean_prompt = "Write a safe Rust function parse_u32(s: &str) -> Result<u32, String>"
    clean_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    s.trim().parse::<u32>().map_err(|e| e.to_string())\n"
        "}\n"
        "#[test]\n"
        "fn test_parse_u32() {\n"
        "    assert_eq!(parse_u32(\"42\").unwrap_or(0), 42);\n"
        "}\n"
    )
    broken_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    loop { todo!() }\n"
        "    unsafe { panic!(\"broken\")\n"
    )

    examples = []
    for _ in range(12):
        examples.append(
            {
                "prompt": clean_prompt,
                "candidate": clean_cand,
                "passed": True,
                "failure_mode": "clean",
                "handbook_hits": 0,
            }
        )
        examples.append(
            {
                "prompt": clean_prompt,
                "candidate": broken_cand,
                "passed": False,
                "failure_mode": "compile_error",
                "handbook_hits": 0,
            }
        )

    stats = critic.calibrate(examples, epochs=60, lr=0.08, seed=42)
    assert stats["accuracy"] >= 0.95
    return critic


# ---------------------------------------------------------------------------
# EpistemicEventBus tests
# ---------------------------------------------------------------------------


def test_event_bus_multi_subscriber_thread_safe_delivery_and_unsubscribe() -> None:
    bus = EpistemicEventBus(max_history=200, max_queue_size=512)
    sub1 = bus.subscribe()
    sub2 = bus.subscribe()
    sub3 = bus.subscribe()
    assert bus.subscriber_count == 3

    num_threads = 4
    per_thread = 25
    total_events = num_threads * per_thread
    barrier = threading.Barrier(num_threads)

    def _publisher(worker_id: int) -> None:
        barrier.wait()
        for seq in range(per_thread):
            bus.publish("probe", {"worker": worker_id, "seq": seq})

    threads = [threading.Thread(target=_publisher, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    for sub in (sub1, sub2, sub3):
        received = []
        while True:
            try:
                received.append(sub.get_nowait())
            except queue.Empty:
                break
        assert len(received) == total_events
        pairs = {(e["payload"]["worker"], e["payload"]["seq"]) for e in received}
        assert len(pairs) == total_events
        assert all(e["type"] == "probe" for e in received)

    # Unsubscribe sub3 and verify only sub1 and sub2 receive subsequent events
    bus.unsubscribe(sub3)
    assert bus.subscriber_count == 2
    bus.publish("after_unsub", {"ok": True})

    assert sub1.get_nowait()["type"] == "after_unsub"
    assert sub2.get_nowait()["type"] == "after_unsub"
    with pytest.raises(queue.Empty):
        sub3.get_nowait()


def test_event_bus_ring_buffer_replay_and_sse_wire_format() -> None:
    bus = EpistemicEventBus(max_history=5)
    for i in range(12):
        bus.publish("tick", {"index": i})

    # Ring buffer retains only the last 5 events
    recent_all = bus.recent(20)
    assert len(recent_all) == 5
    assert [e["payload"]["index"] for e in recent_all] == [7, 8, 9, 10, 11]

    recent_2 = bus.recent(2)
    assert [e["payload"]["index"] for e in recent_2] == [10, 11]

    # Subscribe with replay=3 pre-populates last 3 events
    replayed_q = bus.subscribe(replay=3)
    replayed = [replayed_q.get_nowait() for _ in range(3)]
    assert [e["payload"]["index"] for e in replayed] == [9, 10, 11]

    # Validate SSE wire format: "event: <type>\ndata: <json>\n\n"
    sample = recent_all[-1]
    wire = bus.format_sse(sample)
    assert isinstance(wire, bytes)
    decoded = wire.decode("utf-8")
    assert decoded.endswith("\n\n")

    lines = decoded[:-2].split("\n")
    assert len(lines) == 3
    assert lines[0] == "event: tick"
    assert lines[1] == f"id: {sample['id']}"
    assert lines[2].startswith("data: ")
    parsed = json.loads(lines[2][len("data: ") :])
    assert parsed["type"] == "tick"
    assert parsed["payload"] == {"index": 11}
    assert parsed["id"] == sample["id"]


def test_event_bus_redacts_prompts_and_deep_copies_payloads() -> None:
    bus = EpistemicEventBus()
    sub = bus.subscribe()
    payload = {"turn_id": "t1", "prompt": "TOP SECRET PROMPT", "response": "TOP SECRET RESPONSE", "nested": {"x": 1}}
    event = bus.publish("generation", payload)
    payload["nested"]["x"] = 999
    assert event["payload"]["nested"]["x"] == 1
    assert event["payload"]["prompt"] == "[redacted]"
    assert event["payload"]["response"] == "[redacted]"
    stored = bus.recent(1)[0]
    assert stored["payload"]["prompt"] == "[redacted]"
    assert stored["payload"]["response"] == "[redacted]"
    assert stored["payload"]["nested"]["x"] == 1
    live = sub.get_nowait()
    assert live["payload"]["prompt"] == "[redacted]"
    assert live["payload"]["response"] == "[redacted]"
    # Mutating a returned copy does not corrupt the ring buffer.
    stored["payload"]["nested"]["x"] = 42
    assert bus.recent(1)[0]["payload"]["nested"]["x"] == 1
    # Nested generation payloads are redacted too.
    bus.publish("verdict", {"turn_id": "t2", "detail": "ok", "nested": {"prompt": "secret", "response": "secret2"}})
    nested = bus.recent(1)[0]["payload"]["nested"]
    assert nested["prompt"] == "[redacted]" and nested["response"] == "[redacted]"


def test_event_bus_order_last_event_id_and_subscriber_limit() -> None:
    bus = EpistemicEventBus(max_history=5, max_subscribers=1)
    for i in range(5):
        bus.publish("tick", {"index": i})
    q = bus.subscribe(after_id=2)
    assert [q.get_nowait()["id"] for _ in range(3)] == [3, 4, 5]
    with pytest.raises(SubscriberLimitError):
        bus.subscribe()
    bus.unsubscribe(q)
    q2 = bus.subscribe(replay=999)
    assert [q2.get_nowait()["payload"]["index"] for _ in range(5)] == [0, 1, 2, 3, 4]

    # Concurrent publishers deliver strictly increasing ids to a live subscriber.
    bus2 = EpistemicEventBus(max_history=500, max_queue_size=1000)
    live = bus2.subscribe()
    threads = [threading.Thread(target=lambda w=w: [bus2.publish("probe", {"w": w, "i": i}) for i in range(20)]) for w in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    ids = []
    while True:
        try:
            ids.append(live.get_nowait()["id"])
        except queue.Empty:
            break
    assert len(ids) == 100
    assert ids == sorted(ids)
    assert len(set(ids)) == 100


# ---------------------------------------------------------------------------
# AdaptiveLivingController end-to-end tests
# ---------------------------------------------------------------------------


def test_adaptive_controller_early_exit_emits_generation_event(bundle) -> None:
    soma = Soma(bundle)
    soma.critic = _build_calibrated_critic()

    prompt = "Write a safe Rust function parse_u32(s: &str) -> Result<u32, String>"
    clean_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    s.trim().parse::<u32>().map_err(|e| e.to_string())\n"
        "}\n"
        "#[test]\n"
        "fn test_parse_u32() {\n"
        "    assert_eq!(parse_u32(\"42\").unwrap_or(0), 42);\n"
        "}\n"
    )
    pred = soma.critic.predict(prompt, clean_cand, handbook_hits=0)
    assert pred.pass_prob >= 0.75

    bus = EpistemicEventBus()
    sub = bus.subscribe()
    governor = AdaptiveComputeGovernor(
        max_n=4,
        pass_threshold=0.75,
        surprise_threshold=max(0.35, pred.epistemic_surprise + 0.05),
        tension_threshold=0.4,
    )
    controller = AdaptiveLivingController(
        soma,
        governor=governor,
        bus=bus,
        sleep_open_threshold=3,
    )

    calls: list[int] = []

    def generate_fn(p: str, idx: int) -> str:
        calls.append(idx)
        return clean_cand

    result = controller.handle_chat_adaptive(prompt, generate_fn=generate_fn, max_n=4)

    assert result["early_exited"] is True
    assert result["candidates_generated"] == 1
    assert result["escalation_reasons"] == []
    assert result["best_candidate"] == clean_cand
    assert len(calls) == 1
    assert result["turn_id"]

    # SSE bus received the "generation" event
    ev = sub.get_nowait()
    assert ev["type"] == "generation"
    assert ev["payload"]["turn_id"] == result["turn_id"]
    assert ev["payload"]["early_exited"] is True
    assert ev["payload"]["candidates_generated"] == 1
    assert ev["payload"]["escalation_reasons"] == []
    assert ev["payload"]["prompt"] == "[redacted]"
    assert ev["payload"]["response"] == "[redacted]"

    # Wire-format check on the emitted generation event
    wire = bus.format_sse(ev).decode("utf-8")
    assert wire.startswith("event: generation\nid: ")
    assert "\ndata: " in wire
    assert wire.endswith("\n\n")


def test_adaptive_controller_records_full_provenance_for_chat_adaptive(bundle) -> None:
    soma = Soma(bundle)
    soma.critic = _build_calibrated_critic()
    bus = EpistemicEventBus()
    controller = AdaptiveLivingController(soma, bus=bus)
    prompt = "Write a safe Rust function parse_u32(s: &str) -> Result<u32, String>"
    clean_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    s.trim().parse::<u32>().map_err(|e| e.to_string())\n"
        "}\n"
        "#[test]\n"
        "fn test_parse_u32() {\n"
        "    assert_eq!(parse_u32(\"42\").unwrap_or(0), 42);\n"
        "}\n"
    )
    result = controller.handle_chat_adaptive(
        prompt,
        generate_fn=lambda p, idx: clean_cand,
        max_n=2,
        crafts=["craft-hash"],
        routed=["rust-nostd"],
        organs=[],
        organs_routed=["egm-layout"],
        skills=["panic-handler"],
        endpoint="local/upstream",
        model="upstream-model",
        usage_by_candidate={clean_cand: {"total_tokens": 9}},
        combined_system="system prompt",
    )
    turn = next(r for r in soma.log.read(kind="turn") if r["id"] == result["turn_id"])
    assert turn["crafts"] == ["craft-hash"]
    data = turn["data"]
    assert data["endpoint"] == "local/upstream"
    assert data["model"] == "upstream-model"
    assert data["routed"] == ["rust-nostd"]
    assert data["organs"] == []
    assert data["organs_routed"] == ["egm-layout"]
    assert data["skills"] == ["panic-handler"]
    assert data["usage"] == {"total_tokens": 9}


def test_adaptive_controller_verdict_stream_mines_e0308_and_triggers_sleep(bundle) -> None:
    soma = Soma(bundle)
    soma.critic = _build_calibrated_critic()

    bus = EpistemicEventBus()
    sub = bus.subscribe()
    controller = AdaptiveLivingController(
        soma,
        bus=bus,
        sleep_open_threshold=4,
    )

    # First failed verdict: Rust E0308 + struct PageTable + file src/mm/paging.rs -> 3 open topics (< 4)
    prompt1 = "Fix type mismatch in struct PageTable when mapping frame"
    error_log1 = (
        "error[E0308]: mismatched types\n"
        " --> src/mm/paging.rs:114:18\n"
        "  | expected `u64`, found `usize` in struct `PageTable`\n"
    )
    res1 = controller.handle_verdict_stream(
        "turn-1",
        prompt=prompt1,
        error_log=error_log1,
        passed=False,
        verifier="cargo",
        category="rust",
    )

    assert res1["passed"] is False
    assert "error:E0308" in res1["affected_nodes"]
    assert "struct:PageTable" in res1["affected_nodes"]
    assert "file:src/mm/paging.rs" in res1["affected_nodes"]

    # RelationalGraph contains mined high-tension E0308 + symbol nodes
    graph = soma.plasticity.graph
    assert "error:E0308" in graph.nodes
    assert graph.nodes["error:E0308"]["energy"] >= 0.8
    assert "struct:PageTable" in graph.nodes
    assert graph.nodes["struct:PageTable"]["energy"] >= 0.8

    # EpistemicLedger recorded open ignorance and persisted to bundle
    open_topics = {t["topic"] for t in controller.ledger.open_targets()}
    assert "error:E0308" in open_topics
    assert "struct:PageTable" in open_topics
    assert "file:src/mm/paging.rs" in open_topics
    assert res1["open_ignorance_count"] == 3
    assert res1["should_trigger_sleep"] is False
    assert controller.should_trigger_sleep() is False

    reloaded_ledger = EpistemicLedger.load(bundle.root)
    assert "error:E0308" in reloaded_ledger.open_ignorance

    # Verify both "verdict" and "tension_update" SSE events were emitted
    ev_verdict = sub.get_nowait()
    ev_tension = sub.get_nowait()
    assert ev_verdict["type"] == "verdict"
    assert ev_verdict["payload"]["turn_id"] == "turn-1"
    assert ev_verdict["payload"]["passed"] is False
    assert ev_verdict["payload"]["should_trigger_sleep"] is False

    assert ev_tension["type"] == "tension_update"
    assert ev_tension["payload"]["turn_id"] == "turn-1"
    assert "error:E0308" in ev_tension["payload"]["affected_nodes"]
    assert ev_tension["payload"]["open_ignorance_count"] == 3
    assert ev_tension["payload"]["should_trigger_sleep"] is False

    # Because struct:PageTable is now high-tension, a subsequent chat mentioning PageTable escalates!
    esc_result = controller.handle_chat_adaptive(
        "Update struct PageTable mapping logic",
        generate_fn=lambda p, idx: f"pub fn map_v{idx}() {{}}",
        max_n=3,
        pass_threshold=0.0,
        surprise_threshold=10.0,
        tension_threshold=0.4,
    )
    assert esc_result["early_exited"] is False
    assert esc_result["candidates_generated"] == 3
    assert any(
        r.startswith("high_tension_nodes:") and "struct:PageTable" in r
        for r in esc_result["escalation_reasons"]
    )
    ev_gen = sub.get_nowait()
    assert ev_gen["type"] == "generation"
    assert ev_gen["payload"]["early_exited"] is False
    assert ev_gen["payload"]["candidates_generated"] == 3

    # Second failed verdict pushes open ignorance across threshold (4+) -> triggers sleep!
    res2 = controller.handle_verdict_stream(
        "turn-2",
        prompt="Fix BAR0 register write in fn init_mmio",
        error_log="error[E0599]: no method named `write_bar` found; #GP on BAR0",
        passed=False,
        verifier="cargo",
        category="rust",
    )
    assert res2["open_ignorance_count"] >= 4
    assert res2["should_trigger_sleep"] is True
    assert controller.should_trigger_sleep() is True

    ev_v2 = sub.get_nowait()
    ev_t2 = sub.get_nowait()
    assert ev_v2["type"] == "verdict"
    assert ev_v2["payload"]["should_trigger_sleep"] is True
    assert ev_t2["type"] == "tension_update"
    assert ev_t2["payload"]["should_trigger_sleep"] is True

    # Passing verdict resolves matching nodes in graph & promotes them in EpistemicLedger
    res_pass = controller.handle_verdict_stream(
        "turn-3",
        prompt="Fixed E0308 in struct PageTable src/mm/paging.rs and E0599 #GP BAR0 fn init_mmio write_bar",
        error_log="",
        passed=True,
        verifier="cargo",
        category="rust",
    )
    assert res_pass["passed"] is True
    assert graph.nodes["error:E0308"]["energy"] == 0.0
    assert "error:E0308" in controller.ledger.resolved_curiosity
    assert "error:E0308" not in controller.ledger.open_ignorance
    assert res_pass["open_ignorance_count"] < 4
    assert controller.should_trigger_sleep() is False

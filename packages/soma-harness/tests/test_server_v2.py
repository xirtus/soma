# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 1B: Unified Living Server v2 (``SomaLivingServerV2``)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

import pytest

from soma.bundle import Bundle
from soma.critic import WorldModelCritic
from soma.orchestrator import Soma
from soma.server_v2 import SomaLivingServerV2, make_living_server_v2


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"} if data is not None else {}
    req_headers.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)


def _http_call(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    raw: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    if raw is None and payload is not None:
        raw = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"} if raw is not None else {}
    req_headers.update(headers or {})
    req = urllib.request.Request(url, data=raw, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), dict(err.headers.items()), err.read()


def _parse_sse_frames(raw: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse standard SSE wire text into a list of ``(event_name, parsed_data)`` tuples."""
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            frames.append((ev_name, json.loads("\n".join(data_lines))))
    return frames


def _calibrate_bundle_critic(soma: Soma) -> tuple[str, str, str]:
    """Calibrate and persist a deterministic WorldModelCritic on ``soma``."""
    critic = WorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=42)

    clean_prompt = "Write a safe Rust function parse_u32(s: &str) -> Result<u32, String>"
    clean_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    s.trim().parse::<u32>().map_err(|e| e.to_string())\n"
        "}\n"
        "#[test]\n"
        "fn test_parse_u32() {\n"
        '    assert_eq!(parse_u32("42").unwrap_or(0), 42);\n'
        "}\n"
    )
    broken_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    loop { todo!() }\n"
        '    unsafe { panic!("broken")\n'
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
    critic.save(soma.world_model_dir)
    soma.critic = critic
    return clean_prompt, clean_cand, broken_cand


@contextmanager
def _running_server_v2(
    bundle: Bundle | Soma,
    *,
    generate_fn: Any = None,
    sleep_open_threshold: int = 3,
) -> Iterator[SomaLivingServerV2]:
    srv = make_living_server_v2(
        bundle,
        host="127.0.0.1",
        port=0,
        generate_fn=generate_fn,
        sleep_open_threshold=sleep_open_threshold,
    )
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        thread.join(timeout=5.0)
        srv.server_close()


def test_server_v2_adaptive_chat_early_exit_and_escalation(bundle: Bundle) -> None:
    soma = Soma(bundle)
    clean_prompt, clean_cand, broken_cand = _calibrate_bundle_critic(soma)

    call_log: list[tuple[str, int]] = []

    def generate_fn(messages: list[dict[str, Any]], candidate_index: int = 0) -> str:
        user_msg = messages[-1]["content"]
        call_log.append((user_msg, candidate_index))
        # Confident prompt returns clean candidate immediately.
        if "E0308" not in user_msg and "uncertain" not in user_msg:
            return clean_cand
        # Uncertain prompt: first candidate is broken, later candidate is clean.
        return broken_cand if candidate_index == 0 else clean_cand

    with _running_server_v2(soma, generate_fn=generate_fn) as srv:
        # 1. Confident/calm prompt -> early-exit at 1 candidate
        status, resp_calm = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": clean_prompt}],
                "best_of": "auto",
                "max_n": 4,
            },
        )
        assert status == 200
        assert resp_calm["soma"]["best_of"] == "auto"
        assert resp_calm["soma"]["candidates_generated"] == 1
        assert resp_calm["soma"]["early_exited"] is True
        assert resp_calm["soma"]["escalation_reasons"] == []
        assert len(call_log) == 1

        # 2. Uncertain prompt -> escalates to max_n > 1 and reranks
        call_log.clear()
        status, resp_uncertain = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": f"uncertain: {clean_prompt}"}],
                "best_of": "auto",
                "max_n": 3,
            },
        )
        assert status == 200
        assert resp_uncertain["soma"]["best_of"] == "auto"
        assert resp_uncertain["soma"]["candidates_generated"] == 3
        assert resp_uncertain["soma"]["candidates_generated"] > 1
        assert resp_uncertain["soma"]["early_exited"] is False
        assert len(resp_uncertain["soma"]["escalation_reasons"]) >= 1
        assert len(call_log) == 3

        # 3. High-tension RelationalGraph node also forces escalation even on clean candidate
        soma.plasticity.graph.upsert_node(
            "error:E0308",
            "invariant",
            label="E0308",
            energy=0.9,
        )
        soma.plasticity.save()
        call_log.clear()
        status, resp_tension = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": f"Fix E0308 in {clean_prompt}"}],
                "best_of": "auto",
                "max_n": 3,
            },
        )
        assert status == 200
        assert resp_tension["soma"]["candidates_generated"] == 3
        assert resp_tension["soma"]["early_exited"] is False
        assert any("high_tension_nodes" in r for r in resp_tension["soma"]["escalation_reasons"])

        # 4. Explicit integer best_of still works
        call_log.clear()
        status, resp_fixed = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": clean_prompt}],
                "best_of": 2,
            },
        )
        assert status == 200
        assert resp_fixed["soma"]["best_of"] == 2
        assert resp_fixed["soma"]["candidates_generated"] == 2
        assert len(call_log) == 2


def test_server_v2_verdict_mines_e0308_updates_ledger_and_streams_sse(bundle: Bundle) -> None:
    def generate_fn(messages: list[dict[str, Any]], candidate_index: int = 0) -> str:
        return "pub fn parse_u32(s: &str) -> u32 { 0 }"

    with _running_server_v2(bundle, generate_fn=generate_fn, sleep_open_threshold=2) as srv:
        # First emit a generation event so there are at least 3 total events after verdict.
        status, chat_resp = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": "Implement parse_u32 in src/parser.rs"}],
                "best_of": "auto",
                "max_n": 2,
            },
        )
        assert status == 200
        turn_id = chat_resp["soma"]["turn_id"]

        # Submit a Rust E0308 compiler failure verdict
        error_log = (
            "error[E0308]: mismatched types\n"
            " --> src/parser.rs:12:5\n"
            "  |\n"
            "12|     fn parse_u32(s: &str) -> Result<u32, String>\n"
            "  |     expected `Result<u32, String>`, found `u32`\n"
        )
        status, verdict_resp = _http_json(
            f"{srv.base_url}/v1/soma/verdict",
            method="POST",
            payload={
                "turn_id": turn_id,
                "prompt": "Implement parse_u32 in src/parser.rs",
                "error_log": error_log,
                "passed": False,
                "verifier": "cargo",
                "failure_mode": "compile_error",
                "category": "rust_types",
            },
        )
        assert status == 200
        assert verdict_resp["recorded"] is True
        assert "error:E0308" in verdict_resp["affected_nodes"]
        assert isinstance(verdict_resp["should_trigger_sleep"], bool)
        assert verdict_resp["open_ignorance_count"] >= 1

        # Verify GET /v1/soma/state reflects mined RelationalGraph nodes + EpistemicLedger
        status, state = _http_json(f"{srv.base_url}/v1/soma/state")
        assert status == 200
        assert state["relational_graph"]["node_count"] >= 1
        high_ids = {n["id"] for n in state["relational_graph"]["high_tension"]["nodes"]}
        assert "error:E0308" in high_ids
        assert "epistemic_ledger" in state
        assert "error:E0308" in state["epistemic_ledger"]["open_ignorance"]
        assert state["epistemic_ledger"]["open_count"] >= 1
        assert state["should_trigger_sleep"] == verdict_resp["should_trigger_sleep"]

        # Verify GET /v1/soma/events?replay=5&max_events=3 streams SSE frames cleanly
        req = urllib.request.Request(f"{srv.base_url}/v1/soma/events?replay=5&max_events=3", method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            content_type = resp.headers.get("Content-Type", "")
            assert content_type.startswith("text/event-stream")
            raw_sse = resp.read().decode("utf-8")

        frames = _parse_sse_frames(raw_sse)
        assert len(frames) == 3
        event_types = [ev_type for ev_type, _ in frames]
        assert "generation" in event_types
        assert "verdict" in event_types
        assert "tension_update" in event_types

        verdict_frame = next(data for ev_type, data in frames if ev_type == "verdict")
        assert verdict_frame["payload"]["passed"] is False
        assert "error:E0308" in verdict_frame["payload"]["affected_nodes"]

        tension_frame = next(data for ev_type, data in frames if ev_type == "tension_update")
        assert "error:E0308" in tension_frame["payload"]["affected_nodes"]
        assert tension_frame["payload"]["node_count"] >= 1


def test_server_v2_audit_and_models_on_clean_bundle(bundle: Bundle) -> None:
    with _running_server_v2(bundle) as srv:
        # GET /v1/models
        status, models = _http_json(f"{srv.base_url}/v1/models")
        assert status == 200
        assert models["object"] == "list"
        assert len(models["data"]) == 1
        assert "crafts" in models["data"][0]
        assert "organs" in models["data"][0]

        # GET /v1/soma/audit on clean bundle
        status, audit = _http_json(f"{srv.base_url}/v1/soma/audit")
        assert status == 200
        assert audit["passed"] is True
        assert audit["critical_failures"] == 0
        assert isinstance(audit["findings"], list)
        assert len(audit["findings"]) >= 1


def test_server_v2_strict_validation_and_sse_query_caps(bundle: Bundle) -> None:
    def generate_fn(messages: list[dict[str, Any]], candidate_index: int = 0) -> str:
        return "fn parse_u32() -> u32 { 0 }"

    with _running_server_v2(bundle, generate_fn=generate_fn) as srv:
        base = srv.base_url
        messages = [{"role": "user", "content": "Implement parse_u32"}]
        for payload in (
            {"messages": messages, "stream": True},
            {"messages": messages, "best_of": 100},
            {"messages": messages, "best_of": "auto", "max_n": 100},
            {"messages": messages, "best_of": "bogus"},
            {"messages": messages, "pass_threshold": "high"},
            {"messages": messages, "domains": "rust"},
        ):
            status, _, _ = _http_call(
                f"{base}/v1/chat/completions", method="POST", payload=payload
            )
            assert status == 400, payload

        status, _, _ = _http_call(
            f"{base}/v1/soma/verdict",
            method="POST",
            payload={"turn_id": "t", "passed": "false"},
        )
        assert status == 400
        status, _, _ = _http_call(
            f"{base}/v1/soma/verdict",
            method="POST",
            raw=b'{"passed":false,"default_energy":Infinity}',
        )
        assert status == 400
        status, _, _ = _http_call(
            f"{base}/v1/chat/completions",
            method="POST",
            raw=b'{"messages":[{"role":"user","content":"hi"}],"pass_threshold":1e309}',
        )
        assert status == 400

        for query in (
            "?replay=99999",
            "?replay=-1",
            "?replay=abc",
            "?max_events=99999",
            "?max_events=0",
            "?heartbeat=nan",
            "?heartbeat=0",
        ):
            status, _, body = _http_call(f"{base}/v1/soma/events{query}")
            assert status == 400, (query, status, body)


def test_server_v2_sse_ids_last_event_id_redaction_and_shutdown(bundle: Bundle) -> None:
    def generate_fn(messages: list[dict[str, Any]], candidate_index: int = 0) -> str:
        return "answer-secret-123"

    srv = make_living_server_v2(bundle, host="127.0.0.1", port=0, generate_fn=generate_fn)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        status, chat = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": "prompt-secret-456"}],
                "best_of": 1,
            },
        )
        assert status == 200
        status, verdict = _http_json(
            f"{srv.base_url}/v1/soma/verdict",
            method="POST",
            payload={"turn_id": chat["soma"]["turn_id"], "passed": True, "verifier": "cargo"},
        )
        assert status == 200

        status, headers, raw = _http_call(f"{srv.base_url}/v1/soma/events?replay=10&max_events=3")
        assert status == 200
        assert headers.get("Content-Type", "").startswith("text/event-stream")
        assert "Access-Control-Allow-Origin" not in headers
        text = raw.decode("utf-8")
        assert "prompt-secret-456" not in text
        assert "answer-secret-123" not in text
        blocks = [b for b in text.split("\n\n") if b.strip() and not b.strip().startswith(":")]
        ids = [
            int(line[len("id:") :].strip())
            for block in blocks
            for line in block.splitlines()
            if line.startswith("id:")
        ]
        assert ids == [1, 2, 3]
        frames = _parse_sse_frames(text)
        assert [ev_type for ev_type, _ in frames] == ["generation", "verdict", "tension_update"]

        # Last-Event-ID resumes strictly after the client's last seen event.
        status, _, raw_resume = _http_call(
            f"{srv.base_url}/v1/soma/events?max_events=2",
            headers={"Last-Event-ID": "1"},
        )
        assert status == 200
        resume_text = raw_resume.decode("utf-8")
        resume_ids = [
            int(line[len("id:") :].strip())
            for block in resume_text.split("\n\n")
            if block.strip() and not block.strip().startswith(":")
            for line in block.splitlines()
            if line.startswith("id:")
        ]
        assert resume_ids == [2, 3]

        # An open SSE stream terminates cleanly when the server shuts down.
        stream_done: list[str] = []
        stream_thread = threading.Thread(
            target=lambda: stream_done.append(
                urllib.request.urlopen(
                    f"{srv.base_url}/v1/soma/events?replay=1", timeout=5.0
                ).read()
            ),
            daemon=True,
        )
        stream_thread.start()
        deadline = time.monotonic() + 3.0
        while srv.bus.subscriber_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv.bus.subscriber_count >= 1
        srv.shutdown()
        thread.join(timeout=5.0)
        stream_thread.join(timeout=3.0)
        assert not stream_thread.is_alive()
        assert stream_done
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        srv.server_close()


def test_server_v2_auth_required_when_token_configured(bundle: Bundle) -> None:
    srv = make_living_server_v2(
        bundle, host="127.0.0.1", port=0, generate_fn=lambda *a, **k: "ok", api_token="s3cret"
    )
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        for path in (
            "/v1/soma/state",
            "/v1/models",
            "/v1/soma/audit",
            "/v1/soma/events?max_events=1",
        ):
            status, headers, _ = _http_call(f"{srv.base_url}{path}")
            assert status == 401, path
            assert "Access-Control-Allow-Origin" not in headers
        status, _, _ = _http_call(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 401
        status, _, _ = _http_call(
            f"{srv.base_url}/v1/soma/verdict", method="POST", payload={"passed": True}
        )
        assert status == 401

        status, state = _http_json(
            f"{srv.base_url}/v1/soma/state",
            headers={"Authorization": "Bearer s3cret"},
        )
        assert status == 200
        assert state["bundle"]["name"] == "t"
        status, chat = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hi"}], "best_of": 1},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert status == 200
        status, _, raw = _http_call(
            f"{srv.base_url}/v1/soma/events?replay=1&max_events=1",
            headers={"Authorization": "Bearer s3cret"},
        )
        assert status == 200
        assert b"event: generation" in raw
    finally:
        srv.shutdown()
        thread.join(timeout=5.0)
        srv.server_close()


def test_server_v2_verdict_honors_node_id_and_turn_prompt(bundle: Bundle) -> None:
    def generate_fn(messages: list[dict[str, Any]], candidate_index: int = 0) -> str:
        return "fn parser() -> Result<(), ()> { Ok(()) }"

    with _running_server_v2(bundle, generate_fn=generate_fn) as srv:
        status, chat = _http_json(
            f"{srv.base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {
                        "role": "user",
                        "content": "Fix error[E0308] in src/parser.rs struct Parser",
                    }
                ],
                "best_of": 1,
            },
        )
        assert status == 200
        turn_id = chat["soma"]["turn_id"]

        # Prompt is omitted on purpose: the server must mine tension from the referenced turn.
        status, verdict = _http_json(
            f"{srv.base_url}/v1/soma/verdict",
            method="POST",
            payload={
                "turn_id": turn_id,
                "passed": False,
                "verifier": "cargo",
                "error_log": "",
                "node_id": "custom:tension",
                "node_kind": "struct",
                "node_label": "Custom tension",
                "node_energy": 0.7,
            },
        )
        assert status == 200
        affected = set(verdict["affected_nodes"])
        assert {"custom:tension", "error:E0308", "file:src/parser.rs", "struct:Parser"} <= affected

        status, state = _http_json(f"{srv.base_url}/v1/soma/state")
        assert status == 200
        high = {n["id"]: n for n in state["relational_graph"]["high_tension"]["nodes"]}
        assert high["custom:tension"]["energy"] == pytest.approx(0.7)
        assert high["custom:tension"]["label"] == "Custom tension"
        assert "custom:tension" in state["epistemic_ledger"]["open_ignorance"]

        status, resolved = _http_json(
            f"{srv.base_url}/v1/soma/verdict",
            method="POST",
            payload={
                "turn_id": turn_id,
                "passed": True,
                "verifier": "cargo",
                "node_id": "custom:tension",
            },
        )
        assert status == 200
        assert "custom:tension" in resolved["affected_nodes"]

        status, state2 = _http_json(f"{srv.base_url}/v1/soma/state")
        high_ids = {n["id"] for n in state2["relational_graph"]["high_tension"]["nodes"]}
        assert "custom:tension" not in high_ids
        assert "custom:tension" in state2["epistemic_ledger"]["resolved_curiosity"]

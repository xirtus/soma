# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from soma.anthropic_bridge import (
    AnthropicAPIError,
    AnthropicBridgeError,
    AnthropicCloudClient,
    BudgetExceededError,
    MonthlyBudgetGuard,
    anthropic_response_to_canonical,
    build_bobbin_shader_batch,
    build_build_triage_batch,
    build_content_pipeline_batch,
    build_kaleidoscope_compat_batch,
    canonical_blocks_to_anthropic,
    estimate_cost_usd,
    parse_interleaved_think_blocks,
    write_batch_jsonl,
)


def test_budget_guard_batch_discount_and_rollover(tmp_path: Path) -> None:
    now_dt = [datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)]
    ledger = tmp_path / "budget.json"
    guard = MonthlyBudgetGuard(ledger, monthly_cap_usd=200.0, clock=lambda: now_dt[0])

    # claude-sonnet-4-5: $3/M input, $15/M output -> 1M in + 1M out = $18.00 standard
    rec_std = guard.record_usage("claude-sonnet-4-5", 1_000_000, 1_000_000, is_batch=False)
    assert rec_std["month"] == "2026-12"
    assert rec_std["batch_discount_applied"] is False
    assert rec_std["cost_usd"] == pytest.approx(18.0)
    assert rec_std["spent_usd"] == pytest.approx(18.0)
    assert rec_std["remaining_usd"] == pytest.approx(182.0)

    # Batch API applies 50% discount: $9.00 instead of $18.00
    rec_batch = guard.record_usage("claude-sonnet-4-5", 1_000_000, 1_000_000, is_batch=True)
    assert rec_batch["batch_discount_applied"] is True
    assert rec_batch["cost_usd"] == pytest.approx(9.0)
    assert rec_batch["discount_usd"] == pytest.approx(9.0)
    assert rec_batch["spent_usd"] == pytest.approx(27.0)
    assert rec_batch["remaining_usd"] == pytest.approx(173.0)

    raw_ledger = json.loads(ledger.read_text(encoding="utf-8"))
    dec = raw_ledger["months"]["2026-12"]
    assert dec["input_tokens"] == 2_000_000
    assert dec["output_tokens"] == 2_000_000
    assert dec["batch_discount_applied"] is True
    assert dec["spent_usd"] == pytest.approx(27.0)
    assert dec["remaining_usd"] == pytest.approx(173.0)

    # Rollover to next month resets monthly spend to $0 and full $200 remaining
    now_dt[0] = datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc)
    jan_summary = guard.get_month_summary()
    assert jan_summary["month"] == "2027-01"
    assert jan_summary["spent_usd"] == pytest.approx(0.0)
    assert jan_summary["remaining_usd"] == pytest.approx(200.0)
    guard.check_can_spend(199.50)

    rec_jan = guard.record_usage("claude-sonnet-4-5", 100_000, 100_000, is_batch=True)
    assert rec_jan["month"] == "2027-01"
    assert rec_jan["cost_usd"] == pytest.approx(0.90)
    # December history stays intact
    assert guard.get_month_summary("2026-12")["spent_usd"] == pytest.approx(27.0)


def test_budget_guard_hard_cap(tmp_path: Path) -> None:
    guard = MonthlyBudgetGuard(
        tmp_path / "cap.json",
        monthly_cap_usd=10.0,
        clock=lambda: datetime(2026, 12, 7, tzinfo=timezone.utc),
    )
    guard.record_usage("claude-sonnet-4-5", 1_000_000, 400_000, is_batch=False)  # $3 + $6 = $9.00
    guard.check_can_spend(1.00)  # exactly $10.00 allowed
    with pytest.raises(BudgetExceededError):
        guard.check_can_spend(1.01)


def test_should_escalate_from_local_routing() -> None:
    # Confident and low-surprise -> keep fast local Zebra/MLX inference
    assert AnthropicCloudClient.should_escalate_from_local(0.85, 0.12) is False
    assert AnthropicCloudClient.should_escalate_from_local(0.55, 0.45) is False

    # Low pass probability -> escalate
    assert AnthropicCloudClient.should_escalate_from_local(0.54, 0.10) is True
    # High epistemic surprise -> escalate
    assert AnthropicCloudClient.should_escalate_from_local(0.90, 0.46) is True
    # Custom thresholds respected
    assert (
        AnthropicCloudClient.should_escalate_from_local(
            0.70, 0.30, prob_floor=0.75, surprise_ceil=0.40
        )
        is True
    )


def test_all_batch_builders_and_jsonl(tmp_path: Path) -> None:
    bobbin = build_bobbin_shader_batch(
        [
            {
                "id": "bobbin-ldg-offset",
                "name": "saxpy_sm86",
                "arch": "sm_86",
                "spirv": "OpStorageBuffer ... offset=4096",
                "issue": "LDG displacement out of range",
            }
        ]
    )
    kaleidoscope = build_kaleidoscope_compat_batch(
        [
            {
                "id": "kaleido-resize-observer",
                "name": "ResizeObserver borderBoxSize",
                "spec": "css-resize-observer-1",
                "expected": "sequence<ResizeObserverSize>",
                "actual": "undefined",
            }
        ]
    )
    triage = build_build_triage_batch(
        [
            {
                "id": "triage-sex-bobbin",
                "crate": "crates/sex-bobbin",
                "command": "cargo test -p sex-bobbin",
                "exit_code": 101,
                "stderr": "error[E0308]: mismatched types in src/lower.rs:142",
            }
        ]
    )
    synctank = build_content_pipeline_batch(
        [{"id": "sync-1", "title": "Wave 42 Notes", "content": "Zebra + Claude routing"}],
        pipeline="synctank",
    )
    metaspace = build_content_pipeline_batch(
        [{"id": "meta-1", "title": "Satin Architecture", "content": "Bobbin compiles SPIR-V"}],
        pipeline="metaspace",
    )
    threejse = build_content_pipeline_batch(
        [{"id": "3jse-1", "title": "HUD Viewport", "scene": "pbr_stage", "target_fps": 120}],
        pipeline="3jse",
    )

    with pytest.raises(ValueError, match="unknown pipeline"):
        build_content_pipeline_batch([{"title": "bad"}], pipeline="unknown")

    all_batches = [bobbin, kaleidoscope, triage, synctank, metaspace, threejse]
    for idx, batch in enumerate(all_batches):
        assert len(batch) == 1
        item = batch[0]
        assert set(item.keys()) == {"custom_id", "params"}
        assert item["params"]["model"] == "claude-sonnet-4-5"
        assert isinstance(item["params"]["max_tokens"], int)
        assert item["params"]["messages"][0]["role"] == "user"
        assert len(item["params"]["messages"][0]["content"]) > 10

        out_jsonl = write_batch_jsonl(batch, tmp_path / f"batch_{idx}.jsonl")
        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed == item


def test_cloud_client_against_mock_http_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_requests: list[dict] = []

    class MockAnthropicHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "x-api-key": self.headers.get("x-api-key"),
                    "anthropic-version": self.headers.get("anthropic-version"),
                    "body": body,
                }
            )
            if self.path == "/v1/messages":
                self._send_json(
                    200,
                    {
                        "id": "msg_mock_01",
                        "type": "message",
                        "role": "assistant",
                        "model": body["model"],
                        "content": [{"type": "text", "text": "Use LDG.E.64 with clamped offset."}],
                        "usage": {"input_tokens": 1_000, "output_tokens": 500},
                    },
                )
            elif self.path == "/v1/messages/batches":
                self._send_json(
                    200,
                    {
                        "id": "msgbatch_mock_01",
                        "type": "message_batch",
                        "processing_status": "in_progress",
                        "request_counts": {
                            "processing": len(body["requests"]),
                            "succeeded": 0,
                            "errored": 0,
                            "canceled": 0,
                            "expired": 0,
                        },
                    },
                )
            else:
                self._send_json(404, {"error": {"type": "not_found_error", "message": "nope"}})

        def do_GET(self) -> None:  # noqa: N802
            captured_requests.append(
                {
                    "method": "GET",
                    "path": self.path,
                    "x-api-key": self.headers.get("x-api-key"),
                    "anthropic-version": self.headers.get("anthropic-version"),
                }
            )
            if self.path == "/v1/messages/batches/msgbatch_mock_01":
                self._send_json(
                    200,
                    {
                        "id": "msgbatch_mock_01",
                        "type": "message_batch",
                        "processing_status": "ended",
                        "results_url": f"http://127.0.0.1:{self.server.server_port}/v1/messages/batches/msgbatch_mock_01/results",
                    },
                )
            elif self.path == "/v1/messages/batches/msgbatch_mock_01/results":
                row = {
                    "custom_id": "bobbin-k1",
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "id": "msg_batch_1",
                            "model": "claude-sonnet-4-5",
                            "content": [{"type": "text", "text": "Patched sm86.rs"}],
                            "usage": {"input_tokens": 200_000, "output_tokens": 100_000},
                        },
                    },
                }
                raw = (json.dumps(row) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/x-jsonl")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json(404, {"error": {"type": "not_found_error", "message": "nope"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockAnthropicHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-ephemeral")
        guard = MonthlyBudgetGuard(
            tmp_path / "cloud_budget.json",
            monthly_cap_usd=200.0,
            clock=lambda: datetime(2026, 12, 7, tzinfo=timezone.utc),
        )
        client = AnthropicCloudClient(
            base_url=f"http://127.0.0.1:{server.server_port}",
            budget_guard=guard,
        )

        # 1. Messages API call
        msg_resp = client.messages(
            "Fix LDG displacement check",
            system="You are a Rust compiler assistant.",
            model="claude-sonnet-4-5",
            max_tokens=1024,
        )
        assert AnthropicCloudClient.extract_text(msg_resp) == "Use LDG.E.64 with clamped offset."
        assert captured_requests[0]["x-api-key"] == "sk-ant-test-ephemeral"
        assert captured_requests[0]["anthropic-version"] == "2023-06-01"
        assert captured_requests[0]["body"]["system"] == "You are a Rust compiler assistant."

        expected_msg_cost = estimate_cost_usd("claude-sonnet-4-5", 1_000, 500, is_batch=False)
        assert guard.get_month_summary()["spent_usd"] == pytest.approx(expected_msg_cost)

        # 2. Submit Batch + Poll Batch + Fetch Batch Results (50% off)
        batch_reqs = build_bobbin_shader_batch([{"id": "bobbin-k1", "issue": "LDG offset"}])
        submitted = client.submit_batch(batch_reqs)
        assert submitted["id"] == "msgbatch_mock_01"
        assert submitted["processing_status"] == "in_progress"

        polled = client.poll_batch("msgbatch_mock_01")
        assert polled["processing_status"] == "ended"

        results = client.fetch_batch_results(polled["results_url"])
        assert len(results) == 1
        assert results[0]["custom_id"] == "bobbin-k1"

        expected_batch_cost = estimate_cost_usd("claude-sonnet-4-5", 200_000, 100_000, is_batch=True)
        summary = guard.get_month_summary()
        assert summary["batch_discount_applied"] is True
        assert summary["spent_usd"] == pytest.approx(expected_msg_cost + expected_batch_cost)

        # 3. Missing key error & HTTP error handling
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        no_key_client = AnthropicCloudClient(base_url=f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(AnthropicBridgeError, match="ANTHROPIC_API_KEY"):
            no_key_client.messages("hello")

        err_client = AnthropicCloudClient(
            api_key="sk-ant-test-ephemeral",
            base_url=f"http://127.0.0.1:{server.server_port}",
        )
        with pytest.raises(AnthropicAPIError) as exc_info:
            err_client.poll_batch("does-not-exist")
        assert exc_info.value.status_code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_parse_interleaved_think_blocks() -> None:
    raw = (
        "<|think|>inspect LDG offset limits</|think|>\n"
        "Checking register file.\n"
        "<think>confirm sm_86 alignment</think>"
        "Use 64-bit aligned loads."
    )
    blocks = parse_interleaved_think_blocks(raw)
    assert blocks == [
        {"type": "thinking", "thinking": "inspect LDG offset limits"},
        {"type": "text", "text": "Checking register file."},
        {"type": "thinking", "thinking": "confirm sm_86 alignment"},
        {"type": "text", "text": "Use 64-bit aligned loads."},
    ]
    assert parse_interleaved_think_blocks("plain answer") == [
        {"type": "text", "text": "plain answer"}
    ]
    assert parse_interleaved_think_blocks("") == []


def test_canonical_and_anthropic_blocks_roundtrip_preserves_thinking_signatures() -> None:
    anthropic_resp = {
        "id": "msg_interleaved_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "thinking",
                "thinking": "First check the shader IR.",
                "signature": "sig_alpha_123",
            },
            {"type": "text", "text": "Inspecting kernel IR."},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "read_ir",
                "input": {"kernel": "saxpy"},
            },
            {
                "type": "thinking",
                "thinking": "Now verify register pressure.",
                "signature": "sig_beta_456",
            },
        ],
        "usage": {"input_tokens": 120, "output_tokens": 80},
    }

    canonical = anthropic_response_to_canonical(anthropic_resp)
    assert canonical["visible_text"] == "Inspecting kernel IR."
    assert canonical["thinking_text"] == "First check the shader IR.\nNow verify register pressure."
    assert canonical["content_blocks"] == [
        {
            "type": "thinking",
            "thinking": "First check the shader IR.",
            "signature": "sig_alpha_123",
        },
        {"type": "text", "text": "Inspecting kernel IR."},
        {
            "type": "tool_call",
            "id": "toolu_01",
            "name": "read_ir",
            "input": {"kernel": "saxpy"},
        },
        {
            "type": "thinking",
            "thinking": "Now verify register pressure.",
            "signature": "sig_beta_456",
        },
    ]

    # Handoff back to Anthropic Messages API must keep thinking + signature + tool_use + tool_result
    reconstructed_assistant = canonical_blocks_to_anthropic(canonical["content_blocks"])
    assert reconstructed_assistant == anthropic_resp["content"]

    tool_result_blocks = canonical_blocks_to_anthropic(
        [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01",
                "content": "LDG.E.64 R2, [R4+0x10]",
                "is_error": False,
            }
        ]
    )
    assert tool_result_blocks == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": "LDG.E.64 R2, [R4+0x10]",
            "is_error": False,
        }
    ]

    # Local Zebra/Soma text with <|think|> tags maps to the same canonical grammar
    local_style_resp = {
        "id": "msg_local_01",
        "model": "zebra-local",
        "content": [
            {
                "type": "text",
                "text": "<|think|>local reasoning</|think|>Local answer.",
            }
        ],
    }
    local_canon = anthropic_response_to_canonical(local_style_resp)
    assert local_canon["visible_text"] == "Local answer."
    assert local_canon["thinking_text"] == "local reasoning"
    assert local_canon["content_blocks"] == [
        {"type": "thinking", "thinking": "local reasoning"},
        {"type": "text", "text": "Local answer."},
    ]


def test_messages_create_trace_id_and_jsonl_zero_secret_leakage(tmp_path: Path) -> None:
    captured_bodies: list[dict] = []

    class TraceMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_bodies.append(body)
            payload = {
                "id": "msg_trace_01",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Verify trace propagation.",
                        "signature": "sig_trace_999",
                    },
                    {"type": "text", "text": "Trace complete."},
                ],
                "usage": {"input_tokens": 2_000, "output_tokens": 1_000},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), TraceMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    secret_key = "sk-ant-super-secret-do-not-log"
    trace_log = tmp_path / "traces" / "mmsp_trace.jsonl"
    try:
        guard = MonthlyBudgetGuard(
            tmp_path / "trace_budget.json",
            monthly_cap_usd=200.0,
            clock=lambda: datetime(2026, 12, 7, tzinfo=timezone.utc),
        )
        client = AnthropicCloudClient(
            api_key=secret_key,
            base_url=f"http://127.0.0.1:{server.server_port}",
            budget_guard=guard,
        )

        # 1. Auto-generated trace_id with multi-turn content_blocks handoff
        res1 = client.messages_create(
            messages=[
                {"role": "user", "content": "Run IR check"},
                {
                    "role": "assistant",
                    "content_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "Prior thought",
                            "signature": "sig_prior_01",
                        },
                        {
                            "type": "tool_call",
                            "id": "toolu_prev",
                            "name": "read_ir",
                            "input": {"path": "saxpy.ir"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content_blocks": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_prev",
                            "content": "ok",
                        }
                    ],
                },
            ],
            model="claude-sonnet-4-5",
            trace_log_path=trace_log,
        )
        assert res1["trace_id"].startswith("trace_")
        assert len(res1["trace_id"]) == len("trace_") + 12
        assert res1["canonical_blocks"] == [
            {
                "type": "thinking",
                "thinking": "Verify trace propagation.",
                "signature": "sig_trace_999",
            },
            {"type": "text", "text": "Trace complete."},
        ]
        # Verify thinking + signature + tool_use were preserved in outbound HTTP body
        assert captured_bodies[0]["messages"][1]["content"] == [
            {"type": "thinking", "thinking": "Prior thought", "signature": "sig_prior_01"},
            {
                "type": "tool_use",
                "id": "toolu_prev",
                "name": "read_ir",
                "input": {"path": "saxpy.ir"},
            },
        ]

        # 2. Explicit trace_id
        res2 = client.messages_create(
            "Follow-up check",
            trace_id="trace_custom_42",
            trace_log_path=trace_log,
        )
        assert res2["trace_id"] == "trace_custom_42"

        raw_log = trace_log.read_text(encoding="utf-8")
        assert secret_key not in raw_log
        assert "x-api-key" not in raw_log.lower()
        assert "headers" not in raw_log.lower()

        rows = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
        assert len(rows) == 2
        expected_cost = estimate_cost_usd("claude-sonnet-4-5", 2_000, 1_000, is_batch=False)
        assert rows[0]["trace_id"] == res1["trace_id"]
        assert rows[0]["model"] == "claude-sonnet-4-5"
        assert rows[0]["provider"] == "anthropic"
        assert rows[0]["blocks"] == res1["canonical_blocks"]
        assert rows[0]["usage"] == {"input_tokens": 2_000, "output_tokens": 1_000}
        assert rows[0]["cost_usd"] == pytest.approx(expected_cost)
        assert rows[1]["trace_id"] == "trace_custom_42"
    finally:
        server.shutdown()
        server.server_close()

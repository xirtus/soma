# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 2B tests for Live Holographic Codebase Organ Server (`soma.live_code_organ`)."""
from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
import soma_contract as sc

from soma.bundle import Bundle
from soma.live_code_organ import (
    CodeOrganServer,
    make_code_organ_server,
    mount_codebase_organ,
)

SOMA_CORE_SRC = Path(__file__).resolve().parents[3] / "crates" / "soma-core" / "src"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)


@contextmanager
def _running_code_organ_server(
    bundle: Bundle,
    code_memory: Any,
    *,
    generate_fn: Any = None,
) -> Iterator[CodeOrganServer]:
    srv = make_code_organ_server(
        bundle,
        code_memory,
        host="127.0.0.1",
        port=0,
        generate_fn=generate_fn,
    )
    thread = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        thread.join(timeout=5.0)
        srv.server_close()


def test_mount_and_serve_real_soma_core_holographic_organ(tmp_path: Path) -> None:
    assert SOMA_CORE_SRC.is_dir(), f"expected real Rust crate at {SOMA_CORE_SRC}"

    base = {
        "model_id": "soma/test-spine-4b",
        "hash": sc.hash_bytes(b"soma-live-code-organ-test-base-v1"),
    }
    bundle = Bundle.init(tmp_path / "code-organ.soma", name="soma-core-live", base=base)

    mounted = mount_codebase_organ(
        bundle,
        SOMA_CORE_SRC,
        organ_name="soma-core-holo",
    )

    # 1. Verified <32 KB soma.craft/0.2 organ promoted atomically to epoch 1.
    assert mounted["epoch"] == 1
    assert mounted["memory_bytes"] <= 32 * 1024
    assert mounted["n_triples"] >= 300
    assert mounted["recall_sample"] >= 0.95
    assert mounted["craft_dir"].is_dir()

    craft_doc = sc.verify_craft_dir(
        mounted["craft_dir"],
        expect_hash=mounted["craft_hash"],
        base_hash=base["hash"],
    )
    assert craft_doc["schema"] == "soma.craft/0.2"
    assert craft_doc["kind"] == "organ"
    assert craft_doc["organ"]["architecture"] == "egm"
    assert craft_doc["organ"]["format"] == "gguf"
    assert bundle.active()["epoch"] == 1
    bundle.verify()

    mem = mounted["memory"]
    captured_messages: list[list[dict[str, str]]] = []

    def _stub_generate(messages: list[dict[str, str]], **_: Any) -> str:
        captured_messages.append(list(messages))
        return "Resolved symbols via the mounted 16 KB holographic organ."

    with _running_code_organ_server(bundle, mem, generate_fn=_stub_generate) as srv:
        base_url = srv.base_url

        # 2. POST /v1/soma/holo/query resolves real soma-core symbols in <5 ms with exact recall.
        sample_by_rel = {
            rel: next(t for t in mem.triples if t[1] == rel)
            for rel in ("defined_in", "depends_on", "relates_to")
        }

        # Measure steady-state p50 after warmup so single-shot CI scheduler/Metal
        # jitter does not flake the strict <5.0 ms handler latency SLA.
        timing_samples = 5

        def _measure_query(payload: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
            warm_status, warm_resp = _http_json(
                f"{base_url}/v1/soma/holo/query",
                method="POST",
                payload=payload,
            )
            assert warm_status == 200
            latencies: list[float] = []
            wall_times: list[float] = []
            last_resp = warm_resp
            for _ in range(timing_samples):
                t0 = time.perf_counter()
                status, resp = _http_json(
                    f"{base_url}/v1/soma/holo/query",
                    method="POST",
                    payload=payload,
                )
                wall_times.append((time.perf_counter() - t0) * 1000.0)
                assert status == 200
                latencies.append(float(resp["latency_ms"]))
                last_resp = resp
            return last_resp, statistics.median(latencies), statistics.median(wall_times)

        for rel, (sym, _, expected_dst) in sample_by_rel.items():
            resp, p50_latency_ms, p50_wall_ms = _measure_query(
                {"symbol": sym, "relation": rel}
            )
            assert resp["target"] == expected_dst
            assert resp["confidence"] > 0.5
            assert isinstance(resp["energy"], float)
            assert resp["memory_bytes"] <= 32768
            assert p50_latency_ms < 5.0
            assert p50_wall_ms < 25.0

        # Also verify alias resolution (`Output` -> `file:blake3.rs`) & batch queries.
        alias_resp, alias_p50_ms, _ = _measure_query(
            {"symbol": "Output", "relation": "defined_in"}
        )
        assert alias_resp["target"] == "file:blake3.rs"
        assert alias_resp["memory_bytes"] <= 32768
        assert alias_p50_ms < 5.0

        batch_queries = [
            {"symbol": sym, "relation": rel}
            for rel, (sym, _, _) in sample_by_rel.items()
        ]
        batch_resp, batch_p50_ms, _ = _measure_query({"queries": batch_queries})
        assert batch_resp["count"] == 3
        assert batch_resp["memory_bytes"] <= 32768
        assert batch_p50_ms < 5.0
        for item, (rel, (_, _, expected_dst)) in zip(batch_resp["results"], sample_by_rel.items()):
            assert item["relation"] == rel
            assert item["target"] == expected_dst
            assert item["memory_bytes"] <= 32768

        # Invalid relation returns 400 Bad Request.
        req = urllib.request.Request(
            f"{base_url}/v1/soma/holo/query",
            data=json.dumps({"symbol": "Output", "relation": "invalid_rel"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        assert exc_info.value.code == 400

        # 3. POST /v1/chat/completions enriches `soma.holographic_hits` without raw file stuffing.
        for best_of in (1, "auto"):
            captured_messages.clear()
            status, chat_resp = _http_json(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={
                    "messages": [
                        {
                            "role": "user",
                            "content": "Where are Output and CONTRACT_VERSION defined in soma-core?",
                        }
                    ],
                    "best_of": best_of,
                },
            )
            assert status == 200
            hits = chat_resp["soma"]["holographic_hits"]
            assert isinstance(hits, list) and len(hits) >= 2
            by_mention = {(h["mention"], h["relation"]): h["target"] for h in hits}
            assert by_mention[("Output", "defined_in")] == "file:blake3.rs"
            assert by_mention[("CONTRACT_VERSION", "defined_in")] == "file:bundle.rs"
            assert chat_resp["soma"]["holographic_memory_bytes"] <= 32768

            # Verify zero full-file prompt stuffing into the LLM context.
            assert captured_messages
            total_prompt_chars = sum(len(m["content"]) for m in captured_messages[0])
            joined_prompt = "\n".join(m["content"] for m in captured_messages[0])
            assert total_prompt_chars < 1500
            assert "pub struct Output" not in joined_prompt
            assert "fn first8" not in joined_prompt

        # Prompt mentioning no codebase symbols returns empty holographic_hits.
        status, plain_resp = _http_json(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": "Hello, how are you today?"}],
                "best_of": 1,
            },
        )
        assert status == 200
        assert plain_resp["soma"]["holographic_hits"] == []

        # 4. GET /v1/soma/audit passes 100% on the bundle with the mounted holographic organ.
        status, audit = _http_json(f"{base_url}/v1/soma/audit", method="GET")
        assert status == 200
        assert audit["passed"] is True
        assert audit["critical_failures"] == 0
        assert len(audit["findings"]) > 0
        assert all(f["passed"] is True for f in audit["findings"] if f["severity"] == "critical")
        failed_warnings = [f for f in audit["findings"] if not f["passed"]]
        assert all(
            f["severity"] == "warning" and f["check_id"] == "bundle.receipt_signatures"
            for f in failed_warnings
        )
        assert any("soma-core-holo" in f["check_id"] for f in audit["findings"])

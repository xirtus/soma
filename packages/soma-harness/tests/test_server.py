# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 6: Unified Living Server (`soma.server`)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from soma.critic import WorldModelCritic
from soma.handbook import handbook_ref
from soma.orchestrator import Soma
from soma.server import SomaLivingServer, make_living_server

from conftest import BASE, make_craft
from test_bundle import add
from test_living_loop import make_organ_craft


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _http_post_json(url: str, payload: dict) -> tuple[int, dict[str, str], dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), json.loads(err.read().decode("utf-8"))


def _populate_living_bundle(bundle, tmp_path: Path) -> dict[str, str]:
    """Attach a LoRA craft, an EGM organ craft, a handbook, and a calibrated Tier 1 critic."""
    lora_dir = make_craft(
        tmp_path / "lora_src",
        name="rust-nostd",
        keywords=("no_std", "ringbuf"),
        domains=("rust",),
        group="lang",
    )
    organ_dir = make_organ_craft(
        tmp_path / "organ_src",
        name="egm-layout",
        organ_name="struct_layout",
        keywords=("repr(C)", "no_std"),
        domains=("rust", "systems"),
        group="egm-organs",
    )
    ep1 = add(bundle, lora_dir)
    ep2 = add(bundle, organ_dir)
    lora_hash = next(c["hash"] for c in ep1["crafts"] if c["name"] == "rust-nostd")
    organ_hash = next(c["hash"] for c in ep2["crafts"] if c["name"] == "egm-layout")

    # Mount a handbook inside the bundle and promote an epoch referencing it
    hb_dir = bundle.root / "handbooks" / "abi"
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "sysv.json").write_text(
        json.dumps({"ringbuf_align": 64, "registers": {"rdi": {"width": 64}}}),
        encoding="utf-8",
    )
    hb_ref = handbook_ref("abi", "0.1.0", hb_dir, bundle.root)
    cand = bundle.propose(add_handbooks=[hb_ref], reason="mount abi handbook")
    bundle.promote(cand)

    # Calibrate Tier 1 WorldModelCritic to prefer clean Rust code over broken/risky code
    critic = WorldModelCritic(seed=7)
    clean_examples = [
        {
            "prompt": "Implement no_std ringbuf push in Rust without unwrap",
            "candidate": (
                "pub fn push(&mut self, v: u8) -> Result<(), ()> {\n"
                "    if self.len == self.buf.len() { return Err(()); }\n"
                "    self.buf[self.tail] = v;\n"
                "    self.tail = (self.tail + 1) % self.buf.len();\n"
                "    self.len += 1;\n"
                "    Ok(())\n"
                "}\n"
                "#[test] fn test_push() { assert_eq!(1, 1); }"
            ),
            "passed": True,
            "failure_mode": "clean",
            "handbook_hits": 1,
        }
        for _ in range(12)
    ]
    broken_examples = [
        {
            "prompt": "Implement no_std ringbuf push in Rust without unwrap",
            "candidate": "fn push() { todo!(); panic!(\"boom\"); unwrap() {{{",
            "passed": False,
            "failure_mode": "compile_error",
            "handbook_hits": 1,
        }
        for _ in range(12)
    ]
    stats = critic.calibrate(clean_examples + broken_examples, epochs=35, lr=0.08, seed=7)
    assert stats["accuracy"] >= 0.95
    critic.save(bundle.root / "world_model")

    return {"lora_hash": lora_hash, "organ_hash": organ_hash}


@pytest.fixture
def living_server(bundle, tmp_path):
    """Spin up SomaLivingServer on an ephemeral port with a deterministic multi-candidate generator."""
    hashes = _populate_living_bundle(bundle, tmp_path)
    seen_messages: list[list[dict]] = []

    candidates = [
        "fn push() { todo!(); panic!(\"boom\"); unwrap() {{{",
        (
            "pub fn push(&mut self, v: u8) -> Result<(), ()> {\n"
            "    if self.len == self.buf.len() { return Err(()); }\n"
            "    self.buf[self.tail] = v;\n"
            "    self.tail = (self.tail + 1) % self.buf.len();\n"
            "    self.len += 1;\n"
            "    Ok(())\n"
            "}\n"
            "#[test] fn test_push() { assert_eq!(1, 1); }"
        ),
        "fn push() { unimplemented!(); loop { sleep(99); } {{",
    ]

    def generate_fn(messages, *, candidate_index=0, **_kwargs):
        seen_messages.append(messages)
        return candidates[candidate_index % len(candidates)]

    srv: SomaLivingServer = make_living_server(bundle, host="127.0.0.1", port=0, generate_fn=generate_fn)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv, hashes, seen_messages, candidates[1]
    finally:
        srv.shutdown()
        srv.server_close()


def test_console_html_endpoint(living_server):
    srv, _, _, _ = living_server
    status, headers, body = _http_get(f"{srv.base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")
    assert "Soma Living Mind Console" in html
    assert "/v1/soma/state" in html
    assert "/v1/chat/completions" in html
    assert "/v1/soma/verdict" in html


def test_models_and_state_telemetry(living_server):
    srv, hashes, _, _ = living_server

    # GET /v1/models
    status, _, raw = _http_get(f"{srv.base_url}/v1/models")
    assert status == 200
    models_doc = json.loads(raw.decode("utf-8"))
    assert models_doc["object"] == "list"
    assert len(models_doc["data"]) == 1
    entry = models_doc["data"][0]
    assert entry["id"] == BASE["model_id"]
    assert hashes["lora_hash"] in entry["crafts"]
    assert hashes["organ_hash"] in entry["crafts"]
    assert hashes["organ_hash"] in entry["organs"]

    # GET /v1/soma/state
    status, _, raw_state = _http_get(f"{srv.base_url}/v1/soma/state")
    assert status == 200
    state = json.loads(raw_state.decode("utf-8"))
    for key in (
        "bundle",
        "epoch",
        "spine",
        "crafts",
        "organs",
        "handbooks",
        "critic",
        "plasticity",
        "relational_graph",
        "curiosity_priorities",
    ):
        assert key in state, f"missing telemetry key: {key}"

    assert state["spine"]["model_id"] == BASE["model_id"]
    assert state["epoch"]["epoch"] >= 3
    assert {c["name"] for c in state["crafts"]} == {"rust-nostd", "egm-layout"}
    assert [o["name"] for o in state["organs"]] == ["egm-layout"]
    assert [h["name"] for h in state["handbooks"]] == ["abi"]
    assert state["critic"]["calibration_runs"] == 1
    assert state["critic"]["calibration_samples"] == 24
    assert state["plasticity"]["lesson_count"] == 0
    assert state["relational_graph"]["node_count"] == 0


def test_chat_completions_best_of_3_reranks_clean_candidate(living_server):
    srv, _, seen_messages, expected_clean = living_server

    status, _, resp = _http_post_json(
        f"{srv.base_url}/v1/chat/completions",
        {
            "messages": [
                {"role": "user", "content": "Implement no_std ringbuf_align push in Rust without unwrap"},
            ],
            "best_of": 3,
            "domains": ["rust"],
            "role": "chat",
        },
    )
    assert status == 200
    assert resp["object"] == "chat.completion"
    assert resp["id"].startswith("chatcmpl-")
    assert len(resp["choices"]) == 1
    assert resp["choices"][0]["message"]["role"] == "assistant"
    # Calibrated critic must pick candidate index 1 (the clean Rust implementation) over broken indices 0 and 2
    assert resp["choices"][0]["message"]["content"] == expected_clean

    soma_meta = resp["soma"]
    assert soma_meta["turn_id"]
    assert soma_meta["epoch"] >= 3
    assert "rust-nostd" in soma_meta["crafts"]
    assert "egm-layout" in soma_meta["organs"]
    assert soma_meta["best_of"] == 3
    assert soma_meta["candidates_scored"] == 3
    assert soma_meta["handbook_hits"] >= 1
    assert soma_meta["pass_prob"] > 0.7
    assert isinstance(soma_meta["critic_score"], float)
    assert isinstance(soma_meta["epistemic_surprise"], float)

    # Verify handbook fact was injected into system prompt passed to generate_fn
    assert len(seen_messages) == 3
    sys_msg = seen_messages[0][0]
    assert sys_msg["role"] == "system"
    assert "ringbuf_align" in sys_msg["content"]

    # Verify turn was logged to experience/
    turns = srv.soma.log.read(kind="turn")
    assert any(t["id"] == soma_meta["turn_id"] for t in turns)


def test_verdict_updates_plasticity_replay_graph_and_state(living_server):
    srv, _, _, _ = living_server

    # 1. Run a turn so we have a real turn_id
    status, _, chat_resp = _http_post_json(
        f"{srv.base_url}/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Write no_std ringbuf push"}],
            "best_of": 1,
            "domains": ["rust"],
        },
    )
    assert status == 200
    turn_id = chat_resp["soma"]["turn_id"]

    # 2. Submit a failure verdict with RelationalGraph node tension
    v_status, _, v_resp = _http_post_json(
        f"{srv.base_url}/v1/soma/verdict",
        {
            "turn_id": turn_id,
            "passed": False,
            "verifier": "cargo_test",
            "detail": "never call unwrap() inside no_std ringbuf push",
            "failure_mode": "compile_error",
            "category": "rust_nostd",
            "node_id": "ringbuf::push",
            "node_kind": "struct",
            "node_energy": 0.95,
        },
    )
    assert v_status == 200
    assert v_resp["ok"] is True
    assert v_resp["turn_id"] == turn_id
    assert v_resp["passed"] is False
    assert v_resp["delta"]["observations_added"] == 1
    assert v_resp["delta"]["lessons_added"] == 1
    assert v_resp["delta"]["replay_added"] == 1

    # 3. Verify surprise_replay.jsonl exists and contains the episode
    replay_file = srv.soma.bundle.root / "plasticity" / "surprise_replay.jsonl"
    assert replay_file.is_file()
    lines = [json.loads(line) for line in replay_file.read_text("utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["passed"] is False
    assert lines[0]["category"] == "rust_nostd"
    assert "never call unwrap()" in lines[0]["lesson"]

    # 4. Verify GET /v1/soma/state immediately reflects fast-weights, graph tension, and curiosity priorities
    st_status, _, raw_state = _http_get(f"{srv.base_url}/v1/soma/state")
    assert st_status == 200
    state = json.loads(raw_state.decode("utf-8"))
    assert state["critic"]["observations"] == 1
    assert state["plasticity"]["lesson_count"] == 1
    assert state["plasticity"]["replay_count"] == 1
    assert state["plasticity"]["fast_weight_norm"] > 0.0
    assert any("never call unwrap()" in item["lesson"] for item in state["plasticity"]["lessons"])

    high_tension_nodes = state["relational_graph"]["high_tension"]["nodes"]
    assert len(high_tension_nodes) == 1
    assert high_tension_nodes[0]["id"] == "ringbuf::push"
    assert high_tension_nodes[0]["energy"] == pytest.approx(0.95)

    assert len(state["curiosity_priorities"]) == 1
    assert state["curiosity_priorities"][0]["category"] == "rust_nostd"
    assert state["curiosity_priorities"][0]["surprise_mass"] > 0.0

    # 5. Subsequent PASS verdict resolves the graph node tension
    p_status, _, p_resp = _http_post_json(
        f"{srv.base_url}/v1/soma/verdict",
        {
            "turn_id": turn_id,
            "passed": True,
            "verifier": "cargo_test",
            "node_id": "ringbuf::push",
        },
    )
    assert p_status == 200
    assert p_resp["delta"]["relational_graph"]["high_tension"]["nodes"] == []


def test_error_responses(living_server):
    srv, _, _, _ = living_server

    st_404, _, body_404 = _http_get(f"{srv.base_url}/v1/does-not-exist")
    assert st_404 == 404
    assert "error" in json.loads(body_404.decode("utf-8"))

    st_400, _, body_400 = _http_post_json(f"{srv.base_url}/v1/chat/completions", {"messages": []})
    assert st_400 == 400
    assert "error" in body_400

    st_400_v, _, body_400_v = _http_post_json(f"{srv.base_url}/v1/soma/verdict", {"turn_id": "x"})
    assert st_400_v == 400
    assert "error" in body_400_v

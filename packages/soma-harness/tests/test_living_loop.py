# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end integration tests for Phase 4: the Living Loop.

Covers:
1. Tier 2 EGM organ craft mounting (`Soma.mounted_organs`) and `router_trigger.vec` cosine routing.
2. Tier 1 World-Model Critic inline Best-of-N reranking (`Soma.respond_best_of_n`).
3. Tier 3 Live Plasticity (`FastWeightScratchpad`, `surprise_replay.jsonl`, `RelationalGraph`)
   wired into `Soma.record_verdict` and `Soma.build_system_prompt`.
4. Nightly `soma sleep` helpers: `calibrate_critic_from_experience` and `curiosity_order_failures`.
"""
from __future__ import annotations

import json
from pathlib import Path

import tomli_w

import soma_contract as sc
from soma import CraftRouter, Soma
from soma.crafts import load_crafts, load_trigger_vec
from soma.critic import WorldModelCritic
from soma.models import Endpoint, ModelRouter
from soma.sleep import calibrate_critic_from_experience, curiosity_order_failures

from conftest import BASE, FakeVerifier, make_craft
from test_bundle import add


def make_organ_craft(
    root: Path,
    *,
    name: str = "struct-layout",
    version: str = "0.1.0",
    organ_name: str = "struct_layout",
    trigger_vec: list[float] | None = None,
    keywords: tuple[str, ...] = ("repr(C)",),
    domains: tuple[str, ...] = ("rust",),
    group: str = "egm",
) -> Path:
    d = root / f"{name}.craft"
    (d / "organ").mkdir(parents=True)
    gguf_rel = f"organ/{organ_name}.gguf"
    (d / gguf_rel).write_bytes(b"GGUF" + (3).to_bytes(4, "little") + bytes(16))

    router: dict = {"keywords": list(keywords), "domains": list(domains), "exclusive_group": group}
    if trigger_vec is not None:
        (d / "router_trigger.vec").write_text(json.dumps(trigger_vec) + "\n", encoding="utf-8")
        router["trigger_vec"] = "router_trigger.vec"

    files = []
    for f in sc.build_craft_files(d):
        role = "weights" if f["path"] == gguf_rel else "config"
        files.append(dict(f, role=role))

    doc = {
        "schema": "soma.craft/0.2",
        "name": name,
        "version": version,
        "kind": "organ",
        "description": f"EGM organ {organ_name}",
        "license": "Apache-2.0",
        "created_at": "2026-12-06T00:00:00Z",
        "base": BASE,
        "runtime": {"id": "zebra-organ", "version": "1"},
        "organ": {
            "name": organ_name,
            "format": "gguf",
            "architecture": "egm",
            "weights": gguf_rel,
            "verifier": "repr_c_layout",
            "domains": list(domains),
        },
        "files": files,
        "router": router,
        "provenance": {"author": "test", "method": "egm-train", "tool": "soma egm/organ export"},
    }
    (d / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
    sc.verify_craft_dir(d, base_hash=BASE["hash"])
    return d


class _ScriptedRouter(ModelRouter):
    """Deterministic in-memory ModelRouter that yields scripted replies in sequence."""

    def __init__(self, replies: list[str]):
        super().__init__([Endpoint("scripted", "http://127.0.0.1:0/v1", model="mock")])
        self._replies = list(replies)
        self._idx = 0

    def chat(self, messages, *, role="chat", adapter_path=None, craft_hash=None, craft_scale=1.0, **params):
        text = self._replies[self._idx % len(self._replies)]
        self._idx += 1
        return self.endpoints[0], {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": 10},
        }


def test_trigger_vec_cosine_routing_selects_egm_organ(bundle, tmp_path):
    organ_layout = make_organ_craft(
        tmp_path / "a",
        name="egm-layout",
        organ_name="struct_layout",
        trigger_vec=[1.0, 0.0, 0.0, 0.0],
        keywords=("repr(C)",),
        domains=("systems",),
        group="egm-organs",
    )
    organ_frame = make_organ_craft(
        tmp_path / "b",
        name="egm-frame",
        organ_name="frame_parse",
        trigger_vec=[0.0, 1.0, 0.0, 0.0],
        keywords=("frame_hdr",),
        domains=("net",),
        group="egm-organs",
    )
    lora_craft = make_craft(tmp_path / "c", name="rust-nostd", keywords=("no_std",), domains=("rust",), group="lang")

    add(bundle, organ_layout)
    add(bundle, organ_frame)
    add(bundle, lora_craft)

    crafts = load_crafts(bundle)
    by_name = {c.name: c for c in crafts}
    assert load_trigger_vec(by_name["egm-layout"]) == [1.0, 0.0, 0.0, 0.0]
    assert load_trigger_vec(by_name["egm-frame"]) == [0.0, 1.0, 0.0, 0.0]
    assert load_trigger_vec(by_name["rust-nostd"]) is None

    router = CraftRouter(crafts)
    # Without prompt_vec, unrelated prompt selects nothing (100% backward-compatible).
    assert router.select("compute field offsets for an ABI packet") == []

    # With matching prompt_vec, cosine similarity selects egm-layout over orthogonal egm-frame.
    picked = router.select("compute field offsets for an ABI packet", prompt_vec=[0.95, 0.05, 0.0, 0.0])
    assert [c.name for c in picked] == ["egm-layout"]

    # Orthogonal vector selects egm-frame instead.
    picked2 = router.select("parse binary wire header", prompt_vec=[0.0, 1.0, 0.0, 0.0])
    assert [c.name for c in picked2] == ["egm-frame"]

    # Soma.mounted_organs() returns only kind == "organ" crafts.
    s = Soma(bundle, ModelRouter([]))
    assert {c.name for c in s.mounted_organs()} == {"egm-layout", "egm-frame"}


def test_respond_best_of_n_reranks_clean_candidate_over_broken(bundle):
    clean_code = (
        "#[repr(C)]\n"
        "pub struct Header {\n"
        "    pub magic: u32,\n"
        "    pub len: u16,\n"
        "    pub flags: u16,\n"
        "}\n"
        "#[test]\n"
        "fn test_header_size() {\n"
        "    assert_eq!(core::mem::size_of::<Header>(), 8);\n"
        "}\n"
    )
    broken_code_1 = "pub struct Header { pub magic: u32, todo!() ???"
    broken_code_2 = "fn broken() { loop { panic!(\"unimplemented\"); unwrap() }"

    # Calibrate critic on clean vs broken examples.
    examples = []
    for i in range(12):
        examples.append({
            "prompt": f"Write a repr(C) Rust struct Header variant {i} with a size_of test.",
            "candidate": clean_code,
            "passed": True,
            "failure_mode": "clean",
        })
        examples.append({
            "prompt": f"Write a repr(C) Rust struct Header variant {i} with a size_of test.",
            "candidate": broken_code_1,
            "passed": False,
            "failure_mode": "compile_error",
        })
        examples.append({
            "prompt": f"Write a repr(C) Rust struct Header variant {i} with a size_of test.",
            "candidate": broken_code_2,
            "passed": False,
            "failure_mode": "timeout",
        })

    models = _ScriptedRouter([broken_code_1, clean_code, broken_code_2])
    s = Soma(bundle, models)
    metrics = s.critic.calibrate(examples, epochs=25, lr=0.05, seed=0)
    assert metrics["loss_after"] < metrics["loss_before"]

    reply, preds = s.respond_best_of_n(
        "Write a repr(C) Rust struct Header with a size_of test.",
        n=3,
        session="bon-1",
    )
    assert reply.text == clean_code
    assert len(preds) == 3
    assert preds[0].score >= preds[1].score >= preds[2].score
    assert preds[0].pass_prob > preds[-1].pass_prob

    # Winning turn is logged with best_of_n metadata.
    turns = list(s.log.read(kind="turn", session="bon-1"))
    assert len(turns) == 1
    assert turns[0]["data"]["response"] == clean_code
    assert turns[0]["data"]["best_of_n"] == 3


def test_record_verdict_updates_plasticity_and_surfaces_in_system_prompt(bundle, llm):
    url, _ = llm
    s = Soma(bundle, ModelRouter([Endpoint("local", url)]))
    (bundle.root / "identity" / "SOUL.md").write_text("You are Soma.", encoding="utf-8")

    # When plasticity is empty, build_system_prompt has no Live Plasticity Context block.
    base_sys, _ = s.build_system_prompt("align repr(C) struct Header fields")
    assert base_sys == "You are Soma."
    assert "[Live Plasticity Context]" not in base_sys

    # Run a turn and record a failing verdict (omitting prompt/response to verify log lookup too).
    reply = s.respond("align repr(C) struct Header fields with u64 padding", session="s-live")
    s.record_verdict(
        reply.turn_id,
        False,
        verifier="cargo test",
        detail="Must insert explicit 4-byte padding before u64 field in repr(C) Header",
        session="s-live",
        failure_mode="invariant_violation",
        category="struct-layout",
    )

    assert s.critic.observations == 1
    replay_path = bundle.root / "plasticity" / "surprise_replay.jsonl"
    assert replay_path.is_file()
    assert (bundle.root / "plasticity" / "fast_weights.npz").is_file()

    episodes = s.plasticity.read_surprise_replay()
    assert len(episodes) == 1
    assert episodes[0]["category"] == "struct-layout"
    assert episodes[0]["passed"] is False

    # Lesson now surfaces in build_system_prompt for related prompts.
    updated_sys, _ = s.build_system_prompt("align repr(C) struct Header fields with u64 padding")
    assert "[Live Plasticity Context]" in updated_sys
    assert "Mid-session lessons:" in updated_sys
    assert "Must insert explicit 4-byte padding before u64 field" in updated_sys


def test_relational_graph_high_tension_surfaces_in_system_prompt(bundle):
    s = Soma(bundle, ModelRouter([]))
    (bundle.root / "identity" / "SOUL.md").write_text("You are Soma.", encoding="utf-8")

    s.plasticity.graph.upsert_node("Header", "struct", label="repr(C) Header", energy=0.95)
    s.plasticity.graph.upsert_node("align_8", "invariant", label="8-byte alignment", energy=0.2)
    s.plasticity.graph.add_edge("Header", "align_8", "violates", weight=1.0)
    s.plasticity.graph.propagate_tension(steps=2, damping=0.6)
    s.plasticity.save()

    sys_prompt, _ = s.build_system_prompt("inspect Header layout")
    assert "[Live Plasticity Context]" in sys_prompt
    assert "Active relational tensions:" in sys_prompt
    assert "Header" in sys_prompt
    assert "Header --violates--> align_8" in sys_prompt

    # Resolving both nodes clears tension from the prompt.
    s.plasticity.graph.resolve_node("Header", dampen=0.0)
    s.plasticity.graph.resolve_node("align_8", dampen=0.0)
    cleared_prompt, _ = s.build_system_prompt("inspect Header layout")
    assert "Active relational tensions:" not in cleared_prompt


def test_sleep_critic_calibration_and_curiosity_ordering(bundle):
    # Empty calibration is a clean no-op and does not create world_model/critic.npz.
    noop = calibrate_critic_from_experience(bundle.root, [])
    assert noop["n_samples"] == 0
    assert not (bundle.root / "world_model" / "critic.npz").exists()

    # Record high-surprise failures for "frame" in plasticity/surprise_replay.jsonl.
    s = Soma(bundle, ModelRouter([]))
    for i in range(4):
        s.record_verdict(
            f"turn-frame-{i}",
            False,
            verifier="cargo test",
            detail="CRC mismatch on truncated frame payload",
            prompt=f"Parse binary frame packet {i} and validate CRC32.",
            response="fn parse() { todo!() }",
            failure_mode="test_failed",
            category="frame",
        )

    # Curiosity ordering puts high-surprise "frame" ahead of "struct-layout" even with fewer raw failures.
    ordered = curiosity_order_failures(bundle.root, {"struct-layout": 2, "frame": 1})
    assert [cat for cat, _ in ordered] == ["frame", "struct-layout"]

    # Calibrate critic on mined win rows + surprise_replay.jsonl failures.
    win_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Parse binary frame packet {i} and validate CRC32."},
                {
                    "role": "assistant",
                    "content": (
                        "pub fn parse(buf: &[u8]) -> Option<u32> {\n"
                        "    if buf.len() < 4 { return None; }\n"
                        "    Some(u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]))\n"
                        "}\n"
                    ),
                },
            ],
            "source": "win",
            "category": "frame",
        }
        for i in range(6)
    ]
    metrics = calibrate_critic_from_experience(bundle.root, win_rows, epochs=20)
    assert metrics["n_samples"] == 10  # 6 wins + 4 replay failures
    assert metrics["loss_after"] < metrics["loss_before"]
    assert (bundle.root / "world_model" / "critic.npz").is_file()
    assert (bundle.root / "world_model" / "world.toml").is_file()

    # A fresh Soma instance automatically loads the persisted calibrated critic.
    s2 = Soma(bundle, ModelRouter([]))
    assert s2.critic.calibration_runs == 1
    assert s2.critic.calibration_samples == 10
    p_good = s2.critic.predict(
        "Parse binary frame packet 0 and validate CRC32.",
        "pub fn parse(buf: &[u8]) -> Option<u32> { if buf.len() < 4 { return None; } Some(0) }",
    )
    p_bad = s2.critic.predict(
        "Parse binary frame packet 0 and validate CRC32.",
        "fn parse() { todo!() }",
    )
    assert p_good.pass_prob > p_bad.pass_prob

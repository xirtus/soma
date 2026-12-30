# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 8: Autonomous Homeostatic Curiosity Daemon (`soma.daemon`)."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from soma import Soma
from soma.daemon import HeartbeatPolicy, HomeostaticDaemon
from soma.util import read_jsonl


def test_heartbeat_policy_defaults_when_missing(tmp_path: Path):
    policy = HeartbeatPolicy.from_file(tmp_path / "missing_HEARTBEAT.md")
    assert policy.max_cycles == 5
    assert policy.max_wall_s == 30.0
    assert policy.tension_threshold == 0.25
    assert policy.tasks_per_cycle == 8
    assert policy.sandbox_only is True
    assert policy.allowed_domains == ["struct-layout", "mmio", "protocol"]


def test_heartbeat_policy_parses_kv_markdown(tmp_path: Path):
    hb = tmp_path / "HEARTBEAT.md"
    hb.write_text(
        "# Soma Heartbeat Policy\n\n"
        "- max_cycles: 3\n"
        "- max_wall_s: 12.5\n"
        "- tension_threshold: 0.40\n"
        "- tasks_per_cycle: 6\n"
        "- sandbox_only: true\n"
        "- allowed_domains: [struct-layout, mmio]\n",
        encoding="utf-8",
    )
    policy = HeartbeatPolicy.from_file(hb)
    assert policy.max_cycles == 3
    assert policy.max_wall_s == 12.5
    assert policy.tension_threshold == 0.40
    assert policy.tasks_per_cycle == 6
    assert policy.sandbox_only is True
    assert policy.allowed_domains == ["struct-layout", "mmio"]


def test_heartbeat_policy_parses_fenced_toml(tmp_path: Path):
    hb = tmp_path / "HEARTBEAT.md"
    hb.write_text(
        "# Autonomous Curiosity Heartbeat\n\n"
        "```toml\n"
        "[heartbeat]\n"
        "max_cycles = 4\n"
        "max_wall_s = 18.0\n"
        "tension_threshold = 0.3\n"
        "tasks_per_cycle = 10\n"
        "sandbox_only = false\n"
        'allowed_domains = ["protocol", "mmio"]\n'
        "```\n",
        encoding="utf-8",
    )
    policy = HeartbeatPolicy.from_file(hb)
    assert policy.max_cycles == 4
    assert policy.max_wall_s == 18.0
    assert policy.tension_threshold == 0.3
    assert policy.tasks_per_cycle == 10
    assert policy.sandbox_only is False
    assert policy.allowed_domains == ["protocol", "mmio"]


def test_daemon_rests_when_already_homeostatic(bundle):
    soma = Soma(bundle)
    # Add a low-tension node strictly below threshold
    soma.plasticity.graph.upsert_node("calm_struct", "struct", energy=0.10)
    soma.plasticity.save()

    called = []

    def _never_called(target):
        called.append(target)
        return {"discoveries": [], "verified": True}

    daemon = HomeostaticDaemon(soma, policy=HeartbeatPolicy(tension_threshold=0.25))
    cycle = daemon.run_cycle(probe_fn=_never_called)
    assert cycle["status"] == "homeostatic"
    assert cycle["target"] is None
    assert cycle["tension_before"] == 0.10
    assert cycle["tension_after"] == 0.10
    assert called == []

    summary = daemon.run(probe_fn=_never_called)
    assert summary["status"] == "homeostatic"
    assert summary["homeostatic"] is True
    assert summary["cycles_run"] == 0
    assert called == []

    hb_log = read_jsonl(soma.bundle.root / "plasticity" / "heartbeat_log.jsonl")
    assert len(hb_log) == 1
    assert hb_log[0]["status"] == "homeostatic"


def test_daemon_autonomous_dual_loop_reaches_homeostasis_and_logs(bundle):
    # Write a HEARTBEAT.md into identity/ and verify HomeostaticDaemon auto-loads it
    hb_path = bundle.root / "identity" / "HEARTBEAT.md"
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    hb_path.write_text(
        "max_cycles: 4\n"
        "max_wall_s: 20.0\n"
        "tension_threshold: 0.25\n"
        "tasks_per_cycle: 8\n"
        "sandbox_only: true\n"
        "allowed_domains: [struct-layout, mmio, protocol]\n",
        encoding="utf-8",
    )

    soma = Soma(bundle)
    # Seed high-tension relational graph nodes across two domains
    soma.plasticity.graph.upsert_node(
        "packet_hdr_abi",
        "struct",
        label="repr(C) packet header alignment",
        energy=0.92,
        attrs={"domain": "struct-layout"},
    )
    soma.plasticity.graph.upsert_node(
        "dma_ctrl_reg",
        "register",
        label="DMA control register ordering",
        energy=0.78,
        attrs={"domain": "mmio"},
    )
    soma.plasticity.graph.add_edge("packet_hdr_abi", "dma_ctrl_reg", "depends_on", weight=0.6)
    soma.plasticity.save()

    daemon = HomeostaticDaemon(soma)
    assert daemon.policy.max_cycles == 4
    assert daemon.policy.tasks_per_cycle == 8

    scan_before = daemon.scan_epistemic_tension()
    assert scan_before["homeostatic"] is False
    assert scan_before["max_tension"] == 0.92
    assert scan_before["target"]["node_id"] == "packet_hdr_abi"
    assert scan_before["target"]["domain"] == "struct-layout"

    # Built-in synthetic DualLoop probe must not falsely resolve real graph nodes.
    builtin_cycle = daemon.run_cycle(seed=7)
    assert builtin_cycle["status"] == "explored"
    assert builtin_cycle["probe_sandboxed"] is True
    assert builtin_cycle["target"]["node_id"] == "packet_hdr_abi"
    assert daemon.soma.plasticity.graph.nodes["packet_hdr_abi"]["energy"] > daemon.policy.tension_threshold

    # Domain-verified external sandboxed probes can still resolve real nodes.
    def _verified_probe(target):
        return {
            "discoveries": [{"description": f"verified {target['domain']} rule", "passed": True}],
            "verifier_pass_rate": 1.0,
            "verified": True,
        }

    _verified_probe.sandboxed = True
    summary = daemon.run(probe_fn=_verified_probe, seed=7)

    assert summary["status"] == "homeostatic"
    assert summary["homeostatic"] is True
    # Should resolve both nodes and stop early before hitting max_cycles=4
    assert 1 <= summary["cycles_run"] <= 2
    assert summary["tension_before"] == 0.92
    assert summary["tension_after"] < daemon.policy.tension_threshold
    assert summary["total_discoveries"] >= summary["cycles_run"]
    assert "packet_hdr_abi" in summary["resolved_targets"]

    for c in summary["cycles"]:
        assert c["status"] == "resolved"
        assert c["verifier_pass_rate"] >= 0.5
        assert len(c["discoveries"]) > 0

    # Verify discoveries were persisted into experience/ as verified turns
    verified_turns = list(soma.log.verified_turns(passed=True))
    assert len(verified_turns) == summary["cycles_run"]
    assert verified_turns[0][0]["session"] == "daemon"
    assert verified_turns[0][1]["data"]["verifier"] == "homeostatic_daemon"

    # Verify plasticity persistence (reloaded Soma sees homeostatic graph + replay)
    reloaded = Soma(bundle)
    reloaded_sub = reloaded.plasticity.graph.high_tension_subgraph()
    max_after = max((n["energy"] for n in reloaded_sub["nodes"]), default=0.0)
    assert max_after < daemon.policy.tension_threshold
    assert len(reloaded.plasticity.read_surprise_replay()) >= summary["cycles_run"]

    # Verify heartbeat_log.jsonl recorded the run summary
    hb_log = read_jsonl(bundle.root / "plasticity" / "heartbeat_log.jsonl")
    assert len(hb_log) == 1
    assert hb_log[0]["homeostatic"] is True
    assert hb_log[0]["total_discoveries"] == summary["total_discoveries"]


def test_daemon_respects_budget_and_allowed_domains_and_explored_status(bundle):
    soma = Soma(bundle)
    soma.plasticity.graph.upsert_node(
        "blocked_net",
        "hypothesis",
        energy=0.99,
        attrs={"domain": "external-network"},
    )
    soma.plasticity.graph.upsert_node(
        "proto_fsm",
        "hypothesis",
        energy=0.80,
        attrs={"domain": "protocol"},
    )
    soma.plasticity.save()

    policy = HeartbeatPolicy(
        max_cycles=2,
        max_wall_s=5.0,
        tension_threshold=0.25,
        allowed_domains=["protocol"],
        sandbox_only=False,
    )
    daemon = HomeostaticDaemon(soma, policy=policy)

    # Disallowed domain node is skipped; allowed protocol node is selected
    scan = daemon.scan_epistemic_tension()
    assert scan["target"]["node_id"] == "proto_fsm"
    assert scan["target"]["domain"] == "protocol"

    # Probe that explores without resolving yet
    attempts = []

    def _slow_unverified_probe(target):
        attempts.append(target["node_id"])
        return {
            "discoveries": [{"description": "candidate invariant", "passed": False}],
            "verifier_pass_rate": 0.0,
            "verified": False,
            "resolved": False,
        }

    summary = daemon.run(probe_fn=_slow_unverified_probe)
    assert summary["cycles_run"] == 2
    assert summary["status"] == "budget_exhausted"
    assert attempts == ["proto_fsm", "proto_fsm"]
    assert all(c["status"] == "explored" for c in summary["cycles"])


def test_daemon_respects_wall_clock_budget(bundle):
    soma = Soma(bundle)
    soma.plasticity.graph.upsert_node("n1", "struct", energy=0.9, attrs={"domain": "struct-layout"})
    soma.plasticity.graph.upsert_node("n2", "struct", energy=0.8, attrs={"domain": "struct-layout"})
    soma.plasticity.graph.upsert_node("n3", "struct", energy=0.7, attrs={"domain": "struct-layout"})
    soma.plasticity.save()

    policy = HeartbeatPolicy(max_cycles=5, max_wall_s=0.05, tension_threshold=0.25, sandbox_only=False)
    daemon = HomeostaticDaemon(soma, policy=policy)

    def _sleepy_probe(target):
        time.sleep(0.06)
        return {"discoveries": ["ok"], "verified": True, "verifier_pass_rate": 1.0}

    summary = daemon.run(probe_fn=_sleepy_probe)
    assert summary["cycles_run"] == 1
    assert summary["status"] == "budget_exhausted"


def test_daemon_wakes_on_open_curiosity_priorities_and_settles(bundle):
    soma = Soma(bundle)
    # No graph nodes, but an unresolved high-surprise failure in surprise_replay.jsonl
    soma.plasticity.record_episode(
        "Compute repr(C) struct tail padding",
        "wrong answer",
        passed=False,
        surprise=0.85,
        failure_mode="alignment_error",
        category="struct-layout",
        session="user-1",
    )
    soma.plasticity.save()

    daemon = HomeostaticDaemon(soma, policy=HeartbeatPolicy(max_cycles=3, tension_threshold=0.25, sandbox_only=False))
    scan = daemon.scan_epistemic_tension()
    assert scan["homeostatic"] is False
    assert scan["target"]["kind"] == "curiosity"
    assert scan["target"]["domain"] == "struct-layout"

    summary = daemon.run(
        probe_fn=lambda target: {
            "discoveries": [f"verified {target['domain']} rule"],
            "verifier_pass_rate": 1.0,
            "verified": True,
        }
    )
    assert summary["status"] == "homeostatic"
    assert summary["cycles_run"] == 1
    assert summary["resolved_targets"] == ["struct-layout"]

    # Resolution persists across daemon restarts.
    restarted = HomeostaticDaemon(
        soma, policy=HeartbeatPolicy(max_cycles=3, tension_threshold=0.25, sandbox_only=False)
    )
    assert restarted.scan_epistemic_tension()["homeostatic"] is True


def test_heartbeat_policy_fails_closed_on_malformed_toml_and_empty_domains(tmp_path: Path):
    bad = tmp_path / "bad_HEARTBEAT.md"
    bad.write_text("```toml\nmax_cycles = [unterminated\n```\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed HEARTBEAT"):
        HeartbeatPolicy.from_file(bad)

    bad_num = tmp_path / "bad_num_HEARTBEAT.md"
    bad_num.write_text("max_cycles: not-a-number\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_cycles"):
        HeartbeatPolicy.from_file(bad_num)

    empty = tmp_path / "empty_HEARTBEAT.md"
    empty.write_text("allowed_domains: []\n", encoding="utf-8")
    policy = HeartbeatPolicy.from_file(empty)
    assert policy.allowed_domains == []


def test_daemon_empty_allowlist_blocks_all_and_sandbox_only_refuses_unsandboxed(bundle):
    soma = Soma(bundle)
    soma.plasticity.graph.upsert_node("n1", "struct", energy=0.9, attrs={"domain": "struct-layout"})
    soma.plasticity.save()
    locked = HomeostaticDaemon(
        soma,
        policy=HeartbeatPolicy(tension_threshold=0.25, allowed_domains=[]),
    )
    scan = locked.scan_epistemic_tension()
    assert scan["target"] is None

    policy = HeartbeatPolicy(tension_threshold=0.25, allowed_domains=["struct-layout"], sandbox_only=True)
    daemon = HomeostaticDaemon(soma, policy=policy)
    with pytest.raises(PermissionError, match="sandbox_only"):
        daemon.run_cycle(probe_fn=lambda _target: {"verified": True, "verifier_pass_rate": 1.0})

    wrapped = HomeostaticDaemon(
        soma,
        policy=policy,
        sandbox_runner=lambda fn, target: fn(target),
    )
    cycle = wrapped.run_cycle(probe_fn=lambda _target: {"verified": True, "verifier_pass_rate": 1.0})
    assert cycle["status"] == "resolved"

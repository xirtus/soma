# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 13: AdaptiveComputeGovernor, AutoTensionMiner, and EpistemicLedger."""
from __future__ import annotations

from pathlib import Path

import pytest

from soma.critic import WorldModelCritic
from soma.epistemic_stream import (
    AdaptiveComputeGovernor,
    AutoTensionMiner,
    EpistemicLedger,
    MAX_GRAPH_EDGES,
    MAX_TENSION_ENTITIES,
)
from soma.plasticity import RelationalGraph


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
        for handbook_hits in (0, 2):
            examples.append(
                {
                    "prompt": clean_prompt,
                    "candidate": clean_cand,
                    "passed": True,
                    "failure_mode": "clean",
                    "handbook_hits": handbook_hits,
                }
            )
            examples.append(
                {
                    "prompt": clean_prompt,
                    "candidate": broken_cand,
                    "passed": False,
                    "failure_mode": "compile_error",
                    "handbook_hits": handbook_hits,
                }
            )

    stats = critic.calibrate(examples, epochs=60, lr=0.08, seed=42)
    assert stats["accuracy"] >= 0.95
    return critic


# ---------------------------------------------------------------------------
# AdaptiveComputeGovernor tests
# ---------------------------------------------------------------------------


def test_adaptive_governor_early_exits_on_confident_low_surprise_prompt() -> None:
    critic = _build_calibrated_critic()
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

    # Graph has an unrelated high-tension node and a low-tension node
    graph = RelationalGraph()
    graph.upsert_node("register:BAR0", "register", label="BAR0", energy=0.9)
    graph.upsert_node("fn:parse_u32", "entity", label="parse_u32", energy=0.1)

    calls: list[int] = []

    def generate_fn(p: str, idx: int) -> str:
        calls.append(idx)
        return clean_cand

    pred = critic.predict(prompt, clean_cand, handbook_hits=2)
    assert pred.pass_prob >= 0.75

    gov = AdaptiveComputeGovernor()
    result = gov.generate_adaptive(
        prompt,
        generate_fn=generate_fn,
        critic=critic,
        graph=graph,
        max_n=4,
        pass_threshold=0.75,
        surprise_threshold=max(0.35, pred.epistemic_surprise + 0.05),
        tension_threshold=0.4,
        handbook_hits=2,
    )

    assert result["early_exited"] is True
    assert result["candidates_generated"] == 1
    assert len(calls) == 1
    assert result["escalation_reasons"] == []
    assert result["best_candidate"] == clean_cand
    assert result["best_prediction"].pass_prob >= 0.75


def test_adaptive_governor_escalates_on_uncertain_candidate_and_picks_clean() -> None:
    critic = _build_calibrated_critic()
    prompt = "Write a safe Rust function parse_u32(s: &str) -> Result<u32, String>"
    broken_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    loop { todo!() }\n"
        "    unsafe { panic!(\"broken\")\n"
    )
    clean_cand = (
        "pub fn parse_u32(s: &str) -> Result<u32, String> {\n"
        "    s.trim().parse::<u32>().map_err(|e| e.to_string())\n"
        "}\n"
        "#[test]\n"
        "fn test_parse_u32() {\n"
        "    assert_eq!(parse_u32(\"42\").unwrap_or(0), 42);\n"
        "}\n"
    )

    pool = [broken_cand, broken_cand, clean_cand, broken_cand]
    calls = 0

    def generate_fn(p: str) -> str:
        nonlocal calls
        out = pool[calls]
        calls += 1
        return out

    gov = AdaptiveComputeGovernor()
    result = gov.generate_adaptive(
        prompt,
        generate_fn=generate_fn,
        critic=critic,
        max_n=4,
        pass_threshold=0.75,
        surprise_threshold=0.95,
        handbook_hits=2,
    )

    assert result["early_exited"] is False
    assert result["candidates_generated"] == 4
    assert calls == 4
    assert any(r.startswith("low_pass_prob:") for r in result["escalation_reasons"])
    assert result["best_candidate"] == clean_cand
    assert result["best_prediction"].pass_prob >= 0.75


def test_adaptive_governor_escalates_when_prompt_touches_high_tension_node() -> None:
    critic = _build_calibrated_critic()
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

    graph = RelationalGraph()
    graph.upsert_node("fn:parse_u32", "entity", label="parse_u32", energy=0.85)

    pred = critic.predict(prompt, clean_cand, handbook_hits=2)
    gov = AdaptiveComputeGovernor()
    result = gov.generate_adaptive(
        prompt,
        generate_fn=lambda _: clean_cand,
        critic=critic,
        graph=graph,
        max_n=3,
        pass_threshold=0.5,
        surprise_threshold=max(0.95, pred.epistemic_surprise + 0.1),
        tension_threshold=0.4,
        handbook_hits=2,
    )

    assert result["early_exited"] is False
    assert result["candidates_generated"] == 3
    assert any(
        r.startswith("high_tension_nodes:") and "fn:parse_u32" in r
        for r in result["escalation_reasons"]
    )


# ---------------------------------------------------------------------------
# AutoTensionMiner tests
# ---------------------------------------------------------------------------


def test_auto_tension_miner_extracts_rust_errors_and_resolves_on_pass() -> None:
    graph = RelationalGraph()
    # Pre-existing neighbor connected to struct:PageTable to verify propagation
    graph.upsert_node("struct:PageTable", "struct", label="PageTable", energy=0.0)
    graph.upsert_node("entity:tlb_flush", "entity", label="tlb_flush", energy=0.0)
    graph.add_edge("struct:PageTable", "entity:tlb_flush", "depends_on", weight=1.0)

    prompt = "Fix BAR0 MMIO mapping and PKRU permissions in struct PageTable fn map_frame"
    error_log = (
        "error[E0308]: mismatched types\n"
        " --> src/mm/paging.rs:114:18\n"
        "  |\n"
        "error[E0599]: no method named `set_flags` found for struct `PageTable`\n"
        "kernel PANIC: #GP while updating PKRU\n"
    )

    affected_fail = AutoTensionMiner.mine_verdict_into_graph(
        graph,
        prompt=prompt,
        error_log=error_log,
        passed=False,
        default_energy=0.85,
    )

    assert "error:E0308" in affected_fail
    assert "error:E0599" in affected_fail
    assert "error:#GP" in affected_fail
    assert "error:PANIC" in affected_fail
    assert "struct:PageTable" in affected_fail
    assert "fn:map_frame" in affected_fail
    assert "fn:set_flags" in affected_fail
    assert "register:BAR0" in affected_fail
    assert "register:PKRU" in affected_fail
    assert "file:src/mm/paging.rs" in affected_fail

    # High tension set & propagated to connected neighbor
    assert graph.nodes["error:E0308"]["energy"] == pytest.approx(0.85)
    assert graph.nodes["struct:PageTable"]["energy"] == pytest.approx(0.85)
    assert graph.nodes["entity:tlb_flush"]["energy"] > 0.0

    # Edges include violates and relates_to
    rels = {(e["src"], e["dst"], e["rel"]) for e in graph.edges}
    assert ("struct:PageTable", "error:E0308", "violates") in rels
    assert ("file:src/mm/paging.rs", "struct:PageTable", "relates_to") in rels

    # Passing verdict resolves matching nodes
    affected_pass = AutoTensionMiner.mine_verdict_into_graph(
        graph,
        prompt="Verified fix for E0308, E0599, #GP, PANIC in struct PageTable fn map_frame BAR0 PKRU src/mm/paging.rs",
        error_log="",
        passed=True,
    )

    for nid in ("error:E0308", "error:E0599", "error:#GP", "error:PANIC", "struct:PageTable", "fn:map_frame", "register:BAR0", "register:PKRU"):
        assert nid in affected_pass
        assert graph.nodes[nid]["energy"] == 0.0


def test_auto_tension_miner_caps_entities_and_edges() -> None:
    prompt = "\n".join(f"struct Struct{i:04d} {{ x: u64 }}" for i in range(400))
    error_log = "error[E0308]: mismatched types\n" + "; ".join(f"src/file{i:04d}.rs" for i in range(400))
    extracted = AutoTensionMiner._extract_entities(prompt, error_log)
    assert len(extracted) <= MAX_TENSION_ENTITIES

    graph = RelationalGraph()
    affected = AutoTensionMiner.mine_verdict_into_graph(
        graph,
        prompt=prompt,
        error_log=error_log,
        passed=False,
    )
    assert len(affected) <= MAX_TENSION_ENTITIES
    assert len(graph.nodes) <= MAX_TENSION_ENTITIES
    assert len(graph.edges) <= 64 * 64

    # A large pre-existing graph remains bounded by the total edge cap.
    for i in range(MAX_GRAPH_EDGES + 50):
        graph.upsert_node(f"struct:Fill{i}", "struct", label=f"Fill{i}", energy=0.1)
    for i in range(MAX_GRAPH_EDGES + 50):
        graph.add_edge(f"struct:Fill{i}", f"struct:Fill{(i + 1) % (MAX_GRAPH_EDGES + 50)}", "relates_to")
    before_edges = len(graph.edges)
    AutoTensionMiner.mine_verdict_into_graph(
        graph,
        prompt="error[E0308]: struct NewType src/new.rs",
        error_log="",
        passed=False,
    )
    assert len(graph.edges) == before_edges


def test_adaptive_governor_rejects_non_finite_thresholds() -> None:
    with pytest.raises(ValueError):
        AdaptiveComputeGovernor(pass_threshold=float("nan"))
    with pytest.raises(ValueError):
        AdaptiveComputeGovernor(surprise_threshold=float("inf"))
    critic = _build_calibrated_critic()
    gov = AdaptiveComputeGovernor()
    with pytest.raises(ValueError):
        gov.generate_adaptive(
            "prompt",
            generate_fn=lambda p, idx=0: "x",
            critic=critic,
            max_n=2,
            pass_threshold=float("nan"),
        )
    with pytest.raises(ValueError):
        gov.generate_adaptive(
            "prompt",
            generate_fn=lambda p, idx=0: "x",
            critic=critic,
            max_n=1000,
        )


# ---------------------------------------------------------------------------
# EpistemicLedger tests
# ---------------------------------------------------------------------------


def test_epistemic_ledger_separation_persistence_and_organ_threshold(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "agent.soma"
    (bundle_dir / "plasticity").mkdir(parents=True)

    ledger = EpistemicLedger(bundle_dir)
    assert ledger.path == bundle_dir / "plasticity" / "epistemic_ledger.json"

    # Record open ignorance topics
    ledger.record_open("rust:E0308_type_mismatch", tension=0.9, source="user")
    ledger.record_open("rust:E0599_missing_method", tension=0.7, source="user")
    ledger.record_open("rust:borrow_checker_lifetime", tension=0.8, source="user")
    ledger.record_open("kernel:pkru_fault", tension=0.95, source="user")

    # Open ignorance alone must NEVER trigger organ compilation
    assert ledger.should_compile_organ("rust", threshold=3) is False

    # Open targets ordered by descending tension
    targets = ledger.open_targets()
    assert [t["topic"] for t in targets] == [
        "kernel:pkru_fault",
        "rust:E0308_type_mismatch",
        "rust:borrow_checker_lifetime",
        "rust:E0599_missing_method",
    ]

    # Resolve two rust breakthroughs -> still below threshold=3
    ledger.mark_resolved(
        "rust:E0308_type_mismatch",
        verifier="cargo test",
        evidence="aligned u32/usize conversion",
    )
    ledger.mark_resolved(
        "rust:E0599_missing_method",
        verifier="cargo test",
        evidence="imported trait into scope",
    )
    assert ledger.should_compile_organ("rust", threshold=3) is False

    # Strict separation: resolved topics are removed from open_ignorance & open_targets
    open_topic_names = {t["topic"] for t in ledger.open_targets()}
    assert "rust:E0308_type_mismatch" not in open_topic_names
    assert "rust:E0599_missing_method" not in open_topic_names
    assert "rust:E0308_type_mismatch" in ledger.resolved_curiosity
    assert set(ledger.open_ignorance).isdisjoint(set(ledger.resolved_curiosity))

    # Idle/daemon sources must NOT re-open already resolved breakthroughs
    reopen_attempt = ledger.record_open(
        "rust:E0308_type_mismatch",
        tension=0.85,
        source="daemon",
    )
    assert reopen_attempt is None
    assert "rust:E0308_type_mismatch" not in ledger.open_ignorance
    assert "rust:E0308_type_mismatch" in ledger.resolved_curiosity

    # Save & reload preserves strict separation
    saved_path = ledger.save()
    assert saved_path == bundle_dir / "plasticity" / "epistemic_ledger.json"
    assert saved_path.is_file()

    reloaded = EpistemicLedger.load(bundle_dir)
    assert set(reloaded.open_ignorance) == {"rust:borrow_checker_lifetime", "kernel:pkru_fault"}
    assert set(reloaded.resolved_curiosity) == {
        "rust:E0308_type_mismatch",
        "rust:E0599_missing_method",
    }
    assert reloaded.should_compile_organ("rust", threshold=3) is False

    # Third verified rust breakthrough crosses threshold -> should_compile_organ returns True
    reloaded.mark_resolved(
        "rust:borrow_checker_lifetime",
        verifier="cargo test",
        evidence="bounded slice lifetime 'a",
    )
    assert reloaded.should_compile_organ("rust", threshold=3) is True
    assert reloaded.should_compile_organ("kernel", threshold=3) is False
    assert [t["topic"] for t in reloaded.open_targets()] == ["kernel:pkru_fault"]

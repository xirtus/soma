# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for soma.rsi_plugins (Decoupled RSI Plugin Registry & GDPevo-style Arena)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soma_contract as sc

from soma.rsi_plugins import (
    GDPEVO_SCENARIOS,
    EvolutionScorecard,
    GdpevoMiniBenchmark,
    RsiAlgorithmPlugin,
    RsiBenchmarkPlugin,
    RsiPluginRegistry,
    assert_train_val_disjoint,
    default_agent_state,
    export_arena_eval_report,
    export_leaderboard_json,
    run_evolution_arena,
    scorecard_to_eval_report,
)


# ---------------------------------------------------------------------------
# Custom decoupled plugins for mixing & leakage tests
# ---------------------------------------------------------------------------


class _CustomSleepConsolidationPlugin:
    """Custom sleep_consolidation plugin proving cross-family registration."""

    name = "custom_sleep_consolidator"
    family = "sleep_consolidation"

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        out = copy.deepcopy(agent_state)
        weights = np.asarray(out["weights"], dtype=np.float32).copy()
        # Bounded spectral stabilization
        weights[0, 1] = abs(weights[0, 1]) * 0.5
        weights[1, 1] = 0.5 * weights[1, 1]
        out["weights"] = weights
        skills = dict(out.get("scenario_skills", {}))
        for task in train_tasks:
            scen = str(task.get("scenario", "general"))
            skills[scen] = min(1.0, float(skills.get(scen, 0.0)) + 0.15 * min(budget, 4))
        out["scenario_skills"] = skills
        out["residual_scale"] = min(0.25, float(out.get("residual_scale", 0.0)) + 0.1)
        return out


class _MemorizingOverfitPlugin:
    """Deliberately memorizes train task IDs without generalizing to held-out val."""

    name = "memorize_only"
    family = "harness_rsi"

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        out = copy.deepcopy(agent_state)
        mem = dict(out.get("task_memory", {}))
        for task in train_tasks:
            mem[str(task["task_id"])] = 1.0
        out["task_memory"] = mem
        return out


class _CustomToyBenchmark:
    """Independent custom benchmark verifying algorithm/benchmark decoupling."""

    name = "custom_toy_bench"
    scenarios = ["packet_routing", "cache_eviction"]

    def train_split(self) -> list[dict[str, Any]]:
        tasks: list[dict[str, Any]] = []
        for scen in self.scenarios:
            for idx in range(3):
                tasks.append(
                    {
                        "task_id": f"toy-train-{scen}-{idx}",
                        "scenario": scen,
                    }
                )
        return tasks

    def val_split(self) -> list[dict[str, Any]]:
        tasks: list[dict[str, Any]] = []
        for scen in self.scenarios:
            for idx in range(2):
                tasks.append(
                    {
                        "task_id": f"toy-val-{scen}-{idx}",
                        "scenario": scen,
                    }
                )
        return tasks

    def evaluate(
        self,
        agent_state: dict[str, Any],
        tasks: list[dict[str, Any]],
    ) -> dict[str, float]:
        if not tasks:
            return {"score": 0.0}
        weights = np.asarray(agent_state["weights"], dtype=np.float32)
        diag_strength = float(np.mean(np.diag(weights)))
        skills = agent_state.get("scenario_skills", {})
        scores: list[float] = []
        for task in tasks:
            scen = str(task["scenario"])
            s_val = float(skills.get(scen, 0.0))
            val = float(np.clip(0.25 + 0.35 * diag_strength + 0.40 * s_val, 0.0, 1.0))
            scores.append(val)
        return {
            "score": float(np.mean(scores)),
            "pass_rate": float(sum(1 for s in scores if s >= 0.5) / len(scores)),
        }


class _LeakyBenchmark(_CustomToyBenchmark):
    """Benchmark that leaks a validation task ID into train_split()."""

    name = "leaky_bench"

    def train_split(self) -> list[dict[str, Any]]:
        tasks = super().train_split()
        # Leak the first validation task ID into train
        tasks.append({"task_id": self.val_split()[0]["task_id"], "scenario": self.scenarios[0]})
        return tasks


# ---------------------------------------------------------------------------
# 1. Registry & Plugin Contract Tests
# ---------------------------------------------------------------------------


def test_registry_defaults_and_custom_registration() -> None:
    reg = RsiPluginRegistry.default()
    algos = reg.list_algorithms()
    benchmarks = reg.list_benchmarks()

    assert set(["weight_surgeon", "selfwrite_dgm", "tt_rsi", "openrsi_dual"]).issubset(algos)
    assert "gdpevo_mini" in benchmarks

    for name in ("weight_surgeon", "selfwrite_dgm", "tt_rsi", "openrsi_dual"):
        assert isinstance(reg.get_algorithm(name), RsiAlgorithmPlugin)
    assert isinstance(reg.get_benchmark("gdpevo_mini"), RsiBenchmarkPlugin)

    # Register custom sleep_consolidation algorithm and custom benchmark
    custom_algo = _CustomSleepConsolidationPlugin()
    custom_bench = _CustomToyBenchmark()
    reg.register_algorithm(custom_algo)
    reg.register_benchmark(custom_bench)

    assert "custom_sleep_consolidator" in reg.list_algorithms()
    assert "custom_toy_bench" in reg.list_benchmarks()

    # Duplicate registration fails unless overwrite=True
    with pytest.raises(ValueError, match="already registered"):
        reg.register_algorithm(custom_algo)
    with pytest.raises(ValueError, match="already registered"):
        reg.register_benchmark(custom_bench)

    # Invalid family rejected
    bad_algo = _CustomSleepConsolidationPlugin()
    bad_algo.name = "bad_family_algo"
    bad_algo.family = "unknown_family"
    with pytest.raises(ValueError, match="invalid family"):
        reg.register_algorithm(bad_algo)

    empty_reg = RsiPluginRegistry(with_defaults=False)
    assert empty_reg.list_algorithms() == []
    assert empty_reg.list_benchmarks() == []
    with pytest.raises(KeyError):
        empty_reg.get_algorithm("weight_surgeon")
    with pytest.raises(KeyError):
        empty_reg.get_benchmark("gdpevo_mini")


def test_gdpevo_mini_scenarios_and_disjoint_splits() -> None:
    bench = GdpevoMiniBenchmark()
    assert tuple(bench.scenarios) == GDPEVO_SCENARIOS
    assert len(bench.scenarios) == 6
    assert set(bench.scenarios) == {
        "systems_debugging",
        "compiler_repair",
        "blender_3d_ops",
        "sql_analytics",
        "api_migration",
        "security_audit",
    }

    train_tasks = bench.train_split()
    val_tasks = bench.val_split()
    assert len(train_tasks) == 12
    assert len(val_tasks) == 12

    train_ids, val_ids = assert_train_val_disjoint(train_tasks, val_tasks)
    assert train_ids.isdisjoint(val_ids)
    # Held-out validation tasks must not expose ground-truth target vectors
    assert all("target_vector" not in t for t in val_tasks)


# ---------------------------------------------------------------------------
# 2. Decoupling & Train/Val Leakage Guard Tests
# ---------------------------------------------------------------------------


def test_leakage_guard_raises_on_overlapping_task_ids() -> None:
    reg = RsiPluginRegistry.default()
    reg.register_benchmark(_LeakyBenchmark())

    with pytest.raises(ValueError, match="leakage"):
        run_evolution_arena(
            reg,
            ["weight_surgeon"],
            "leaky_bench",
            budget=2,
        )

    with pytest.raises(ValueError, match="Duplicate task_id"):
        assert_train_val_disjoint(
            [{"task_id": "dup-1"}, {"task_id": "dup-1"}],
            [{"task_id": "val-1"}],
        )

    with pytest.raises(ValueError, match="budget must be >= 1"):
        run_evolution_arena(reg, ["weight_surgeon"], "gdpevo_mini", budget=0)


def test_decoupled_mixing_any_algorithm_with_any_benchmark() -> None:
    reg = RsiPluginRegistry.default()
    reg.register_algorithm(_CustomSleepConsolidationPlugin())
    reg.register_benchmark(_CustomToyBenchmark())

    # 1. All built-in algorithms run cleanly on custom_toy_bench
    toy_cards = run_evolution_arena(
        reg,
        ["weight_surgeon", "selfwrite_dgm", "tt_rsi", "openrsi_dual"],
        "custom_toy_bench",
        budget=3,
    )
    assert len(toy_cards) == 4
    assert [c.rank for c in toy_cards] == [1, 2, 3, 4]
    assert all(c.benchmark_name == "custom_toy_bench" for c in toy_cards)

    # 2. Custom sleep_consolidation algorithm runs cleanly on gdpevo_mini
    sleep_cards = run_evolution_arena(
        reg,
        ["custom_sleep_consolidator"],
        "gdpevo_mini",
        budget=3,
    )
    assert len(sleep_cards) == 1
    assert sleep_cards[0].algorithm_family == "sleep_consolidation"
    assert sleep_cards[0].val_gain > 0.0


# ---------------------------------------------------------------------------
# 3. Arena Comparison, Ranking, Overfit Gap & Contract Export Tests
# ---------------------------------------------------------------------------


def test_arena_compares_builtin_algorithms_and_tracks_overfit_gap() -> None:
    reg = RsiPluginRegistry.default()
    reg.register_algorithm(_MemorizingOverfitPlugin())

    algo_names = [
        "weight_surgeon",
        "selfwrite_dgm",
        "tt_rsi",
        "openrsi_dual",
        "memorize_only",
    ]
    budget = 4
    base_state = default_agent_state()
    baseline_snapshot = copy.deepcopy(base_state)

    scorecards = run_evolution_arena(
        reg,
        algo_names,
        "gdpevo_mini",
        budget=budget,
        base_state=base_state,
    )

    # Base state passed by caller must remain unmutated
    assert np.array_equal(base_state["weights"], baseline_snapshot["weights"])

    assert len(scorecards) == 5
    assert [sc.rank for sc in scorecards] == [1, 2, 3, 4, 5]

    # Strictly sorted descending by held-out val_gain
    val_gains = [sc.val_gain for sc in scorecards]
    assert val_gains == sorted(val_gains, reverse=True)

    by_name = {sc.algorithm_name: sc for sc in scorecards}
    for builtin in ("weight_surgeon", "selfwrite_dgm", "tt_rsi", "openrsi_dual"):
        sc_item = by_name[builtin]
        assert isinstance(sc_item, EvolutionScorecard)
        assert sc_item.val_gain > 0.0
        assert sc_item.val_after > sc_item.val_before
        assert sc_item.efficiency_per_unit_budget == pytest.approx(sc_item.val_gain / budget)
        assert sc_item.elapsed_ms >= 0.0
        expected_gap = max(0.0, sc_item.train_gain - sc_item.val_gain)
        assert sc_item.overfit_gap == pytest.approx(expected_gap)

    # Memorizing algorithm gains only on train, 0 on held-out val -> positive overfit_gap
    mem_card = by_name["memorize_only"]
    assert mem_card.train_gain > 0.2
    assert mem_card.val_gain == pytest.approx(0.0)
    assert mem_card.overfit_gap == pytest.approx(mem_card.train_gain)
    assert mem_card.rank == 5


def test_leaderboard_json_and_eval_report_contract_export(tmp_path: Path) -> None:
    reg = RsiPluginRegistry.default()
    bench = reg.get_benchmark("gdpevo_mini")

    scorecards = run_evolution_arena(
        reg,
        ["weight_surgeon", "selfwrite_dgm", "tt_rsi", "openrsi_dual"],
        "gdpevo_mini",
        budget=3,
    )

    out_json = tmp_path / "leaderboard.json"
    raw_json = export_leaderboard_json(scorecards, out_path=out_json)
    assert out_json.is_file()
    loaded = json.loads(raw_json)
    assert json.loads(out_json.read_text("utf-8")) == loaded
    assert loaded["format"] == "soma.rsi_leaderboard/0.1"
    assert loaded["count"] == 4
    assert [row["algorithm_name"] for row in loaded["leaderboard"]] == [
        sc_item.algorithm_name for sc_item in scorecards
    ]

    # Single-scorecard soma.eval_report/0.1 validation via soma_contract
    single_report = scorecard_to_eval_report(
        scorecards[0],
        scenarios=bench.scenarios,
        n_val_tasks=len(bench.val_split()),
        visibility="hidden",
    )
    assert single_report["schema"] == "soma.eval_report/0.1"
    assert sc.validate(single_report, "eval_report") == "eval_report"

    # Arena-wide soma.eval_report/0.1 validation via soma_contract
    arena_report = export_arena_eval_report(
        scorecards,
        benchmark=bench,
        visibility="hidden",
    )
    assert arena_report["schema"] == "soma.eval_report/0.1"
    assert sc.validate(arena_report, "eval_report") == "eval_report"
    assert arena_report["ext"]["winner"] == scorecards[0].algorithm_name

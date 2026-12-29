# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from soma.critic import WorldModelCritic
from soma.dream_rsi import DreamTrajectoryBank
from soma.rsi_anything import RsiAnythingLoop


def _compile_exec_verifier(fn_name: str, cases: list[tuple[tuple[Any, ...], Any]]):
    """Build a real deterministic Python compile()/exec() verifier for a function."""

    def verify(code: str) -> tuple[bool, str]:
        try:
            compiled = compile(code, "<candidate>", "exec")
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg}"

        ns: dict[str, Any] = {}
        try:
            exec(compiled, {}, ns)
        except Exception as exc:  # noqa: BLE001
            return False, f"ExecError: {type(exc).__name__}: {exc}"

        fn = ns.get(fn_name)
        if not callable(fn):
            return False, f"MissingFunction: {fn_name}"

        for args, expected in cases:
            try:
                actual = fn(*args)
            except Exception as exc:  # noqa: BLE001
                return False, f"RuntimeError: {type(exc).__name__}: {exc}"
            if actual != expected:
                return False, f"AssertionError: {fn_name}{args} == {actual!r} != {expected!r}"
        return True, "ok"

    return verify


class _SpyRsJepaCritic:
    """Duck-typed RsJepaWorldModel spy implementing predict_and_rank & train_on_executed."""

    def __init__(self) -> None:
        self.predict_calls: list[tuple[str, int, str]] = []
        self.trained_batches: list[list[dict[str, Any]]] = []

    def predict_and_rank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        goal: str = "",
    ) -> list[dict[str, Any]]:
        self.predict_calls.append((prompt, len(candidates), goal))
        ranked = []
        for idx, cand in enumerate(candidates):
            # Score valid-looking Python functions higher than broken stubs
            score = 0.9 if ("def " in cand and "return " in cand and "TODO" not in cand and "???" not in cand) else 0.1
            ranked.append({"index": idx, "score": score, "candidate": cand})
        ranked.sort(key=lambda item: (-item["score"], item["index"]))
        return ranked

    def train_on_executed(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        self.trained_batches.append(list(records))
        return {"updated": len(records)}


def _make_8_candidates(fn_name: str, valid_body_a: str, valid_body_b: str) -> list[str]:
    """Return K=8 candidates: 6 broken (syntax/runtime/wrong) and 2 valid."""
    return [
        f"def {fn_name}(x):\n    return ???  # syntax error",
        f"def {fn_name}(x):\n    # TODO: implement\n    pass",
        f"def {fn_name}(x):\n    raise ValueError('broken')",
        f"def {fn_name}(x):\n    return x * 999  # wrong logic",
        f"def {fn_name}(x):\n    {valid_body_a}",
        f"def other_name(x):\n    return x",
        f"def {fn_name}(x):\n    {valid_body_b}",
        f"def {fn_name}(x):\n    return 1 / 0",
    ]


def test_rsi_anything_campaign_budget_saved_and_solve_rate(tmp_path: Path) -> None:
    """Full 6-stage loop saves 75.0% execution budget (M=2 of K=8) with real compile/exec."""
    # Pre-warm WorldModelCritic on 2 simple examples so Stage-1 distinguishes valid vs broken
    critic = WorldModelCritic(seed=7)
    critic.calibrate(
        [
            {"prompt": "Write add_one(x)", "candidate": "def add_one(x):\n    return x + 1", "passed": True},
            {"prompt": "Write add_one(x)", "candidate": "def add_one(x):\n    return ???  # syntax error", "passed": False, "failure_mode": "syntax_error"},
            {"prompt": "Write add_one(x)", "candidate": "def add_one(x):\n    # TODO: implement\n    pass", "passed": False, "failure_mode": "incomplete"},
            {"prompt": "Write add_one(x)", "candidate": "def add_one(x):\n    raise ValueError('broken')", "passed": False, "failure_mode": "runtime_error"},
        ],
        epochs=25,
        lr=0.1,
        seed=7,
    )

    bank = DreamTrajectoryBank(tmp_path / "trajectories.jsonl")
    loop = RsiAnythingLoop(critic=critic, trajectory_bank=bank, seed=7)

    tasks = [
        {
            "task_id": "t_double",
            "prompt": "Write double(x) returning 2 * x",
            "goal": "arithmetic",
            "propose_fn": lambda _p, _k: _make_8_candidates("double", "return x * 2", "return x + x"),
            "verify_fn": _compile_exec_verifier("double", [((3,), 6), ((0,), 0), ((-4,), -8)]),
        },
        {
            "task_id": "t_square",
            "prompt": "Write square(x) returning x * x",
            "goal": "arithmetic",
            "propose_fn": lambda _p, _k: _make_8_candidates("square", "return x * x", "return x ** 2"),
            "verify_fn": _compile_exec_verifier("square", [((3,), 9), ((0,), 0), ((-5,), 25)]),
        },
        {
            "task_id": "t_inc",
            "prompt": "Write inc(x) returning x + 1",
            "goal": "arithmetic",
            "propose_fn": lambda _p, _k: _make_8_candidates("inc", "return x + 1", "return 1 + x"),
            "verify_fn": _compile_exec_verifier("inc", [((3,), 4), ((0,), 1), ((-1,), 0)]),
        },
        {
            "task_id": "t_neg",
            "prompt": "Write neg(x) returning -x",
            "goal": "arithmetic",
            "propose_fn": lambda _p, _k: _make_8_candidates("neg", "return -x", "return 0 - x"),
            "verify_fn": _compile_exec_verifier("neg", [((3,), -3), ((0,), 0), ((-5,), 5)]),
        },
    ]

    summary = loop.run_campaign(
        tasks,
        propose_fn=tasks[0]["propose_fn"],
        verify_fn=tasks[0]["verify_fn"],
        k_propose=8,
        m_select=2,
    )

    assert summary["total_tasks"] == 4
    assert summary["total_proposed"] == 32
    assert summary["total_executed"] == 8
    assert summary["total_pruned"] == 24
    assert summary["execution_budget_saved_pct"] == pytest.approx(75.0)
    assert summary["pass_rate"] >= 0.75
    assert summary["solved_count"] >= 3

    for ep in summary["episodes"]:
        assert ep["proposals_count"] == 8
        assert ep["executed_count"] == 2
        assert ep["pruned_count"] == 6
        assert ep["execution_budget_saved_pct"] == pytest.approx(75.0)
        assert ep["jepa_latency_ms"] < 20.0

    # Stage 6 Retain: verified passing solutions persisted to DreamTrajectoryBank
    assert len(loop.retained_solutions) >= 3
    assert len(bank) == len(loop.retained_solutions)
    assert all(rec.passed for rec in bank.read_all())


def test_rsi_anything_trains_strictly_on_executed_never_pruned() -> None:
    """JEPA trains strictly on the M executed outcomes; pruned K - M candidates are never executed or trained."""
    spy = _SpyRsJepaCritic()
    loop = RsiAnythingLoop(critic=spy)

    executed_seen: list[str] = []
    candidates = [
        "def f(x):\n    return x + 1",   # valid -> will be selected
        "def f(x):\n    return x * 99",  # valid syntax, wrong logic -> selected (2nd)
        "def f(x):\n    # TODO pruned_a",
        "def f(x):\n    # TODO pruned_b",
        "def f(x):\n    # TODO pruned_c",
        "def f(x):\n    # TODO pruned_d",
        "def f(x):\n    # TODO pruned_e",
        "def f(x):\n    # TODO pruned_f",
    ]
    base_verify = _compile_exec_verifier("f", [((2,), 3), ((0,), 1)])

    def tracking_verify(cand: str) -> tuple[bool, str]:
        executed_seen.append(cand)
        return base_verify(cand)

    ep = loop.run_episode(
        "Write f(x) -> x + 1",
        propose_fn=lambda _p, _k: candidates,
        verify_fn=tracking_verify,
        k_propose=8,
        m_select=2,
        goal="unit_test",
        task_id="strict_exec",
    )

    # Exactly M=2 candidates executed by verifier
    assert len(executed_seen) == 2
    assert ep["executed_count"] == 2
    assert ep["pruned_count"] == 6
    assert ep["execution_budget_saved_pct"] == pytest.approx(75.0)
    assert ep["solved"] is True
    assert ep["best_candidate"] == "def f(x):\n    return x + 1"

    # Exactly M=2 records passed to train_on_executed, none of the 6 pruned ones
    assert len(spy.trained_batches) == 1
    trained_batch = spy.trained_batches[0]
    assert len(trained_batch) == 2
    assert all(rec["executed"] is True for rec in trained_batch)
    trained_cands = {rec["candidate"] for rec in trained_batch}
    assert trained_cands == set(executed_seen)
    assert all("pruned_" not in c for c in trained_cands)

    # Executed failure gets hindsight relabeling
    failed_recs = [r for r in trained_batch if not r["passed"]]
    assert len(failed_recs) == 1
    assert failed_recs[0]["hindsight_relabeled"] is True
    assert failed_recs[0]["hindsight_goal"].startswith("avoid:")


def test_rsi_anything_edge_cases() -> None:
    """Handles m_select=0 and empty proposals cleanly without crashing."""
    spy = _SpyRsJepaCritic()
    loop = RsiAnythingLoop(critic=spy)

    ep_zero_m = loop.run_episode(
        "Write g(x)",
        propose_fn=lambda _p, k: [f"def g(x): return {i}" for i in range(k)],
        verify_fn=lambda _c: (True, "ok"),
        k_propose=4,
        m_select=0,
    )
    assert ep_zero_m["executed_count"] == 0
    assert ep_zero_m["pruned_count"] == 4
    assert ep_zero_m["execution_budget_saved_pct"] == pytest.approx(100.0)
    assert ep_zero_m["solved"] is False
    assert spy.trained_batches == []

    ep_empty = loop.run_episode(
        "Write h(x)",
        propose_fn=lambda _p, _k: [],
        verify_fn=lambda _c: (True, "ok"),
        k_propose=8,
        m_select=2,
    )
    assert ep_empty["proposals_count"] == 0
    assert ep_empty["executed_count"] == 0
    assert ep_empty["solved"] is False


def test_rsi_anything_preserves_original_indices_from_sorted_rankers() -> None:
    candidates = ["best_at_end", "candidate_b", "candidate_c", "winner_here"]

    class _UnindexedRanker:
        def predict_and_rank(self, prompt: str, cands: list[str], *, goal: str = "") -> list[dict[str, Any]]:
            # Sorted output without an "index" field: identity must map back to index 3.
            return [
                {"candidate": cands[3], "score": 0.99},
                {"candidate": cands[0], "score": 0.20},
                {"candidate": cands[1], "score": 0.10},
                {"candidate": cands[2], "score": 0.05},
            ]

    executed: list[str] = []
    loop = RsiAnythingLoop(critic=_UnindexedRanker())

    def verify(cand: str) -> tuple[bool, str]:
        executed.append(cand)
        return cand == "winner_here", "ok"

    ep = loop.run_episode(
        "pick the winner",
        propose_fn=lambda _p, _k: candidates,
        verify_fn=verify,
        k_propose=4,
        m_select=1,
        task_id="identity",
    )
    assert executed == ["winner_here"]
    assert ep["solved"] is True
    assert ep["best_candidate"] == "winner_here"
    rec = ep["executed_outcomes"][0]
    assert rec["candidate"] == "winner_here"
    assert rec["candidate_index"] == 3
    assert rec["predicted_score"] == pytest.approx(0.99)


def test_rsi_anything_drops_unresolvable_ranker_entries_fail_closed() -> None:
    class _AmbiguousRanker:
        def predict_and_rank(self, prompt: str, cands: list[str], *, goal: str = "") -> list[dict[str, Any]]:
            return [{"candidate": c, "score": 0.9} for c in cands]

    executed: list[str] = []
    loop = RsiAnythingLoop(critic=_AmbiguousRanker())
    ep = loop.run_episode(
        "ambiguous candidates",
        propose_fn=lambda _p, _k: ["same", "same"],
        verify_fn=lambda c: (executed.append(c) or True, "ok"),
        k_propose=2,
        m_select=1,
    )
    assert executed == []
    assert ep["executed_count"] == 0
    assert ep["solved"] is False

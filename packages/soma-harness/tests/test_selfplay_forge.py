# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 24: Multi-Turn Compiler-Feedback Self-Play Forge."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from soma.critic import WorldModelCritic
from soma.plasticity import PlasticityStore
from soma.selfplay_forge import SelfPlayAttempt, SelfPlayForge


def _make_python_verifier(test_code: str, *, filename: str = "candidate.py"):
    """Real deterministic Python compiler (``compile``) + execution/assertion verifier."""

    def _verify(code: str) -> tuple[bool, str]:
        try:
            compiled_cand = compile(code, filename, "exec")
        except SyntaxError as exc:
            err = f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}\n{exc.text or ''}".strip()
            return False, err

        ns: dict = {}
        try:
            exec(compiled_cand, ns, ns)
            compiled_tests = compile(test_code, f"test_{filename}", "exec")
            exec(compiled_tests, ns, ns)
        except Exception as exc:
            tb = traceback.format_exc()
            return False, f"{type(exc).__name__}: {exc}\n{tb}"
        return True, ""

    return _verify


def test_syntax_bug_repaired_via_compiler_feedback_and_tension_resolution(tmp_path: Path) -> None:
    """Turn 1 emits a real SyntaxError; turn 2 reads compiler feedback + plasticity context and repairs it."""
    critic = WorldModelCritic(seed=7)
    plasticity = PlasticityStore(tmp_path / "plasticity")
    forge = SelfPlayForge()

    prompt = "Write a Python function `factorial(n)` in math_ops.py that returns n! for n >= 0."
    verify_fn = _make_python_verifier(
        "assert factorial(0) == 1\nassert factorial(5) == 120\n",
        filename="math_ops.py",
    )

    seen_prompts: list[str] = []

    def generate_fn(turn_prompt: str, turn: int) -> str:
        seen_prompts.append(turn_prompt)
        if turn == 1:
            # Real Python SyntaxError: missing colon after def signature
            return (
                "def factorial(n)\n"
                "    return 1 if n <= 1 else n * factorial(n - 1)\n"
            )
        # Turn 2 must receive real compiler error feedback and live plasticity context
        assert "SyntaxError" in turn_prompt
        assert "[Live Plasticity Context]" in turn_prompt
        assert "Active relational tensions:" in turn_prompt
        assert "Mid-session lessons:" in turn_prompt
        return (
            "def factorial(n):\n"
            "    return 1 if n <= 1 else n * factorial(n - 1)\n"
        )

    result = forge.run_repair_loop(
        prompt,
        generate_fn=generate_fn,
        verify_fn=verify_fn,
        critic=critic,
        plasticity=plasticity,
        max_turns=4,
        task_id="py-factorial",
        category="python_math",
    )

    assert result["solved"] is True
    assert result["source"] == "self"
    assert result["turns_to_solve"] == 2
    assert len(seen_prompts) == 2
    assert len(result["failed_attempts"]) == 1
    assert "SyntaxError" in result["failed_attempts"][0]["error_log"]
    assert len(result["attempts"]) == 2
    assert isinstance(result["attempts"][0], SelfPlayAttempt)
    assert result["attempts"][0].passed is False
    assert result["attempts"][1].passed is True

    # Tension nodes were mined on turn 1 and resolved to 0.0 on turn 2
    assert len(result["attempts"][0].tension_nodes) > 0
    assert len(result["resolved_tension_nodes"]) > 0
    for nid in result["resolved_tension_nodes"]:
        assert plasticity.graph.nodes[nid]["energy"] == 0.0
    assert plasticity.graph.high_tension_subgraph()["nodes"] == []

    # Fast-weight scratchpad recorded the compiler error lesson
    assert len(plasticity.scratchpad.notes) >= 1
    assert any("SyntaxError" in n["lesson"] for n in plasticity.scratchpad.notes)

    # Verified soma sleep chat trace is emitted and JSON-serializable
    trace = result["trace"]
    assert trace is not None
    assert trace["source"] == "self"
    assert trace["turns_to_solve"] == 2
    assert trace["prompt"] == prompt
    assert trace["winning_code"] == result["winning_code"]
    assert len(trace["messages"]) == 2
    assert trace["messages"][0] == {"role": "user", "content": prompt}
    assert trace["messages"][1] == {"role": "assistant", "content": result["winning_code"]}
    json.dumps(trace)  # Must be cleanly JSON-serializable for soma sleep

    # Winning code genuinely compiles and passes the real verifier
    ok, err = verify_fn(trace["winning_code"])
    assert ok is True, err


def test_multi_turn_type_and_logic_bug_repair(tmp_path: Path) -> None:
    """Turn 1 hits TypeError, turn 2 hits ZeroDivisionError, turn 3 repairs both."""
    critic = WorldModelCritic(seed=11)
    plasticity = PlasticityStore(tmp_path / "plasticity")
    forge = SelfPlayForge(system_prompt="You are a careful Python engineer.")

    prompt = "Write `safe_mean(values)` in stats.py returning 0.0 for empty lists and float mean otherwise."
    verify_fn = _make_python_verifier(
        "assert safe_mean([2, 4, 6]) == 4.0\nassert safe_mean([]) == 0.0\n",
        filename="stats.py",
    )

    def generate_fn(turn_prompt: str, turn: int) -> str:
        if turn == 1:
            # TypeError: cannot divide list by int
            return "def safe_mean(values):\n    return values / len(values)\n"
        if turn == 2:
            assert "TypeError" in turn_prompt
            # Fixes TypeError, but misses empty list -> ZeroDivisionError
            return "def safe_mean(values):\n    return sum(values) / len(values)\n"
        assert "ZeroDivisionError" in turn_prompt
        return (
            "def safe_mean(values):\n"
            "    if not values:\n"
            "        return 0.0\n"
            "    return sum(values) / len(values)\n"
        )

    result = forge.run_repair_loop(
        prompt,
        generate_fn=generate_fn,
        verify_fn=verify_fn,
        critic=critic,
        plasticity=plasticity,
        max_turns=4,
    )

    assert result["solved"] is True
    assert result["turns_to_solve"] == 3
    assert len(result["failed_attempts"]) == 2
    assert "TypeError" in result["failed_attempts"][0]["error_log"]
    assert "ZeroDivisionError" in result["failed_attempts"][1]["error_log"]

    # Both mined exception nodes resolved to 0.0
    assert plasticity.graph.nodes["error:TypeError"]["energy"] == 0.0
    assert plasticity.graph.nodes["error:ZeroDivisionError"]["energy"] == 0.0
    assert plasticity.graph.high_tension_subgraph()["nodes"] == []

    # System prompt included in soma sleep messages
    msgs = result["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[2]["role"] == "assistant"


def test_exhausted_turns_returns_rejected_trace_and_keeps_tension(tmp_path: Path) -> None:
    """When all turns fail, no self trace is emitted and graph tension remains elevated."""
    critic = WorldModelCritic(seed=3)
    plasticity = PlasticityStore(tmp_path / "plasticity")
    forge = SelfPlayForge()

    prompt = "Write `double(x)` returning 2 * x."
    verify_fn = _make_python_verifier("assert double(3) == 6\n")

    def always_buggy(_prompt: str, _turn: int) -> str:
        return "def double(x):\n    return x + 1\n"

    result = forge.run_repair_loop(
        prompt,
        generate_fn=always_buggy,
        verify_fn=verify_fn,
        critic=critic,
        plasticity=plasticity,
        max_turns=3,
    )

    assert result["solved"] is False
    assert result["source"] == "rejected"
    assert result["trace"] is None
    assert result["turns_to_solve"] is None
    assert len(result["failed_attempts"]) == 3
    assert len(plasticity.graph.high_tension_subgraph()["nodes"]) > 0


def test_forge_dataset_aggregates_first_turn_repair_and_rejected(tmp_path: Path) -> None:
    """Batch forge produces accurate counts, repair_solved > 0, and genuine source='self' rows."""
    critic = WorldModelCritic(seed=19)
    plasticity = PlasticityStore(tmp_path / "plasticity")
    forge = SelfPlayForge()

    tasks = [
        {
            "task_id": "t-first",
            "category": "python_basic",
            "prompt": "Write `add(a, b)` returning a + b.",
            "verify_fn": _make_python_verifier("assert add(2, 3) == 5\n", filename="add.py"),
        },
        {
            "task_id": "t-syntax-repair",
            "category": "python_syntax",
            "prompt": "Write `square(x)` returning x * x.",
            "verify_fn": _make_python_verifier("assert square(4) == 16\n", filename="square.py"),
        },
        {
            "task_id": "t-logic-repair",
            "category": "python_logic",
            "prompt": "Write `is_even(n)` returning True iff n is even.",
            "verify_fn": _make_python_verifier(
                "assert is_even(4) is True\nassert is_even(5) is False\n",
                filename="even.py",
            ),
        },
        {
            "task_id": "t-unsolved",
            "category": "python_hard",
            "prompt": "Write `cube(x)` returning x ** 3.",
            "verify_fn": _make_python_verifier("assert cube(3) == 27\n", filename="cube.py"),
        },
    ]

    def generate_fn(turn_prompt: str, turn: int) -> str:
        if "`add(a, b)`" in turn_prompt:
            return "def add(a, b):\n    return a + b\n"
        if "`square(x)`" in turn_prompt:
            if turn == 1:
                return "def square(x)\n    return x * x\n"  # SyntaxError
            assert "SyntaxError" in turn_prompt
            return "def square(x):\n    return x * x\n"
        if "`is_even(n)`" in turn_prompt:
            if turn == 1:
                return "def is_even(n):\n    return n % 2 == 1\n"  # Logic/AssertionError
            assert "AssertionError" in turn_prompt
            return "def is_even(n):\n    return n % 2 == 0\n"
        # Always broken for cube(x)
        return "def cube(x):\n    return x * x\n"

    summary = forge.forge_dataset(
        tasks,
        generate_fn=generate_fn,
        verify_fn=lambda _code: (False, "unused fallback"),
        critic=critic,
        plasticity=plasticity,
        max_turns=3,
    )

    assert summary["total_tasks"] == 4
    assert summary["solved_count"] == 3
    assert summary["first_turn_solved"] == 1
    assert summary["repair_solved"] == 2
    assert summary["repair_solved"] > 0
    assert len(summary["self_traces"]) == 3
    assert len(summary["rejected_traces"]) == 1

    for trace in summary["self_traces"]:
        assert trace["source"] == "self"
        assert len(trace["messages"]) == 2
        assert trace["messages"][0]["role"] == "user"
        assert trace["messages"][1]["role"] == "assistant"
        assert trace["winning_code"] == trace["messages"][1]["content"]

    assert summary["rejected_traces"][0]["source"] == "rejected"
    assert summary["rejected_traces"][0]["task_id"] == "t-unsolved"


def test_rust_compiler_error_mined_by_auto_tension_miner_and_resolved(tmp_path: Path) -> None:
    """AutoTensionMiner extracts Rust E0382 + file + fn nodes and resolves them to 0.0 on repair."""
    critic = WorldModelCritic(seed=23)
    plasticity = PlasticityStore(tmp_path / "plasticity")
    forge = SelfPlayForge()

    prompt = "Fix ownership error in `fn map_page` in src/mm/paging.rs."

    def rust_verify(code: str) -> tuple[bool, str]:
        if "&mut PageTable" in code:
            return True, ""
        return (
            False,
            "error[E0382]: borrow of moved value in src/mm/paging.rs:42 in fn map_page",
        )

    def rust_generate(turn_prompt: str, turn: int) -> str:
        if turn == 1:
            return "fn map_page(pt: PageTable) { drop(pt); }"
        assert "E0382" in turn_prompt
        assert "error:E0382" in turn_prompt
        return "fn map_page(pt: &mut PageTable) { pt.flush(); }"

    res = forge.run_repair_loop(
        prompt,
        generate_fn=rust_generate,
        verify_fn=rust_verify,
        critic=critic,
        plasticity=plasticity,
        max_turns=3,
    )

    assert res["solved"] is True
    assert res["turns_to_solve"] == 2
    assert "error:E0382" in plasticity.graph.nodes
    assert "file:src/mm/paging.rs" in plasticity.graph.nodes
    assert "fn:map_page" in plasticity.graph.nodes
    assert plasticity.graph.nodes["error:E0382"]["energy"] == 0.0
    assert plasticity.graph.nodes["file:src/mm/paging.rs"]["energy"] == 0.0
    assert plasticity.graph.nodes["fn:map_page"]["energy"] == 0.0
    assert plasticity.graph.high_tension_subgraph()["nodes"] == []

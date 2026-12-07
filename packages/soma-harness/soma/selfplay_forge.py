# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 24: Multi-Turn Compiler-Feedback Self-Play Forge.

Turns deterministic compiler/test failures into live relational tension,
fast-weight mid-session lessons, and multi-turn self-repair loops that emit
verified ``source="self"`` chat training traces ready for ``soma sleep``.
"""
from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .critic import WorldModelCritic
from .epistemic_stream import AutoTensionMiner
from .plasticity import PlasticityStore, RelationalGraph

_PY_EXCEPTION_RE = re.compile(
    r"\b("
    r"SyntaxError|IndentationError|TabError|NameError|TypeError|ValueError|"
    r"AssertionError|ZeroDivisionError|IndexError|KeyError|AttributeError|"
    r"ImportError|ModuleNotFoundError|RecursionError|RuntimeError|OverflowError|"
    r"UnboundLocalError|MemoryError"
    r")\b"
)
_PY_DEF_RE = re.compile(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_PY_CLASS_RE = re.compile(r"\bclass\s+([A-Z_][a-zA-Z0-9_]*)\b")

_COMPILE_CUES = (
    "syntaxerror",
    "indentationerror",
    "taberror",
    "nameerror",
    "error[e",
    "cannot find",
    "py_compile",
    "rustc",
    "compile",
)
_TIMEOUT_CUES = ("timeout", "timed out", "deadlock", "hang", "infinite")
_INVARIANT_CUES = (
    "panic",
    "sigsegv",
    "zerodivisionerror",
    "indexerror",
    "keyerror",
    "overflow",
    "invariant",
    "#gp",
    "#pf",
)


@dataclass
class SelfPlayAttempt:
    """Outcome of a single turn inside :class:`SelfPlayForge`."""

    turn: int
    code: str
    passed: bool
    error_log: str
    critic_score: float
    tension_nodes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": int(self.turn),
            "code": self.code,
            "passed": bool(self.passed),
            "error_log": self.error_log,
            "critic_score": float(self.critic_score),
            "tension_nodes": list(self.tension_nodes),
        }


def _call_generate_fn(generate_fn: Callable[..., Any], prompt: str, turn: int) -> str:
    """Invoke ``generate_fn`` whether it accepts 0, 1 (prompt), or 2 (prompt, turn) args."""
    try:
        sig = inspect.signature(generate_fn)
    except (TypeError, ValueError):
        return str(generate_fn(prompt))

    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())

    if has_varargs or len(pos_params) >= 2:
        return str(generate_fn(prompt, turn))
    if len(pos_params) == 1:
        return str(generate_fn(prompt))
    return str(generate_fn())


def _call_verify_fn(
    verify_fn: Callable[..., tuple[bool, str]],
    code: str,
    task: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Invoke ``verify_fn`` with ``(code)`` or ``(code, task)`` depending on its signature."""
    if task is not None:
        try:
            sig = inspect.signature(verify_fn)
            pos_params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
            )
            if has_varargs or len(pos_params) >= 2:
                passed, log = verify_fn(code, task)
                return bool(passed), str(log or "")
        except (TypeError, ValueError):
            pass
    passed, log = verify_fn(code)
    return bool(passed), str(log or "")


def _infer_failure_mode(error_log: str) -> str:
    low = (error_log or "").lower()
    if any(cue in low for cue in _TIMEOUT_CUES):
        return "timeout"
    if any(cue in low for cue in _COMPILE_CUES):
        return "compile_error"
    if any(cue in low for cue in _INVARIANT_CUES):
        return "invariant_violation"
    return "test_failed"


def _extract_focused_error(error_log: str, max_chars: int = 800) -> str:
    """Return a concise, high-signal diagnostic excerpt from a compiler/test log."""
    text = (error_log or "").strip()
    if not text:
        return "verifier failed with empty error log"
    if len(text) <= max_chars:
        return text
    head = max_chars // 3
    tail = max_chars - head - 5
    return text[:head].rstrip() + "\n...\n" + text[-tail:].lstrip()


def _mine_failure_tension(
    graph: RelationalGraph,
    *,
    prompt: str,
    code: str,
    error_log: str,
    default_energy: float = 0.85,
) -> list[str]:
    """Mine compiler/runtime failure diagnostics into ``graph`` via :class:`AutoTensionMiner`.

    Always invokes :meth:`AutoTensionMiner.mine_verdict_into_graph` first, and supplements
    with Python exception/symbol nodes (or a deterministic fallback node) when needed so
    that Python compiler/runtime failures also create trackable tension in the graph.
    """
    affected = AutoTensionMiner.mine_verdict_into_graph(
        graph,
        prompt=prompt,
        error_log=error_log,
        passed=False,
        default_energy=default_energy,
    )
    seen = set(affected)
    extra_errors: list[str] = []
    extra_symbols: list[str] = []
    energy = max(0.0, float(default_energy))

    def _upsert(node_id: str, kind: str, label: str) -> None:
        existing = graph.nodes.get(node_id)
        eff_energy = max(float(existing["energy"]), energy) if existing else energy
        graph.upsert_node(
            node_id,
            kind,
            label=label,
            energy=eff_energy,
            attrs={"source": "selfplay_forge"},
        )
        if node_id not in seen:
            seen.add(node_id)
            affected.append(node_id)

    for m in _PY_EXCEPTION_RE.finditer(error_log or ""):
        exc_name = m.group(1)
        nid = f"error:{exc_name}"
        _upsert(nid, "invariant", exc_name)
        if nid not in extra_errors:
            extra_errors.append(nid)

    code_and_prompt = f"{code or ''}\n{prompt or ''}"
    for m in _PY_DEF_RE.finditer(code_and_prompt):
        fn_name = m.group(1)
        nid = f"fn:{fn_name}"
        _upsert(nid, "entity", fn_name)
        if nid not in extra_symbols:
            extra_symbols.append(nid)

    for m in _PY_CLASS_RE.finditer(code_and_prompt):
        cls_name = m.group(1)
        nid = f"struct:{cls_name}"
        _upsert(nid, "struct", cls_name)
        if nid not in extra_symbols:
            extra_symbols.append(nid)

    if not affected:
        _upsert("error:verifier_failure", "invariant", "verifier_failure")
        extra_errors.append("error:verifier_failure")

    if extra_errors or extra_symbols:
        for err_id in extra_errors:
            for sym_id in extra_symbols:
                graph.add_edge(sym_id, err_id, "violates", weight=0.9)
        graph.propagate_tension()

    return affected


def _build_repair_prompt(
    base_prompt: str,
    *,
    turn: int,
    previous_code: str,
    error_log: str,
    plasticity_context: str,
) -> str:
    """Build the turn > 1 repair prompt combining diagnostics and live plasticity context."""
    sections = [base_prompt.strip()]
    if plasticity_context.strip():
        sections.append(plasticity_context.strip())
    sections.append(
        f"[Compiler/Verifier Feedback — Repair Turn {turn}]\n"
        f"Previous attempt failed with:\n{error_log}\n\n"
        f"Previous code:\n{previous_code}\n\n"
        "Fix the error above and return only the corrected code."
    )
    return "\n\n".join(s for s in sections if s)


def _trace_id(prompt: str, winning_code: str) -> str:
    h = hashlib.sha256(f"selfplay:{prompt}\n---\n{winning_code}".encode("utf-8")).hexdigest()
    return f"selfplay-{h[:16]}"


class SelfPlayForge:
    """Multi-turn compiler-feedback self-play forge producing verified ``self`` traces."""

    def __init__(self, *, system_prompt: str = "") -> None:
        self.system_prompt = system_prompt.strip()

    def run_repair_loop(
        self,
        prompt: str,
        *,
        generate_fn: Callable[..., Any],
        verify_fn: Callable[[str], tuple[bool, str]],
        critic: WorldModelCritic,
        plasticity: PlasticityStore,
        max_turns: int = 4,
        task_id: str = "",
        category: str = "selfplay",
    ) -> dict[str, Any]:
        """Execute a closed-loop multi-turn generate -> verify -> mine/repair cycle.

        On failure:
          - Mines error diagnostics into ``plasticity.graph`` via :class:`AutoTensionMiner`.
          - Updates ``plasticity.scratchpad`` (and surprise replay) with the error lesson.
          - Feeds focused diagnostics + ``plasticity.build_plasticity_context(prompt)``
            into the next turn.

        On pass:
          - Resolves tension nodes in ``plasticity.graph``.
          - Emits a verified ``source="self"`` training trace ready for ``soma sleep``.
        """
        turns_budget = max(1, int(max_turns))
        attempts: list[SelfPlayAttempt] = []
        active_tension_nodes: list[str] = []
        active_set: set[str] = set()

        last_code = ""
        last_error = ""
        solved = False
        winning_code = ""
        turns_to_solve: int | None = None
        resolved_nodes: list[str] = []

        for turn in range(1, turns_budget + 1):
            if turn == 1:
                turn_prompt = prompt
            else:
                plasticity_ctx = plasticity.build_plasticity_context(prompt)
                turn_prompt = _build_repair_prompt(
                    prompt,
                    turn=turn,
                    previous_code=last_code,
                    error_log=last_error,
                    plasticity_context=plasticity_ctx,
                )

            code = _call_generate_fn(generate_fn, turn_prompt, turn)
            pred = critic.predict(prompt, code)
            critic_score = float(pred.score)

            passed, error_log = _call_verify_fn(verify_fn, code)
            failure_mode = "clean" if passed else _infer_failure_mode(error_log)
            actual_surprise = critic.observe(
                prompt,
                code,
                passed,
                failure_mode=failure_mode,
            )

            if not passed:
                focused_error = _extract_focused_error(error_log)
                mined = _mine_failure_tension(
                    plasticity.graph,
                    prompt=prompt,
                    code=code,
                    error_log=error_log,
                )
                for nid in mined:
                    if nid not in active_set:
                        active_set.add(nid)
                        active_tension_nodes.append(nid)

                eff_surprise = max(float(actual_surprise), float(plasticity.surprise_threshold))
                plasticity.record_episode(
                    prompt,
                    code,
                    passed=False,
                    surprise=eff_surprise,
                    failure_mode=failure_mode,
                    category=category,
                    detail=focused_error,
                    session=task_id or "selfplay",
                    epoch=turn,
                )

                attempts.append(
                    SelfPlayAttempt(
                        turn=turn,
                        code=code,
                        passed=False,
                        error_log=error_log,
                        critic_score=critic_score,
                        tension_nodes=list(mined),
                    )
                )
                last_code = code
                last_error = focused_error
                continue

            # Passed: resolve tension mined during this repair loop and any matching nodes
            mined_resolved = AutoTensionMiner.mine_verdict_into_graph(
                plasticity.graph,
                prompt=prompt,
                error_log=last_error or error_log,
                passed=True,
            )
            seen_resolved: set[str] = set()
            for nid in list(active_tension_nodes) + list(mined_resolved):
                if nid in plasticity.graph.nodes:
                    plasticity.graph.resolve_node(nid, dampen=0.0)
                    if nid not in seen_resolved:
                        seen_resolved.add(nid)
                        resolved_nodes.append(nid)

            attempts.append(
                SelfPlayAttempt(
                    turn=turn,
                    code=code,
                    passed=True,
                    error_log=error_log,
                    critic_score=critic_score,
                    tension_nodes=list(resolved_nodes),
                )
            )
            solved = True
            winning_code = code
            turns_to_solve = turn
            break

        failed_attempts = [a.to_dict() for a in attempts if not a.passed]

        if solved and turns_to_solve is not None:
            messages: list[dict[str, str]] = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            messages.append({"role": "assistant", "content": winning_code})

            trace: dict[str, Any] = {
                "id": _trace_id(prompt, winning_code),
                "source": "self",
                "category": category,
                "task_id": task_id,
                "turns_to_solve": turns_to_solve,
                "prompt": prompt,
                "winning_code": winning_code,
                "failed_attempts": failed_attempts,
                "messages": messages,
            }
            return {
                "solved": True,
                "source": "self",
                "turns_to_solve": turns_to_solve,
                "prompt": prompt,
                "winning_code": winning_code,
                "failed_attempts": failed_attempts,
                "messages": messages,
                "attempts": attempts,
                "resolved_tension_nodes": resolved_nodes,
                "trace": trace,
            }

        rejected: dict[str, Any] = {
            "source": "rejected",
            "category": category,
            "task_id": task_id,
            "turns_to_solve": None,
            "prompt": prompt,
            "winning_code": "",
            "failed_attempts": failed_attempts,
            "messages": [],
        }
        return {
            "solved": False,
            "source": "rejected",
            "turns_to_solve": None,
            "prompt": prompt,
            "winning_code": "",
            "failed_attempts": failed_attempts,
            "messages": [],
            "attempts": attempts,
            "resolved_tension_nodes": [],
            "trace": None,
            "rejected": rejected,
        }

    def forge_dataset(
        self,
        tasks: list[dict[str, Any]],
        *,
        generate_fn: Callable[..., Any],
        verify_fn: Callable[..., tuple[bool, str]],
        critic: WorldModelCritic,
        plasticity: PlasticityStore,
        max_turns: int = 4,
    ) -> dict[str, Any]:
        """Run the multi-turn repair loop across a batch of tasks and aggregate traces."""
        solved_count = 0
        first_turn_solved = 0
        repair_solved = 0
        self_traces: list[dict[str, Any]] = []
        rejected_traces: list[dict[str, Any]] = []

        for idx, task in enumerate(tasks):
            prompt = str(task.get("prompt") or task.get("instruction") or "")
            task_id = str(task.get("task_id") or task.get("id") or f"task-{idx}")
            category = str(task.get("category") or "selfplay")

            task_verifier = task.get("verify_fn")
            if callable(task_verifier):
                effective_verify: Callable[[str], tuple[bool, str]] = task_verifier
            else:
                def _bound_verify(code: str, _task: dict[str, Any] = task) -> tuple[bool, str]:
                    return _call_verify_fn(verify_fn, code, _task)

                effective_verify = _bound_verify

            res = self.run_repair_loop(
                prompt,
                generate_fn=generate_fn,
                verify_fn=effective_verify,
                critic=critic,
                plasticity=plasticity,
                max_turns=max_turns,
                task_id=task_id,
                category=category,
            )

            if res["solved"] and res["trace"] is not None:
                solved_count += 1
                if res["turns_to_solve"] == 1:
                    first_turn_solved += 1
                else:
                    repair_solved += 1
                self_traces.append(res["trace"])
            else:
                rejected_traces.append(res["rejected"])

        return {
            "solved_count": solved_count,
            "first_turn_solved": first_turn_solved,
            "repair_solved": repair_solved,
            "total_tasks": len(tasks),
            "self_traces": self_traces,
            "rejected_traces": rejected_traces,
        }

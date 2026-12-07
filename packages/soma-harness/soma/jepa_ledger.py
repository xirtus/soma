# SPDX-License-Identifier: GPL-3.0-or-later
"""Durable append-only ledger of executed RS-JEPA transitions (``soma.jepa_transition/1.0``).

Enforces the RS-JEPA optimistic-drift guard mechanically at write time:
only transitions with ``executed is True`` are accepted; unexecuted or
imagined transitions raise ``ValueError`` before touching disk. Failed
transitions with ``hindsight_goal=None`` are automatically relabeled with
``hindsight_goal = actual_outcome`` for hindsight world-model training.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import soma_contract

from .util import append_jsonl, now, read_jsonl

JEPA_TRANSITION_SCHEMA = "soma.jepa_transition/1.0"
UNEXECUTED_ERROR_MSG = (
    "Refused unexecuted transition: RS-JEPA requires executed=True to prevent optimistic drift"
)


class ExecutedTransitionLedger:
    """Append-only JSONL ledger stored under ``<bundle>/world_model/transitions.jsonl``."""

    def __init__(self, path: Path | str) -> None:
        p = Path(path)
        if p.exists() and p.is_dir():
            if p.name == "world_model":
                self.path = p / "transitions.jsonl"
            else:
                self.path = p / "world_model" / "transitions.jsonl"
        else:
            self.path = p

    def record(
        self,
        context: str,
        action: str,
        actual_outcome: str,
        *,
        goal: str,
        passed: bool,
        verifier_id: str,
        cost: float = 0.0,
        executed: bool = True,
        hindsight_goal: str | None = None,
    ) -> dict[str, Any]:
        """Record an executed transition, relabeling failed goals in hindsight.

        Raises ``ValueError`` if ``executed is not True`` (writes nothing to disk).
        """
        if executed is not True:
            raise ValueError(UNEXECUTED_ERROR_MSG)

        cost_val = float(cost)
        if not math.isfinite(cost_val) or cost_val < 0.0:
            raise ValueError(f"cost must be a finite non-negative number, got {cost!r}")

        passed_bool = bool(passed)
        actual_outcome_str = str(actual_outcome)
        resolved_hindsight: str | None
        if not passed_bool and hindsight_goal is None:
            resolved_hindsight = actual_outcome_str
        elif hindsight_goal is not None:
            resolved_hindsight = str(hindsight_goal)
        else:
            resolved_hindsight = None

        rec: dict[str, Any] = {
            "schema": JEPA_TRANSITION_SCHEMA,
            "executed": True,
            "context": str(context),
            "action": str(action),
            "actual_outcome": actual_outcome_str,
            "goal": str(goal),
            "hindsight_goal": resolved_hindsight,
            "passed": passed_bool,
            "verifier_id": str(verifier_id),
            "cost": cost_val,
            "ts": now(),
        }
        rec["content_hash"] = soma_contract.content_hash(rec)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(self.path, rec)
        return rec

    def read_all(self) -> list[dict[str, Any]]:
        """Return all stored transition records in append order."""
        return read_jsonl(self.path)

    def hindsight_examples(self) -> list[dict[str, Any]]:
        """Return transitions carrying a populated ``hindsight_goal``."""
        return [rec for rec in self.read_all() if rec.get("hindsight_goal") is not None]

    def stats(self) -> dict[str, Any]:
        """Return summary counts and cost/pass statistics for the ledger."""
        records = self.read_all()
        total = len(records)
        passed = sum(1 for r in records if r.get("passed") is True)
        failed = total - passed
        hindsight_count = sum(1 for r in records if r.get("hindsight_goal") is not None)
        total_cost = sum(float(r.get("cost", 0.0)) for r in records)
        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "hindsight_count": hindsight_count,
            "pass_rate": (passed / total) if total else 0.0,
            "total_cost": total_cost,
            "mean_cost": (total_cost / total) if total else 0.0,
        }

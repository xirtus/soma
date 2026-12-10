# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 17: Dream-RSI Offline Trajectory Replay & Fast Critic Pre-Screening.

Replays historical verified rollouts from an append-only JSONL trajectory bank
against the Tier 1 Resident World-Model Critic to pre-screen candidate harness,
prompt, or post-processing transforms offline in milliseconds before spending
any training GPU compute.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .critic import WorldModelCritic
from .util import append_jsonl, now, read_jsonl

TransformFn = Callable[[str, str], tuple[str, str]]


@dataclass(frozen=True)
class TrajectoryRecord:
    """A single verified rollout stored for offline Dream-RSI replay."""

    task_id: str
    prompt: str
    response: str
    passed: bool
    failure_mode: str = ""
    domain: str = ""
    ts: str = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "response": self.response,
            "passed": bool(self.passed),
            "failure_mode": self.failure_mode,
            "domain": self.domain,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryRecord:
        return cls(
            task_id=str(data.get("task_id", "")),
            prompt=str(data.get("prompt", "")),
            response=str(data.get("response", "")),
            passed=bool(data.get("passed", False)),
            failure_mode=str(data.get("failure_mode", "")),
            domain=str(data.get("domain", "")),
            ts=str(data.get("ts", "")),
        )


class DreamTrajectoryBank:
    """Append-only JSONL store (``<bundle>/rsi/trajectories.jsonl``) of verified rollouts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @classmethod
    def for_bundle(cls, bundle_root: str | Path) -> DreamTrajectoryBank:
        """Open the default ``<bundle>/rsi/trajectories.jsonl`` bank for a bundle."""
        return cls(Path(bundle_root) / "rsi" / "trajectories.jsonl")

    def add(
        self,
        record: TrajectoryRecord | None = None,
        *,
        task_id: str = "",
        prompt: str = "",
        response: str = "",
        passed: bool = False,
        failure_mode: str = "",
        domain: str = "",
        ts: str = "",
    ) -> TrajectoryRecord:
        """Append a verified rollout to the JSONL bank and return the stored record."""
        if record is None:
            rec = TrajectoryRecord(
                task_id=task_id,
                prompt=prompt,
                response=response,
                passed=bool(passed),
                failure_mode=failure_mode,
                domain=domain,
                ts=ts or now(),
            )
        else:
            rec = (
                record
                if record.ts
                else TrajectoryRecord(
                    task_id=record.task_id,
                    prompt=record.prompt,
                    response=record.response,
                    passed=record.passed,
                    failure_mode=record.failure_mode,
                    domain=record.domain,
                    ts=now(),
                )
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(self.path, rec.to_dict())
        return rec

    def read_all(self) -> list[TrajectoryRecord]:
        """Return all stored trajectories in append order."""
        return [TrajectoryRecord.from_dict(row) for row in read_jsonl(self.path)]

    def failures(self) -> list[TrajectoryRecord]:
        """Return all stored trajectories where ``passed`` is False."""
        return [rec for rec in self.read_all() if not rec.passed]

    def wins(self) -> list[TrajectoryRecord]:
        """Return all stored trajectories where ``passed`` is True."""
        return [rec for rec in self.read_all() if rec.passed]

    def __len__(self) -> int:
        return len(self.read_all())


@dataclass(frozen=True)
class DreamScreenResult:
    """Outcome of offline Dream-RSI pre-screening for a candidate transform."""

    passed_screen: bool
    fixed_failures: int
    broken_wins: int
    total_failures: int
    total_wins: int
    mean_score_delta: float
    elapsed_ms: float
    reasons: list[str]


class DreamRsiScreener:
    """Offline pre-screener that replays saved trajectories through ``WorldModelCritic``."""

    def __init__(self, bank: DreamTrajectoryBank, critic: WorldModelCritic) -> None:
        self.bank = bank
        self.critic = critic

    def screen_transform(
        self,
        transform_fn: TransformFn,
        *,
        max_broken_wins: int = 0,
        min_fixed_failures: int = 1,
        pass_threshold: float = 0.5,
    ) -> DreamScreenResult:
        """Evaluate a candidate ``(prompt, response) -> (new_prompt, new_response)`` offline.

        Counts saved failures that cross ``pass_threshold`` after the transform
        (``fixed_failures``) and saved wins that drop below ``pass_threshold``
        (``broken_wins``). Approves only when ``fixed_failures >= min_fixed_failures``
        and ``broken_wins <= max_broken_wins``.
        """
        t0 = time.perf_counter()
        trajectories = self.bank.read_all()

        total_failures = 0
        total_wins = 0
        fixed_failures = 0
        broken_wins = 0
        score_delta_sum = 0.0

        for rec in trajectories:
            before = self.critic.predict(rec.prompt, rec.response)
            new_prompt, new_response = transform_fn(rec.prompt, rec.response)
            if new_prompt == rec.prompt and new_response == rec.response:
                after = before
            else:
                after = self.critic.predict(new_prompt, new_response)

            score_delta_sum += after.score - before.score

            if rec.passed:
                total_wins += 1
                if before.pass_prob >= pass_threshold and after.pass_prob < pass_threshold:
                    broken_wins += 1
            else:
                total_failures += 1
                if before.pass_prob < pass_threshold and after.pass_prob >= pass_threshold:
                    fixed_failures += 1

        n = len(trajectories)
        mean_score_delta = score_delta_sum / n if n > 0 else 0.0

        reasons: list[str] = []
        if n == 0:
            reasons.append("trajectory bank is empty")
        if fixed_failures < min_fixed_failures:
            reasons.append(
                f"fixed_failures={fixed_failures} < min_fixed_failures={min_fixed_failures}"
            )
        if broken_wins > max_broken_wins:
            reasons.append(
                f"broken_wins={broken_wins} > max_broken_wins={max_broken_wins}"
            )

        passed_screen = (
            fixed_failures >= min_fixed_failures and broken_wins <= max_broken_wins
        )
        if passed_screen:
            reasons.append(
                f"approved: fixed {fixed_failures}/{total_failures} failures, "
                f"broke {broken_wins}/{total_wins} wins "
                f"(mean_score_delta={mean_score_delta:+.4f})"
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DreamScreenResult(
            passed_screen=passed_screen,
            fixed_failures=fixed_failures,
            broken_wins=broken_wins,
            total_failures=total_failures,
            total_wins=total_wins,
            mean_score_delta=mean_score_delta,
            elapsed_ms=elapsed_ms,
            reasons=reasons,
        )

    def screen_candidates(
        self,
        candidates: dict[str, TransformFn],
        **kwargs: Any,
    ) -> list[tuple[str, DreamScreenResult]]:
        """Screen multiple candidate transforms offline and rank best-first.

        Ordering:
        1. Passing candidates before rejected candidates.
        2. Higher ``fixed_failures - 2 * broken_wins``.
        3. Higher ``mean_score_delta``.
        4. Candidate name (deterministic tie-breaker).
        """
        results: list[tuple[str, DreamScreenResult]] = [
            (name, self.screen_transform(fn, **kwargs))
            for name, fn in candidates.items()
        ]
        results.sort(
            key=lambda item: (
                0 if item[1].passed_screen else 1,
                -(item[1].fixed_failures - 2 * item[1].broken_wins),
                -item[1].mean_score_delta,
                item[0],
            )
        )
        return results

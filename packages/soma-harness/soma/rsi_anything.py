# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 42: RSI-Anything 6-Stage Pipeline (Propose -> Predict -> Select -> Evaluate -> Learn -> Retain).

Implements the Gen-Verse RSI-Anything two-stage verification loop:
  1. Propose:  Generate K candidate actions/patches via ``propose_fn(prompt, k)``.
  2. Predict:  Score all K candidates in latent space with a JEPA critic (<5 ms, zero sandbox calls).
  3. Select:   Prune K - M low-scoring candidates, keeping only the top M (e.g., 1-2 of 8).
  4. Evaluate: Run deterministic hard verifier ``verify_fn(cand) -> (bool, str)`` ONLY on the M selected.
  5. Learn:    Train/calibrate the JEPA critic strictly on the M actually executed outcomes
               (plus hindsight relabeling on failures; zero updates on the K - M pruned candidates).
  6. Retain:   Store verified passing solutions into ``DreamTrajectoryBank`` / retained solutions list.
"""
from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .critic import WorldModelCritic
from .dream_rsi import DreamTrajectoryBank
from .util import now

ProposeFn = Callable[[str, int], list[str]]
VerifyFn = Callable[[str], tuple[bool, str]]


@runtime_checkable
class JepaCriticProtocol(Protocol):
    """Duck-typed protocol supporting both ``RsJepaWorldModel`` and ``WorldModelCritic``."""

    def predict_and_rank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        goal: str = "",
    ) -> list[Any]: ...

    def train_on_executed(self, records: list[dict[str, Any]]) -> dict[str, Any]: ...


def _default_critic(seed: int = 0) -> Any:
    """Lazily load ``RsJepaWorldModel`` if available, else fall back to ``WorldModelCritic``."""
    try:
        from .rs_jepa import RsJepaWorldModel  # type: ignore[import-not-found]

        sig = inspect.signature(RsJepaWorldModel)
        if "seed" in sig.parameters:
            return RsJepaWorldModel(seed=seed)
        return RsJepaWorldModel()
    except ImportError:
        return WorldModelCritic(seed=seed)


def _extract_rank_entry(
    item: Any,
    *,
    candidates: list[str] | None = None,
) -> tuple[int, float, Any] | None:
    """Normalize diverse ranker outputs into ``(candidate_index, score, raw_item)``.

    The index must be explicit (carried by the ranker output) or recoverable by
    unique candidate identity. A ranker's post-sort list position is never
    treated as an original candidate index: unresolved entries return ``None``
    and are dropped fail-closed by the caller.
    """
    explicit_idx: int | None = None
    raw: Any = item

    if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], int) and not isinstance(item[0], bool):
        explicit_idx = int(item[0])
        pred = item[1]
        if isinstance(pred, dict):
            score = float(pred.get("score", pred.get("pass_prob", 0.0)))
        else:
            score = float(getattr(pred, "score", getattr(pred, "pass_prob", 0.0)))
        raw = pred
    elif isinstance(item, dict):
        if item.get("index") is not None:
            explicit_idx = int(item["index"])
        elif item.get("candidate_index") is not None:
            explicit_idx = int(item["candidate_index"])
        score = float(item.get("score", item.get("pass_prob", 0.0)))
        raw = item
        if explicit_idx is None and candidates is not None:
            cand = item.get("candidate")
            if isinstance(cand, str):
                matches = [idx for idx, value in enumerate(candidates) if value == cand]
                if len(matches) == 1:
                    explicit_idx = matches[0]
    else:
        idx_attr = getattr(item, "index", None)
        if idx_attr is None:
            idx_attr = getattr(item, "candidate_index", None)
        if idx_attr is not None:
            explicit_idx = int(idx_attr)
        score = float(getattr(item, "score", getattr(item, "pass_prob", 0.0)))
        raw = item
        if explicit_idx is None and candidates is not None:
            cand = getattr(item, "candidate", None)
            if isinstance(cand, str):
                matches = [idx for idx, value in enumerate(candidates) if value == cand]
                if len(matches) == 1:
                    explicit_idx = matches[0]

    if explicit_idx is None:
        return None
    return explicit_idx, score, raw


class RsiAnythingLoop:
    """Gen-Verse RSI-Anything 6-stage loop: Propose -> Predict -> Select -> Evaluate -> Learn -> Retain."""

    def __init__(
        self,
        critic: Any | None = None,
        *,
        trajectory_bank: DreamTrajectoryBank | None = None,
        bank_path: str | Path | None = None,
        seed: int = 0,
        online_epochs: int = 8,
        online_lr: float = 0.05,
    ) -> None:
        self.critic: Any = critic if critic is not None else _default_critic(seed=seed)
        if trajectory_bank is not None:
            self.trajectory_bank: DreamTrajectoryBank | None = trajectory_bank
        elif bank_path is not None:
            self.trajectory_bank = DreamTrajectoryBank(bank_path)
        else:
            self.trajectory_bank = None

        self.seed = int(seed)
        self.online_epochs = int(online_epochs)
        self.online_lr = float(online_lr)

        self.retained_solutions: list[dict[str, Any]] = []
        self.executed_history: list[dict[str, Any]] = []
        self._replay_buffer: list[dict[str, Any]] = []

    # ------------------------------------------------------------ Stage 2: Predict

    @staticmethod
    def _normalize_ranked(
        raw_ranked: list[Any],
        candidates: list[str],
    ) -> list[tuple[int, float, Any]]:
        """Bind ranker entries to original candidate indices; fail closed when ambiguous."""
        ranked: list[tuple[int, float, Any]] = []
        seen: set[int] = set()
        for item in raw_ranked:
            entry = _extract_rank_entry(item, candidates=candidates)
            if entry is None:
                continue
            idx, score, raw = entry
            if idx < 0 or idx >= len(candidates) or idx in seen:
                continue
            seen.add(idx)
            ranked.append((idx, score, raw))
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked

    def _predict_and_rank(
        self,
        prompt: str,
        candidates: list[str],
        *,
        goal: str = "",
    ) -> tuple[list[tuple[int, float, Any]], float]:
        """Score and rank all K candidates in latent space without executing any verifier."""
        t0 = time.perf_counter()
        if not candidates:
            return [], 0.0

        if hasattr(self.critic, "predict_and_rank"):
            try:
                raw_ranked = self.critic.predict_and_rank(prompt, candidates, goal=goal)
            except TypeError:
                raw_ranked = self.critic.predict_and_rank(prompt, candidates)
            ranked = self._normalize_ranked(raw_ranked, candidates)
        elif hasattr(self.critic, "rerank"):
            raw_ranked = self.critic.rerank(prompt, candidates)
            ranked = self._normalize_ranked(raw_ranked, candidates)
        elif hasattr(self.critic, "predict"):
            ranked = []
            for idx, cand in enumerate(candidates):
                pred = self.critic.predict(prompt, cand)
                score = float(getattr(pred, "score", getattr(pred, "pass_prob", 0.0)))
                ranked.append((idx, score, pred))
            ranked.sort(key=lambda x: (-x[1], x[0]))
        else:
            ranked = [(idx, 0.0, None) for idx in range(len(candidates))]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ranked, float(elapsed_ms)

    # ------------------------------------------------------------ Stage 5: Learn

    def _learn_from_executed(self, executed_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Update the JEPA critic strictly on the M executed outcomes (never pruned ones)."""
        if not executed_records:
            return {"trained_count": 0, "skipped_pruned": True}

        # Enforce invariant: only executed=True records may enter critic training.
        strict_executed = [rec for rec in executed_records if rec.get("executed") is True]
        if not strict_executed:
            return {"trained_count": 0, "skipped_pruned": True}

        if hasattr(self.critic, "train_on_executed"):
            result = self.critic.train_on_executed(strict_executed)
            if isinstance(result, dict):
                return {"trained_count": len(strict_executed), **result}
            return {"trained_count": len(strict_executed), "result": result}

        # Duck-typed fallback for WorldModelCritic
        if hasattr(self.critic, "observe"):
            for rec in strict_executed:
                self.critic.observe(
                    rec["prompt"],
                    rec["candidate"],
                    bool(rec["passed"]),
                    failure_mode=str(rec.get("failure_mode", "")),
                )

        self._replay_buffer.extend(strict_executed)
        if hasattr(self.critic, "calibrate"):
            cal = self.critic.calibrate(
                self._replay_buffer,
                epochs=self.online_epochs,
                lr=self.online_lr,
                seed=self.seed,
            )
            return {"trained_count": len(strict_executed), **cal}

        return {"trained_count": len(strict_executed)}

    # ------------------------------------------------------------ Stage 6: Retain

    def _retain_passing(
        self,
        *,
        task_id: str,
        prompt: str,
        goal: str,
        executed_records: list[dict[str, Any]],
    ) -> int:
        """Store verified passing solutions into retained list and optional DreamTrajectoryBank."""
        retained_now = 0
        for rec in executed_records:
            if not rec.get("passed"):
                continue
            entry = {
                "task_id": task_id,
                "prompt": prompt,
                "goal": goal,
                "candidate": rec["candidate"],
                "reason": rec.get("reason", ""),
                "ts": now(),
            }
            self.retained_solutions.append(entry)
            if self.trajectory_bank is not None:
                self.trajectory_bank.add(
                    task_id=task_id,
                    prompt=prompt,
                    response=rec["candidate"],
                    passed=True,
                    domain=goal or "rsi_anything",
                )
            retained_now += 1
        return retained_now

    # ------------------------------------------------------------ Public API

    def run_episode(
        self,
        prompt: str,
        *,
        propose_fn: ProposeFn,
        verify_fn: VerifyFn,
        k_propose: int = 8,
        m_select: int = 2,
        goal: str = "",
        task_id: str = "",
        learn: bool = True,
    ) -> dict[str, Any]:
        """Run one full 6-stage RSI-Anything episode on ``prompt``."""
        # 1. Propose
        candidates = list(propose_fn(prompt, k_propose))
        proposals_count = len(candidates)

        # 2. Predict (latent JEPA scoring, zero verifier calls)
        ranked, jepa_latency_ms = self._predict_and_rank(prompt, candidates, goal=goal)

        # 3. Select (keep top M, prune K - M)
        m = max(0, min(int(m_select), proposals_count))
        selected = ranked[:m]
        executed_count = len(selected)
        pruned_count = proposals_count - executed_count
        budget_saved_pct = (
            (pruned_count / proposals_count) * 100.0 if proposals_count > 0 else 0.0
        )

        # 4. Evaluate (run deterministic verifier ONLY on selected M candidates)
        t_ver0 = time.perf_counter()
        executed_records: list[dict[str, Any]] = []
        best_candidate: str | None = None
        solved = False

        for idx, pred_score, _ in selected:
            cand = candidates[idx]
            outcome = verify_fn(cand)
            if isinstance(outcome, tuple):
                passed, reason = bool(outcome[0]), str(outcome[1]) if len(outcome) > 1 else ""
            else:
                passed, reason = bool(outcome), ""

            failure_mode = "" if passed else (reason or "verification_failed")
            hindsight_goal = goal if passed else f"avoid:{failure_mode}"
            rec = {
                "task_id": task_id,
                "prompt": prompt,
                "goal": goal,
                "candidate": cand,
                "candidate_index": idx,
                "predicted_score": pred_score,
                "passed": passed,
                "failure_mode": failure_mode,
                "reason": reason,
                "executed": True,
                "hindsight_goal": hindsight_goal,
                "hindsight_relabeled": not passed,
            }
            executed_records.append(rec)
            self.executed_history.append(rec)

            if passed and not solved:
                solved = True
                best_candidate = cand

        verifier_latency_ms = (time.perf_counter() - t_ver0) * 1000.0

        # 5. Learn (strictly on the M executed outcomes; zero updates on K - M pruned)
        learn_stats: dict[str, Any] = {"trained_count": 0}
        if learn and executed_records:
            learn_stats = self._learn_from_executed(executed_records)

        # 6. Retain (store verified passing solutions)
        retained_count = self._retain_passing(
            task_id=task_id,
            prompt=prompt,
            goal=goal,
            executed_records=executed_records,
        )

        return {
            "task_id": task_id,
            "prompt": prompt,
            "goal": goal,
            "proposals_count": proposals_count,
            "executed_count": executed_count,
            "pruned_count": pruned_count,
            "execution_budget_saved_pct": float(budget_saved_pct),
            "solved": solved,
            "best_candidate": best_candidate,
            "jepa_latency_ms": float(jepa_latency_ms),
            "verifier_latency_ms": float(verifier_latency_ms),
            "retained_count": retained_count,
            "learn_stats": learn_stats,
            "executed_outcomes": executed_records,
        }

    def run_campaign(
        self,
        tasks: list[dict[str, Any]],
        *,
        propose_fn: ProposeFn,
        verify_fn: VerifyFn,
        k_propose: int = 8,
        m_select: int = 2,
    ) -> dict[str, Any]:
        """Run a multi-task campaign with online JEPA calibration after each episode."""
        episodes: list[dict[str, Any]] = []
        solved_count = 0
        total_proposed = 0
        total_executed = 0

        for i, task in enumerate(tasks):
            prompt = str(task.get("prompt", ""))
            goal = str(task.get("goal", ""))
            task_id = str(task.get("task_id", f"task_{i}"))
            task_propose = task.get("propose_fn", propose_fn)
            task_verify = task.get("verify_fn", verify_fn)

            ep = self.run_episode(
                prompt,
                propose_fn=task_propose,
                verify_fn=task_verify,
                k_propose=k_propose,
                m_select=m_select,
                goal=goal,
                task_id=task_id,
                learn=True,
            )
            episodes.append(ep)
            if ep["solved"]:
                solved_count += 1
            total_proposed += ep["proposals_count"]
            total_executed += ep["executed_count"]

        total_tasks = len(tasks)
        total_pruned = total_proposed - total_executed
        pass_rate = (solved_count / total_tasks) if total_tasks > 0 else 0.0
        saved_pct = (
            (total_pruned / total_proposed) * 100.0
            if total_proposed > 0
            else 0.0
        )

        return {
            "solved_count": solved_count,
            "total_tasks": total_tasks,
            "pass_rate": float(pass_rate),
            "total_proposed": total_proposed,
            "total_executed": total_executed,
            "total_pruned": total_pruned,
            "execution_budget_saved_pct": float(saved_pct),
            "episodes": episodes,
        }


__all__ = [
    "JepaCriticProtocol",
    "ProposeFn",
    "RsiAnythingLoop",
    "VerifyFn",
]

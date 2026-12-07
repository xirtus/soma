# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 31: Autonomous ApexLM-Class R&D Campaign Orchestrator.

Unifies the Soma self-improvement stack into one resumable, budget-capped
autonomous R&D loop:
- Wave 7  (:class:`~soma.epigenetics.EpigeneticScaffold`): epigenetic
  ``gain_per_minute`` tracking & sleep-gene promotion.
- Wave 16 (:class:`~soma.sim_rsi.SimExperimentLedger` +
  :class:`~soma.sim_rsi.DualSplitRsiRunner`): durable append-only ledger,
  atomic workspace rollback, and opaque locked-split anti-overfitting gate.
- Wave 17 (:class:`~soma.dream_rsi.DreamTrajectoryBank` +
  :class:`~soma.dream_rsi.DreamRsiScreener`): offline millisecond pre-screening
  to reject regressive candidate transforms before spending training compute.
- Wave 18 (:class:`~soma.rsi_index.SomaRsiIndex` +
  :class:`~soma.rsi_index.JudgeHarnessOptimizer`): 4-pillar Vals-style log
  RSI Index and Cohen's kappa judge-harness calibration.
- Wave 19 (:func:`~soma.research_report.generate_research_report`): ApexLM-style
  Markdown research report synthesis (``<bundle>/rsi/REPORT.md``).
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .critic import WorldModelCritic
from .dream_rsi import DreamRsiScreener, DreamTrajectoryBank, TransformFn
from .epigenetics import EpigeneticScaffold
from .research_report import generate_research_report
from .rsi_index import DEFAULT_ANCHORS, JudgeHarnessOptimizer, SomaRsiIndex
from .sim_rsi import DualSplitRsiRunner, SimExperimentLedger, SimProposal
from .util import atomic_write, now

CAMPAIGN_STATE_SCHEMA = "soma.campaign/0.1"


def _resolve_root(bundle_root: str | Path | Any) -> Path:
    if isinstance(bundle_root, (str, Path)):
        return Path(bundle_root)
    return Path(getattr(bundle_root, "root", bundle_root))


@dataclass(frozen=True)
class CampaignBudget:
    """Resource and safety guardrails for an autonomous R&D campaign."""

    max_iterations: int = 8
    max_wall_s: float = 120.0
    require_dream_screen: bool = True

    def __post_init__(self) -> None:
        if int(self.max_iterations) < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {self.max_iterations}"
            )
        if float(self.max_wall_s) <= 0.0:
            raise ValueError(f"max_wall_s must be > 0.0, got {self.max_wall_s}")


class CampaignRunner:
    """Resumable, budget-capped autonomous R&D campaign orchestrator."""

    def __init__(
        self,
        bundle_root: str | Path | Any,
        workspace: str | Path,
        *,
        budget: CampaignBudget | None = None,
        critic: WorldModelCritic | None = None,
        judge_critic: WorldModelCritic | None = None,
        rsi_index: SomaRsiIndex | None = None,
        title: str = "Soma Autonomous R&D Campaign Report",
        min_locked_delta: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.bundle_root: Path = _resolve_root(bundle_root)
        self.workspace: Path = Path(workspace).resolve()
        if not self.workspace.is_dir():
            raise FileNotFoundError(
                f"Workspace directory does not exist: {self.workspace}"
            )

        self.budget: CampaignBudget = budget or CampaignBudget()
        self.title: str = str(title)
        self.min_locked_delta: float = float(min_locked_delta)
        self.seed: int = int(seed)

        self._critic: WorldModelCritic | None = critic
        self._judge_critic: WorldModelCritic | None = judge_critic

        self.rsi_dir: Path = self.bundle_root / "rsi"
        self.rsi_dir.mkdir(parents=True, exist_ok=True)

        self.ledger: SimExperimentLedger = SimExperimentLedger(
            self.rsi_dir / "ledger.jsonl"
        )
        self.trajectory_bank: DreamTrajectoryBank = DreamTrajectoryBank.for_bundle(
            self.bundle_root
        )
        self.epigenetics: EpigeneticScaffold = EpigeneticScaffold(self.bundle_root)
        self.rsi_index_evaluator: SomaRsiIndex = rsi_index or SomaRsiIndex()

        self.rsi_index_path: Path = self.rsi_dir / "rsi_index.json"
        self.report_path: Path = self.rsi_dir / "REPORT.md"
        self.state_path: Path = self.rsi_dir / "campaign_state.json"

    # ------------------------------------------------------------------ helpers

    def _get_critic(self) -> WorldModelCritic:
        if self._critic is None:
            wm_dir = self.bundle_root / "world_model"
            if (wm_dir / "critic.npz").is_file():
                self._critic = WorldModelCritic.load(wm_dir)
            else:
                self._critic = WorldModelCritic(seed=self.seed)
        return self._critic

    def _get_judge_critic(self) -> WorldModelCritic:
        if self._judge_critic is not None:
            return self._judge_critic
        return self._get_critic()

    def load_state(self) -> dict[str, Any]:
        """Load persisted campaign state for resumability, if present."""
        if not self.state_path.is_file():
            return {
                "schema": CAMPAIGN_STATE_SCHEMA,
                "runs_completed": 0,
                "total_iterations": 0,
                "last_status": None,
                "updated_at": None,
            }
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "schema": CAMPAIGN_STATE_SCHEMA,
            "runs_completed": 0,
            "total_iterations": 0,
            "last_status": None,
            "updated_at": None,
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.state_path, json.dumps(state, indent=2, sort_keys=True))

    # ------------------------------------------------------------------ main loop

    def run(
        self,
        propose_fn: Callable[[dict[str, Any]], SimProposal | dict[str, Any] | None],
        *,
        dev_eval_fn: Callable[[Path], tuple[float, str]],
        locked_eval_fn: Callable[[Path], float],
        train_fn: Callable[[Path], Any] | None = None,
        dream_candidates: dict[str, TransformFn] | None = None,
        judge_dev: Sequence[dict[str, Any] | tuple[Any, ...]] | None = None,
        judge_locked: Sequence[dict[str, Any] | tuple[Any, ...]] | None = None,
        extra_rsi_metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Execute one resumable, budget-capped autonomous R&D campaign."""
        t0 = time.monotonic()
        prior_state = self.load_state()
        prior_ledger_count = len(self.ledger.read_all())
        prior_epi_count = len(self.epigenetics.history())

        # ------------------------------------------------------------------
        # 1. Optional Dream-RSI offline pre-screening
        # ------------------------------------------------------------------
        dream_blocked = False
        approved_dream_names: list[str] = []

        if dream_candidates:
            screener = DreamRsiScreener(self.trajectory_bank, self._get_critic())
            ranked = screener.screen_candidates(dream_candidates)
            approved_dream_names = [name for name, res in ranked if res.passed_screen]
            rejected_dream_names = [
                name for name, res in ranked if not res.passed_screen
            ]
            dream_summary: dict[str, Any] = {
                "ran": True,
                "total_candidates": len(ranked),
                "approved_names": approved_dream_names,
                "rejected_names": rejected_dream_names,
                "winner": approved_dream_names[0] if approved_dream_names else None,
                "results": {
                    name: {
                        "passed_screen": res.passed_screen,
                        "fixed_failures": res.fixed_failures,
                        "broken_wins": res.broken_wins,
                        "total_failures": res.total_failures,
                        "total_wins": res.total_wins,
                        "mean_score_delta": res.mean_score_delta,
                        "elapsed_ms": res.elapsed_ms,
                        "reasons": list(res.reasons),
                    }
                    for name, res in ranked
                },
            }
            if self.budget.require_dream_screen and not approved_dream_names:
                dream_blocked = True
        else:
            dream_summary = {
                "ran": False,
                "total_candidates": 0,
                "approved_names": [],
                "rejected_names": [],
                "winner": None,
                "results": {},
            }

        # ------------------------------------------------------------------
        # 2. Dual-Split RSI loop within CampaignBudget + Epigenetic tracking
        # ------------------------------------------------------------------
        wall_budget_exhausted = False
        epigenetic_commits = 0

        if dream_blocked:
            baseline_dev_raw, _ = dev_eval_fn(self.workspace)
            baseline_dev = float(baseline_dev_raw)
            baseline_locked = float(locked_eval_fn(self.workspace))
            sim_summary: dict[str, Any] = {
                "baseline_dev": baseline_dev,
                "baseline_locked": baseline_locked,
                "final_dev": baseline_dev,
                "final_locked": baseline_locked,
                "accepted_iterations": 0,
                "rejected_iterations": 0,
                "overfit_catches": 0,
                "mean_calibration_error": 0.0,
                "iterations_run": 0,
                "wall_budget_exhausted": False,
                "records": [],
                "epigenetics": {
                    "evaluations_this_run": 0,
                    "committed_this_run": 0,
                    "best_gain_per_minute": self.epigenetics.active_baseline(),
                    "active_genes": self.epigenetics.active_genes(),
                    "generation": int(
                        self.epigenetics.load_scaffold().get("generation", 0)
                    ),
                },
            }
            campaign_status = "dream_screen_blocked"
        else:
            iter_genes: dict[int, dict[str, float | int]] = {}
            iter_start_ts: dict[int, float] = {}
            iter_end_ts: dict[int, float] = {}

            def _timed_locked_eval(ws: Path) -> float:
                score = float(locked_eval_fn(ws))
                if iter_start_ts:
                    latest_it = max(iter_start_ts.keys())
                    iter_end_ts[latest_it] = time.monotonic()
                return score

            def _budgeted_propose(
                ctx: dict[str, Any],
            ) -> SimProposal | dict[str, Any] | None:
                nonlocal wall_budget_exhausted
                elapsed = time.monotonic() - t0
                if elapsed >= self.budget.max_wall_s:
                    wall_budget_exhausted = True
                    return None

                it = int(ctx["iteration"])
                genes = self.epigenetics.propose_next_genes(
                    seed=self.seed + prior_epi_count + it
                )
                iter_genes[it] = genes
                iter_start_ts[it] = time.monotonic()

                enriched_ctx = dict(ctx)
                enriched_ctx["campaign_budget"] = asdict(self.budget)
                enriched_ctx["elapsed_s"] = elapsed
                enriched_ctx["remaining_wall_s"] = max(
                    0.0, self.budget.max_wall_s - elapsed
                )
                enriched_ctx["epigenetic_genes"] = dict(genes)
                enriched_ctx["dream_approved"] = list(approved_dream_names)
                enriched_ctx["prior_ledger_count"] = prior_ledger_count
                return propose_fn(enriched_ctx)

            runner = DualSplitRsiRunner(
                self.workspace,
                self.ledger,
                dev_eval_fn=dev_eval_fn,
                locked_eval_fn=_timed_locked_eval,
                train_fn=train_fn,
                min_locked_delta=self.min_locked_delta,
            )
            sim_raw = runner.run(
                _budgeted_propose, max_iterations=int(self.budget.max_iterations)
            )

            # Update epigenetic scaffold with gain_per_minute for every iteration
            records = list(sim_raw["records"])
            for idx, rec in enumerate(records, start=1):
                it = rec.iteration
                genes = iter_genes.get(it, self.epigenetics.active_genes())
                t_start = iter_start_ts.get(it, t0)
                t_end = iter_end_ts.get(it, time.monotonic())
                duration_min = max((t_end - t_start) / 60.0, 1e-4)
                committed = self.epigenetics.commit_if_improved(
                    genes,
                    delta_pass_rate=float(rec.actual_dev_delta),
                    duration_min=duration_min,
                    passed_gate=bool(rec.accepted),
                    epoch=prior_epi_count + idx,
                )
                if committed:
                    epigenetic_commits += 1

            scaffold_doc = self.epigenetics.load_scaffold()
            sim_summary = dict(sim_raw)
            sim_summary["iterations_run"] = len(records)
            sim_summary["wall_budget_exhausted"] = wall_budget_exhausted
            sim_summary["epigenetics"] = {
                "evaluations_this_run": len(records),
                "committed_this_run": epigenetic_commits,
                "best_gain_per_minute": float(
                    scaffold_doc.get("best_gain_per_minute", 0.0)
                ),
                "active_genes": dict(scaffold_doc.get("genes", {})),
                "generation": int(scaffold_doc.get("generation", 0)),
            }

            campaign_status = (
                "budget_exhausted" if wall_budget_exhausted else "completed"
            )

        # ------------------------------------------------------------------
        # 3. Optional JudgeHarnessOptimizer calibration on dev/locked splits
        # ------------------------------------------------------------------
        if judge_dev and judge_locked:
            judge_opt = JudgeHarnessOptimizer().optimize(
                self._get_judge_critic(), judge_dev, judge_locked
            )
            judge_summary: dict[str, Any] = {"ran": True, **judge_opt}
        else:
            judge_summary = {"ran": False}

        # ------------------------------------------------------------------
        # 4. 4-pillar SomaRsiIndex & persist <bundle>/rsi/rsi_index.json
        # ------------------------------------------------------------------
        default_epistemic = (
            max(
                DEFAULT_ANCHORS["epistemic_autonomy"]["baseline"],
                min(
                    DEFAULT_ANCHORS["epistemic_autonomy"]["optimum"],
                    1.0 - float(sim_summary.get("mean_calibration_error", 0.5)),
                ),
            )
            if sim_summary.get("iterations_run", 0) > 0
            else DEFAULT_ANCHORS["epistemic_autonomy"]["baseline"]
        )
        measurements: dict[str, float] = {
            "post_training_craft": float(sim_summary["final_locked"]),
            "judge_harness": (
                float(judge_summary["locked_kappa_after"])
                if judge_summary.get("ran")
                else DEFAULT_ANCHORS["judge_harness"]["baseline"]
            ),
            "holographic_compression": DEFAULT_ANCHORS["holographic_compression"][
                "baseline"
            ],
            "epistemic_autonomy": float(default_epistemic),
        }
        if extra_rsi_metrics:
            for key, val in extra_rsi_metrics.items():
                measurements[str(key)] = float(val)

        rsi_index = self.rsi_index_evaluator.score_all(measurements)
        self.rsi_index_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(
            self.rsi_index_path, json.dumps(rsi_index, indent=2, sort_keys=True)
        )

        # ------------------------------------------------------------------
        # 5. Generate <bundle>/rsi/REPORT.md
        # ------------------------------------------------------------------
        flat_rsi_scores: dict[str, float] = {
            "composite": float(rsi_index["composite_index"])
        }
        for pillar_name, pillar_data in rsi_index.get("pillars", {}).items():
            flat_rsi_scores[str(pillar_name)] = float(pillar_data["index_score"])

        report_res = generate_research_report(
            self.bundle_root,
            title=self.title,
            rsi_scores=flat_rsi_scores,
            out_path=self.report_path,
        )

        elapsed_s = time.monotonic() - t0

        # Persist resumable campaign state
        state_doc: dict[str, Any] = {
            "schema": CAMPAIGN_STATE_SCHEMA,
            "runs_completed": int(prior_state.get("runs_completed", 0)) + 1,
            "total_iterations": prior_ledger_count
            + int(sim_summary.get("iterations_run", 0)),
            "last_status": campaign_status,
            "last_elapsed_s": float(elapsed_s),
            "best_dev": float(sim_summary["final_dev"]),
            "best_locked": float(sim_summary["final_locked"]),
            "composite_rsi_index": float(rsi_index["composite_index"]),
            "dream_approved": list(approved_dream_names),
            "active_genes": self.epigenetics.active_genes(),
            "updated_at": now(),
        }
        self._save_state(state_doc)

        return {
            "campaign_status": campaign_status,
            "rsi_index": rsi_index,
            "sim_summary": sim_summary,
            "dream_summary": dream_summary,
            "judge_summary": judge_summary,
            "report_path": report_res["report_path"],
            "elapsed_s": float(elapsed_s),
        }

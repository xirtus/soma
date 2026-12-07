# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 19: ApexLM-Style Autonomous Research Paper & Lineage Report Generator.

Synthesizes campaign telemetry from a Soma bundle into a structured Markdown
research report (``REPORT.md``) covering:
1. Abstract & Executive Scorecard
2. What Worked (Accepted Breakthroughs)
3. What Failed & Why (Rejected & Overfit Experiments)
4. Orchestrator Scientific Calibration
5. Epigenetic & Homeostatic Dynamics
6. Recommended Next Hypotheses
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .util import atomic_write, now, read_jsonl

_ACCEPTED_STATUSES = {"accepted", "promoted", "committed", "pass", "passed"}
_OVERFIT_STATUSES = {"overfit", "overfit_rejected", "rejected_overfit"}
_ERROR_STATUSES = {"error", "errored", "crash", "crashed", "exception", "failed_exec"}


def _resolve_root(bundle_root: str | Path | Any) -> Path:
    if isinstance(bundle_root, (str, Path)):
        return Path(bundle_root)
    return Path(getattr(bundle_root, "root", bundle_root))


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN check
        return None
    return out


def _fmt_signed(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{precision}f}"


def _fmt_float(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _fmt_pct(value: float | None, precision: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.{precision}f}%"


def _md_cell(text: Any) -> str:
    s = str(text if text is not None else "").replace("\r", " ").replace("\n", " ").strip()
    return s.replace("|", "\\|")


def _extract_delta(
    rec: dict[str, Any],
    direct_keys: tuple[str, ...],
    after_keys: tuple[str, ...],
    before_keys: tuple[str, ...],
) -> float | None:
    for key in direct_keys:
        val = _to_float(rec.get(key))
        if val is not None:
            return val
    after_val = None
    for key in after_keys:
        after_val = _to_float(rec.get(key))
        if after_val is not None:
            break
    before_val = None
    for key in before_keys:
        before_val = _to_float(rec.get(key))
        if before_val is not None:
            break
    if after_val is not None and before_val is not None:
        return after_val - before_val
    return None


def _normalize_ledger_record(rec: dict[str, Any], idx: int) -> dict[str, Any]:
    iteration = rec.get("iteration", rec.get("iter", rec.get("id", idx)))
    hypothesis = str(
        rec.get("hypothesis")
        or rec.get("title")
        or rec.get("description")
        or f"Iteration {iteration}"
    ).strip()
    domain = str(
        rec.get("domain")
        or rec.get("area")
        or rec.get("target")
        or rec.get("category")
        or rec.get("failure_mode_targeted")
        or "general"
    ).strip()

    raw_status = str(
        rec.get("status")
        or rec.get("outcome")
        or rec.get("decision")
        or rec.get("verdict")
        or ""
    ).strip().lower()
    raw_reason = str(
        rec.get("reason")
        or rec.get("rejection_reason")
        or rec.get("error")
        or rec.get("failure_reason")
        or rec.get("notes")
        or ""
    ).strip()
    raw_failure_mode = str(rec.get("failure_mode") or rec.get("error_type") or "").strip()

    if raw_status in _OVERFIT_STATUSES or rec.get("overfit") is True or "overfit" in raw_reason.lower():
        status = "overfit"
    elif raw_status in _ERROR_STATUSES or (rec.get("error") and raw_status not in _ACCEPTED_STATUSES):
        status = "error"
    elif raw_status in _ACCEPTED_STATUSES or rec.get("accepted") is True:
        status = "accepted"
    else:
        status = "rejected"

    actual_dev_delta = _extract_delta(
        rec,
        ("actual_dev_delta", "dev_delta", "delta_dev"),
        ("dev_after", "dev_score", "dev_pass_rate"),
        ("dev_before", "baseline_dev_score", "baseline_dev"),
    )
    locked_delta = _extract_delta(
        rec,
        ("locked_delta", "actual_locked_delta", "delta_locked", "locked_gain"),
        ("locked_after", "locked_score", "locked_pass_rate"),
        ("locked_before", "baseline_locked_score", "baseline_locked"),
    )
    predicted_dev_delta = _to_float(
        rec.get("predicted_dev_delta")
        if rec.get("predicted_dev_delta") is not None
        else rec.get("pred_dev_delta", rec.get("expected_dev_delta"))
    )

    explicit_cal_err = _to_float(
        rec.get("calibration_error")
        if rec.get("calibration_error") is not None
        else rec.get("abs_calibration_error")
    )
    signed_error: float | None = None
    if predicted_dev_delta is not None and actual_dev_delta is not None:
        signed_error = actual_dev_delta - predicted_dev_delta
        abs_error = abs(signed_error)
    elif explicit_cal_err is not None:
        abs_error = abs(explicit_cal_err)
    else:
        abs_error = None

    if status == "accepted":
        failure_mode = ""
    elif raw_failure_mode:
        failure_mode = raw_failure_mode
    elif status == "overfit":
        failure_mode = "overfit"
    elif status == "error":
        failure_mode = "runtime_error"
    else:
        failure_mode = "insufficient_gain"

    reason = raw_reason or failure_mode

    return {
        "index": idx,
        "iteration": iteration,
        "hypothesis": hypothesis,
        "domain": domain,
        "status": status,
        "actual_dev_delta": actual_dev_delta,
        "locked_delta": locked_delta,
        "predicted_dev_delta": predicted_dev_delta,
        "calibration_error": abs_error,
        "signed_calibration_error": signed_error,
        "failure_mode": failure_mode,
        "reason": reason,
    }


def _extract_composite_rsi(rsi_scores: dict[str, Any] | None) -> float | None:
    if not rsi_scores:
        return None
    for key in ("composite", "rsi_index", "index", "overall", "score"):
        val = _to_float(rsi_scores.get(key))
        if val is not None:
            return val
    numeric = [v for v in (_to_float(x) for x in rsi_scores.values()) if v is not None]
    if not numeric:
        return None
    return sum(numeric) / len(numeric)


def _synthesize_next_hypotheses(
    *,
    entries: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    calibration_entries: list[dict[str, Any]],
    mean_abs_cal_error: float | None,
    epigenetics_stats: dict[str, Any],
    daemon_stats: dict[str, Any],
) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []

    if not entries:
        recommendations.append(
            {
                "priority": "P1",
                "target": "baseline",
                "category": "initialization",
                "hypothesis": "Establish a verified baseline on dev and locked benchmarks and log iteration 1 to rsi/ledger.jsonl.",
                "rationale": "No SIM ledger iterations have been recorded yet; a baseline anchors future dev/locked delta and calibration tracking.",
            }
        )
        recommendations.append(
            {
                "priority": "P2",
                "target": "epigenetics",
                "category": "meta-learning",
                "hypothesis": "Run an initial nightly epigenetic evaluation to seed gain_per_minute fitness bounds.",
                "rationale": "Epigenetic history is empty, leaving sleep-gene selection at default priors.",
            }
        )
        recommendations.append(
            {
                "priority": "P3",
                "target": "homeostasis",
                "category": "exploration",
                "hypothesis": "Trigger a bounded idle daemon scan to surface initial epistemic tension targets.",
                "rationale": "No heartbeat cycles have been logged to map open ignorance domains.",
            }
        )
        return recommendations

    # 1. Recurring failure modes
    mode_counts: Counter[str] = Counter()
    mode_domains: dict[str, Counter[str]] = defaultdict(Counter)
    for item in failed:
        mode = item["failure_mode"] or item["status"]
        mode_counts[mode] += 1
        mode_domains[mode][item["domain"]] += 1

    ranked_modes = sorted(mode_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for mode, count in ranked_modes[:2]:
        top_domain = sorted(mode_domains[mode].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if mode == "overfit":
            recommendations.append(
                {
                    "priority": "P1",
                    "target": top_domain,
                    "category": "anti-overfit",
                    "hypothesis": (
                        f"Introduce stricter regularization and cross-slice validation for `{top_domain}` "
                        f"hypotheses before locked-set gating."
                    ),
                    "rationale": (
                        f"`overfit` recurred {count} time(s) (most frequently in `{top_domain}`), "
                        f"indicating dev-only gains that fail to generalize to the locked benchmark."
                    ),
                }
            )
        elif mode == "runtime_error" or "error" in mode.lower() or "crash" in mode.lower():
            recommendations.append(
                {
                    "priority": "P1",
                    "target": top_domain,
                    "category": "reliability",
                    "hypothesis": (
                        f"Add deterministic pre-flight schema and sandbox invariant checks for `{top_domain}` "
                        f"candidates prior to full evaluation."
                    ),
                    "rationale": (
                        f"`{mode}` caused {count} crashed/errored iteration(s), concentrated in `{top_domain}`."
                    ),
                }
            )
        else:
            recommendations.append(
                {
                    "priority": "P1",
                    "target": top_domain,
                    "category": "failure-mode-remediation",
                    "hypothesis": (
                        f"Design a targeted counter-hypothesis addressing `{mode}` in `{top_domain}` "
                        f"using smaller, isolated causal interventions."
                    ),
                    "rationale": (
                        f"`{mode}` is a recurring rejection mode ({count} occurrence(s)), centered on `{top_domain}`."
                    ),
                }
            )

    # 2. High-calibration-error domains
    domain_cal_errors: dict[str, list[float]] = defaultdict(list)
    domain_signed_errors: dict[str, list[float]] = defaultdict(list)
    for item in calibration_entries:
        if item["calibration_error"] is not None:
            domain_cal_errors[item["domain"]].append(item["calibration_error"])
        if item["signed_calibration_error"] is not None:
            domain_signed_errors[item["domain"]].append(item["signed_calibration_error"])

    if domain_cal_errors:
        domain_maes = sorted(
            (
                (dom, sum(errs) / len(errs), len(errs))
                for dom, errs in domain_cal_errors.items()
            ),
            key=lambda row: (-row[1], row[0]),
        )
        worst_domain, worst_mae, worst_n = domain_maes[0]
        threshold = mean_abs_cal_error if mean_abs_cal_error is not None else 0.0
        if worst_mae > 0.0 and (worst_mae >= threshold or worst_mae >= 0.03):
            signed_list = domain_signed_errors.get(worst_domain, [])
            bias_note = ""
            if signed_list:
                mean_signed = sum(signed_list) / len(signed_list)
                if mean_signed < -1e-6:
                    bias_note = " (predictions are systematically over-optimistic)"
                elif mean_signed > 1e-6:
                    bias_note = " (predictions are systematically conservative)"
            recommendations.append(
                {
                    "priority": "P2",
                    "target": worst_domain,
                    "category": "calibration",
                    "hypothesis": (
                        f"Recalibrate the orchestrator delta predictor on `{worst_domain}` using recent "
                        f"predicted-vs-actual residuals before allocating high-cost runs."
                    ),
                    "rationale": (
                        f"`{worst_domain}` exhibits the highest mean absolute calibration error "
                        f"({worst_mae:.4f} across {worst_n} sample(s)){bias_note}."
                    ),
                }
            )

    # 3. Compound on best accepted breakthrough
    if accepted:
        top_win = accepted[0]
        recommendations.append(
            {
                "priority": "P2",
                "target": top_win["domain"],
                "category": "compounding",
                "hypothesis": (
                    f"Run a focused ablation and follow-up extension of `{top_win['hypothesis']}` "
                    f"in `{top_win['domain']}` to isolate its highest-leverage mechanism."
                ),
                "rationale": (
                    f"Highest locked-set breakthrough so far ({_fmt_signed(top_win['locked_delta'])} locked delta, "
                    f"iteration {top_win['iteration']})."
                ),
            }
        )

    # 4. Epigenetic or homeostatic follow-up if needed
    if epigenetics_stats["evaluations"] > 0 and epigenetics_stats["best_gain_per_minute"] <= 0.0:
        recommendations.append(
            {
                "priority": "P3",
                "target": "epigenetics",
                "category": "meta-learning",
                "hypothesis": "Narrow epigenetic mutation scale and reset replay/learning-rate bounds to recover positive gain_per_minute.",
                "rationale": (
                    f"Best observed epigenetic fitness is {epigenetics_stats['best_gain_per_minute']:+.4f} "
                    f"gain/min across {epigenetics_stats['evaluations']} evaluation(s)."
                ),
            }
        )
    elif daemon_stats["runs"] > 0 and daemon_stats["latest_tension_after"] is not None and daemon_stats["latest_tension_after"] > 0.0:
        recommendations.append(
            {
                "priority": "P3",
                "target": "homeostasis",
                "category": "epistemic-tension",
                "hypothesis": "Schedule a targeted probe cycle for remaining high-tension nodes from the idle daemon.",
                "rationale": (
                    f"Residual epistemic tension remains at {daemon_stats['latest_tension_after']:.4f} "
                    f"after {daemon_stats['cycles_run']} daemon cycle(s)."
                ),
            }
        )

    # Ensure priorities are cleanly numbered P1..Pn in order
    for idx, rec in enumerate(recommendations, start=1):
        rec["priority"] = f"P{idx}"
    return recommendations


def generate_research_report(
    bundle_root: Path | str,
    *,
    title: str = "Soma Autonomous R&D Report",
    rsi_scores: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Synthesize campaign telemetry into an ApexLM-style Markdown research paper.

    Reads available telemetry from ``bundle_root``:
    - ``rsi/ledger.jsonl``
    - ``epigenetics/history.jsonl``
    - ``plasticity/heartbeat_log.jsonl``
    - ``epochs/journal.jsonl``

    Atomically writes ``REPORT.md`` (default ``<bundle_root>/rsi/REPORT.md``)
    and returns ``{"report_path": Path, "markdown": str, "stats": dict}``.
    """
    root = _resolve_root(bundle_root)
    report_path = Path(out_path) if out_path is not None else (root / "rsi" / "REPORT.md")

    raw_ledger = read_jsonl(root / "rsi" / "ledger.jsonl")
    raw_epigenetics = read_jsonl(root / "epigenetics" / "history.jsonl")
    raw_heartbeats = read_jsonl(root / "plasticity" / "heartbeat_log.jsonl")
    raw_journal = read_jsonl(root / "epochs" / "journal.jsonl")

    # ------------------------------------------------------------------ Ledger analysis
    entries = [_normalize_ledger_record(rec, idx + 1) for idx, rec in enumerate(raw_ledger)]
    accepted = [e for e in entries if e["status"] == "accepted"]
    overfit = [e for e in entries if e["status"] == "overfit"]
    errored = [e for e in entries if e["status"] == "error"]
    plain_rejected = [e for e in entries if e["status"] == "rejected"]
    failed = [e for e in entries if e["status"] != "accepted"]

    # Rank accepted breakthroughs by locked-set gain (descending), then dev delta, then iteration order
    accepted.sort(
        key=lambda e: (
            -(e["locked_delta"] if e["locked_delta"] is not None else float("-inf")),
            -(e["actual_dev_delta"] if e["actual_dev_delta"] is not None else float("-inf")),
            e["index"],
        )
    )

    iterations_run = len(entries)
    accepted_count = len(accepted)
    overfit_blocked_count = len(overfit)
    error_count = len(errored)
    rejected_count = len(failed)
    acceptance_rate = (accepted_count / iterations_run) if iterations_run > 0 else 0.0

    net_dev_delta = sum(e["actual_dev_delta"] for e in accepted if e["actual_dev_delta"] is not None)
    net_locked_delta = sum(e["locked_delta"] for e in accepted if e["locked_delta"] is not None)
    best_locked_gain = max(
        (e["locked_delta"] for e in accepted if e["locked_delta"] is not None),
        default=0.0,
    )

    # ------------------------------------------------------------------ Calibration analysis
    calibration_entries = [e for e in entries if e["calibration_error"] is not None]
    cal_errors = [float(e["calibration_error"]) for e in calibration_entries]
    signed_errors = [
        float(e["signed_calibration_error"])
        for e in calibration_entries
        if e["signed_calibration_error"] is not None
    ]

    mean_abs_cal_error = (sum(cal_errors) / len(cal_errors)) if cal_errors else None
    mean_signed_cal_error = (sum(signed_errors) / len(signed_errors)) if signed_errors else None

    early_mae: float | None = None
    late_mae: float | None = None
    calibration_trend = "insufficient_data"
    if len(cal_errors) >= 2:
        mid = len(cal_errors) // 2
        early_mae = sum(cal_errors[:mid]) / len(cal_errors[:mid])
        late_mae = sum(cal_errors[mid:]) / len(cal_errors[mid:])
        if late_mae < early_mae - 1e-6:
            calibration_trend = "improving"
        elif late_mae > early_mae + 1e-6:
            calibration_trend = "degrading"
        else:
            calibration_trend = "stable"

    # ------------------------------------------------------------------ Epigenetics analysis
    epi_gpms = [
        v for v in (_to_float(r.get("gain_per_minute")) for r in raw_epigenetics) if v is not None
    ]
    epi_gates_passed = sum(1 for r in raw_epigenetics if r.get("passed_gate") is True)
    epi_committed = sum(1 for r in raw_epigenetics if r.get("committed") is True)
    best_epi_record = (
        max(
            raw_epigenetics,
            key=lambda r: _to_float(r.get("gain_per_minute")) or float("-inf"),
        )
        if raw_epigenetics
        else None
    )
    epigenetics_stats: dict[str, Any] = {
        "evaluations": len(raw_epigenetics),
        "gates_passed": epi_gates_passed,
        "committed": epi_committed,
        "best_gain_per_minute": max(epi_gpms) if epi_gpms else 0.0,
        "mean_gain_per_minute": (sum(epi_gpms) / len(epi_gpms)) if epi_gpms else 0.0,
        "latest_gain_per_minute": epi_gpms[-1] if epi_gpms else 0.0,
        "best_genes": dict(best_epi_record.get("genes", {})) if best_epi_record else {},
    }

    # ------------------------------------------------------------------ Heartbeat / Daemon analysis
    daemon_cycles_run = sum(int(r.get("cycles_run", 0) or 0) for r in raw_heartbeats)
    daemon_discoveries = sum(int(r.get("total_discoveries", 0) or 0) for r in raw_heartbeats)
    homeostatic_runs = sum(
        1
        for r in raw_heartbeats
        if r.get("homeostatic") is True or str(r.get("status", "")).lower() == "homeostatic"
    )
    resolved_targets: list[str] = []
    seen_targets: set[str] = set()
    tension_reductions: list[float] = []
    latest_tension_after: float | None = None
    for r in raw_heartbeats:
        for t in r.get("resolved_targets", []) or []:
            ts = str(t)
            if ts and ts not in seen_targets:
                seen_targets.add(ts)
                resolved_targets.append(ts)
        tb = _to_float(r.get("tension_before"))
        ta = _to_float(r.get("tension_after"))
        if ta is not None:
            latest_tension_after = ta
        if tb is not None and ta is not None:
            tension_reductions.append(tb - ta)

    daemon_stats: dict[str, Any] = {
        "runs": len(raw_heartbeats),
        "cycles_run": daemon_cycles_run,
        "total_discoveries": daemon_discoveries,
        "homeostatic_runs": homeostatic_runs,
        "resolved_targets": resolved_targets,
        "mean_tension_reduction": (
            sum(tension_reductions) / len(tension_reductions) if tension_reductions else None
        ),
        "latest_tension_after": latest_tension_after,
    }

    # ------------------------------------------------------------------ Epoch journal analysis
    epoch_rollbacks = sum(1 for r in raw_journal if str(r.get("action", "")).lower() == "rollback")
    epoch_flips = sum(
        1
        for r in raw_journal
        if str(r.get("action", "")).lower() in {"commit", "flip", "promote"}
    )
    latest_epoch = raw_journal[-1].get("to") if raw_journal else None
    epoch_stats: dict[str, Any] = {
        "events": len(raw_journal),
        "flips": epoch_flips,
        "rollbacks": epoch_rollbacks,
        "latest_epoch": latest_epoch,
    }

    # ------------------------------------------------------------------ RSI Index & Next Hypotheses
    composite_rsi = _extract_composite_rsi(rsi_scores)
    recommendations = _synthesize_next_hypotheses(
        entries=entries,
        accepted=accepted,
        failed=failed,
        calibration_entries=calibration_entries,
        mean_abs_cal_error=mean_abs_cal_error,
        epigenetics_stats=epigenetics_stats,
        daemon_stats=daemon_stats,
    )

    stats: dict[str, Any] = {
        "iterations_run": iterations_run,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "plain_rejected_count": len(plain_rejected),
        "overfit_blocked_count": overfit_blocked_count,
        "error_count": error_count,
        "acceptance_rate": acceptance_rate,
        "net_dev_delta": net_dev_delta,
        "net_locked_delta": net_locked_delta,
        "best_locked_gain": best_locked_gain,
        "composite_rsi_index": composite_rsi,
        "rsi_scores": dict(rsi_scores) if rsi_scores is not None else None,
        "calibration": {
            "samples": len(calibration_entries),
            "mean_abs_error": mean_abs_cal_error,
            "mean_signed_error": mean_signed_cal_error,
            "early_mae": early_mae,
            "late_mae": late_mae,
            "trend": calibration_trend,
        },
        "epigenetics": epigenetics_stats,
        "daemon": daemon_stats,
        "epochs": epoch_stats,
        "recommended_next_hypotheses": recommendations,
    }

    # ------------------------------------------------------------------ Render Markdown
    generated_at = now()
    lines: list[str] = [
        f"# {title}",
        "",
        f"> **Generated:** `{generated_at}` | **Bundle:** `{root.name or str(root)}`"
        + (f" | **Active Epoch:** `{latest_epoch}`" if latest_epoch is not None else ""),
        "",
        "## 1. Abstract & Executive Scorecard",
        "",
    ]

    if iterations_run == 0:
        lines.append(
            "This report summarizes an initialized Soma bundle with no completed SIM iterations yet. "
            "All telemetry channels were inspected safely and baseline recommendations are provided below."
        )
    else:
        abstract = (
            f"Across **{iterations_run}** autonomous R&D iteration(s), Soma promoted "
            f"**{accepted_count}** breakthrough(s) ({_fmt_pct(acceptance_rate)} acceptance rate), "
            f"achieving a net **{_fmt_signed(net_dev_delta)}** dev delta and "
            f"**{_fmt_signed(net_locked_delta)}** locked-set delta while blocking "
            f"**{overfit_blocked_count}** overfit attempt(s) and containing "
            f"**{error_count}** errored run(s)."
        )
        if composite_rsi is not None:
            abstract += f" Composite RSI Index stands at **{composite_rsi:.4f}**."
        lines.append(abstract)

    lines.extend(
        [
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Iterations Run | {iterations_run} |",
            f"| Accepted Breakthroughs | {accepted_count} |",
            f"| Acceptance Rate | {_fmt_pct(acceptance_rate)} |",
            f"| Rejected / Failed Total | {rejected_count} |",
            f"| Overfit Attempts Blocked | {overfit_blocked_count} |",
            f"| Crashed / Errored Runs | {error_count} |",
            f"| Net Dev Delta (Accepted) | {_fmt_signed(net_dev_delta)} |",
            f"| Net Locked Delta (Accepted) | {_fmt_signed(net_locked_delta)} |",
            f"| Epoch Flips / Rollbacks | {epoch_flips} / {epoch_rollbacks} |",
        ]
    )
    if composite_rsi is not None:
        lines.append(f"| Composite RSI Index | {composite_rsi:.4f} |")
    if rsi_scores:
        for key in sorted(rsi_scores.keys()):
            if key in {"composite", "rsi_index", "index", "overall", "score"}:
                continue
            val = _to_float(rsi_scores[key])
            if val is not None:
                lines.append(f"| RSI Sub-Score: `{_md_cell(key)}` | {val:.4f} |")

    # Section 2: What Worked
    lines.extend(["", "## 2. What Worked (Accepted Breakthroughs)", ""])
    if not accepted:
        lines.append("_No promoted breakthroughs have been recorded in `rsi/ledger.jsonl` yet._")
    else:
        lines.extend(
            [
                "Promoted hypotheses ranked by locked-set gain:",
                "",
                "| Rank | Iter | Domain | Hypothesis | Dev Delta | Locked Delta |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rank, item in enumerate(accepted, start=1):
            lines.append(
                f"| {rank} | {_md_cell(item['iteration'])} | `{_md_cell(item['domain'])}` | "
                f"{_md_cell(item['hypothesis'])} | {_fmt_signed(item['actual_dev_delta'])} | "
                f"{_fmt_signed(item['locked_delta'])} |"
            )

    # Section 3: What Failed & Why
    lines.extend(["", "## 3. What Failed & Why (Rejected & Overfit Experiments)", ""])
    if not failed:
        lines.append("_No rejected, overfit, or crashed experiments recorded._")
    else:
        lines.extend(
            [
                "Recorded dead ends, overfit blocks, and execution errors (retained to prevent repeat trials):",
                "",
                "| Iter | Status | Domain | Hypothesis | Dev Delta | Locked Delta | Failure Mode / Reason |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in failed:
            reason_display = item["reason"]
            if item["failure_mode"] and item["failure_mode"] not in reason_display:
                reason_display = f"{item['failure_mode']}: {reason_display}" if reason_display else item["failure_mode"]
            lines.append(
                f"| {_md_cell(item['iteration'])} | `{_md_cell(item['status'])}` | `{_md_cell(item['domain'])}` | "
                f"{_md_cell(item['hypothesis'])} | {_fmt_signed(item['actual_dev_delta'])} | "
                f"{_fmt_signed(item['locked_delta'])} | {_md_cell(reason_display)} |"
            )

    # Section 4: Orchestrator Scientific Calibration
    lines.extend(["", "## 4. Orchestrator Scientific Calibration", ""])
    if not calibration_entries:
        lines.append(
            "_No calibration pairs (`predicted_dev_delta` vs `actual_dev_delta`) recorded yet._"
        )
    else:
        lines.extend(
            [
                f"- **Measured Iterations:** {len(calibration_entries)}",
                f"- **Mean Absolute Calibration Error (MAE):** {_fmt_float(mean_abs_cal_error)}",
                f"- **Mean Signed Error (Actual - Predicted):** {_fmt_signed(mean_signed_cal_error)}",
                f"- **Calibration Trend:** `{calibration_trend}`"
                + (
                    f" (early MAE `{early_mae:.4f}` -> late MAE `{late_mae:.4f}`)"
                    if early_mae is not None and late_mae is not None
                    else ""
                ),
                "",
                "| Iter | Domain | Predicted Dev Delta | Actual Dev Delta | Abs Calibration Error |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in calibration_entries:
            lines.append(
                f"| {_md_cell(item['iteration'])} | `{_md_cell(item['domain'])}` | "
                f"{_fmt_signed(item['predicted_dev_delta'])} | {_fmt_signed(item['actual_dev_delta'])} | "
                f"{_fmt_float(item['calibration_error'])} |"
            )

    # Section 5: Epigenetic & Homeostatic Dynamics
    lines.extend(["", "## 5. Epigenetic & Homeostatic Dynamics", ""])
    lines.append("### Epigenetic Sleep-Gene Fitness")
    if epigenetics_stats["evaluations"] == 0:
        lines.append("_No epigenetic evaluations recorded in `epigenetics/history.jsonl`._")
    else:
        lines.extend(
            [
                f"- **Evaluations:** {epigenetics_stats['evaluations']} "
                f"(gates passed: {epigenetics_stats['gates_passed']}, committed: {epigenetics_stats['committed']})",
                f"- **Best `gain_per_minute`:** {_fmt_signed(epigenetics_stats['best_gain_per_minute'])}",
                f"- **Mean `gain_per_minute`:** {_fmt_signed(epigenetics_stats['mean_gain_per_minute'])}",
                f"- **Latest `gain_per_minute`:** {_fmt_signed(epigenetics_stats['latest_gain_per_minute'])}",
            ]
        )
        if epigenetics_stats["best_genes"]:
            genes_summary = ", ".join(
                f"`{k}={v}`" for k, v in sorted(epigenetics_stats["best_genes"].items())
            )
            lines.append(f"- **Best Gene Profile:** {genes_summary}")

    lines.extend(["", "### Homeostatic Idle Daemon & Epoch Lineage"])
    if daemon_stats["runs"] == 0:
        lines.append("_No idle daemon heartbeats recorded in `plasticity/heartbeat_log.jsonl`._")
    else:
        lines.extend(
            [
                f"- **Heartbeat Runs:** {daemon_stats['runs']} "
                f"(homeostatic: {daemon_stats['homeostatic_runs']})",
                f"- **Total Daemon Cycles:** {daemon_stats['cycles_run']}",
                f"- **Total Discoveries:** {daemon_stats['total_discoveries']}",
                f"- **Mean Tension Reduction:** {_fmt_signed(daemon_stats['mean_tension_reduction'])}",
                f"- **Resolved Targets:** "
                + (
                    ", ".join(f"`{_md_cell(t)}`" for t in daemon_stats["resolved_targets"])
                    if daemon_stats["resolved_targets"]
                    else "_none_"
                ),
            ]
        )

    if epoch_stats["events"] == 0:
        lines.append("- **Epoch Journal:** _no epoch transitions recorded._")
    else:
        lines.append(
            f"- **Epoch Journal:** {epoch_stats['events']} event(s) "
            f"({epoch_stats['flips']} flip(s), {epoch_stats['rollbacks']} rollback(s), "
            f"latest epoch: `{epoch_stats['latest_epoch']}`)"
        )

    # Section 6: Recommended Next Hypotheses
    lines.extend(["", "## 6. Recommended Next Hypotheses", ""])
    for rec in recommendations:
        lines.append(
            f"1. **[{rec['priority']} | `{_md_cell(rec['target'])}` | {rec['category']}]** "
            f"{rec['hypothesis']}  "
        )
        lines.append(f"   - *Rationale:* {rec['rationale']}")

    lines.append("")
    markdown = "\n".join(lines)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(report_path, markdown)

    return {
        "report_path": report_path,
        "markdown": markdown,
        "stats": stats,
    }

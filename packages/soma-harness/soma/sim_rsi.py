# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 16: SIM Durable Experiment Ledger & Dual-Split Anti-Overfitting RSI Gate.

Provides three self-improvement primitives:
- :class:`SimExperimentRecord`: Structured record of a single RSI iteration,
  including hypothesis, diff summary, predicted vs actual dev delta, opaque
  locked score, calibration error, and promotion status.
- :class:`SimExperimentLedger`: Durable append-only JSONL ledger
  (``<bundle>/rsi/ledger.jsonl``) with orchestrator-safe context summaries and
  calibration / overfit-catch statistics.
- :class:`DualSplitRsiRunner`: Sandboxed dual-split RSI execution loop with
  workspace snapshotting and byte-for-byte atomic rollback (git-independent),
  strict path-traversal guards, opaque locked-split anti-overfitting promotion
  gate, and crash/timeout recovery.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .util import append_jsonl, atomic_write, now, read_jsonl

ExperimentStatus = Literal["accepted", "rejected", "error"]
_VALID_STATUSES: frozenset[str] = frozenset({"accepted", "rejected", "error"})


@dataclass
class SimExperimentRecord:
    """Single iteration record in the durable SIM RSI experiment ledger."""

    iteration: int
    ts: str
    status: str  # "accepted" | "rejected" | "error"
    failure_mode_targeted: str
    hypothesis: str
    diff_summary: str
    predicted_dev_delta: float
    actual_dev_score: float
    actual_dev_delta: float
    actual_locked_score: float
    calibration_error: float
    accepted: bool
    notes: str = ""

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; expected one of {sorted(_VALID_STATUSES)}"
            )
        self.iteration = int(self.iteration)
        self.predicted_dev_delta = float(self.predicted_dev_delta)
        self.actual_dev_score = float(self.actual_dev_score)
        self.actual_dev_delta = float(self.actual_dev_delta)
        self.actual_locked_score = float(self.actual_locked_score)
        self.calibration_error = float(self.calibration_error)
        self.accepted = bool(self.accepted)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimExperimentRecord:
        return cls(
            iteration=int(data["iteration"]),
            ts=str(data["ts"]),
            status=str(data["status"]),
            failure_mode_targeted=str(data.get("failure_mode_targeted", "")),
            hypothesis=str(data.get("hypothesis", "")),
            diff_summary=str(data.get("diff_summary", "")),
            predicted_dev_delta=float(data["predicted_dev_delta"]),
            actual_dev_score=float(data["actual_dev_score"]),
            actual_dev_delta=float(data["actual_dev_delta"]),
            actual_locked_score=float(data["actual_locked_score"]),
            calibration_error=float(data["calibration_error"]),
            accepted=bool(data["accepted"]),
            notes=str(data.get("notes", "")),
        )


@dataclass
class SimProposal:
    """Structured proposal returned by ``propose_fn``."""

    failure_mode_targeted: str = ""
    hypothesis: str = ""
    diff_summary: str = ""
    predicted_dev_delta: float = 0.0
    edits: dict[str, str | bytes | None] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def coerce(cls, raw: SimProposal | dict[str, Any]) -> SimProposal:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            return cls(
                failure_mode_targeted=str(raw.get("failure_mode_targeted", "")),
                hypothesis=str(raw.get("hypothesis", "")),
                diff_summary=str(raw.get("diff_summary", "")),
                predicted_dev_delta=float(raw.get("predicted_dev_delta", 0.0)),
                edits=dict(raw.get("edits", {}) or {}),
                notes=str(raw.get("notes", "")),
            )
        raise TypeError(
            f"Proposal must be SimProposal or dict, got {type(raw).__name__}"
        )


def _is_overfit_catch(record: SimExperimentRecord) -> bool:
    """Return True when a proposal improved dev but was rejected by the locked gate."""
    return (
        record.status == "rejected"
        and not record.accepted
        and record.actual_dev_delta > 0.0
    )


class SimExperimentLedger:
    """Durable append-only JSONL ledger for SIM RSI experiments."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, record: SimExperimentRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(self.path, record.to_dict())

    def read_all(self) -> list[SimExperimentRecord]:
        rows = read_jsonl(self.path)
        return [SimExperimentRecord.from_dict(row) for row in rows]

    def calibration_stats(self) -> dict[str, Any]:
        records = self.read_all()
        accepted_count = sum(1 for r in records if r.status == "accepted")
        rejected_count = sum(1 for r in records if r.status == "rejected")
        error_count = sum(1 for r in records if r.status == "error")
        overfit_catches = sum(1 for r in records if _is_overfit_catch(r))
        evaluated = [r for r in records if r.status in ("accepted", "rejected")]
        if evaluated:
            mean_abs_error = sum(r.calibration_error for r in evaluated) / len(evaluated)
        else:
            mean_abs_error = 0.0
        return {
            "mean_abs_error": float(mean_abs_error),
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "overfit_catches": overfit_catches,
            "error_count": error_count,
            "total_count": len(records),
        }

    def summary(self, max_entries: int = 15) -> str:
        """Render an orchestrator-safe summary of recent ledger entries.

        Deliberately omits ``actual_locked_score`` so the opaque locked split
        is never leaked into proposer context.
        """
        records = self.read_all()
        if not records:
            return "SIM Experiment Ledger: no prior experiments recorded."

        stats = self.calibration_stats()
        recent = records[-max_entries:] if max_entries > 0 else []
        lines = [
            (
                f"SIM Experiment Ledger ({stats['total_count']} total | "
                f"accepted={stats['accepted_count']} rejected={stats['rejected_count']} "
                f"errors={stats['error_count']} overfit_catches={stats['overfit_catches']} | "
                f"mean_cal_err={stats['mean_abs_error']:.4f})"
            )
        ]
        for rec in recent:
            overfit_tag = " [overfit]" if _is_overfit_catch(rec) else ""
            lines.append(
                f"- iter={rec.iteration} [{rec.status}{overfit_tag}] "
                f"target={rec.failure_mode_targeted!r} "
                f"dev={rec.actual_dev_score:.4f} (delta={rec.actual_dev_delta:+.4f}, "
                f"pred={rec.predicted_dev_delta:+.4f}, cal_err={rec.calibration_error:.4f}) "
                f"| hyp={rec.hypothesis} | diff={rec.diff_summary}"
                + (f" | notes={rec.notes}" if rec.notes else "")
            )
        return "\n".join(lines)


class _WorkspaceSnapshot:
    """Git-independent byte-for-byte snapshot & rollback of a workspace directory."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="soma_sim_rsi_snap_")
        self._backup_root = Path(self._tmpdir.name) / "snapshot"
        self._capture()

    def _capture(self) -> None:
        self._backup_root.mkdir(parents=True, exist_ok=True)
        for root, dirs, files in os.walk(self.workspace):
            # Never touch .git internals if workspace happens to be a git repo.
            if ".git" in dirs:
                dirs.remove(".git")
            rel_root = Path(root).relative_to(self.workspace)
            dest_dir = self._backup_root / rel_root
            dest_dir.mkdir(parents=True, exist_ok=True)
            for dname in dirs:
                (dest_dir / dname).mkdir(parents=True, exist_ok=True)
            for fname in files:
                src_file = Path(root) / fname
                dst_file = dest_dir / fname
                if src_file.is_symlink():
                    os.symlink(os.readlink(src_file), dst_file)
                else:
                    shutil.copy2(src_file, dst_file)

    def restore(self) -> None:
        """Restore ``workspace`` to match the snapshot byte-for-byte."""
        # 1. Remove files/symlinks/dirs not present in the snapshot (bottom-up).
        for root, dirs, files in os.walk(self.workspace, topdown=False):
            rel_root = Path(root).relative_to(self.workspace)
            if rel_root.parts and rel_root.parts[0] == ".git":
                continue
            snap_dir = self._backup_root / rel_root
            for fname in files:
                ws_file = Path(root) / fname
                snap_file = snap_dir / fname
                if not snap_file.exists() and not snap_file.is_symlink():
                    ws_file.unlink()
            for dname in dirs:
                if rel_root == Path(".") and dname == ".git":
                    continue
                ws_sub = Path(root) / dname
                snap_sub = snap_dir / dname
                if ws_sub.is_symlink():
                    if not snap_sub.is_symlink():
                        ws_sub.unlink()
                elif not snap_sub.is_dir():
                    shutil.rmtree(ws_sub)

        # 2. Restore directories and files from the snapshot.
        for root, dirs, files in os.walk(self._backup_root):
            rel_root = Path(root).relative_to(self._backup_root)
            ws_dir = self.workspace / rel_root
            ws_dir.mkdir(parents=True, exist_ok=True)
            for dname in dirs:
                (ws_dir / dname).mkdir(parents=True, exist_ok=True)
            for fname in files:
                snap_file = Path(root) / fname
                ws_file = ws_dir / fname
                if snap_file.is_symlink():
                    if ws_file.exists() or ws_file.is_symlink():
                        ws_file.unlink()
                    os.symlink(os.readlink(snap_file), ws_file)
                else:
                    raw = snap_file.read_bytes()
                    if (
                        ws_file.is_symlink()
                        or not ws_file.exists()
                        or ws_file.read_bytes() != raw
                    ):
                        if ws_file.is_symlink():
                            ws_file.unlink()
                        atomic_write(ws_file, raw)
                        shutil.copystat(snap_file, ws_file)

    def cleanup(self) -> None:
        self._tmpdir.cleanup()

    def __enter__(self) -> _WorkspaceSnapshot:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


class DualSplitRsiRunner:
    """Dual-split anti-overfitting RSI runner with durable ledger and atomic rollback."""

    def __init__(
        self,
        workspace: Path | str,
        ledger: SimExperimentLedger,
        *,
        dev_eval_fn: Callable[[Path], tuple[float, str]],
        locked_eval_fn: Callable[[Path], float],
        train_fn: Callable[[Path], Any] | None = None,
        min_locked_delta: float = 0.0,
    ) -> None:
        ws = Path(workspace).resolve()
        if not ws.is_dir():
            raise FileNotFoundError(f"Workspace directory does not exist: {ws}")
        self.workspace: Path = ws
        self.ledger: SimExperimentLedger = ledger
        self.dev_eval_fn = dev_eval_fn
        self.locked_eval_fn = locked_eval_fn
        self.train_fn = train_fn
        self.min_locked_delta = float(min_locked_delta)

    def resolve_safe_path(self, target_path: str | Path) -> Path:
        """Resolve ``target_path`` inside ``self.workspace`` or raise ``PermissionError``."""
        root = self.workspace.resolve()
        raw = Path(target_path)
        candidate = (root / raw).resolve() if not raw.is_absolute() else raw.resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise PermissionError(
                f"Path traversal blocked: {target_path!r} resolves outside workspace {root}"
            ) from exc
        if candidate == root:
            raise PermissionError(
                f"Refusing to modify workspace root directly: {target_path!r}"
            )
        return candidate

    def apply_edits(self, edits: dict[str, str | bytes | None]) -> list[Path]:
        """Validate all paths strictly within ``workspace`` and apply file edits."""
        # Validate every target path up front so a traversal attempt writes nothing.
        resolved_ops: list[tuple[Path, str | bytes | None]] = [
            (self.resolve_safe_path(rel_path), content)
            for rel_path, content in edits.items()
        ]
        touched: list[Path] = []
        for dst, content in resolved_ops:
            if content is None:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(dst, content)
            touched.append(dst)
        return touched

    def run(
        self,
        propose_fn: Callable[[dict[str, Any]], SimProposal | dict[str, Any] | None],
        *,
        max_iterations: int = 5,
    ) -> dict[str, Any]:
        """Execute up to ``max_iterations`` of dual-split gated RSI."""
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")

        baseline_dev_raw, best_diagnostics = self.dev_eval_fn(self.workspace)
        baseline_dev = float(baseline_dev_raw)
        baseline_locked = float(self.locked_eval_fn(self.workspace))

        best_dev = baseline_dev
        best_locked = baseline_locked

        accepted_iterations = 0
        rejected_iterations = 0
        overfit_catches = 0
        records: list[SimExperimentRecord] = []

        for iteration in range(1, int(max_iterations) + 1):
            with _WorkspaceSnapshot(self.workspace) as snapshot:
                # OPAQUE LOCKED SPLIT: never include locked score in proposer context.
                context: dict[str, Any] = {
                    "iteration": iteration,
                    "workspace": self.workspace,
                    "dev_score": best_dev,
                    "diagnostics": best_diagnostics,
                    "ledger_summary": self.ledger.summary(),
                }

                try:
                    raw_proposal = propose_fn(context)
                except PermissionError:
                    snapshot.restore()
                    raise

                if raw_proposal is None:
                    break

                proposal = SimProposal.coerce(raw_proposal)

                try:
                    if proposal.edits:
                        self.apply_edits(proposal.edits)
                except PermissionError as exc:
                    snapshot.restore()
                    err_record = SimExperimentRecord(
                        iteration=iteration,
                        ts=now(),
                        status="error",
                        failure_mode_targeted=proposal.failure_mode_targeted,
                        hypothesis=proposal.hypothesis,
                        diff_summary=proposal.diff_summary,
                        predicted_dev_delta=proposal.predicted_dev_delta,
                        actual_dev_score=best_dev,
                        actual_dev_delta=0.0,
                        actual_locked_score=best_locked,
                        calibration_error=abs(proposal.predicted_dev_delta - 0.0),
                        accepted=False,
                        notes=f"PermissionError: {exc}",
                    )
                    self.ledger.append(err_record)
                    records.append(err_record)
                    raise

                try:
                    if self.train_fn is not None:
                        self.train_fn(self.workspace)
                    new_dev_raw, new_diagnostics = self.dev_eval_fn(self.workspace)
                    new_dev = float(new_dev_raw)
                    new_locked = float(self.locked_eval_fn(self.workspace))
                except Exception as exc:
                    snapshot.restore()
                    err_record = SimExperimentRecord(
                        iteration=iteration,
                        ts=now(),
                        status="error",
                        failure_mode_targeted=proposal.failure_mode_targeted,
                        hypothesis=proposal.hypothesis,
                        diff_summary=proposal.diff_summary,
                        predicted_dev_delta=proposal.predicted_dev_delta,
                        actual_dev_score=best_dev,
                        actual_dev_delta=0.0,
                        actual_locked_score=best_locked,
                        calibration_error=abs(proposal.predicted_dev_delta - 0.0),
                        accepted=False,
                        notes=f"{type(exc).__name__}: {exc}",
                    )
                    self.ledger.append(err_record)
                    records.append(err_record)
                    continue

                actual_dev_delta = new_dev - best_dev
                calibration_error = abs(proposal.predicted_dev_delta - actual_dev_delta)
                dev_improved = new_dev > best_dev
                locked_ok = new_locked >= best_locked + self.min_locked_delta
                accepted = dev_improved and locked_ok

                if accepted:
                    status: ExperimentStatus = "accepted"
                    best_dev = new_dev
                    best_locked = new_locked
                    best_diagnostics = new_diagnostics
                    accepted_iterations += 1
                    notes = proposal.notes
                else:
                    status = "rejected"
                    snapshot.restore()
                    rejected_iterations += 1
                    if dev_improved and not locked_ok:
                        overfit_catches += 1
                        gate_note = "overfit_catch: dev improved but locked gate not met"
                    else:
                        gate_note = "rejected: dev score did not improve"
                    notes = (
                        f"{proposal.notes}; {gate_note}" if proposal.notes else gate_note
                    )

                record = SimExperimentRecord(
                    iteration=iteration,
                    ts=now(),
                    status=status,
                    failure_mode_targeted=proposal.failure_mode_targeted,
                    hypothesis=proposal.hypothesis,
                    diff_summary=proposal.diff_summary,
                    predicted_dev_delta=proposal.predicted_dev_delta,
                    actual_dev_score=new_dev,
                    actual_dev_delta=actual_dev_delta,
                    actual_locked_score=new_locked,
                    calibration_error=calibration_error,
                    accepted=accepted,
                    notes=notes,
                )
                self.ledger.append(record)
                records.append(record)

        evaluated = [r for r in records if r.status in ("accepted", "rejected")]
        mean_calibration_error = (
            sum(r.calibration_error for r in evaluated) / len(evaluated)
            if evaluated
            else 0.0
        )

        return {
            "baseline_dev": baseline_dev,
            "baseline_locked": baseline_locked,
            "final_dev": best_dev,
            "final_locked": best_locked,
            "accepted_iterations": accepted_iterations,
            "rejected_iterations": rejected_iterations,
            "overfit_catches": overfit_catches,
            "mean_calibration_error": float(mean_calibration_error),
            "records": records,
        }

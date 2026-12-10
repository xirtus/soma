# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 16: SIM Durable Experiment Ledger & Dual-Split Anti-Overfitting RSI Gate."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from soma.sim_rsi import (
    DualSplitRsiRunner,
    SimExperimentLedger,
    SimExperimentRecord,
    SimProposal,
)


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "policy.json").write_text(
        json.dumps({"dev": 0.50, "locked": 0.50, "version": "v0"}),
        encoding="utf-8",
    )
    (ws / "weights.bin").write_bytes(b"\x00\x01\x02\x03baseline\xff")
    return ws


def _read_scores(workspace: Path) -> dict[str, Any]:
    return json.loads((workspace / "policy.json").read_text(encoding="utf-8"))


def _dev_eval(workspace: Path) -> tuple[float, str]:
    data = _read_scores(workspace)
    score = float(data["dev"])
    return score, f"version={data.get('version')} dev={score:.2f}"


def _locked_eval(workspace: Path) -> float:
    data = _read_scores(workspace)
    return float(data["locked"])


def test_genuine_improvement_promotes_and_persists_ledger(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    ledger_path = tmp_path / "bundle" / "rsi" / "ledger.jsonl"
    ledger = SimExperimentLedger(ledger_path)

    seen_contexts: list[dict[str, Any]] = []

    def propose(ctx: dict[str, Any]) -> SimProposal | None:
        seen_contexts.append(dict(ctx))
        it = ctx["iteration"]
        if it == 1:
            return SimProposal(
                failure_mode_targeted="math_reasoning",
                hypothesis="Add step-by-step verification",
                diff_summary="policy v0 -> v1",
                predicted_dev_delta=0.20,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.72, "locked": 0.68, "version": "v1"}
                    ),
                    "notes/changelog.txt": "promoted v1\n",
                },
            )
        if it == 2:
            return SimProposal(
                failure_mode_targeted="edge_cases",
                hypothesis="Handle empty input cleanly",
                diff_summary="policy v1 -> v2",
                predicted_dev_delta=0.10,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.80, "locked": 0.75, "version": "v2"}
                    )
                },
            )
        return None

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    result = runner.run(propose, max_iterations=3)

    assert result["baseline_dev"] == pytest.approx(0.50)
    assert result["baseline_locked"] == pytest.approx(0.50)
    assert result["final_dev"] == pytest.approx(0.80)
    assert result["final_locked"] == pytest.approx(0.75)
    assert result["accepted_iterations"] == 2
    assert result["rejected_iterations"] == 0
    assert result["overfit_catches"] == 0
    assert len(result["records"]) == 2

    # Workspace retains promoted files.
    assert _read_scores(ws)["version"] == "v2"
    assert (ws / "notes" / "changelog.txt").read_text(encoding="utf-8") == "promoted v1\n"

    # Opaque locked split is NEVER exposed to proposer context or ledger summary.
    for ctx in seen_contexts:
        assert "locked" not in " ".join(ctx.keys()).lower()
        assert "0.68" not in ctx["ledger_summary"]
        assert "0.75" not in ctx["ledger_summary"]

    # Durable JSONL persistence across fresh ledger instance.
    reloaded = SimExperimentLedger(ledger_path)
    records = reloaded.read_all()
    assert len(records) == 2
    assert all(isinstance(r, SimExperimentRecord) for r in records)
    assert records[0].accepted is True
    assert records[0].status == "accepted"
    assert records[0].actual_dev_score == pytest.approx(0.72)
    assert records[0].actual_dev_delta == pytest.approx(0.22)
    assert records[0].actual_locked_score == pytest.approx(0.68)
    assert records[1].actual_dev_score == pytest.approx(0.80)
    assert records[1].actual_dev_delta == pytest.approx(0.08)

    stats = reloaded.calibration_stats()
    assert stats["accepted_count"] == 2
    assert stats["rejected_count"] == 0
    assert stats["overfit_catches"] == 0
    # iter 1 err: |0.20 - 0.22| = 0.02; iter 2 err: |0.10 - 0.08| = 0.02 -> mean 0.02
    assert stats["mean_abs_error"] == pytest.approx(0.02)
    assert result["mean_calibration_error"] == pytest.approx(0.02)

    summary = reloaded.summary(max_entries=10)
    assert "iter=1 [accepted]" in summary
    assert "iter=2 [accepted]" in summary
    assert "0.68" not in summary
    assert "0.75" not in summary


def test_anti_overfitting_gate_rejects_and_rolls_back_byte_for_byte(
    tmp_path: Path,
) -> None:
    ws = _make_workspace(tmp_path)
    # Also simulate a .git directory to confirm rollback works with git present too.
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    orig_policy_bytes = (ws / "policy.json").read_bytes()
    orig_weights_bytes = (ws / "weights.bin").read_bytes()

    ledger = SimExperimentLedger(tmp_path / "bundle" / "rsi" / "ledger.jsonl")

    def propose(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "failure_mode_targeted": "dev_memorization",
            "hypothesis": "Hardcode dev benchmark patterns",
            "diff_summary": "overfit dev 0.50 -> 0.85, locked 0.50 -> 0.40",
            "predicted_dev_delta": 0.35,
            "edits": {
                "policy.json": json.dumps(
                    {"dev": 0.85, "locked": 0.40, "version": "overfit"}
                ),
                "weights.bin": b"\xff\xfe\xfdoverfit_weights",
                "junk/spurious.txt": "should be deleted on rollback",
            },
        }

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    result = runner.run(propose, max_iterations=1)

    assert result["baseline_dev"] == pytest.approx(0.50)
    assert result["baseline_locked"] == pytest.approx(0.50)
    assert result["final_dev"] == pytest.approx(0.50)
    assert result["final_locked"] == pytest.approx(0.50)
    assert result["accepted_iterations"] == 0
    assert result["rejected_iterations"] == 1
    assert result["overfit_catches"] == 1

    # Byte-for-byte rollback verified, extra files/dirs removed, .git untouched.
    assert (ws / "policy.json").read_bytes() == orig_policy_bytes
    assert (ws / "weights.bin").read_bytes() == orig_weights_bytes
    assert not (ws / "junk").exists()
    assert (ws / ".git" / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"

    records = ledger.read_all()
    assert len(records) == 1
    rec = records[0]
    assert rec.status == "rejected"
    assert rec.accepted is False
    assert rec.actual_dev_score == pytest.approx(0.85)
    assert rec.actual_dev_delta == pytest.approx(0.35)
    assert rec.actual_locked_score == pytest.approx(0.40)
    assert rec.calibration_error == pytest.approx(0.0)

    stats = ledger.calibration_stats()
    assert stats["overfit_catches"] == 1
    assert stats["rejected_count"] == 1
    assert stats["accepted_count"] == 0


def test_min_locked_delta_gate_rejects_insufficient_locked_gain(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    ledger = SimExperimentLedger(tmp_path / "ledger.jsonl")

    def propose(ctx: dict[str, Any]) -> SimProposal:
        return SimProposal(
            failure_mode_targeted="generalization",
            hypothesis="Small locked gain below min_locked_delta",
            diff_summary="dev +0.20, locked +0.01",
            predicted_dev_delta=0.20,
            edits={
                "policy.json": json.dumps(
                    {"dev": 0.70, "locked": 0.51, "version": "tiny_locked"}
                )
            },
        )

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
        min_locked_delta=0.05,
    )
    result = runner.run(propose, max_iterations=1)

    assert result["accepted_iterations"] == 0
    assert result["rejected_iterations"] == 1
    assert result["overfit_catches"] == 1
    assert _read_scores(ws)["version"] == "v0"


def test_path_traversal_attack_blocked_with_permission_error(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    orig_policy_bytes = (ws / "policy.json").read_bytes()
    escape_target = tmp_path / "escape.txt"
    ledger = SimExperimentLedger(tmp_path / "ledger.jsonl")

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )

    # 1. Direct relative traversal via run()
    def malicious_propose(ctx: dict[str, Any]) -> SimProposal:
        return SimProposal(
            failure_mode_targeted="escape",
            hypothesis="Write outside workspace",
            diff_summary="touch ../escape.txt",
            predicted_dev_delta=0.1,
            edits={
                "policy.json": json.dumps({"dev": 0.99, "locked": 0.99}),
                "../escape.txt": "pwned",
            },
        )

    with pytest.raises(PermissionError):
        runner.run(malicious_propose, max_iterations=1)

    assert not escape_target.exists()
    assert (ws / "policy.json").read_bytes() == orig_policy_bytes

    # 2. Absolute path outside workspace
    with pytest.raises(PermissionError):
        runner.apply_edits({str(tmp_path / "abs_escape.txt"): "pwned"})
    assert not (tmp_path / "abs_escape.txt").exists()

    # 3. Symlink inside workspace pointing outside workspace
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("safe", encoding="utf-8")
    symlink_path = ws / "link_out.txt"
    symlink_path.symlink_to(outside_file)
    with pytest.raises(PermissionError):
        runner.apply_edits({"link_out.txt": "overwritten"})
    assert outside_file.read_text(encoding="utf-8") == "safe"


def test_crash_and_timeout_during_train_fn_rolls_back_and_records_error(
    tmp_path: Path,
) -> None:
    ws = _make_workspace(tmp_path)
    orig_policy_bytes = (ws / "policy.json").read_bytes()
    orig_weights_bytes = (ws / "weights.bin").read_bytes()
    ledger = SimExperimentLedger(tmp_path / "ledger.jsonl")

    train_calls = 0

    def flaky_train(workspace: Path) -> None:
        nonlocal train_calls
        train_calls += 1
        if train_calls == 1:
            # Mutate workspace before crashing to verify full rollback.
            (workspace / "weights.bin").write_bytes(b"corrupted_partial_ckpt")
            (workspace / "partial.tmp").write_text("half-written", encoding="utf-8")
            raise TimeoutError("training exceeded 60s budget")

    def propose(ctx: dict[str, Any]) -> SimProposal:
        if ctx["iteration"] == 1:
            return SimProposal(
                failure_mode_targeted="slow_kernel",
                hypothesis="Heavy training step that times out",
                diff_summary="policy -> timeout_v1",
                predicted_dev_delta=0.15,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.90, "locked": 0.90, "version": "timeout_v1"}
                    )
                },
            )
        return SimProposal(
            failure_mode_targeted="fast_fix",
            hypothesis="Lightweight fix after recovery",
            diff_summary="policy -> recovered_v2",
            predicted_dev_delta=0.10,
            edits={
                "policy.json": json.dumps(
                    {"dev": 0.62, "locked": 0.58, "version": "recovered_v2"}
                )
            },
        )

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
        train_fn=flaky_train,
    )
    result = runner.run(propose, max_iterations=2)

    assert len(result["records"]) == 2

    # Iteration 1 failed with TimeoutError and rolled back cleanly.
    r1 = result["records"][0]
    assert r1.status == "error"
    assert r1.accepted is False
    assert "TimeoutError" in r1.notes
    assert not (ws / "partial.tmp").exists()
    assert (ws / "weights.bin").read_bytes() == orig_weights_bytes

    # Iteration 2 recovered from clean baseline and succeeded.
    r2 = result["records"][1]
    assert r2.status == "accepted"
    assert r2.accepted is True
    assert result["final_dev"] == pytest.approx(0.62)
    assert result["final_locked"] == pytest.approx(0.58)
    assert result["accepted_iterations"] == 1
    assert result["rejected_iterations"] == 0
    assert _read_scores(ws)["version"] == "recovered_v2"
    assert orig_policy_bytes != (ws / "policy.json").read_bytes()


def test_calibration_error_tracking_across_iterations(tmp_path: Path) -> None:
    ws = _make_workspace(tmp_path)
    ledger = SimExperimentLedger(tmp_path / "ledger.jsonl")

    proposals = [
        # iter 1: predicted +0.30, actual +0.10 (0.50 -> 0.60) => cal_err = 0.20 (accepted)
        SimProposal(
            failure_mode_targeted="f1",
            hypothesis="h1",
            diff_summary="d1",
            predicted_dev_delta=0.30,
            edits={"policy.json": json.dumps({"dev": 0.60, "locked": 0.55})},
        ),
        # iter 2: predicted +0.10, actual -0.05 (0.60 -> 0.55) => cal_err = 0.15 (rejected, dev drop)
        SimProposal(
            failure_mode_targeted="f2",
            hypothesis="h2",
            diff_summary="d2",
            predicted_dev_delta=0.10,
            edits={"policy.json": json.dumps({"dev": 0.55, "locked": 0.55})},
        ),
        # iter 3: predicted +0.20, actual +0.25 (0.60 -> 0.85, locked drops 0.55 -> 0.45)
        #         => cal_err = 0.05 (rejected, overfit catch)
        SimProposal(
            failure_mode_targeted="f3",
            hypothesis="h3",
            diff_summary="d3",
            predicted_dev_delta=0.20,
            edits={"policy.json": json.dumps({"dev": 0.85, "locked": 0.45})},
        ),
    ]

    runner = DualSplitRsiRunner(
        ws,
        ledger,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    result = runner.run(lambda ctx: proposals[ctx["iteration"] - 1], max_iterations=3)

    recs = result["records"]
    assert recs[0].calibration_error == pytest.approx(0.20)
    assert recs[1].calibration_error == pytest.approx(0.15)
    assert recs[2].calibration_error == pytest.approx(0.05)

    expected_mae = (0.20 + 0.15 + 0.05) / 3.0
    assert result["mean_calibration_error"] == pytest.approx(expected_mae)
    assert result["accepted_iterations"] == 1
    assert result["rejected_iterations"] == 2
    assert result["overfit_catches"] == 1

    stats = ledger.calibration_stats()
    assert stats["mean_abs_error"] == pytest.approx(expected_mae)
    assert stats["accepted_count"] == 1
    assert stats["rejected_count"] == 2
    assert stats["overfit_catches"] == 1

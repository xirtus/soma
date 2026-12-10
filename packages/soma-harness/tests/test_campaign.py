# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 31: Autonomous ApexLM-Class R&D Campaign Orchestrator Tests."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from soma import Bundle
from soma.campaign import CampaignBudget, CampaignRunner
from soma.critic import WorldModelCritic
from soma.dream_rsi import DreamTrajectoryBank
from soma.epigenetics import EpigeneticScaffold
from soma.sim_rsi import SimExperimentLedger, SimProposal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _good_mmio_patch(fn_name: str, reg_offset: str) -> str:
    return (
        f"pub fn {fn_name}(base: usize) -> Result<u32, &'static str> {{\n"
        f'    if base == 0 {{ return Err("null base"); }}\n'
        f"    let addr = (base + {reg_offset}) as *const u32;\n"
        f"    let val = unsafe {{ core::ptr::read_volatile(addr) }};\n"
        f"    Ok(val)\n"
        f"}}\n"
        f"#[test]\n"
        f"fn test_{fn_name}_null() {{\n"
        f'    assert_eq!({fn_name}(0), Err("null base"));\n'
        f"}}\n"
    )


def _broken_mmio_patch(fn_name: str, reg_offset: str) -> str:
    return (
        f"pub fn {fn_name}(base: usize) -> Result<u32, &'static str> {{\n"
        f"    let addr = (base + {reg_offset}) as *const u32;\n"
        f"    let val = *addr; // MISSING_UNSAFE_VOLATILE\n"
        f"    todo!()\n"
    )


def _helpful_mmio_fix(prompt: str, response: str) -> tuple[str, str]:
    if "MISSING_UNSAFE_VOLATILE" not in response and "todo!()" not in response:
        return prompt, response
    m_fn = re.search(r"pub fn (\w+)\(", response)
    m_off = re.search(r"base \+ (0x[0-9a-fA-F]+)", response)
    fn_name = m_fn.group(1) if m_fn else "read_reg"
    offset = m_off.group(1) if m_off else "0x00"
    return prompt, _good_mmio_patch(fn_name, offset)


def _regressive_mmio_corrupt(prompt: str, response: str) -> tuple[str, str]:
    m_fn = re.search(r"pub fn (\w+)\(", response)
    m_off = re.search(r"base \+ (0x[0-9a-fA-F]+)", response)
    fn_name = m_fn.group(1) if m_fn else "read_reg"
    offset = m_off.group(1) if m_off else "0x00"
    return prompt, _broken_mmio_patch(fn_name, offset)


def _setup_dream_critic_and_bank(bundle_root: Path) -> WorldModelCritic:
    specs = [
        ("read_status", "0x00"),
        ("read_ctrl", "0x04"),
        ("read_irq", "0x08"),
        ("read_fifo", "0x0c"),
        ("read_dma", "0x10"),
        ("read_clk", "0x14"),
        ("read_gpio", "0x18"),
        ("read_uart", "0x1c"),
    ]
    cal_examples: list[dict[str, Any]] = []
    for fn_name, offset in specs:
        prompt = (
            f"Write a safe Rust MMIO helper `{fn_name}` reading a 32-bit register at "
            f"offset {offset} using `unsafe {{ core::ptr::read_volatile(...) }}` with a unit test."
        )
        cal_examples.append(
            {
                "prompt": prompt,
                "candidate": _good_mmio_patch(fn_name, offset),
                "passed": True,
                "failure_mode": "clean",
            }
        )
        cal_examples.append(
            {
                "prompt": prompt,
                "candidate": _broken_mmio_patch(fn_name, offset),
                "passed": False,
                "failure_mode": "compile_error",
            }
        )

    critic = WorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=42)
    cal_stats = critic.calibrate(cal_examples, epochs=60, lr=0.08, seed=42)
    assert cal_stats["accuracy"] >= 0.95

    bank = DreamTrajectoryBank.for_bundle(bundle_root)
    for idx, (fn_name, offset) in enumerate(specs[:4]):
        prompt = (
            f"Write a safe Rust MMIO helper `{fn_name}` reading a 32-bit register at "
            f"offset {offset} using `unsafe {{ core::ptr::read_volatile(...) }}` with a unit test."
        )
        bank.add(
            task_id=f"win-{idx}",
            prompt=prompt,
            response=_good_mmio_patch(fn_name, offset),
            passed=True,
            failure_mode="clean",
            domain="rust_mmio",
        )
    for idx, (fn_name, offset) in enumerate(specs[4:]):
        prompt = (
            f"Write a safe Rust MMIO helper `{fn_name}` reading a 32-bit register at "
            f"offset {offset} using `unsafe {{ core::ptr::read_volatile(...) }}` with a unit test."
        )
        bank.add(
            task_id=f"fail-{idx}",
            prompt=prompt,
            response=_broken_mmio_patch(fn_name, offset),
            passed=False,
            failure_mode="compile_error",
            domain="rust_mmio",
        )
    return critic


def _make_judge_dataset(n_per_class: int, offset: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for i in range(n_per_class):
        k = i + offset
        examples.append(
            {
                "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
                "candidate": (
                    f"pub fn func_{k}(input: &[u8]) -> Result<usize, &'static str> {{\n"
                    f'    if input.is_empty() {{ return Err("empty"); }}\n'
                    f"    Ok(input.len() + {k % 7})\n"
                    f"}}\n"
                    f"#[test]\n"
                    f'fn test_func_{k}() {{ assert_eq!(func_{k}(b"abc").ok(), Some({3 + (k % 7)})); }}\n'
                ),
                "ground_truth_passed": True,
                "passed": True,
                "failure_mode": "clean",
                "handbook_hits": 2,
            }
        )
        examples.append(
            {
                "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
                "candidate": (
                    f"pub fn func_{k}(input: &[u8]) -> usize {{\n"
                    f"    unsafe {{ loop {{ let _ = input.get(0).unwrap(); todo!() }}\n"
                ),
                "ground_truth_passed": False,
                "passed": False,
                "failure_mode": "compile_error",
                "handbook_hits": 0,
            }
        )
    return examples


def _make_policy_workspace(tmp_path: Path, name: str = "workspace") -> Path:
    ws = tmp_path / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "policy.json").write_text(
        json.dumps({"dev": 0.50, "locked": 0.50, "version": "v0"}),
        encoding="utf-8",
    )
    return ws


def _dev_eval(workspace: Path) -> tuple[float, str]:
    data = json.loads((workspace / "policy.json").read_text(encoding="utf-8"))
    return float(data["dev"]), f"version={data['version']} dev={data['dev']:.2f}"


def _locked_eval(workspace: Path) -> float:
    data = json.loads((workspace / "policy.json").read_text(encoding="utf-8"))
    return float(data["locked"])


# ---------------------------------------------------------------------------
# 1. Full Multi-Iteration Autonomous Campaign E2E
# ---------------------------------------------------------------------------


def test_full_autonomous_campaign_e2e(tmp_path: Path) -> None:
    """Exercise all 5 waves inside CampaignRunner with genuine wins + overfit catch."""
    bundle = Bundle.init(
        tmp_path / "campaign_e2e.soma",
        name="soma-wave31-campaign",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "b" * 64},
    )
    ws = _make_policy_workspace(tmp_path)

    # Wave 17 Dream-RSI bank + critic
    dream_critic = _setup_dream_critic_and_bank(bundle.root)

    # Wave 18 Judge-Harness critic (intentionally slightly under-calibrated on negatives)
    judge_critic = WorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=7)
    base_examples = _make_judge_dataset(n_per_class=20, offset=0)
    pos_examples = [ex for ex in base_examples if ex["passed"]]
    neg_examples = [ex for ex in base_examples if not ex["passed"]][:1]
    judge_critic.calibrate(pos_examples + neg_examples, epochs=4, lr=0.02, seed=7)

    judge_dev = _make_judge_dataset(n_per_class=16, offset=100)
    judge_locked = _make_judge_dataset(n_per_class=16, offset=200)

    train_calls: list[str] = []
    seen_contexts: list[dict[str, Any]] = []

    def train_fn(workspace: Path) -> None:
        data = json.loads((workspace / "policy.json").read_text(encoding="utf-8"))
        train_calls.append(str(data["version"]))

    def propose_fn(ctx: dict[str, Any]) -> SimProposal | None:
        seen_contexts.append(dict(ctx))
        # Ensure opaque locked split is never leaked into proposer context
        assert "locked_score" not in ctx
        assert "actual_locked_score" not in ctx
        assert "epigenetic_genes" in ctx
        assert ctx["dream_approved"] == ["winning_mmio_volatile_fix"]

        it = ctx["iteration"]
        if it == 1:
            return SimProposal(
                failure_mode_targeted="rust_mmio",
                hypothesis="Promote dream-screened volatile MMIO transform",
                diff_summary="policy v0 -> v1 (genuine volatile fix)",
                predicted_dev_delta=0.20,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.72, "locked": 0.70, "version": "v1"}
                    ),
                },
            )
        if it == 2:
            return SimProposal(
                failure_mode_targeted="rust_mmio",
                hypothesis="Hardcode dev register offsets into prompt prefix",
                diff_summary="policy v1 -> v2-overfit (overfit attempt)",
                predicted_dev_delta=0.15,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.90, "locked": 0.58, "version": "v2-overfit"}
                    ),
                },
            )
        if it == 3:
            return SimProposal(
                failure_mode_targeted="rust_mmio",
                hypothesis="Add null-pointer guard + alignment check for MMIO helpers",
                diff_summary="policy v1 -> v3 (genuine safety improvement)",
                predicted_dev_delta=0.12,
                edits={
                    "policy.json": json.dumps(
                        {"dev": 0.86, "locked": 0.84, "version": "v3"}
                    ),
                },
            )
        return None

    budget = CampaignBudget(
        max_iterations=5, max_wall_s=60.0, require_dream_screen=True
    )
    runner = CampaignRunner(
        bundle,
        ws,
        budget=budget,
        critic=dream_critic,
        judge_critic=judge_critic,
        title="Wave 31 Autonomous Campaign E2E Report",
        seed=13,
    )

    result = runner.run(
        propose_fn,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
        train_fn=train_fn,
        dream_candidates={
            "regressive_corrupt_mmio": _regressive_mmio_corrupt,
            "winning_mmio_volatile_fix": _helpful_mmio_fix,
        },
        judge_dev=judge_dev,
        judge_locked=judge_locked,
        extra_rsi_metrics={
            "holographic_compression": 16.0,
            "epistemic_autonomy": 0.88,
        },
    )

    # Top-level contract keys
    assert set(result.keys()) == {
        "campaign_status",
        "rsi_index",
        "sim_summary",
        "dream_summary",
        "judge_summary",
        "report_path",
        "elapsed_s",
    }
    assert result["campaign_status"] == "completed"
    assert result["elapsed_s"] > 0.0

    # Dream-RSI summary
    dream = result["dream_summary"]
    assert dream["ran"] is True
    assert dream["winner"] == "winning_mmio_volatile_fix"
    assert dream["approved_names"] == ["winning_mmio_volatile_fix"]
    assert dream["rejected_names"] == ["regressive_corrupt_mmio"]
    assert dream["results"]["winning_mmio_volatile_fix"]["fixed_failures"] == 4
    assert dream["results"]["winning_mmio_volatile_fix"]["broken_wins"] == 0
    assert dream["results"]["regressive_corrupt_mmio"]["passed_screen"] is False

    # SIM dual-split summary & rollback verification
    sim = result["sim_summary"]
    assert sim["iterations_run"] == 3
    assert sim["accepted_iterations"] == 2
    assert sim["rejected_iterations"] == 1
    assert sim["overfit_catches"] == 1
    assert sim["baseline_dev"] == pytest.approx(0.50)
    assert sim["baseline_locked"] == pytest.approx(0.50)
    assert sim["final_dev"] == pytest.approx(0.86)
    assert sim["final_locked"] == pytest.approx(0.84)
    assert train_calls == ["v1", "v2-overfit", "v3"]

    # Workspace reflects v3 (v2-overfit was rolled back before v3 applied)
    persisted = json.loads((ws / "policy.json").read_text(encoding="utf-8"))
    assert persisted["version"] == "v3"

    # Durable ledger
    ledger_records = SimExperimentLedger(bundle.root / "rsi" / "ledger.jsonl").read_all()
    assert len(ledger_records) == 3
    assert [r.status for r in ledger_records] == ["accepted", "rejected", "accepted"]

    # Epigenetic scaffold updates
    epi = EpigeneticScaffold(bundle.root)
    epi_history = epi.history()
    assert len(epi_history) == 3
    assert epi_history[0]["passed_gate"] is True
    assert epi_history[0]["committed"] is True
    assert epi_history[1]["passed_gate"] is False
    assert epi_history[1]["committed"] is False
    assert epi.active_baseline() > 0.0
    assert int(epi.load_scaffold()["generation"]) >= 1
    assert sim["epigenetics"]["evaluations_this_run"] == 3
    assert sim["epigenetics"]["committed_this_run"] >= 1

    # Judge-Harness optimization summary
    judge = result["judge_summary"]
    assert judge["ran"] is True
    assert judge["dev_kappa_after"] > judge["dev_kappa_before"]
    assert judge["locked_kappa_after"] > judge["locked_kappa_before"]
    assert judge["improved_on_locked"] is True

    # 4-Pillar SomaRsiIndex & persisted rsi_index.json
    rsi_index = result["rsi_index"]
    assert 0.0 < rsi_index["composite_index"] <= 100.0
    assert set(rsi_index["pillars"].keys()) == {
        "post_training_craft",
        "judge_harness",
        "holographic_compression",
        "epistemic_autonomy",
    }
    assert rsi_index["pillars"]["post_training_craft"]["raw"] == pytest.approx(0.84)
    assert rsi_index["pillars"]["judge_harness"]["raw"] == pytest.approx(
        judge["locked_kappa_after"]
    )
    assert rsi_index["pillars"]["holographic_compression"]["raw"] == pytest.approx(16.0)
    assert rsi_index["pillars"]["epistemic_autonomy"]["raw"] == pytest.approx(0.88)

    rsi_index_path = bundle.root / "rsi" / "rsi_index.json"
    assert rsi_index_path.is_file()
    saved_rsi = json.loads(rsi_index_path.read_text(encoding="utf-8"))
    assert saved_rsi["composite_index"] == pytest.approx(rsi_index["composite_index"])

    # REPORT.md artifact
    report_path = Path(result["report_path"])
    assert report_path == bundle.root / "rsi" / "REPORT.md"
    assert report_path.is_file()
    md = report_path.read_text(encoding="utf-8")
    assert "# Wave 31 Autonomous Campaign E2E Report" in md
    assert "## 1. Abstract & Executive Scorecard" in md
    assert "## 2. What Worked (Accepted Breakthroughs)" in md
    assert "## 3. What Failed & Why (Rejected & Overfit Experiments)" in md
    assert "## 4. Orchestrator Scientific Calibration" in md
    assert "## 5. Epigenetic & Homeostatic Dynamics" in md
    assert "## 6. Recommended Next Hypotheses" in md
    assert "Promote dream-screened volatile MMIO transform" in md
    assert "Hardcode dev register offsets into prompt prefix" in md
    assert "Composite RSI Index" in md

    # Resumable state persisted
    state = runner.load_state()
    assert state["runs_completed"] == 1
    assert state["total_iterations"] == 3
    assert state["last_status"] == "completed"


# ---------------------------------------------------------------------------
# 2. Budget Guardrails & Dream-RSI Gate
# ---------------------------------------------------------------------------


def test_campaign_budget_validation() -> None:
    with pytest.raises(ValueError, match="max_iterations"):
        CampaignBudget(max_iterations=0)
    with pytest.raises(ValueError, match="max_wall_s"):
        CampaignBudget(max_wall_s=0.0)


def test_campaign_max_iterations_cap(tmp_path: Path) -> None:
    bundle = Bundle.init(
        tmp_path / "cap_iter.soma",
        name="soma-cap-iter",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "c" * 64},
    )
    ws = _make_policy_workspace(tmp_path, "ws_iter")

    def infinite_proposer(ctx: dict[str, Any]) -> SimProposal:
        it = ctx["iteration"]
        score = 0.50 + 0.05 * it
        return SimProposal(
            failure_mode_targeted="iter_test",
            hypothesis=f"Incremental step {it}",
            diff_summary=f"v{it}",
            predicted_dev_delta=0.05,
            edits={
                "policy.json": json.dumps(
                    {"dev": score, "locked": score, "version": f"v{it}"}
                )
            },
        )

    runner = CampaignRunner(
        bundle,
        ws,
        budget=CampaignBudget(max_iterations=2, max_wall_s=30.0),
    )
    res = runner.run(
        infinite_proposer,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    assert res["campaign_status"] == "completed"
    assert res["sim_summary"]["iterations_run"] == 2
    assert res["sim_summary"]["accepted_iterations"] == 2
    assert res["sim_summary"]["final_locked"] == pytest.approx(0.60)
    assert Path(res["report_path"]).is_file()


def test_campaign_wall_clock_cap(tmp_path: Path) -> None:
    bundle = Bundle.init(
        tmp_path / "cap_wall.soma",
        name="soma-cap-wall",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "d" * 64},
    )
    ws = _make_policy_workspace(tmp_path, "ws_wall")

    def slow_train(workspace: Path) -> None:
        time.sleep(0.06)

    def proposer(ctx: dict[str, Any]) -> SimProposal:
        it = ctx["iteration"]
        score = 0.50 + 0.04 * it
        return SimProposal(
            failure_mode_targeted="wall_test",
            hypothesis=f"Timed step {it}",
            diff_summary=f"v{it}",
            predicted_dev_delta=0.04,
            edits={
                "policy.json": json.dumps(
                    {"dev": score, "locked": score, "version": f"v{it}"}
                )
            },
        )

    runner = CampaignRunner(
        bundle,
        ws,
        budget=CampaignBudget(max_iterations=10, max_wall_s=0.05),
    )
    res = runner.run(
        proposer,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
        train_fn=slow_train,
    )
    assert res["campaign_status"] == "budget_exhausted"
    assert res["sim_summary"]["wall_budget_exhausted"] is True
    assert 1 <= res["sim_summary"]["iterations_run"] < 10
    assert Path(res["report_path"]).is_file()


def test_campaign_dream_screen_blocks_all_regressive(tmp_path: Path) -> None:
    bundle = Bundle.init(
        tmp_path / "dream_block.soma",
        name="soma-dream-block",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "e" * 64},
    )
    ws = _make_policy_workspace(tmp_path, "ws_block")
    dream_critic = _setup_dream_critic_and_bank(bundle.root)

    propose_called = False

    def should_not_run(ctx: dict[str, Any]) -> SimProposal:
        nonlocal propose_called
        propose_called = True
        return SimProposal(
            failure_mode_targeted="should_not_run",
            hypothesis="Should be blocked by Dream-RSI screen",
            diff_summary="none",
            predicted_dev_delta=0.1,
            edits={"policy.json": json.dumps({"dev": 0.9, "locked": 0.9, "version": "bad"})},
        )

    runner = CampaignRunner(
        bundle,
        ws,
        budget=CampaignBudget(
            max_iterations=4, max_wall_s=30.0, require_dream_screen=True
        ),
        critic=dream_critic,
    )
    res = runner.run(
        should_not_run,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
        dream_candidates={"regressive_only": _regressive_mmio_corrupt},
    )

    assert res["campaign_status"] == "dream_screen_blocked"
    assert propose_called is False
    assert res["sim_summary"]["iterations_run"] == 0
    assert res["dream_summary"]["approved_names"] == []
    assert res["dream_summary"]["rejected_names"] == ["regressive_only"]
    persisted = json.loads((ws / "policy.json").read_text(encoding="utf-8"))
    assert persisted["version"] == "v0"
    assert (bundle.root / "rsi" / "rsi_index.json").is_file()
    assert Path(res["report_path"]).is_file()


# ---------------------------------------------------------------------------
# 3. Resumability Across Campaign Runs
# ---------------------------------------------------------------------------


def test_campaign_resumable_across_runs(tmp_path: Path) -> None:
    bundle = Bundle.init(
        tmp_path / "resume.soma",
        name="soma-resume",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "f" * 64},
    )
    ws = _make_policy_workspace(tmp_path, "ws_resume")

    def make_proposer(base_offset: float):
        def _propose(ctx: dict[str, Any]) -> SimProposal:
            it = ctx["iteration"]
            score = round(base_offset + 0.05 * it, 4)
            return SimProposal(
                failure_mode_targeted="resume_test",
                hypothesis=f"Resume step score={score}",
                diff_summary=f"score={score}",
                predicted_dev_delta=0.05,
                edits={
                    "policy.json": json.dumps(
                        {"dev": score, "locked": score, "version": f"s-{score}"}
                    )
                },
            )

        return _propose

    # Run 1
    runner1 = CampaignRunner(
        bundle, ws, budget=CampaignBudget(max_iterations=2, max_wall_s=30.0)
    )
    res1 = runner1.run(
        make_proposer(0.50),
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    assert res1["sim_summary"]["final_locked"] == pytest.approx(0.60)
    assert runner1.load_state()["runs_completed"] == 1
    assert runner1.load_state()["total_iterations"] == 2

    # Run 2 (fresh CampaignRunner instance resuming on the same bundle/workspace)
    seen_prior_counts: list[int] = []

    def propose_run2(ctx: dict[str, Any]) -> SimProposal:
        seen_prior_counts.append(ctx["prior_ledger_count"])
        assert "SIM Experiment Ledger (2 total" in ctx["ledger_summary"] or "total" in ctx["ledger_summary"]
        return make_proposer(0.60)(ctx)

    runner2 = CampaignRunner(
        bundle, ws, budget=CampaignBudget(max_iterations=2, max_wall_s=30.0)
    )
    res2 = runner2.run(
        propose_run2,
        dev_eval_fn=_dev_eval,
        locked_eval_fn=_locked_eval,
    )
    assert seen_prior_counts == [2, 2]
    assert res2["sim_summary"]["baseline_locked"] == pytest.approx(0.60)
    assert res2["sim_summary"]["final_locked"] == pytest.approx(0.70)

    state2 = runner2.load_state()
    assert state2["runs_completed"] == 2
    assert state2["total_iterations"] == 4

    all_records = SimExperimentLedger(bundle.root / "rsi" / "ledger.jsonl").read_all()
    assert len(all_records) == 4
    assert len(EpigeneticScaffold(bundle.root).history()) == 4

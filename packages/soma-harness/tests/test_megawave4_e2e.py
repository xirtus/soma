# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 20: End-to-End Megawave IV Autonomous R&D Pipeline & Unified Living CLI Tests."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from soma import Bundle, Soma
from soma.burnin import BURNIN_PROMPTS, run_mlx_burnin as _real_run_mlx_burnin
from soma.cli import main
from soma.critic import WorldModelCritic
from soma.dream_rsi import DreamRsiScreener, DreamTrajectoryBank
from soma.rsi_index import JudgeHarnessOptimizer, SomaRsiIndex
from soma.server import SomaLivingServer
from soma.sim_rsi import DualSplitRsiRunner, SimExperimentLedger, SimProposal


# ---------------------------------------------------------------------------
# Helpers for Stage 1 (Dream-RSI) & Stage 3 (Judge-Harness)
# ---------------------------------------------------------------------------


def _good_mmio_patch(fn_name: str, reg_offset: str) -> str:
    return (
        f"pub fn {fn_name}(base: usize) -> Result<u32, &'static str> {{\n"
        f"    if base == 0 {{ return Err(\"null base\"); }}\n"
        f"    let addr = (base + {reg_offset}) as *const u32;\n"
        f"    let val = unsafe {{ core::ptr::read_volatile(addr) }};\n"
        f"    Ok(val)\n"
        f"}}\n"
        f"#[test]\n"
        f"fn test_{fn_name}_null() {{\n"
        f"    assert_eq!({fn_name}(0), Err(\"null base\"));\n"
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


def _make_judge_dataset(n_per_class: int, offset: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for i in range(n_per_class):
        k = i + offset
        examples.append({
            "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
            "candidate": (
                f"pub fn func_{k}(input: &[u8]) -> Result<usize, &'static str> {{\n"
                f"    if input.is_empty() {{ return Err(\"empty\"); }}\n"
                f"    Ok(input.len() + {k % 7})\n"
                f"}}\n"
                f"#[test]\n"
                f"fn test_func_{k}() {{ assert_eq!(func_{k}(b\"abc\").ok(), Some({3 + (k % 7)})); }}\n"
            ),
            "ground_truth_passed": True,
            "passed": True,
            "failure_mode": "clean",
            "handbook_hits": 2,
        })
        examples.append({
            "prompt": f"Implement safe Rust helper func_{k} returning Result<usize, Error> with unit test.",
            "candidate": (
                f"pub fn func_{k}(input: &[u8]) -> usize {{\n"
                f"    unsafe {{ loop {{ let _ = input.get(0).unwrap(); todo!() }}\n"
            ),
            "ground_truth_passed": False,
            "passed": False,
            "failure_mode": "compile_error",
            "handbook_hits": 0,
        })
    return examples


# ---------------------------------------------------------------------------
# End-to-End Megawave IV Autonomous R&D Pipeline Test
# ---------------------------------------------------------------------------


def test_megawave4_autonomous_rnd_e2e(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise the entire Megawave IV R&D loop on a single .soma bundle."""
    bundle = Bundle.init(
        tmp_path / "megawave4.soma",
        name="soma-megawave4-e2e",
        base={"model_id": "qwen3-0.6b-4bit", "hash": "blake3:" + "a" * 64},
    )

    # ------------------------------------------------------------------
    # 1. Dream-RSI: Offline Trajectory Bank + Critic Pre-Screening
    # ------------------------------------------------------------------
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
        cal_examples.append({
            "prompt": prompt,
            "candidate": _good_mmio_patch(fn_name, offset),
            "passed": True,
            "failure_mode": "clean",
        })
        cal_examples.append({
            "prompt": prompt,
            "candidate": _broken_mmio_patch(fn_name, offset),
            "passed": False,
            "failure_mode": "compile_error",
        })

    dream_critic = WorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=42)
    cal_stats = dream_critic.calibrate(cal_examples, epochs=60, lr=0.08, seed=42)
    assert cal_stats["accuracy"] >= 0.95

    bank = DreamTrajectoryBank.for_bundle(bundle.root)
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

    screener = DreamRsiScreener(bank, dream_critic)
    ranked = screener.screen_candidates({
        "regressive_corrupt_mmio": _regressive_mmio_corrupt,
        "winning_mmio_volatile_fix": _helpful_mmio_fix,
    })
    winner_name, winner_res = ranked[0]
    loser_name, loser_res = ranked[1]

    assert winner_name == "winning_mmio_volatile_fix"
    assert winner_res.passed_screen is True
    assert winner_res.fixed_failures == 4
    assert winner_res.broken_wins == 0
    assert winner_res.elapsed_ms < 500.0

    assert loser_name == "regressive_corrupt_mmio"
    assert loser_res.passed_screen is False
    assert loser_res.broken_wins >= 1

    # ------------------------------------------------------------------
    # 2. SIM Dual-Split Anti-Overfitting RSI Gate -> rsi/ledger.jsonl
    # ------------------------------------------------------------------
    ws = tmp_path / "sim_workspace"
    ws.mkdir()
    (ws / "policy.json").write_text(
        json.dumps({"dev": 0.50, "locked": 0.50, "version": "v0"}),
        encoding="utf-8",
    )

    def dev_eval(workspace: Path) -> tuple[float, str]:
        data = json.loads((workspace / "policy.json").read_text(encoding="utf-8"))
        return float(data["dev"]), f"version={data['version']} dev={data['dev']:.2f}"

    def locked_eval(workspace: Path) -> float:
        data = json.loads((workspace / "policy.json").read_text(encoding="utf-8"))
        return float(data["locked"])

    def propose(ctx: dict[str, Any]) -> SimProposal | None:
        it = ctx["iteration"]
        if it == 1:
            return SimProposal(
                failure_mode_targeted="rust_mmio",
                hypothesis=f"Promote dream-screened transform `{winner_name}` into MMIO synthesis policy",
                diff_summary="policy v0 -> v1 (genuine volatile fix)",
                predicted_dev_delta=0.25,
                edits={
                    "policy.json": json.dumps({"dev": 0.78, "locked": 0.74, "version": "v1"}),
                },
            )
        if it == 2:
            return SimProposal(
                failure_mode_targeted="rust_mmio",
                hypothesis="Memorize dev register offsets in prompt prefix",
                diff_summary="policy v1 -> v2 (overfit attempt)",
                predicted_dev_delta=0.12,
                edits={
                    "policy.json": json.dumps({"dev": 0.92, "locked": 0.60, "version": "v2-overfit"}),
                },
            )
        return None

    ledger_path = bundle.root / "rsi" / "ledger.jsonl"
    runner = DualSplitRsiRunner(
        ws,
        SimExperimentLedger(ledger_path),
        dev_eval_fn=dev_eval,
        locked_eval_fn=locked_eval,
    )
    sim_result = runner.run(propose, max_iterations=2)

    assert sim_result["accepted_iterations"] == 1
    assert sim_result["rejected_iterations"] == 1
    assert sim_result["overfit_catches"] == 1
    assert sim_result["final_dev"] == pytest.approx(0.78)
    assert sim_result["final_locked"] == pytest.approx(0.74)
    # Verify workspace was rolled back after the overfit attempt
    persisted_policy = json.loads((ws / "policy.json").read_text(encoding="utf-8"))
    assert persisted_policy["version"] == "v1"
    assert ledger_path.is_file()

    # ------------------------------------------------------------------
    # 3. Judge-Harness Self-Optimization (Dev vs Locked Cohen's kappa)
    # ------------------------------------------------------------------
    judge_critic = WorldModelCritic(feat_dim=128, latent_dim=32, hidden_dim=64, seed=7)
    base_examples = _make_judge_dataset(n_per_class=20, offset=0)
    pos_examples = [ex for ex in base_examples if ex["passed"]]
    neg_examples = [ex for ex in base_examples if not ex["passed"]][:1]
    judge_critic.calibrate(pos_examples + neg_examples, epochs=4, lr=0.02, seed=7)

    dev_judge = _make_judge_dataset(n_per_class=16, offset=100)
    locked_judge = _make_judge_dataset(n_per_class=16, offset=200)

    judge_opt = JudgeHarnessOptimizer().optimize(judge_critic, dev_judge, locked_judge)
    assert judge_opt["dev_kappa_after"] > judge_opt["dev_kappa_before"]
    assert judge_opt["locked_kappa_after"] > judge_opt["locked_kappa_before"]
    assert judge_opt["improved_on_locked"] is True

    # ------------------------------------------------------------------
    # 4. 4-Pillar Vals-Style Soma RSI Index
    # ------------------------------------------------------------------
    rsi_report = SomaRsiIndex().score_all({
        "post_training_craft": sim_result["final_locked"],
        "judge_harness": float(judge_opt["locked_kappa_after"]),
        "holographic_compression": 12.0,
        "epistemic_autonomy": 0.85,
    })
    assert 0.0 < rsi_report["composite_index"] <= 100.0
    assert set(rsi_report["pillars"].keys()) == {
        "post_training_craft",
        "judge_harness",
        "holographic_compression",
        "epistemic_autonomy",
    }

    # Persist RSI Index scorecard so `soma report` automatically includes it
    rsi_index_path = bundle.root / "rsi" / "rsi_index.json"
    rsi_index_path.parent.mkdir(parents=True, exist_ok=True)
    rsi_index_path.write_text(json.dumps(rsi_report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. CLI: `soma daemon -C <bundle> --max-cycles 2`
    # ------------------------------------------------------------------
    soma = Soma(bundle)
    soma.plasticity.graph.upsert_node("struct-layout", "struct", label="repr(C) padding", energy=0.85)
    soma.plasticity.save()

    rc_daemon = main(["daemon", "-C", str(bundle.root), "--max-cycles", "2"])
    assert rc_daemon == 0
    daemon_out = capsys.readouterr().out
    daemon_summary = json.loads(daemon_out)
    assert daemon_summary["cycles_run"] <= 2
    assert "status" in daemon_summary

    # ------------------------------------------------------------------
    # 6. CLI: `soma report -C <bundle>` -> <bundle>/rsi/REPORT.md
    # ------------------------------------------------------------------
    rc_report = main([
        "report",
        "-C",
        str(bundle.root),
        "--title",
        "Megawave IV E2E Autonomous R&D Report",
    ])
    assert rc_report == 0
    report_cli_out = capsys.readouterr().out
    assert "overfit_blocked=1" in report_cli_out
    assert "rsi      composite=" in report_cli_out

    report_md_path = bundle.root / "rsi" / "REPORT.md"
    assert report_md_path.is_file()
    md = report_md_path.read_text(encoding="utf-8")

    # Verify all 6 required ApexLM-style sections
    for heading in (
        "## 1. Abstract & Executive Scorecard",
        "## 2. What Worked (Accepted Breakthroughs)",
        "## 3. What Failed & Why (Rejected & Overfit Experiments)",
        "## 4. Orchestrator Scientific Calibration",
        "## 5. Epigenetic & Homeostatic Dynamics",
        "## 6. Recommended Next Hypotheses",
    ):
        assert heading in md, f"Missing section: {heading}"

    # Verify exact overfit catch count and RSI Index scorecard
    assert "| Iterations Run | 2 |" in md
    assert "| Accepted Breakthroughs | 1 |" in md
    assert "| Overfit Attempts Blocked | 1 |" in md
    assert f"| Composite RSI Index | {rsi_report['composite_index']:.4f} |" in md
    for pillar in (
        "post_training_craft",
        "judge_harness",
        "holographic_compression",
        "epistemic_autonomy",
    ):
        assert f"| RSI Sub-Score: `{pillar}` |" in md


# ---------------------------------------------------------------------------
# Unified Living CLI Tests: `soma serve` and `soma burnin`
# ---------------------------------------------------------------------------


def test_cli_serve_starts_and_handles_ctrl_c(
    bundle: Bundle,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    served: dict[str, Any] = {}

    def _fake_serve_forever(self: SomaLivingServer) -> None:
        served["url"] = self.base_url
        raise KeyboardInterrupt

    monkeypatch.setattr(SomaLivingServer, "serve_forever", _fake_serve_forever)

    rc = main(["serve", "-C", str(bundle.root), "--host", "127.0.0.1", "--port", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "serving" in out
    assert served["url"].startswith("http://127.0.0.1:")
    assert "shutting down" in out


def test_cli_burnin_runs_and_prints_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = {"bon": 0}

    def _deterministic_gen(prompt: str, temp: float, max_tokens: int) -> str:
        lower = prompt.lower()
        spec = BURNIN_PROMPTS[0]
        for candidate_spec in BURNIN_PROMPTS:
            if candidate_spec["prompt"].lower() in lower:
                spec = candidate_spec
                break
        if temp <= 0.0:
            return spec["broken_example"]
        idx = calls["bon"]
        calls["bon"] += 1
        return spec["clean_example"] if idx % 2 == 1 else spec["broken_example"]

    def _wrapped_burnin(model_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        kwargs["generate_fn"] = _deterministic_gen
        return _real_run_mlx_burnin(model_path, **kwargs)

    monkeypatch.setattr("soma.burnin.run_mlx_burnin", _wrapped_burnin)

    work_dir = tmp_path / "cli-burnin"
    rc = main([
        "burnin",
        "--model-path",
        str(tmp_path / "fake-mlx-model"),
        "--work-dir",
        str(work_dir),
        "--n-prompts",
        "2",
        "--best-of",
        "2",
        "--max-tokens",
        "48",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "burnin   PASS" in out
    assert "best_of_n=" in out
    assert (work_dir / "burnin_report.json").is_file()

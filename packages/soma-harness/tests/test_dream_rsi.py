# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 17: Dream-RSI Offline Trajectory Replay & Fast Critic Pre-Screening."""
from __future__ import annotations

from pathlib import Path

from soma.critic import WorldModelCritic
from soma.dream_rsi import (
    DreamRsiScreener,
    DreamScreenResult,
    DreamTrajectoryBank,
    TrajectoryRecord,
)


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
    # Missing unsafe + read_volatile, contains todo!(), and has unbalanced syntax.
    return (
        f"pub fn {fn_name}(base: usize) -> Result<u32, &'static str> {{\n"
        f"    let addr = (base + {reg_offset}) as *const u32;\n"
        f"    let val = *addr; // MISSING_UNSAFE_VOLATILE\n"
        f"    todo!()\n"
    )


def _build_calibrated_critic_and_bank(
    tmp_path: Path,
) -> tuple[WorldModelCritic, DreamTrajectoryBank]:
    """Calibrate a WorldModelCritic on good vs broken Rust MMIO patches and populate a bank."""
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

    examples: list[dict[str, object]] = []
    for fn_name, offset in specs:
        prompt = (
            f"Write a safe Rust MMIO helper `{fn_name}` reading a 32-bit register at "
            f"offset {offset} using `unsafe {{ core::ptr::read_volatile(...) }}` with a unit test."
        )
        examples.append({
            "prompt": prompt,
            "candidate": _good_mmio_patch(fn_name, offset),
            "passed": True,
            "failure_mode": "clean",
        })
        examples.append({
            "prompt": prompt,
            "candidate": _broken_mmio_patch(fn_name, offset),
            "passed": False,
            "failure_mode": "compile_error",
        })

    critic = WorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=42)
    stats = critic.calibrate(examples, epochs=60, lr=0.08, seed=42)
    assert stats["accuracy"] >= 0.95, f"expected well-calibrated critic, got {stats}"

    bank = DreamTrajectoryBank.for_bundle(tmp_path)
    # Populate 4 saved wins and 4 saved failures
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

    return critic, bank


def _helpful_mmio_fix(prompt: str, response: str) -> tuple[str, str]:
    """Repair broken MMIO patches (missing unsafe/read_volatile + todo!()/unclosed brace)
    while leaving already-clean patches untouched."""
    if "MISSING_UNSAFE_VOLATILE" not in response and "todo!()" not in response:
        return prompt, response

    # Extract function name and offset from the broken patch
    fn_name = "read_reg"
    offset = "0x00"
    for line in response.splitlines():
        if line.startswith("pub fn "):
            fn_name = line.split("pub fn ", 1)[1].split("(", 1)[0].strip()
        if "(base + " in line:
            offset = line.split("(base + ", 1)[1].split(")", 1)[0].strip()
    return prompt, _good_mmio_patch(fn_name, offset)


def _regressive_transform(prompt: str, response: str) -> tuple[str, str]:
    """Corrupts responses with broken syntax and todo!(), breaking existing wins."""
    return prompt, "pub fn broken(base: usize -> u32 {\n    let x = *addr;\n    todo!()\n"


def _noop_transform(prompt: str, response: str) -> tuple[str, str]:
    """Leaves all prompts and responses unchanged."""
    return prompt, response


def _partial_fix_transform(prompt: str, response: str) -> tuple[str, str]:
    """Only fixes `read_dma` failures, leaving other failures broken and wins intact."""
    if "pub fn read_dma(" in response and "MISSING_UNSAFE_VOLATILE" in response:
        return _helpful_mmio_fix(prompt, response)
    return prompt, response


def test_trajectory_bank_persistence_and_filtering(tmp_path: Path) -> None:
    bank_path = tmp_path / "rsi" / "trajectories.jsonl"
    bank = DreamTrajectoryBank(bank_path)
    assert bank.read_all() == []
    assert len(bank) == 0

    rec_win = TrajectoryRecord(
        task_id="t1",
        prompt="fix parser",
        response="fn parse() -> Result<(), ()> { Ok(()) }",
        passed=True,
        failure_mode="clean",
        domain="rust",
        ts="2026-12-07T00:00:00Z",
    )
    bank.add(rec_win)
    bank.add(
        task_id="t2",
        prompt="fix mmio",
        response="fn bad( { todo!()",
        passed=False,
        failure_mode="compile_error",
        domain="rust_mmio",
    )

    assert bank_path.is_file()
    reloaded = DreamTrajectoryBank(bank_path)
    all_recs = reloaded.read_all()
    assert len(all_recs) == 2
    assert [r.task_id for r in reloaded.wins()] == ["t1"]
    assert [r.task_id for r in reloaded.failures()] == ["t2"]
    assert all_recs[0] == rec_win
    assert all_recs[1].ts != ""


def test_helpful_transform_passes_offline_screen_under_50ms(tmp_path: Path) -> None:
    critic, bank = _build_calibrated_critic_and_bank(tmp_path)
    screener = DreamRsiScreener(bank, critic)

    res = screener.screen_transform(_helpful_mmio_fix)

    assert isinstance(res, DreamScreenResult)
    assert res.passed_screen is True
    assert res.total_failures == 4
    assert res.total_wins == 4
    assert res.fixed_failures == 4
    assert res.broken_wins == 0
    assert res.mean_score_delta > 0.0
    assert res.elapsed_ms < 50.0, f"expected offline screen <50ms, took {res.elapsed_ms:.2f}ms"
    assert any("approved" in r for r in res.reasons)


def test_regressive_and_noop_transforms_are_rejected(tmp_path: Path) -> None:
    critic, bank = _build_calibrated_critic_and_bank(tmp_path)
    screener = DreamRsiScreener(bank, critic)

    reg_res = screener.screen_transform(_regressive_transform)
    assert reg_res.passed_screen is False
    assert reg_res.broken_wins == 4
    assert reg_res.fixed_failures == 0
    assert reg_res.mean_score_delta < 0.0
    assert any("broken_wins" in r for r in reg_res.reasons)

    noop_res = screener.screen_transform(_noop_transform)
    assert noop_res.passed_screen is False
    assert noop_res.fixed_failures == 0
    assert noop_res.broken_wins == 0
    assert noop_res.mean_score_delta == 0.0
    assert any("fixed_failures" in r for r in noop_res.reasons)


def test_screen_candidates_ranks_net_positive_first(tmp_path: Path) -> None:
    critic, bank = _build_calibrated_critic_and_bank(tmp_path)
    screener = DreamRsiScreener(bank, critic)

    ranked = screener.screen_candidates({
        "regressive": _regressive_transform,
        "noop": _noop_transform,
        "partial_fix": _partial_fix_transform,
        "full_mmio_fix": _helpful_mmio_fix,
    })

    names = [name for name, _ in ranked]
    assert names[0] == "full_mmio_fix"
    assert names[1] == "partial_fix"
    assert names[2] == "noop"
    assert names[3] == "regressive"

    assert ranked[0][1].passed_screen is True
    assert ranked[1][1].passed_screen is True
    assert ranked[2][1].passed_screen is False
    assert ranked[3][1].passed_screen is False
    assert ranked[0][1].fixed_failures > ranked[1][1].fixed_failures
    assert ranked[0][1].mean_score_delta > ranked[1][1].mean_score_delta


def test_empty_bank_rejected_gracefully(tmp_path: Path) -> None:
    critic = WorldModelCritic(seed=7)
    bank = DreamTrajectoryBank(tmp_path / "rsi" / "empty.jsonl")
    screener = DreamRsiScreener(bank, critic)

    res = screener.screen_transform(_helpful_mmio_fix)
    assert res.passed_screen is False
    assert res.total_failures == 0
    assert res.total_wins == 0
    assert res.mean_score_delta == 0.0
    assert any("empty" in r for r in res.reasons)

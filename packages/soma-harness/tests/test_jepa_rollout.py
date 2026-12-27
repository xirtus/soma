# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 43: Multi-Step Action-Conditioned JEPA Rollout & Process Reward."""
from __future__ import annotations

import statistics

from soma.jepa_rollout import JepaLatentPlanner, LatentStepResult


def _build_repair_trajectories() -> list[dict]:
    goal = "verified mmio bar0 volatile driver passes cargo test"
    valid_traj = {
        "goal": goal,
        "steps": [
            {
                "context": "raw kernel elf binary with unparsed pci bar0 mmio",
                "action": "parse_elf",
                "next_state": "elf sections decoded, pci device symbols located",
                "cost": 0.02,
            },
            {
                "context": "elf sections decoded, pci device symbols located",
                "action": "extract_bar0",
                "next_state": "bar0 mmio base address and register offsets extracted",
                "cost": 0.03,
            },
            {
                "context": "bar0 mmio base address and register offsets extracted",
                "action": "add_volatile",
                "next_state": "mmio reads/writes wrapped in volatile ptr operations",
                "cost": 0.04,
            },
            {
                "context": "mmio reads/writes wrapped in volatile ptr operations",
                "action": "run_cargo",
                "next_state": "verified mmio bar0 volatile driver passes cargo test",
                "cost": 0.02,
            },
        ],
    }

    destructive_steps = [
        {
            "context": "bar0 mmio base address and register offsets extracted",
            "action": "drop_unsafe",
            "next_state": "broken build: unsafe mmio pointer dereference removed",
            "cost": 1.2,
            "goal": goal,
        },
        {
            "context": "mmio reads/writes wrapped in volatile ptr operations",
            "action": "skip_verify",
            "next_state": "unverified driver skipped cargo test with abi risk",
            "cost": 1.1,
            "goal": goal,
        },
        {
            "context": "raw kernel elf binary with unparsed pci bar0 mmio",
            "action": "drop_unsafe",
            "next_state": "panic: missing mmio unsafe block fails compilation",
            "cost": 1.3,
            "goal": goal,
        },
    ]

    return [valid_traj, *destructive_steps]


def test_jepa_rollout_latent_dimensions_and_speed() -> None:
    planner = JepaLatentPlanner(latent_dim=64, seed=42)
    trajectories = _build_repair_trajectories()
    metrics = planner.train_transitions(trajectories, epochs=40, lr=3e-3)

    assert metrics["final_loss"] < metrics["initial_loss"]
    assert metrics["num_steps"] == 7

    ctx = "raw kernel elf binary with unparsed pci bar0 mmio"
    goal = "verified mmio bar0 volatile driver passes cargo test"
    valid_plan = ["parse_elf", "extract_bar0", "add_volatile", "run_cargo"]

    # Warmup once to ensure MLX kernel compilation isn't counted against steady-state latency,
    # then assert the strict <5.0 ms SLA against p50 to avoid single-shot CI runner jitter.
    _ = planner.rollout_plan(ctx, valid_plan, goal)

    samples = [planner.rollout_plan(ctx, valid_plan, goal) for _ in range(5)]
    rollout = samples[-1]
    assert statistics.median(float(s["elapsed_ms"]) for s in samples) < 5.0
    assert len(rollout["steps"]) == len(valid_plan)
    assert all(isinstance(s, LatentStepResult) for s in rollout["steps"])

    # Verify latent state dimensionality (d=64)
    z0 = planner.state_enc(ctx)
    z1 = planner.step_predict(z0, "parse_elf")
    assert tuple(z0.shape) == (64,)
    assert tuple(z1.shape) == (64,)
    assert isinstance(planner.cost_head(z0, z1), float)


def test_jepa_dense_process_rewards_and_plan_selection() -> None:
    planner = JepaLatentPlanner(latent_dim=64, cost_weight=0.5, seed=7)
    trajectories = _build_repair_trajectories()
    planner.train_transitions(trajectories, epochs=50, lr=3e-3)

    ctx = "raw kernel elf binary with unparsed pci bar0 mmio"
    goal = "verified mmio bar0 volatile driver passes cargo test"

    valid_plan = ["parse_elf", "extract_bar0", "add_volatile", "run_cargo"]
    unsafe_plan = ["parse_elf", "extract_bar0", "drop_unsafe", "skip_verify"]
    broken_plan = ["drop_unsafe", "skip_verify"]

    valid_rollout = planner.rollout_plan(ctx, valid_plan, goal)
    unsafe_rollout = planner.rollout_plan(ctx, unsafe_plan, goal)

    # Valid repair steps should yield positive dense step-level process rewards
    assert all(step.step_reward > 0.0 for step in valid_rollout["steps"])

    # Destructive steps in unsafe_plan should have negative reward and high cost
    destructive_results = unsafe_rollout["steps"][2:]
    assert all(step.step_reward < 0.0 for step in destructive_results)
    assert all(step.step_cost > 0.5 for step in destructive_results)

    # select_best_plan should pick the valid multi-step repair trajectory
    selection = planner.select_best_plan(
        ctx,
        [unsafe_plan, broken_plan, valid_plan],
        goal,
    )
    assert selection["best_plan"] == valid_plan
    assert selection["best_index"] == 2
    assert selection["best_utility"] == valid_rollout["total_reward"]

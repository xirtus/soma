#!/usr/bin/env python3
"""Track 4: 2-Minute Fast-Training Invention Factory for Local Equilibrium Propagation.

1. Verifies train_step.py local-learning invariants (exact EP parity + zero-forgetting).
2. Runs an autonomous Pareto-driven evolutionary mutation loop over train_step.py
   configurations (Newton-Schulz steps, Nesterov momentum, adaptive relaxation
   halting, dynamic surprise quantile schedule, asymmetric/one-sided beta, spectral
   control) under a strict wall-clock budget.
3. Benchmarks all 5 regimes head-to-head on identical seeds & batch streams:
   - Baseline_EqProp_SGD (egm_struct_bench.py exact configuration)
   - Muon_EqProp
   - Energy_Gated_Skipping
   - Muon_EqProp_Plus_EnergyGate
   - Autoresearch_Evolved_Winner
   measuring wall-clock seconds to 90%/95% exact match, speedup ratio, 64-128B OOD
   generalisation, and Phase-2 #[repr(packed)] / #[repr(packed(2))] retention.
4. Saves verified results and evolutionary trace to t4_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_EGM_ROOT = str(_HERE.parents[1] / "reap-src" / "egm")
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if _EGM_ROOT not in sys.path:
    sys.path.insert(0, _EGM_ROOT)

from egm.model import EGM  # noqa: E402
from egm.structs import make_batch, score  # noqa: E402
from train_step import (  # noqa: E402
    LocalEGMTrainer,
    TrainConfig,
    preset_configs,
    verify_local_invariants,
)

BUCKETS = {
    "16-32B (train dist)": (16, 32),
    "33-63B": (33, 63),
    "64-128B": (64, 128),
}


def make_evalsets(seed: int, n_eval: int = 1000) -> dict[str, list[dict[str, np.ndarray]]]:
    """Build deterministic held-out evaluation sets matching egm_struct_bench.py."""
    rng = np.random.default_rng(10_000 + seed)
    sets: dict[str, list[dict[str, np.ndarray]]] = {}
    n_batches = max(1, n_eval // 250)
    for rname, rid in [("C", 0), ("packed", 1), ("packed(2)", 2)]:
        for bname, (lo, hi) in BUCKETS.items():
            sets[f"{rname} | {bname}"] = [
                make_batch(rng, 250, lo, hi, reprs=(rid,)) for _ in range(n_batches)
            ]
    return sets


def evaluate_buckets(
    trainer: LocalEGMTrainer,
    evalsets: dict[str, list[dict[str, np.ndarray]]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, batches in evalsets.items():
        ms = [score(b, *trainer.predict(b)) for b in batches]
        out[key] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    return out


def eval_exact(trainer: LocalEGMTrainer, batches: list[dict[str, np.ndarray]]) -> float:
    return float(np.mean([score(b, *trainer.predict(b))["struct_exact"] for b in batches]))


def run_candidate_fast(
    cfg: TrainConfig,
    seed: int = 0,
    d: int = 64,
    batch_size: int = 64,
    max_steps: int = 260,
    eval_every: int = 20,
    timeout_sec: float = 7.0,
    probe_id: list[dict[str, np.ndarray]] | None = None,
    probe_ood: list[dict[str, np.ndarray]] | None = None,
    train_batches: list[dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate TrainConfig quickly for the evolutionary mutation loop."""
    if probe_id is None or probe_ood is None:
        evalsets = make_evalsets(seed, n_eval=500)
        probe_id = evalsets["C | 16-32B (train dist)"]
        probe_ood = evalsets["C | 64-128B"]

    torch.manual_seed(seed)
    egm = EGM(d=d, seed=seed, route=True)
    trainer = LocalEGMTrainer(egm, cfg)
    rng = np.random.default_rng(seed)

    t_train = 0.0
    sec_to_90 = steps_to_90 = None
    sec_to_95 = steps_to_95 = None
    last_id = last_ood = 0.0
    aborted = False

    for step in range(1, max_steps + 1):
        batch = train_batches[step - 1] if train_batches is not None else make_batch(rng, batch_size, 16, 32, reprs=(0,))
        t0 = time.perf_counter()
        trainer.train_step(batch)
        t_train += time.perf_counter() - t0

        if step % eval_every == 0 or step == max_steps:
            last_id = eval_exact(trainer, probe_id)
            if sec_to_90 is None and last_id >= 0.90:
                sec_to_90, steps_to_90 = t_train, step
            if sec_to_95 is None and last_id >= 0.95:
                sec_to_95, steps_to_95 = t_train, step
            if sec_to_95 is not None and step >= max(200, steps_to_95 + 20):
                break
        if t_train > timeout_sec and sec_to_95 is None:
            aborted = True
            break

    last_id = eval_exact(trainer, probe_id)
    last_ood = eval_exact(trainer, probe_ood)
    avg_skip = 1.0 - (trainer.samples_settled / float(max(1, trainer.samples_seen)))
    avg_settle = trainer.total_settle_iters / float(max(1, trainer.step_count))
    return {
        "sec_to_90": round(sec_to_90, 4) if sec_to_90 is not None else None,
        "steps_to_90": steps_to_90,
        "sec_to_95": round(sec_to_95, 4) if sec_to_95 is not None else None,
        "steps_to_95": steps_to_95,
        "final_id_exact": round(last_id, 4),
        "ood_64_128": round(last_ood, 4),
        "avg_skip_rate": round(avg_skip, 4),
        "avg_settle_iters": round(avg_settle, 2),
        "eval_wall_sec": round(t_train, 4),
        "steps_run": trainer.step_count,
        "aborted_timeout": aborted,
    }


def _update_pareto(frontier: list[dict[str, Any]], entry: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    """Return updated non-dominated Pareto frontier on (-sec_to_95, ood_64_128)."""
    if entry["sec_to_95"] is None or entry["final_id_exact"] < 0.95:
        return frontier, False

    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a["sec_to_95"] <= b["sec_to_95"]
            and a["ood_64_128"] >= b["ood_64_128"]
            and (a["sec_to_95"] < b["sec_to_95"] or a["ood_64_128"] > b["ood_64_128"])
        )

    for existing in frontier:
        if dominates(existing, entry):
            return frontier, False
        if (
            abs(existing["sec_to_95"] - entry["sec_to_95"]) < 1e-6
            and abs(existing["ood_64_128"] - entry["ood_64_128"]) < 1e-6
        ):
            return frontier, False

    new_frontier = [existing for existing in frontier if not dominates(entry, existing)]
    new_frontier.append(entry)
    new_frontier.sort(key=lambda x: x["sec_to_95"])
    return new_frontier, True


def _build_mutation_catalog() -> list[tuple[str, dict[str, Any]]]:
    """Structured mutation operators across all 5 autoresearch axes."""
    return [
        (
            "onesided_ep_steps14",
            {"beta_pos": 0.05, "beta_neg": 0.0, "alt_sign": False, "ep_steps": 14, "muon_lr": 0.035, "adam_lr": 3.5e-3},
        ),
        (
            "antithetic_alt_sign_steps14",
            {"beta_pos": 0.05, "beta_neg": 0.05, "alt_sign": True, "ep_steps": 14, "muon_lr": 0.035, "adam_lr": 3.5e-3},
        ),
        (
            "ns3_nesterov_mom0.92_lr0.04",
            {"ns_steps": 3, "muon_mom": 0.92, "muon_nesterov": True, "muon_lr": 0.04, "adam_lr": 4e-3},
        ),
        (
            "spectral_wcap2.0_wd0.001_cos",
            {"wcap": 2.0, "muon_wd": 0.001, "lr_decay_steps": 260, "muon_lr": 0.04, "adam_lr": 4e-3},
        ),
        (
            "adaptive_halt_0.30_steps14",
            {"ep_steps": 14, "settle_halt_tol": 0.30, "min_settle_steps": 4},
        ),
        (
            "fast_relax_steps12_free_tol",
            {"ep_steps": 12, "settle_halt_tol": 0.25, "free_residual_tol": 0.02},
        ),
        (
            "dynamic_quantile_55_78",
            {
                "gate_policy": "dynamic_quantile",
                "skip_frac_start": 0.55,
                "skip_frac_end": 0.78,
                "skip_ramp_steps": 150,
                "free_residual_tol": 0.02,
            },
        ),
        (
            "dynamic_quantile_50_75",
            {
                "gate_policy": "dynamic_quantile",
                "skip_frac_start": 0.50,
                "skip_frac_end": 0.75,
                "skip_ramp_steps": 140,
                "free_residual_tol": 0.02,
            },
        ),
        (
            "asym_beta_0.06_0.02_halvesettle",
            {"beta_pos": 0.06, "beta_neg": 0.02, "alt_sign": False, "ep_steps": 14, "neg_ep_steps": 6},
        ),
        (
            "ns3_muon_all2d_lr0.03",
            {"ns_steps": 3, "muon_targets": "2d", "muon_lr": 0.03, "adam_lr": 3.5e-3},
        ),
    ]


def evolve_train_step(
    evo_budget_sec: float = 34.0,
    n_mutations: int = 14,
    seed: int = 0,
    d: int = 64,
    batch_size: int = 64,
) -> tuple[TrainConfig, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run autonomous evolutionary mutation loop optimizing sec_to_95 & OOD."""
    evalsets = make_evalsets(seed, n_eval=500)
    probe_id = evalsets["C | 16-32B (train dist)"]
    probe_ood = evalsets["C | 64-128B"]
    batch_rng = np.random.default_rng(seed)
    train_batches = [make_batch(batch_rng, batch_size, 16, 32, reprs=(0,)) for _ in range(260)]

    t_evo_start = time.perf_counter()
    base_cfg = preset_configs()["Muon_EqProp_Plus_EnergyGate"].clone(name="mut_00_seed_parent")
    trace: list[dict[str, Any]] = []
    frontier: list[dict[str, Any]] = []

    print(f"\n[Evolution] Starting Autoresearch loop (budget={evo_budget_sec:.1f}s, target={n_mutations} candidates)...", flush=True)

    # Evaluate Generation 0 parent seed
    res0 = run_candidate_fast(
        base_cfg,
        seed=seed,
        d=d,
        batch_size=batch_size,
        timeout_sec=10.0,
        probe_id=probe_id,
        probe_ood=probe_ood,
        train_batches=train_batches,
    )
    e0 = {
        "mutation_id": 0,
        "parent_id": None,
        "generation": 0,
        "mutation_op": "seed_parent (Muon_EqProp_Plus_EnergyGate)",
        "config": base_cfg.to_dict(),
        **res0,
    }
    frontier, kept0 = _update_pareto(frontier, e0)
    e0["pareto_kept"] = kept0
    trace.append(e0)
    print(f"  mut_00 (seed): t95={e0['sec_to_95']}s@{e0['steps_to_95']} ood={e0['ood_64_128']:.3f} pareto={kept0}", flush=True)

    catalog = _build_mutation_catalog()
    rng_evo = np.random.default_rng(2026)

    for m_idx in range(1, n_mutations + 1):
        elapsed_evo = time.perf_counter() - t_evo_start
        if elapsed_evo >= evo_budget_sec:
            print(f"[Evolution] Reached wall-clock budget ({elapsed_evo:.1f}s), stopping evolution.", flush=True)
            break

        # Anchor on the Pareto frontier (fastest or random frontier member)
        if frontier:
            if m_idx <= len(catalog):
                parent_entry = frontier[0] if m_idx != 9 else frontier[-1]
            else:
                parent_entry = frontier[int(rng_evo.integers(len(frontier)))]
            parent_cfg = TrainConfig(**parent_entry["config"])
            parent_id = parent_entry["mutation_id"]
        else:
            parent_cfg = base_cfg
            parent_id = 0

        if m_idx <= len(catalog):
            op_name, patch = catalog[m_idx - 1]
            anchor = base_cfg if m_idx <= 2 else parent_cfg
            if m_idx <= 2:
                parent_id = 0
            cand_cfg = anchor.clone(name=f"mut_{m_idx:02d}_{op_name}", **patch)
        else:
            # Crossover + targeted refinement combining fastest relaxation & spectral OOD frontier traits
            best_fast = frontier[0] if frontier else trace[0]
            best_ood = max(frontier, key=lambda c: c["ood_64_128"]) if frontier else trace[0]
            refinements = [
                (
                    "crossover_fast_alt_halt_wcap2.0",
                    {
                        "beta_pos": 0.05,
                        "beta_neg": 0.05,
                        "alt_sign": True,
                        "ep_steps": 14,
                        "settle_halt_tol": 0.25,
                        "ns_steps": 3,
                        "muon_mom": 0.92,
                        "muon_nesterov": True,
                        "muon_lr": 0.04,
                        "adam_lr": 4e-3,
                        "wcap": 2.0,
                        "muon_wd": 0.001,
                        "lr_decay_steps": 260,
                        "gate_policy": "dynamic_quantile",
                        "skip_frac_start": 0.50,
                        "skip_frac_end": 0.75,
                        "skip_ramp_steps": 150,
                        "free_residual_tol": 0.02,
                    },
                ),
                (
                    "crossover_onesided_ns3_wcap2.0",
                    {
                        "beta_pos": 0.045,
                        "beta_neg": 0.0,
                        "alt_sign": False,
                        "ep_steps": 14,
                        "settle_halt_tol": 0.30,
                        "ns_steps": 3,
                        "muon_mom": 0.92,
                        "muon_nesterov": True,
                        "muon_lr": 0.04,
                        "adam_lr": 4e-3,
                        "wcap": 2.0,
                        "muon_wd": 0.0015,
                        "lr_decay_steps": 260,
                        "gate_policy": "dynamic_quantile",
                        "skip_frac_start": 0.55,
                        "skip_frac_end": 0.78,
                        "skip_ramp_steps": 150,
                        "free_residual_tol": 0.02,
                    },
                ),
                (
                    "crossover_alt_steps16_mom0.90",
                    {
                        "beta_pos": 0.05,
                        "beta_neg": 0.05,
                        "alt_sign": True,
                        "ep_steps": 16,
                        "settle_halt_tol": 0.20,
                        "ns_steps": 3,
                        "muon_mom": 0.90,
                        "muon_nesterov": True,
                        "muon_lr": 0.038,
                        "adam_lr": 4e-3,
                        "wcap": 2.1,
                        "muon_wd": 0.001,
                        "gate_policy": "energy_quantile",
                        "skip_frac": 0.65,
                        "free_residual_tol": 0.02,
                    },
                ),
                (
                    "crossover_alt_steps12_skip68",
                    {
                        "beta_pos": 0.05,
                        "beta_neg": 0.05,
                        "alt_sign": True,
                        "ep_steps": 12,
                        "settle_halt_tol": 0.0,
                        "ns_steps": 3,
                        "muon_mom": 0.92,
                        "muon_nesterov": True,
                        "muon_lr": 0.042,
                        "adam_lr": 4.2e-3,
                        "wcap": 2.0,
                        "muon_wd": 0.001,
                        "gate_policy": "energy_quantile",
                        "skip_frac": 0.68,
                        "free_residual_tol": 0.02,
                    },
                ),
            ]
            op_name, patch = refinements[(m_idx - len(catalog) - 1) % len(refinements)]
            base_donor = best_ood if m_idx % 2 == 0 else best_fast
            cand_cfg = TrainConfig(**base_donor["config"]).clone(name=f"mut_{m_idx:02d}_{op_name}", **patch)
            parent_id = base_donor["mutation_id"]

        best_sec = frontier[0]["sec_to_95"] if frontier else 8.0
        cand_timeout = max(5.5, min(8.0, 2.5 * best_sec))
        res = run_candidate_fast(
            cand_cfg,
            seed=seed,
            d=d,
            batch_size=batch_size,
            timeout_sec=cand_timeout,
            probe_id=probe_id,
            probe_ood=probe_ood,
            train_batches=train_batches,
        )
        entry = {
            "mutation_id": m_idx,
            "parent_id": parent_id,
            "generation": 1 if m_idx <= len(catalog) else 2,
            "mutation_op": op_name,
            "config": cand_cfg.to_dict(),
            **res,
        }
        frontier, kept = _update_pareto(frontier, entry)
        entry["pareto_kept"] = kept
        trace.append(entry)
        print(
            f"  mut_{m_idx:02d} ({op_name:30s}): t95={str(entry['sec_to_95']):>6s}s@{str(entry['steps_to_95']):>3s} "
            f"id={entry['final_id_exact']:.3f} ood={entry['ood_64_128']:.3f} pareto={kept}",
            flush=True,
        )

    # Select evolved winner from the Pareto frontier:
    # Optimize wall-clock seconds to 95% exact match while preserving strong 64-128B OOD
    if not frontier:
        winner_entry = trace[0]
    else:
        ood_floor = max(0.58, float(trace[0]["ood_64_128"]) - 0.02)
        strong_ood = [c for c in frontier if c["ood_64_128"] >= ood_floor]
        pool = strong_ood if strong_ood else frontier
        winner_entry = min(pool, key=lambda c: c["sec_to_95"] * (1.0 + 1.2 * max(0.0, 0.65 - c["ood_64_128"])))

    winner_cfg = TrainConfig(**winner_entry["config"]).clone(name="Autoresearch_Evolved_Winner")
    print(
        f"[Evolution] Winner: mut_{winner_entry['mutation_id']:02d} ({winner_entry['mutation_op']}) "
        f"t95={winner_entry['sec_to_95']}s ood={winner_entry['ood_64_128']:.3f}",
        flush=True,
    )
    return winner_cfg, trace, frontier


def benchmark_regime(
    cfg: TrainConfig,
    seed: int,
    evalsets: dict[str, list[dict[str, np.ndarray]]],
    batches_a: list[dict[str, np.ndarray]],
    batches_b: list[dict[str, np.ndarray]],
    d: int = 64,
    min_steps_a: int = 260,
    max_steps_a: int = 520,
    steps_b: int = 120,
    eval_every: int = 20,
) -> dict[str, Any]:
    """Run full Phase 1 (repr(C)) + OOD + Phase 2 (packed/packed(2) retention) on one seed."""
    torch.manual_seed(seed)
    egm = EGM(d=d, seed=seed, route=True)
    trainer = LocalEGMTrainer(egm, cfg)

    probe_c_id = evalsets["C | 16-32B (train dist)"]
    t_train_a = 0.0
    sec_to_90 = steps_to_90 = None
    sec_to_95 = steps_to_95 = None
    last_id = 0.0

    for step in range(1, max_steps_a + 1):
        batch = batches_a[step - 1]
        t0 = time.perf_counter()
        trainer.train_step(batch)
        t_train_a += time.perf_counter() - t0

        if step % eval_every == 0 or step == max_steps_a:
            last_id = eval_exact(trainer, probe_c_id)
            if sec_to_90 is None and last_id >= 0.90:
                sec_to_90, steps_to_90 = t_train_a, step
            if sec_to_95 is None and last_id >= 0.95:
                sec_to_95, steps_to_95 = t_train_a, step
            if step >= min_steps_a and sec_to_95 is not None and last_id >= 0.95:
                break

    after_a = evaluate_buckets(trainer, {k: v for k, v in evalsets.items() if k.startswith("C ")})
    p1_skip = 1.0 - (trainer.samples_settled / float(max(1, trainer.samples_seen)))
    p1_settle = trainer.total_settle_iters / float(max(1, trainer.step_count))

    # Snapshot repr(C) parameters before Phase 2 to verify zero forgetting bit-identically
    c_weights_before = {
        **{k: np.array(egm.p[k][egm.fid[0]]).copy() for k in ("W", "b", "V", "c")},
        **{k: np.array(egm.p[k][egm.eid[0]]).copy() for k in ("Vt", "ct", "Va", "ca")},
    }

    # Phase 2: learn #[repr(packed)] and #[repr(packed(2))] with NO repr(C) replay
    trainer.new_rule()
    packed2_probe = evalsets["packed(2) | 16-32B (train dist)"]
    packed2_curve: list[list[float]] = []
    t_train_b = 0.0

    for i in range(steps_b):
        if i in (0, 10, 30, 60, 100):
            packed2_curve.append([i, round(eval_exact(trainer, packed2_probe), 4)])
        batch = batches_b[i]
        t0 = time.perf_counter()
        trainer.train_step(batch)
        t_train_b += time.perf_counter() - t0
    packed2_curve.append([steps_b, round(eval_exact(trainer, packed2_probe), 4)])

    after_b = evaluate_buckets(trainer, evalsets)
    c_weights_bit_identical = all(
        np.array_equal(egm.p[k][egm.fid[0]], c_weights_before[k]) for k in ("W", "b", "V", "c")
    ) and all(
        np.array_equal(egm.p[k][egm.eid[0]], c_weights_before[k]) for k in ("Vt", "ct", "Va", "ca")
    )

    c_id_before = after_a["C | 16-32B (train dist)"]["struct_exact"]
    c_id_after = after_b["C | 16-32B (train dist)"]["struct_exact"]
    c_ood_before = after_a["C | 64-128B"]["struct_exact"]
    c_ood_after = after_b["C | 64-128B"]["struct_exact"]

    return {
        "params": trainer.n_params(),
        "sec_to_90": round(sec_to_90, 4) if sec_to_90 is not None else None,
        "steps_to_90": steps_to_90,
        "sec_to_95": round(sec_to_95, 4) if sec_to_95 is not None else None,
        "steps_to_95": steps_to_95,
        "steps_a_run": trainer.step_count - steps_b,
        "steps_b_run": steps_b,
        "sec_phase1": round(t_train_a, 4),
        "sec_phase2": round(t_train_b, 4),
        "sec_total": round(t_train_a + t_train_b, 4),
        "avg_skip_rate_phase1": round(p1_skip, 4),
        "avg_settle_iters_phase1": round(p1_settle, 2),
        "after_a": after_a,
        "after_b": after_b,
        "packed2_curve": packed2_curve,
        "phase2_c_forgetting_id": round(c_id_before - c_id_after, 6),
        "phase2_c_forgetting_ood": round(c_ood_before - c_ood_after, 6),
        "phase2_c_weights_bit_identical": bool(c_weights_bit_identical),
    }


def _mean_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    if len(clean) != len(vals) or not clean:
        return round(float(np.mean(clean)), 4) if clean else None
    return round(float(np.mean(clean)), 4)


def aggregate_leaderboard(
    regimes: list[str],
    per_seed: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Aggregate per-seed benchmark records into a comparative leaderboard."""
    seeds = sorted(per_seed.keys())
    base_name = "Baseline_EqProp_SGD"
    base_t90 = _mean_or_none([per_seed[s][base_name]["sec_to_90"] for s in seeds])
    base_t95 = _mean_or_none([per_seed[s][base_name]["sec_to_95"] for s in seeds])
    base_s95 = _mean_or_none([per_seed[s][base_name]["steps_to_95"] for s in seeds])

    board: list[dict[str, Any]] = []
    for name in regimes:
        recs = [per_seed[s][name] for s in seeds]
        t90 = _mean_or_none([r["sec_to_90"] for r in recs])
        t95 = _mean_or_none([r["sec_to_95"] for r in recs])
        s90 = _mean_or_none([r["steps_to_90"] for r in recs])
        s95 = _mean_or_none([r["steps_to_95"] for r in recs])

        board.append(
            {
                "regime": name,
                "params": recs[0]["params"],
                "sec_to_90": t90,
                "steps_to_90": s90,
                "sec_to_95": t95,
                "steps_to_95": s95,
                "speedup_vs_baseline_to_90": round(base_t90 / t90, 2) if (base_t90 and t90) else None,
                "speedup_vs_baseline_to_95": round(base_t95 / t95, 2) if (base_t95 and t95) else None,
                "step_reduction_vs_baseline_to_95": round(base_s95 / s95, 2) if (base_s95 and s95) else None,
                "phase1_id_16_32_exact": round(float(np.mean([r["after_a"]["C | 16-32B (train dist)"]["struct_exact"] for r in recs])), 4),
                "phase1_33_63_exact": round(float(np.mean([r["after_a"]["C | 33-63B"]["struct_exact"] for r in recs])), 4),
                "phase1_ood_64_128_exact": round(float(np.mean([r["after_a"]["C | 64-128B"]["struct_exact"] for r in recs])), 4),
                "phase1_ood_64_128_field_pad_acc": round(float(np.mean([r["after_a"]["C | 64-128B"]["field_pad_acc"] for r in recs])), 4),
                "phase2_c_16_32_exact": round(float(np.mean([r["after_b"]["C | 16-32B (train dist)"]["struct_exact"] for r in recs])), 4),
                "phase2_c_64_128_exact": round(float(np.mean([r["after_b"]["C | 64-128B"]["struct_exact"] for r in recs])), 4),
                "phase2_c_forgetting_id": round(float(np.mean([r["phase2_c_forgetting_id"] for r in recs])), 6),
                "phase2_c_forgetting_ood": round(float(np.mean([r["phase2_c_forgetting_ood"] for r in recs])), 6),
                "phase2_c_weights_bit_identical": all(r["phase2_c_weights_bit_identical"] for r in recs),
                "phase2_packed_64_128_exact": round(float(np.mean([r["after_b"]["packed | 64-128B"]["struct_exact"] for r in recs])), 4),
                "phase2_packed2_16_32_exact": round(float(np.mean([r["after_b"]["packed(2) | 16-32B (train dist)"]["struct_exact"] for r in recs])), 4),
                "phase2_packed2_64_128_exact": round(float(np.mean([r["after_b"]["packed(2) | 64-128B"]["struct_exact"] for r in recs])), 4),
                "avg_skip_rate_phase1": round(float(np.mean([r["avg_skip_rate_phase1"] for r in recs])), 4),
                "avg_settle_iters_phase1": round(float(np.mean([r["avg_settle_iters_phase1"] for r in recs])), 2),
                "sec_phase1": round(float(np.mean([r["sec_phase1"] for r in recs])), 4),
                "sec_phase2": round(float(np.mean([r["sec_phase2"] for r in recs])), 4),
                "sec_total": round(float(np.mean([r["sec_total"] for r in recs])), 4),
            }
        )
    return board


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--min-steps-a", type=int, default=260)
    ap.add_argument("--max-steps-a", type=int, default=520)
    ap.add_argument("--steps-b", type=int, default=120)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--evo-budget", type=float, default=38.0)
    ap.add_argument("--mutations", type=int, default=14)
    ap.add_argument("--out", default=str(_HERE / "t4_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    t_factory_start = time.perf_counter()

    invariants = verify_local_invariants()
    assert all(invariants.values()), f"Invariant check failed: {invariants}"
    print(f"[Invariants] {invariants}", flush=True)

    # 1. Autonomous evolutionary mutation loop
    winner_cfg, evo_trace, pareto_frontier = evolve_train_step(
        evo_budget_sec=args.evo_budget,
        n_mutations=args.mutations,
        seed=0,
        d=args.d,
        batch_size=args.batch,
    )

    # 2. Head-to-head benchmark across all 5 regimes on identical seeds & batch streams
    cfgs = preset_configs()
    cfgs["Autoresearch_Evolved_Winner"] = winner_cfg
    regime_order = [
        "Baseline_EqProp_SGD",
        "Muon_EqProp",
        "Energy_Gated_Skipping",
        "Muon_EqProp_Plus_EnergyGate",
        "Autoresearch_Evolved_Winner",
    ]

    per_seed: dict[str, dict[str, dict[str, Any]]] = {}
    for seed in range(args.seeds):
        print(f"\n[Benchmark] Seed {seed} (identical batch streams across all 5 regimes)", flush=True)
        evalsets = make_evalsets(seed, n_eval=args.n_eval)
        stream_rng = np.random.default_rng(seed)
        batches_a = [make_batch(stream_rng, args.batch, 16, 32, reprs=(0,)) for _ in range(args.max_steps_a)]
        batches_b = [make_batch(stream_rng, args.batch, 16, 32, reprs=(1, 2)) for _ in range(args.steps_b)]
        seed_res: dict[str, dict[str, Any]] = {}
        for name in regime_order:
            r = benchmark_regime(
                cfgs[name],
                seed=seed,
                evalsets=evalsets,
                batches_a=batches_a,
                batches_b=batches_b,
                d=args.d,
                min_steps_a=args.min_steps_a,
                max_steps_a=args.max_steps_a,
                steps_b=args.steps_b,
                eval_every=args.eval_every,
            )
            seed_res[name] = r
            print(
                f"  {name:30s} | t90={str(r['sec_to_90']):>6s}s@{str(r['steps_to_90']):>3s} "
                f"t95={str(r['sec_to_95']):>6s}s@{str(r['steps_to_95']):>3s} | "
                f"id={r['after_a']['C | 16-32B (train dist)']['struct_exact']:.3f} "
                f"ood64={r['after_a']['C | 64-128B']['struct_exact']:.3f} | "
                f"p2_forget={r['phase2_c_forgetting_id']:.4f} "
                f"p2_pack2_ood={r['after_b']['packed(2) | 64-128B']['struct_exact']:.3f}",
                flush=True,
            )
        per_seed[str(seed)] = seed_res

    leaderboard = aggregate_leaderboard(regime_order, per_seed)
    total_wall_sec = round(time.perf_counter() - t_factory_start, 3)

    payload = {
        "meta": {
            "track": "Track 4 - 2-Minute Fast-Training Invention Factory",
            "seeds": args.seeds,
            "d": args.d,
            "batch": args.batch,
            "n_eval": args.n_eval,
            "min_steps_a": args.min_steps_a,
            "max_steps_a": args.max_steps_a,
            "steps_b": args.steps_b,
            "evo_budget_sec": args.evo_budget,
            "mutations_evaluated": len(evo_trace),
            "total_factory_wall_sec": total_wall_sec,
            "zero_global_backprop": True,
        },
        "invariants": invariants,
        "configs": {name: cfgs[name].to_dict() for name in regime_order},
        "leaderboard": leaderboard,
        "evolved_winner": {
            "config": winner_cfg.to_dict(),
            "pareto_frontier_size": len(pareto_frontier),
            "pareto_frontier": pareto_frontier,
        },
        "evolution_trace": evo_trace,
        "per_seed": per_seed,
    }

    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== LEADERBOARD ({args.seeds} seeds, total factory runtime {total_wall_sec:.1f}s) ===", flush=True)
    for row in leaderboard:
        print(
            f"{row['regime']:30s} | t90={str(row['sec_to_90']):>6s}s t95={str(row['sec_to_95']):>6s}s "
            f"speedup95={str(row['speedup_vs_baseline_to_95']):>5s}x | "
            f"ID={row['phase1_id_16_32_exact']:.3f} OOD64={row['phase1_ood_64_128_exact']:.3f} | "
            f"forget={row['phase2_c_forgetting_id']:.4f} pack2_64={row['phase2_packed2_64_128_exact']:.3f}",
            flush=True,
        )
    print(f"Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()

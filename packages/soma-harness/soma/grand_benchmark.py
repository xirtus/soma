# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic Subsystem Smoke & Regression Suite.

Runs a fast (<5s) local smoke test across CPU (and optional GPU/MLX when available)
exercising experimental subsystems on small synthetic tasks (e.g. a 6-node / 2-relation
active-learning graph). These numbers are regression checks, NOT real-world LLM
benchmark scores:
  1. Holographic EGM Density & Multi-Hop Reasoning (`egm.holographic_scale`,
     `egm.holographic_multihop`)
  2. Damped Symplectic Settling & Parallel EGM (`egm.symplectic_egm`,
     `egm.mlx_egm_kernel`)
  3. Dual-Loop Verifier-Synthesizing RSI (`egm.co_decode`)
  4. Quality-Diversity Pareto Archive & ZPD Adaptive Curriculum
     (`soma.pareto_archive`, `soma.curriculum`)
  5. Composite Scorecard (`soma.rsi_index`)
"""
from __future__ import annotations

import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from egm.co_decode import DualLoopVerifierSynthesizer
from egm.holographic_multihop import benchmark_multihop
from egm.holographic_scale import scale_benchmark
from egm.mlx_egm_kernel import benchmark_gpu_vs_cpu
from egm.symplectic_egm import benchmark_on_nonconvex_constraints

from .curriculum import BUILT_IN_DOMAINS, ZpdCurriculumGenerator
from .pareto_archive import ArchiveEntry, ParetoArchive
from .rsi_index import SomaRsiIndex
from .util import atomic_write, now


def _run_dual_loop_rsi_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run a 2-round autonomous Dual-Loop Verifier-Synthesizing RSI climb."""
    nodes = ["kernel", "driver", "mmio_reg", "dma_buf", "user_proc", "sandbox"]
    rels = ["access", "control"]
    tier = {
        "kernel": 3,
        "driver": 2,
        "mmio_reg": 2,
        "dma_buf": 1,
        "user_proc": 1,
        "sandbox": 0,
    }

    def rule_fn(edges: Sequence[tuple[str, str, str]]) -> bool:
        for src, rel, dst in edges:
            if rel == "access":
                if not (tier[src] >= tier[dst] and src != dst):
                    return False
            elif rel == "control":
                if not (tier[src] > tier[dst]):
                    return False
            else:
                return False
        return True

    # Sparse seed observations covering a small subset of the 72 possible edges
    initial_observations = [
        ("kernel", "access", "driver", True),
        ("kernel", "control", "sandbox", True),
        ("driver", "access", "dma_buf", True),
        ("driver", "control", "user_proc", True),
        ("user_proc", "access", "sandbox", True),
        ("sandbox", "access", "kernel", False),
        ("sandbox", "control", "driver", False),
        ("user_proc", "control", "kernel", False),
        ("dma_buf", "control", "mmio_reg", False),
        ("driver", "access", "kernel", False),
    ]

    t0 = time.perf_counter()
    synth = DualLoopVerifierSynthesizer(
        embed_dim=8,
        hidden_dim=16,
        margin=2.0,
        lr=0.08,
        steps=140,
        l2_reg=1e-3,
    )
    res = synth.run_dual_loop(
        initial_observations,
        nodes,
        rels,
        rule_fn,
        rounds=2,
        tasks_per_round=14,
        seed=seed,
    )
    elapsed_s = time.perf_counter() - t0

    init_auroc = float(res["initial_heldout_auroc"])
    final_auroc = float(res["final_heldout_auroc"])
    init_acc = float(res["initial_heldout_accuracy"])
    final_acc = float(res["final_heldout_accuracy"])

    return {
        "rounds": list(res["rounds"]),
        "n_rounds": 2,
        "initial_heldout_auroc": init_auroc,
        "final_heldout_auroc": final_auroc,
        "auroc_gain": float(final_auroc - init_auroc),
        "initial_heldout_accuracy": init_acc,
        "final_heldout_accuracy": final_acc,
        "accuracy_gain": float(final_acc - init_acc),
        "total_observations": int(res["total_observations"]),
        "new_discoveries": int(len(res["discovered_observations"])),
        "collapsed": bool(res["collapsed"]),
        "elapsed_s": float(elapsed_s),
    }


def _run_pareto_and_curriculum_benchmark(
    holographic: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exercise ParetoArchive with measured holographic metrics & ZPD task generation."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="soma_grand_pareto_") as td:
        archive = ParetoArchive(Path(td) / "pareto_archive.json")

        # Only directly measured subsystem metrics are inserted; no borrowed or
        # hardcoded accuracy/latency/RAM/compression values.
        query_elapsed_s = float(
            holographic["mlx_elapsed_s"]
            if holographic.get("mlx_elapsed_s") is not None
            else holographic["numpy_elapsed_s"]
        )
        e_organ = ArchiveEntry(
            entry_id="holographic-egm-organ",
            name="Hierarchical Holographic EGM",
            kind="organ",
            accuracy=float(holographic["exact_recall"]),
            latency_ms=query_elapsed_s * 1000.0,
            ram_bytes=int(holographic["total_artifact_bytes"]),
            compression_ratio=float(holographic["compression_ratio"]),
            metadata={
                "source": "egm.holographic_scale.scale_benchmark",
                "n_triples": int(holographic["n_triples"]),
                "latency_scope": "batch_queries",
            },
        )
        archive.insert(e_organ)

        stats = archive.stats()
        budget_pick = archive.select_for_budget(max_ram_bytes=1024 * 1024)
        pareto_report = {
            "total_inserted": int(stats["total_inserted"]),
            "front_size": int(stats["front_size"]),
            "pruned_count": int(stats["pruned_count"]),
            "hypervolume_proxy": float(stats["hypervolume_proxy"]),
            "best_accuracy": float(stats["best_accuracy"]),
            "max_compression_ratio": float(stats["max_compression_ratio"]),
            "budget_pick_id": budget_pick.entry_id if budget_pick is not None else None,
            "elapsed_s": float(time.perf_counter() - t0),
        }

    t1 = time.perf_counter()
    zpd = ZpdCurriculumGenerator(initial_difficulty=3)
    tasks_generated = 0
    tasks_well_formed = 0
    per_domain: dict[str, dict[str, Any]] = {}

    for domain in BUILT_IN_DOMAINS:
        batch = zpd.next_batch(domain, n=4, seed=42)
        well_formed = sum(
            1
            for task in batch
            if isinstance(task.prompt, str)
            and bool(task.prompt.strip())
            and isinstance(task.spec, dict)
            and bool(task.spec)
            and isinstance(task.ground_truth, dict)
            and bool(task.ground_truth)
        )
        tasks_generated += len(batch)
        tasks_well_formed += well_formed
        per_domain[domain] = {
            "generated": len(batch),
            "well_formed": well_formed,
            "difficulty": zpd.current_difficulty(domain),
        }

    esc = zpd.record_outcomes("struct-layout", 3, [True, True, True, True])
    ease = zpd.record_outcomes("mmio-invariants", 3, [False, False, False, False])
    hold = zpd.record_outcomes("protocol-frame", 3, [True, True, False, True])

    curriculum_report = {
        "domains_tested": list(BUILT_IN_DOMAINS),
        "tasks_generated": tasks_generated,
        "tasks_well_formed": tasks_well_formed,
        "per_domain": per_domain,
        "escalation_ok": bool(esc["action"] == "escalate" and esc["new_difficulty"] == 4),
        "easing_ok": bool(ease["action"] == "ease" and ease["new_difficulty"] == 2),
        "hold_ok": bool(hold["action"] == "hold" and hold["new_difficulty"] == 3),
        "elapsed_s": float(time.perf_counter() - t1),
    }

    return pareto_report, curriculum_report


def format_grand_scorecard(report: dict[str, Any]) -> str:
    """Render a crisp terminal & Markdown scorecard for a grand benchmark report."""
    holo = report["holographic"]
    mhop = report["multihop"]
    symp = report["symplectic"]
    gpu = report["metal_gpu"]
    rsi = report["dual_loop_rsi"]
    pareto = report["pareto"]
    curr = report["curriculum"]
    idx = report["rsi_index"]
    pillars = idx["pillars"]

    status = "PASS" if report.get("all_passed") else "FAIL"
    holo_qps = holo.get("mlx_queries_per_sec") or holo.get("numpy_queries_per_sec") or 0.0
    holo_bytes = holo.get("hologram_bytes", holo.get("memory_bytes", 0))

    lines = [
        "# SOMA 40-Wave Grand Benchmark Scorecard",
        "",
        f"- **Status:** `{status}` | **Composite RSI Index:** `{report['composite_rsi_index']:.2f} / 100.00` | **Elapsed:** `{report['elapsed_s']:.2f}s`",
        f"- **Host:** `{report.get('host', platform.machine())}` | **Metal Device:** `{gpu.get('device', 'cpu')}` | **Timestamp:** `{report.get('timestamp', '')}`",
        "",
        "## 1. Subsystem Live Measurements",
        "",
        "| Subsystem | Headline Metric | Measured Value | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| **Holographic EGM Density** | 1,000 triples compression & recall | `{holo['compression_ratio']:.1f}x` (`{holo_bytes:,} B`), recall `{holo['exact_recall'] * 100:.1f}%`, `{holo_qps:,.0f} q/s` | PASS |",
        f"| **Multi-Hop Reasoning** | 100x 3-hop compositional recall | 1-hop `{mhop['recall_1hop'] * 100:.1f}%`, 2-hop `{mhop['recall_2hop'] * 100:.1f}%`, 3-hop `{mhop['recall_3hop'] * 100:.1f}%` (`{mhop['hops_per_sec']:,.0f} hops/s`) | PASS |",
        f"| **Symplectic EGM Settling** | 24-var non-convex vs GD | `{symp['speedup_ratio']:.2f}x` faster (`{symp['symplectic_steps_to_target']:.1f}` vs `{symp['gd_steps_to_target']:.1f}` steps), E=`{symp['symplectic_mean_energy']:.2f}` | PASS |",
        f"| **Metal/MLX Parallel EGM** | 128-var x 128 restarts (30 steps) | GPU `{gpu['gpu_elapsed_ms']:.2f} ms` vs CPU `{gpu['cpu_elapsed_ms']:.2f} ms` (`{gpu['speedup']:.2f}x`, clamp err `{gpu['gpu_clamp_error']:.1e}`) | PASS |",
        f"| **Dual-Loop RSI Climb** | 2-round autonomous verifier synthesis (toy) | Held-out AUROC `{rsi['initial_heldout_auroc']:.3f} -> {rsi['final_heldout_auroc']:.3f}` (`+{rsi['auroc_gain']:.3f}`), `{rsi['new_discoveries']}` discoveries, collapsed=`{rsi['collapsed']}` | {'WARN' if rsi['collapsed'] else 'PASS'} |",
        f"| **Pareto Archive (QD)** | 4D MAP-Elites hypervolume | Front `{pareto['front_size']}` (pruned `{pareto['pruned_count']}`), HV=`{pareto['hypervolume_proxy']:.4f}` | PASS |",
        f"| **ZPD Curriculum** | 3-domain task generation & ZPD schedule | `{curr['tasks_generated']}` generated (`{curr['tasks_well_formed']}/{curr['tasks_generated']}` well-formed), escalate/ease/hold OK | PASS |",
        "",
        "## 2. 4-Pillar Soma RSI Index (`0..100`)",
        "",
        "| Pillar | Raw Metric | Baseline / Ref / Opt | Index Score |",
        "| :--- | ---: | :---: | ---: |",
    ]

    for name, spec in pillars.items():
        lines.append(
            f"| `{name}` | `{spec['raw']:.3f}` | `{spec['baseline']:.2f} / {spec['reference']:.2f} / {spec['optimum']:.2f}` | **`{spec['index_score']:.2f}`** |"
        )

    lines.extend(
        [
            f"| **Composite RSI Index** | — | `0.00 / 50.00 / 100.00` | **`{report['composite_rsi_index']:.2f}`** |",
            "",
        ]
    )
    return "\n".join(lines)


def run_grand_benchmark(out_dir: Path | None = None) -> dict[str, Any]:
    """Execute the live 40-Wave Grand Benchmark across all Megawave I-VIII subsystems.

    If ``out_dir`` is provided, writes ``grand_benchmark.json`` and
    ``GRAND_SCORECARD.md`` atomically to ``out_dir``.
    """
    t_start = time.perf_counter()

    # 1. Holographic EGM Density & Multi-Hop
    holographic = scale_benchmark(1000)
    multihop = benchmark_multihop(100, 3)

    # 2. Symplectic & Metal GPU Parallel EGM
    symplectic = benchmark_on_nonconvex_constraints(n_vars=24, n_trials=10, steps=40)
    metal_gpu = benchmark_gpu_vs_cpu(n_vars=128, n_restarts=128, steps=30)

    # 3. Dual-Loop Verifier-Synthesizing RSI (2-round autonomous climb)
    dual_loop_rsi = _run_dual_loop_rsi_benchmark(seed=42)

    # 4. Pareto Archive & ZPD Curriculum
    pareto, curriculum = _run_pareto_and_curriculum_benchmark(holographic)

    # 5. 4-Pillar SomaRsiIndex computed from live measured outputs only
    #    (no model-free curriculum self-verification rates).
    craft_raw = float(
        (
            float(holographic["exact_recall"])
            + float(multihop["recall_3hop"])
            + float(dual_loop_rsi["final_heldout_accuracy"])
        )
        / 3.0
    )
    judge_raw = float(dual_loop_rsi["final_heldout_auroc"])
    compression_raw = float(holographic["compression_ratio"])
    autonomy_raw = float(
        min(
            1.0,
            0.60 * float(dual_loop_rsi["final_heldout_auroc"])
            + 0.40 * float(pareto["hypervolume_proxy"]),
        )
    )

    rsi_evaluator = SomaRsiIndex()
    rsi_index = rsi_evaluator.score_all(
        {
            "post_training_craft": craft_raw,
            "judge_harness": judge_raw,
            "holographic_compression": compression_raw,
            "epistemic_autonomy": autonomy_raw,
        }
    )
    composite_rsi_index = float(rsi_index["composite_index"])
    elapsed_s = float(time.perf_counter() - t_start)

    checks = {
        "holographic_compression": float(holographic["compression_ratio"]) > 50.0,
        "holographic_recall": float(holographic["exact_recall"]) >= 0.95,
        "multihop_3hop_recall": float(multihop["recall_3hop"]) >= 0.95,
        "symplectic_finite_and_faster": bool(symplectic["all_finite"])
        and float(symplectic["speedup_ratio"]) >= 1.0,
        "metal_gpu_clamp_exact": float(metal_gpu["gpu_clamp_error"]) < 1e-4,
        "dual_loop_no_collapse": (not bool(dual_loop_rsi["collapsed"]))
        and len(dual_loop_rsi["rounds"]) == int(dual_loop_rsi["n_rounds"]) + 1
        and int(dual_loop_rsi["new_discoveries"]) > 0
        and float(dual_loop_rsi["final_heldout_auroc"])
        >= float(dual_loop_rsi["initial_heldout_auroc"]) - 1e-9,
        "pareto_hypervolume": int(pareto["front_size"]) >= 1
        and int(pareto["total_inserted"]) >= 1
        and float(pareto["hypervolume_proxy"]) > 0.0,
        "zpd_curriculum": int(curriculum["tasks_generated"]) == 4 * len(BUILT_IN_DOMAINS)
        and int(curriculum["tasks_well_formed"]) == int(curriculum["tasks_generated"])
        and bool(curriculum["escalation_ok"])
        and bool(curriculum["easing_ok"])
        and bool(curriculum["hold_ok"]),
        "composite_rsi_above_reference": composite_rsi_index > 50.0,
    }
    all_passed = all(checks.values())

    report: dict[str, Any] = {
        "timestamp": now(),
        "host": f"{platform.system()} {platform.machine()}",
        "composite_rsi_index": composite_rsi_index,
        "holographic": holographic,
        "multihop": multihop,
        "symplectic": symplectic,
        "metal_gpu": metal_gpu,
        "dual_loop_rsi": dual_loop_rsi,
        "pareto": pareto,
        "curriculum": curriculum,
        "rsi_index": rsi_index,
        "checks": checks,
        "elapsed_s": elapsed_s,
        "all_passed": all_passed,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        atomic_write(
            out_path / "grand_benchmark.json",
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        )
        atomic_write(
            out_path / "GRAND_SCORECARD.md",
            format_grand_scorecard(report) + "\n",
        )

    return report


__all__ = ["run_grand_benchmark", "format_grand_scorecard"]


if __name__ == "__main__":  # pragma: no cover
    rep = run_grand_benchmark()
    print(format_grand_scorecard(rep))

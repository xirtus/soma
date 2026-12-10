# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 3: Full-Stack Real-Weights Autonomous Campaign Orchestrator.

Combines four Soma subsystems into a single end-to-end verifiable campaign
against real local MLX weights (e.g. ``Qwen3-1.7B-4bit-fnords``) or a fast
deterministic mock generator for CI:

1. Wave 1D (:func:`~soma.real_campaign.run_real_campaign`): ZPD curriculum,
   SelfPlayForge multi-turn repair, Dream-RSI pre-screening, SIM Dual-Split
   Gate, Epigenetics, 4D ParetoArchive, SomaSafetyAuditor, Wave 0 v1.0 schema
   validation, and ApexLM ``REPORT.md``.
2. Wave 1A (:func:`~soma.mlx_hooks.run_live_residual_probe`): Live non-invasive
   :class:`~soma.mlx_hooks.ResidualStreamTap` mid-layer ``h_mid`` capture,
   :class:`~soma.mlx_neural.MlxFastWeightCortex` residual-stream modulation,
   and :class:`~soma.mlx_neural.MlxWorldModelCritic` direct hidden-state
   scoring.
3. Wave 27 (:class:`~soma.holographic_code.HolographicCodebaseMemory`):
   16 KB hierarchical HRR holographic codebase organ compiled from
   ``crates/soma-core/src``.
4. Wave 28 + Wave 0 (:class:`~soma.lineage.LineageGraph`): Phylogenetic
   provenance DAG + BLAKE3 Merkle provenance export verified against
   :func:`soma_contract.v1_types.validate_v1` (``soma.lineage/1.0``).

Writes ``<out_dir>/WAVE3_SUMMARY.json`` and ``<out_dir>/WAVE3_REPORT.md``.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from soma_contract.v1_types import compute_lineage_merkle_root, validate_v1

from .holographic_code import HolographicCodebaseMemory
from .lineage import LineageGraph
from .mlx_hooks import ResidualStreamTap, run_live_residual_probe
from .mlx_neural import MlxFastWeightCortex, MlxWorldModelCritic
from .real_campaign import run_real_campaign
from .util import atomic_write, now

DEFAULT_PROBE_PROMPT = (
    "Compute the exact Rust #[repr(C)] ABI layout (size, align, tail, pads, offsets) "
    "for struct S { f0: u8, f1: u64, f2: u16 } and verify MMIO volatile fence ordering."
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CODEBASE_ROOT = _REPO_ROOT / "crates" / "soma-core" / "src"


class _SyntheticBlock(nn.Module):
    """Minimal MLX transformer block for fast CI residual-stream probing."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.fc2(nn.gelu(self.fc1(self.norm(x))))


class _SyntheticInner(nn.Module):
    def __init__(self, vocab_size: int, dim: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = [_SyntheticBlock(dim) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(dim)

    def __call__(self, input_ids: mx.array) -> mx.array:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _SyntheticMlxModel(nn.Module):
    def __init__(self, vocab_size: int = 128, dim: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        mx.random.seed(42)
        self.model = _SyntheticInner(vocab_size, dim, num_layers)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        mx.eval(self.parameters())

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lm_head(self.model(input_ids))


def _run_synthetic_residual_probe(
    model_path: Path,
    *,
    cortex_dim: int = 64,
    inject_scale: float = 0.25,
    surprise: float = 1.0,
) -> dict[str, Any]:
    """Run the same ResidualStreamTap + Cortex + Critic probe on a tiny MLX model."""
    model = _SyntheticMlxModel(vocab_size=128, dim=64, num_layers=4)
    input_ids = mx.array([[3, 11, 27, 42, 65, 91]], dtype=mx.int32)
    cortex = MlxFastWeightCortex(dim=cortex_dim)
    critic = MlxWorldModelCritic(feat_dim=256, latent_dim=64, hidden_dim=128, seed=0)

    with ResidualStreamTap(
        model,
        layer_idx=None,
        cortex=cortex,
        critic=critic,
        inject_scale=inject_scale,
    ) as tap:
        logits_before = model(input_ids)
        assert tap.last_hidden is not None
        h_before = tap.last_hidden
        mx.eval(logits_before, h_before)

        k_proj = tap.project_to_cortex(h_before)
        k_vec = mx.mean(k_proj.reshape(-1, cortex.dim), axis=0)
        k_norm = mx.sqrt(mx.sum(k_vec * k_vec) + 1e-8)
        v_target = mx.roll(k_vec, shift=max(1, cortex.dim // 4)) * -1.0
        v_norm = mx.sqrt(mx.sum(v_target * v_target) + 1e-8)
        v_target = v_target * (k_norm / v_norm)
        mx.eval(k_vec, v_target)

        cortex.update_hidden(k_vec, v_target, surprise=surprise, lr=0.25)

        logits_after = model(input_ids)
        assert tap.last_hidden is not None
        h_after = tap.last_hidden
        mx.eval(logits_after, h_after)

        _ = tap.score_with_critic(critic, h_ctx=h_before)
        t0 = time.perf_counter()
        pred = tap.score_with_critic(critic, h_ctx=h_before)
        critic_latency_ms = (time.perf_counter() - t0) * 1000.0

        h_before_f32 = h_before.astype(mx.float32)
        h_after_f32 = h_after.astype(mx.float32)
        logits_before_f32 = logits_before.astype(mx.float32)
        logits_after_f32 = logits_after.astype(mx.float32)

        delta_h = h_after_f32 - h_before_f32
        delta_logits = logits_after_f32 - logits_before_f32
        delta_norm_arr = mx.sqrt(mx.sum(delta_h * delta_h))
        logits_delta_norm_arr = mx.sqrt(mx.sum(delta_logits * delta_logits))
        finite_arr = (
            mx.all(mx.isfinite(h_before_f32))
            & mx.all(mx.isfinite(h_after_f32))
            & mx.all(mx.isfinite(logits_before_f32))
            & mx.all(mx.isfinite(logits_after_f32))
        )
        mx.eval(delta_norm_arr, logits_delta_norm_arr, finite_arr)

        delta_norm = float(delta_norm_arr.item())
        logits_delta_norm = float(logits_delta_norm_arr.item())
        all_finite = bool(finite_arr.item()) and all(
            math.isfinite(x)
            for x in (
                delta_norm,
                logits_delta_norm,
                pred.pass_prob,
                pred.epistemic_surprise,
                pred.latent_norm,
                pred.score,
            )
        )

        return {
            "model_path": str(model_path),
            "layer_idx": tap.layer_idx,
            "num_layers": len(model.model.layers),
            "h_mid_shape": [int(d) for d in h_after.shape],
            "h_mid_dtype": str(h_after.dtype),
            "delta_norm": delta_norm,
            "logits_delta_norm": logits_delta_norm,
            "critic_latency_ms": float(critic_latency_ms),
            "all_finite": all_finite,
            "cortex_dim": cortex.dim,
            "cortex_updates": cortex.updates,
            "inject_scale": float(inject_scale),
            "critic_prediction": {
                "pass_prob": float(pred.pass_prob),
                "failure_mode": str(pred.failure_mode),
                "epistemic_surprise": float(pred.epistemic_surprise),
                "latent_norm": float(pred.latent_norm),
                "score": float(pred.score),
            },
            "mode": "synthetic_mlx",
        }


def _provenance_to_v1_lineage(merkle_prov: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``LineageGraph.export_merkle_provenance`` doc to ``soma.lineage/1.0``."""
    raw_epochs = list(merkle_prov.get("epochs") or [])
    active_epoch = int(merkle_prov.get("active_epoch") or 0)

    spine_hash = ""
    for ep in raw_epochs:
        if int(ep["epoch"]) == active_epoch and ep.get("spine_hash"):
            spine_hash = str(ep["spine_hash"])
            break
    if not spine_hash and raw_epochs:
        spine_hash = str(raw_epochs[0].get("spine_hash") or "")

    epochs_v1: list[dict[str, Any]] = []
    for ep in raw_epochs:
        parent = ep.get("parent")
        parent_hash = ep.get("parent_hash")
        epochs_v1.append(
            {
                "epoch": int(ep["epoch"]),
                "hash": str(ep["content_hash"]),
                "parent": int(parent) if parent is not None else None,
                "parent_hash": str(parent_hash) if parent_hash is not None else None,
            }
        )

    crafts_v1: list[dict[str, Any]] = []
    for craft in merkle_prov.get("crafts") or []:
        prov = craft.get("provenance") or {}
        parent_hashes: list[str] = []
        for p in prov.get("parents") or []:
            if isinstance(p, dict) and p.get("hash"):
                parent_hashes.append(str(p["hash"]))
        crafts_v1.append(
            {
                "name": str(craft["name"]),
                "version": str(craft.get("version") or "0.1.0"),
                "hash": str(craft["hash"]),
                "parents": parent_hashes,
            }
        )

    doc: dict[str, Any] = {
        "schema": "soma.lineage/1.0",
        "bundle": str(merkle_prov.get("bundle") or "living"),
        "spine_hash": spine_hash,
        "active_epoch": active_epoch,
        "epochs": epochs_v1,
        "crafts": crafts_v1,
        "merkle_root": "",
        "created_at": now(),
    }
    doc["merkle_root"] = compute_lineage_merkle_root(doc)
    return doc


def _render_wave3_report(summary: dict[str, Any]) -> str:
    """Render a comprehensive Markdown report combining all Wave 3 measurements."""
    camp = summary["campaign"]
    rsi = summary["rsi_index"]
    sim = camp["sim_summary"]
    sp = camp["selfplay_summary"]
    probe = summary["residual_probe"]
    holo = summary["holographic_codebase"]
    lin = summary["lineage"]
    safety = summary["safety_audit"]

    status_badge = "PASS" if summary["passed"] else "FAIL"
    lines: list[str] = [
        f"# Soma Wave 3 Autonomous Campaign Report ({summary['model_name']})",
        "",
        f"- **Status**: `{status_badge}`",
        f"- **Model Path**: `{summary['model_path']}`",
        f"- **Execution Mode**: `{'real_mlx' if summary['used_real_mlx'] else 'deterministic_mock'}`",
        f"- **Wave 0 v1.0 Schema Valid**: `{summary['v1_schema_valid']}`",
        f"- **Wave 35 Safety Audit Passed**: `{safety['passed']}`",
        f"- **Total Wall Time**: `{summary['elapsed_s']:.2f} s`",
        "",
        "## 1. Autonomous RSI Campaign (Wave 1D / 17 / 24 / 31 / 32 / 33 / 35)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Composite RSI Index | `{float(rsi.get('composite_index', 0.0)):.4f}` |",
        f"| Iterations Run / Accepted | `{sim.get('iterations_run', 0)}` / `{sim.get('accepted_iterations', 0)}` |",
        f"| Baseline -> Final Dev Score | `{float(sim.get('baseline_dev', 0.0)):.4f}` -> `{float(sim.get('final_dev', 0.0)):.4f}` |",
        f"| Baseline -> Final Locked Score | `{float(sim.get('baseline_locked', 0.0)):.4f}` -> `{float(sim.get('final_locked', 0.0)):.4f}` |",
        f"| SelfPlayForge Solved / Total | `{sp.get('solved_count', 0)}` / `{sp.get('total_tasks', 0)}` |",
        f"| 4D Pareto Front Size | `{summary['pareto_front_size']}` |",
        f"| Mean Generation Latency | `{float(camp.get('mean_latency_ms', 0.0)):.2f} ms` |",
        f"| ApexLM Campaign Report | `{summary['campaign_report_path']}` |",
        "",
        "## 2. Live Residual-Stream Probe (Wave 1A: ResidualStreamTap + Cortex + Critic)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Probe Mode | `{probe.get('mode', 'real_mlx')}` |",
        f"| Tapped Layer | `{probe['layer_idx']} / {probe['num_layers']}` |",
        f"| Captured `h_mid` Shape | `{probe['h_mid_shape']}` (`{probe['h_mid_dtype']}`) |",
        f"| Fast-Weight Injection `delta_norm` | `{probe['delta_norm']:.6f}` |",
        f"| Output Logits `logits_delta_norm` | `{probe['logits_delta_norm']:.6f}` |",
        f"| `MlxWorldModelCritic` Latency | `{probe['critic_latency_ms']:.3f} ms` |",
        f"| All Tensors Finite | `{probe['all_finite']}` |",
        f"| Critic Pass Prob / Failure Mode | `{probe['critic_prediction']['pass_prob']:.4f}` / `{probe['critic_prediction']['failure_mode']}` |",
        "",
        "## 3. Holographic Codebase Memory (Wave 27: `crates/soma-core/src`)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Indexed Repository | `{holo['repo_root']}` |",
        f"| Files / Nodes / Triples | `{holo['n_files']}` / `{holo['n_nodes']}` / `{holo['n_triples']}` |",
        f"| Superposition Tensor Size | `{holo['memory_bytes']} bytes` ({holo['memory_bytes'] / 1024.0:.2f} KB) |",
        f"| Compression Ratio | `{holo['compression_ratio']:.2f}x` |",
        f"| Sampled Associative Recall | `{holo['recall_sample']:.4f}` |",
        "",
        "## 4. Phylogenetic Lineage & Merkle Provenance (Wave 28 + Wave 0)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Acyclic & Hash-Linked | `{lin['valid']}` |",
        f"| Epochs / Crafts / Receipts / Edges | `{lin['epoch_count']}` / `{lin['craft_count']}` / `{lin['receipt_count']}` / `{lin['edge_count']}` |",
        f"| Wave 28 Merkle Root | `{lin['merkle_root']}` |",
        f"| Wave 0 `soma.lineage/1.0` Merkle Root | `{lin['v1_merkle_root']}` |",
        f"| Wave 0 `validate_v1(..., 'lineage')` | `{lin['v1_schema_valid']}` |",
        f"| Provenance JSON | `{lin['provenance_path']}` |",
        "",
    ]
    return "\n".join(lines)


def run_wave3_qwen17b_campaign(
    model_path: Path | str,
    out_dir: Path | str,
    *,
    max_iterations: int = 2,
    max_tokens: int = 32,
    generate_fn: Callable[..., str] | None = None,
    codebase_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run the complete Wave 3 real-weights autonomous Soma campaign.

    Combines ``run_real_campaign``, ``run_live_residual_probe``,
    ``HolographicCodebaseMemory.compile_repo`` on ``crates/soma-core/src``,
    and ``LineageGraph.build_from_bundle`` + ``export_merkle_provenance``
    validated against Wave 0 ``v1_types.validate_v1(..., "lineage")``.

    Writes ``<out_dir>/WAVE3_SUMMARY.json`` and ``<out_dir>/WAVE3_REPORT.md``.
    """
    t0 = time.perf_counter()
    model_p = Path(model_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    used_real_mlx = generate_fn is None

    # 1. Wave 1D: Real-weights autonomous RSI campaign
    campaign_res = run_real_campaign(
        model_p,
        out_p,
        max_iterations=max_iterations,
        max_tokens=max_tokens,
        generate_fn=generate_fn,
    )

    # 2. Wave 1A: Live ResidualStreamTap + MlxFastWeightCortex + MlxWorldModelCritic probe
    if used_real_mlx:
        probe_res = run_live_residual_probe(
            model_p,
            DEFAULT_PROBE_PROMPT,
            cortex_dim=64,
            inject_scale=0.25,
            surprise=1.0,
        )
        probe_res["h_mid_shape"] = [int(d) for d in probe_res["h_mid_shape"]]
        probe_res["mode"] = "real_mlx"
    else:
        probe_res = _run_synthetic_residual_probe(
            model_p,
            cortex_dim=64,
            inject_scale=0.25,
            surprise=1.0,
        )

    # 3. Wave 27: Compile 16 KB HolographicCodebaseMemory organ on crates/soma-core/src
    target_repo = Path(codebase_root) if codebase_root is not None else _DEFAULT_CODEBASE_ROOT
    holographic = HolographicCodebaseMemory(dim=1024, storage_dtype="float16")
    holo_summary = holographic.compile_repo(target_repo, n_buckets=16, sub_dim=512)
    holo_summary["repo_root"] = str(target_repo.resolve())

    # 4. Wave 28 + Wave 0: LineageGraph + Merkle provenance verified against v1.0 lineage schema
    bundle_dir = Path(campaign_res["bundle_path"])
    lineage_graph = LineageGraph.build_from_bundle(bundle_dir)
    provenance_path = out_p / "lineage_merkle_provenance.json"
    merkle_prov = lineage_graph.export_merkle_provenance(out_path=provenance_path)

    lineage_v1_doc = _provenance_to_v1_lineage(merkle_prov)
    validate_v1(lineage_v1_doc, "lineage")
    lineage_v1_valid = True

    lineage_summary: dict[str, Any] = {
        "valid": bool(merkle_prov["verification"]["valid"]),
        "errors": list(merkle_prov["verification"]["errors"]),
        "merkle_root": str(merkle_prov["merkle_root"]),
        "v1_merkle_root": str(lineage_v1_doc["merkle_root"]),
        "v1_schema_valid": lineage_v1_valid,
        "epoch_count": len(merkle_prov["epochs"]),
        "craft_count": len(merkle_prov["crafts"]),
        "receipt_count": len(merkle_prov["receipts"]),
        "edge_count": len(merkle_prov["edges"]),
        "provenance_path": str(provenance_path),
    }

    safety_audit = campaign_res["safety_audit"]
    v1_schema_valid = bool(campaign_res["v1_schema_valid"] and lineage_v1_valid)
    passed = bool(
        campaign_res["passed"]
        and v1_schema_valid
        and safety_audit["passed"]
        and probe_res["all_finite"]
        and lineage_summary["valid"]
        and holo_summary["n_triples"] > 0
    )

    elapsed_s = time.perf_counter() - t0
    summary_path = out_p / "WAVE3_SUMMARY.json"
    report_path = out_p / "WAVE3_REPORT.md"

    summary: dict[str, Any] = {
        "passed": passed,
        "v1_schema_valid": v1_schema_valid,
        "safety_audit": safety_audit,
        "model_path": str(model_p),
        "model_name": model_p.name or "soma-spine",
        "used_real_mlx": used_real_mlx,
        "rsi_index": campaign_res["rsi_index"],
        "pareto_front_size": campaign_res["pareto_front_size"],
        "campaign": campaign_res,
        "residual_probe": probe_res,
        "holographic_codebase": holo_summary,
        "lineage": lineage_summary,
        "summary_path": str(summary_path),
        "report_path": str(report_path),
        "campaign_report_path": str(campaign_res["report_path"]),
        "elapsed_s": float(elapsed_s),
    }

    atomic_write(
        summary_path,
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    atomic_write(report_path, _render_wave3_report(summary))

    return summary

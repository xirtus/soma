# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 41: RS-JEPA Recursive Self-Model + LeWorldModel SIGReg + LLM-JEPA."""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from soma.rs_jepa import (
    RsJepaWorldModel,
    llm_jepa_alignment_loss,
    sigreg_loss,
)


def _snapshot_weights(model: RsJepaWorldModel) -> dict[str, np.ndarray]:
    flat = {k: v for k, v in tree_flatten(model.parameters())}
    mx.eval(*flat.values())
    return {k: np.array(v, copy=True) for k, v in flat.items()}


def test_sigreg_loss_isotropic_vs_collapsed() -> None:
    mx.random.seed(7)
    # Large isotropic Gaussian batch -> near 0 SIGReg loss
    z_iso = mx.random.normal(shape=(2048, 32))
    loss_iso = sigreg_loss(z_iso)
    mx.eval(loss_iso)
    assert float(loss_iso.item()) < 0.1

    # Collapsed constant latents -> spikes high (mean=1 -> 1.0, var=0 -> 1.0 => >= 2.0)
    z_collapsed = mx.ones((64, 32), dtype=mx.float32)
    loss_col = sigreg_loss(z_collapsed)
    mx.eval(loss_col)
    assert float(loss_col.item()) >= 1.9


def test_train_on_executed_anti_collapse_and_sigreg() -> None:
    model = RsJepaWorldModel(feat_dim=128, latent_dim=16, hidden_dim=64, seed=11)
    kinds = [
        "json", "xml", "csv", "yaml", "toml", "ini", "elf", "macho",
        "pe", "wasm", "sql", "http", "grpc", "tls", "ssh", "dns",
    ]
    records = [
        {
            "prompt": f"Task {i}: parse {kinds[i]} payload len={i * 17 + 3}",
            "action": f"handler_{i}(buf, {i * 8})",
            "outcome": f"status_{i % 3} bytes={i * 17 + 3}",
            "goal": f"valid_{i}",
            "passed": (i % 2 == 0),
            "cost": 0.2 if (i % 2 == 0) else 1.5,
            "executed": True,
        }
        for i in range(16)
    ]

    z_init = mx.concatenate([model.encode_context(r["prompt"]) for r in records], axis=0)
    init_var = mx.mean(mx.var(z_init, axis=0))
    mx.eval(init_var)

    metrics = model.train_on_executed(records, epochs=60, lr=1e-2)
    assert metrics["executed_count"] == 16
    assert metrics["skipped_unexecuted"] == 0
    assert metrics["loss_after"] < metrics["loss_before"]
    assert metrics["sigreg_after"] < metrics["sigreg_before"]
    assert metrics["latent_cov_offdiag"] < 0.25

    # Verify context latents expand from near-zero init variance and resist collapse
    z_ctxs = mx.concatenate([model.encode_context(r["prompt"]) for r in records], axis=0)
    latent_vars = mx.var(z_ctxs, axis=0)
    mx.eval(latent_vars)
    mean_var = float(mx.mean(latent_vars).item())
    assert mean_var > 0.10
    assert mean_var > float(init_var.item()) * 100.0


def test_optimistic_drift_guard_rejects_unexecuted() -> None:
    model = RsJepaWorldModel(feat_dim=128, latent_dim=16, hidden_dim=64, seed=19)
    before = _snapshot_weights(model)

    imagined_records = [
        {
            "prompt": "Solve hard ABI layout",
            "action": "imagined_perfect_patch()",
            "outcome": "all tests pass",
            "goal": "all tests pass",
            "passed": True,
            "cost": 0.0,
            "executed": False,
        },
        {
            "prompt": "Optimize kernel loop",
            "action": "imagined_zero_cost_patch()",
            "outcome": "10x speedup",
            "goal": "10x speedup",
            "passed": True,
            "cost": 0.0,
            "executed": False,
        },
    ]

    metrics = model.train_on_executed(imagined_records, epochs=25, lr=1e-2)
    assert metrics["executed_count"] == 0
    assert metrics["skipped_unexecuted"] == 2

    after = _snapshot_weights(model)
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])


def test_hindsight_relabeling_improves_self_pred_accuracy() -> None:
    model = RsJepaWorldModel(feat_dim=128, latent_dim=16, hidden_dim=64, seed=23)

    prompt = "Write a bounded binary search helper"
    missed_goal = "zero-allocation SIMD binary search"
    actual_outcome = "standard iterative binary search passing basic tests"

    records = [
        {
            "prompt": prompt,
            "action": "def bsearch(arr, x): ...",
            "outcome": actual_outcome,
            "goal": missed_goal,
            "hindsight_goal": actual_outcome,
            "passed": False,
            "cost": 0.8,
            "executed": True,
        },
        {
            "prompt": "Write a linear scan helper",
            "action": "def lscan(arr, x): ...",
            "outcome": "basic linear scan passing tests",
            "goal": "sublinear scan",
            "passed": False,
            "cost": 0.9,
            "executed": True,
        },
    ]

    z_ctx = model.encode_context(prompt)
    z_hindsight = model.encode_goal(actual_outcome)
    z_actual = model.encode_outcome(actual_outcome)
    err_before = mx.mean((model.self_pred(z_ctx, z_hindsight) - z_actual) ** 2)
    mx.eval(err_before)

    metrics = model.train_on_executed(records, epochs=40, lr=1e-2)
    assert metrics["hindsight_relabels"] == 2

    z_ctx_a = model.encode_context(prompt)
    z_hindsight_a = model.encode_goal(actual_outcome)
    z_actual_a = model.encode_outcome(actual_outcome)
    err_after = mx.mean((model.self_pred(z_ctx_a, z_hindsight_a) - z_actual_a) ** 2)
    mx.eval(err_after)
    assert float(err_after.item()) < float(err_before.item())


def test_llm_jepa_alignment_loss() -> None:
    mx.random.seed(31)
    # Aligned isotropic Gaussian pair vs unaligned pair
    z_nl = mx.random.normal(shape=(128, 32))
    z_code_aligned = z_nl + 0.05 * mx.random.normal(shape=(128, 32))
    z_code_random = mx.random.normal(shape=(128, 32))

    loss_aligned = llm_jepa_alignment_loss(z_nl, z_code_aligned)
    loss_random = llm_jepa_alignment_loss(z_nl, z_code_random)
    mx.eval(loss_aligned, loss_random)
    assert float(loss_aligned.item()) < float(loss_random.item())

    # Training a linear adapter with llm_jepa_alignment_loss aligns NL -> Code
    adapter = nn.Linear(32, 32)
    opt = optim.Adam(learning_rate=5e-2)

    def step_loss(mod: nn.Linear) -> mx.array:
        return llm_jepa_alignment_loss(mod(z_nl), z_code_random)

    loss_and_grad = nn.value_and_grad(adapter, step_loss)
    l0 = float(step_loss(adapter).item())
    for _ in range(30):
        lval, grads = loss_and_grad(adapter)
        opt.update(adapter, grads)
        mx.eval(lval, adapter.parameters(), opt.state)
    l1 = float(step_loss(adapter).item())
    assert l1 < l0


def test_feature_encoder_override_uses_supplied_features_for_training_and_ranking() -> None:
    calls: list[str] = []

    def encoder(text: str) -> np.ndarray:
        calls.append(text)
        seed = (sum(ord(ch) for ch in text) * 2654435761) % (2**32 - 1)
        return np.random.default_rng(seed).standard_normal(64).astype(np.float32)

    model = RsJepaWorldModel(
        feat_dim=64,
        latent_dim=16,
        hidden_dim=32,
        seed=9,
        feature_encoder=encoder,
    )
    record = {
        "prompt": "Fix off-by-one",
        "action": "return len(xs) - 1",
        "outcome": "all_tests_passed",
        "goal": "all_tests_passed",
        "passed": True,
        "cost": 0.0,
        "executed": True,
    }
    stats = model.train_on_executed([record], epochs=2, lr=1e-2)
    assert stats["executed_count"] == 1
    assert "Fix off-by-one" in calls
    assert "return len(xs) - 1" in calls

    ranked = model.predict_and_rank(
        "Fix off-by-one",
        ["return len(xs) - 1", "return 0"],
        goal="all_tests_passed",
    )
    assert {item["index"] for item in ranked} == {0, 1}
    assert "return 0" in calls


def test_predict_and_rank_and_save_load(tmp_path: Path) -> None:
    model = RsJepaWorldModel(feat_dim=128, latent_dim=16, hidden_dim=64, seed=5)
    ranked = model.predict_and_rank(
        "Fix memory leak in buffer",
        ["free(buf); return 0;", "return 0;"],
        goal="leak-free buffer cleanup",
    )
    assert len(ranked) == 2
    assert ranked[0]["score"] >= ranked[1]["score"]
    for item in ranked:
        assert {"index", "candidate", "pass_prob", "expected_cost", "self_alignment", "score"} <= set(item)
        assert item["candidate"] == ["free(buf); return 0;", "return 0;"][item["index"]]

    save_dir = model.save(tmp_path / "rs_jepa_ckpt")
    loaded = RsJepaWorldModel.load(save_dir)
    ranked_loaded = loaded.predict_and_rank(
        "Fix memory leak in buffer",
        ["free(buf); return 0;", "return 0;"],
        goal="leak-free buffer cleanup",
    )
    assert ranked == ranked_loaded

# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

import soma_contract as sc
from soma.crossover import (
    crossover_crafts,
    merge_tensors_linear,
    merge_tensors_orthogonal,
    merge_tensors_ties,
    pareto_gate,
)
from soma.epigenetics import DEFAULT_GENES, GENE_SPECS, EpigeneticScaffold


# ------------------------------------------------------------------ helpers


def _make_lora_craft(
    craft_dir: Path,
    *,
    name: str,
    version: str,
    base_hash: str,
    tensors: dict[str, np.ndarray],
    domains: list[str],
    keywords: list[str],
    target_modules: list[str] | None = None,
) -> Path:
    adapters_dir = craft_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, str(adapters_dir / "adapters.safetensors"))

    files = sc.build_craft_files(craft_dir)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"

    doc = {
        "schema": "soma.craft/0.2",
        "name": name,
        "version": version,
        "kind": "lora",
        "license": "Apache-2.0",
        "created_at": "2026-12-06T20:00:00Z",
        "base": {
            "model_id": "test/base-4bit",
            "hash": base_hash,
            "quantization": "mlx-4bit",
        },
        "adapter": {
            "format": "mlx-lora",
            "rank": 8,
            "alpha": 16.0,
            "target_modules": target_modules or ["q_proj", "v_proj"],
            "fused": False,
        },
        "router": {
            "domains": domains,
            "keywords": keywords,
        },
        "files": files,
        "provenance": {
            "method": "lora-sft",
            "tool": "test-suite",
        },
    }
    (craft_dir / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
    sc.verify_craft_dir(craft_dir, base_hash=base_hash)
    return craft_dir


# ------------------------------------------------------------------ EpigeneticScaffold tests


def test_epigenetic_fitness_tracking_and_history(tmp_path: Path):
    scaffold = EpigeneticScaffold(tmp_path)
    assert scaffold.scaffold_path.is_file()
    assert scaffold.active_genes() == DEFAULT_GENES
    assert scaffold.active_baseline() == 0.0

    rec1 = scaffold.record_night_outcome(
        DEFAULT_GENES,
        delta_pass_rate=0.06,
        duration_min=3.0,
        passed_gate=True,
        epoch=1,
    )
    assert rec1["gain_per_minute"] == pytest.approx(0.02)
    assert rec1["epoch"] == 1
    assert rec1["passed_gate"] is True

    # Duration floor at 0.1 min prevents division-by-zero blowup
    rec2 = scaffold.record_night_outcome(
        DEFAULT_GENES,
        delta_pass_rate=0.05,
        duration_min=0.0,
        passed_gate=False,
        epoch=2,
    )
    assert rec2["gain_per_minute"] == pytest.approx(0.5)

    hist = scaffold.history()
    assert len(hist) == 2
    assert hist[0]["epoch"] == 1
    assert hist[1]["epoch"] == 2


def test_epigenetic_bounded_gene_mutation_and_exploitation(tmp_path: Path):
    scaffold = EpigeneticScaffold(tmp_path)

    # Sparse history exploration: all proposed genes remain strictly in bounds and properly typed
    for seed in range(10):
        cand = scaffold.propose_next_genes(seed=seed)
        assert set(cand.keys()) == set(GENE_SPECS.keys())
        for name, spec in GENE_SPECS.items():
            assert spec.low <= cand[name] <= spec.high
            if spec.is_int:
                assert isinstance(cand[name], int)

    # Populate verified history with a clear winner near the upper-middle of the space
    winner_genes = {
        "replay_ratio": 0.65,
        "surprise_threshold": 0.80,
        "counterfactual_ratio": 0.45,
        "best_of_n": 12,
        "lora_lr": 2.5e-4,
        "egm_steps": 96,
    }
    low_genes = {
        "replay_ratio": 0.10,
        "surprise_threshold": 0.20,
        "counterfactual_ratio": 0.05,
        "best_of_n": 2,
        "lora_lr": 1e-5,
        "egm_steps": 16,
    }
    scaffold.record_night_outcome(low_genes, delta_pass_rate=0.01, duration_min=10.0, passed_gate=True, epoch=1)
    scaffold.record_night_outcome(low_genes, delta_pass_rate=0.02, duration_min=10.0, passed_gate=True, epoch=2)
    scaffold.record_night_outcome(winner_genes, delta_pass_rate=0.20, duration_min=2.0, passed_gate=True, epoch=3)
    # Failed high-delta run must NOT be exploited
    scaffold.record_night_outcome(low_genes, delta_pass_rate=0.99, duration_min=1.0, passed_gate=False, epoch=4)

    # Deterministic per seed & centered near winner_genes
    p_a = scaffold.propose_next_genes(seed=42)
    p_b = scaffold.propose_next_genes(seed=42)
    assert p_a == p_b
    for name, spec in GENE_SPECS.items():
        assert spec.low <= p_a[name] <= spec.high
    # At least 3 genes should remain close to winner_genes (only 1-3 mutated during exploitation)
    close_count = sum(
        1
        for k in GENE_SPECS
        if abs(float(p_a[k]) - float(winner_genes[k])) <= 0.35 * (GENE_SPECS[k].high - GENE_SPECS[k].low)
    )
    assert close_count >= 3


def test_epigenetic_commit_on_improvement_and_rollback_on_failure(tmp_path: Path):
    scaffold = EpigeneticScaffold(tmp_path)
    cand1 = dict(DEFAULT_GENES, replay_ratio=0.40, best_of_n=8)

    # 1. Passing gate with positive gain_per_minute commits atomically
    ok1 = scaffold.commit_if_improved(
        cand1,
        delta_pass_rate=0.08,
        duration_min=4.0,  # 0.02 gain/min
        passed_gate=True,
        epoch=1,
    )
    assert ok1 is True
    state1 = scaffold.load_scaffold()
    assert state1["generation"] == 1
    assert state1["epoch"] == 1
    assert state1["best_gain_per_minute"] == pytest.approx(0.02)
    assert state1["genes"]["replay_ratio"] == pytest.approx(0.40)
    assert state1["genes"]["best_of_n"] == 8

    # 2. Failed gate rolls back cleanly (scaffold.toml untouched even if delta is huge)
    cand_bad = dict(DEFAULT_GENES, replay_ratio=0.75, best_of_n=16)
    ok_bad = scaffold.commit_if_improved(
        cand_bad,
        delta_pass_rate=0.50,
        duration_min=1.0,
        passed_gate=False,
        epoch=2,
    )
    assert ok_bad is False
    state_after_bad = scaffold.load_scaffold()
    assert state_after_bad["generation"] == 1
    assert state_after_bad["genes"]["replay_ratio"] == pytest.approx(0.40)
    assert state_after_bad["best_gain_per_minute"] == pytest.approx(0.02)

    # 3. Passed gate but lower gain_per_minute also does NOT overwrite active scaffold
    cand_slow = dict(DEFAULT_GENES, replay_ratio=0.15, best_of_n=2)
    ok_slow = scaffold.commit_if_improved(
        cand_slow,
        delta_pass_rate=0.05,
        duration_min=5.0,  # 0.01 < 0.02
        passed_gate=True,
        epoch=3,
    )
    assert ok_slow is False
    assert scaffold.load_scaffold()["generation"] == 1
    assert scaffold.active_genes()["replay_ratio"] == pytest.approx(0.40)

    # 4. Passed gate with strictly higher gain_per_minute promotes to generation 2
    cand2 = dict(DEFAULT_GENES, replay_ratio=0.55, egm_steps=64)
    ok2 = scaffold.commit_if_improved(
        cand2,
        delta_pass_rate=0.12,
        duration_min=2.0,  # 0.06 > 0.02
        passed_gate=True,
        epoch=4,
    )
    assert ok2 is True
    state2 = scaffold.load_scaffold()
    assert state2["generation"] == 2
    assert state2["epoch"] == 4
    assert state2["best_gain_per_minute"] == pytest.approx(0.06)
    assert state2["genes"]["egm_steps"] == 64
    assert len(scaffold.history()) == 4


# ------------------------------------------------------------------ Tensor merging tests


def test_merge_tensors_linear():
    a = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    b = {"w": np.array([3.0, 6.0, 9.0], dtype=np.float32)}
    merged = merge_tensors_linear([a, b], weights=[0.25, 0.75])
    np.testing.assert_allclose(merged["w"], np.array([2.5, 5.0, 7.5], dtype=np.float32))


def test_merge_tensors_ties_trim_elect_disjoint():
    # 4 elements, density=0.5 -> keep top 2 by magnitude per model.
    # Model A: [ 10.0,  0.1, -8.0,  0.2] -> trimmed: [ 10.0,  0.0, -8.0,  0.0]
    # Model B: [  6.0,  0.2,  2.0, -9.0] -> trimmed: [  6.0,  0.0,  0.0, -9.0]
    # Model C: [ -2.0, -5.0, -4.0,  0.1] -> trimmed: [  0.0, -5.0, -4.0,  0.0]
    #
    # Coordinate-wise:
    # idx 0: trimmed = [10, 6, 0] -> sum=+16 -> sign=+1 -> agreeing non-zero: {10, 6} -> mean = 8.0
    # idx 1: trimmed = [0, 0, -5] -> sum=-5  -> sign=-1 -> agreeing non-zero: {-5}    -> mean = -5.0
    # idx 2: trimmed = [-8, 0, -4]-> sum=-12 -> sign=-1 -> agreeing non-zero: {-8, -4}-> mean = -6.0
    # idx 3: trimmed = [0, -9, 0] -> sum=-9  -> sign=-1 -> agreeing non-zero: {-9}    -> mean = -9.0
    a = {"t": np.array([10.0, 0.1, -8.0, 0.2], dtype=np.float32)}
    b = {"t": np.array([6.0, 0.2, 2.0, -9.0], dtype=np.float32)}
    c = {"t": np.array([-2.0, -5.0, -4.0, 0.1], dtype=np.float32)}

    merged = merge_tensors_ties([a, b, c], density=0.5)
    np.testing.assert_allclose(
        merged["t"],
        np.array([8.0, -5.0, -6.0, -9.0], dtype=np.float32),
        atol=1e-6,
    )

    # Disagreement check: at idx 0, if C has -1.0 (kept with density=1.0), elected sign is +1
    # so C's -1.0 is excluded from the disjoint mean -> still (10 + 6)/2 = 8.0!
    a2 = {"t": np.array([10.0], dtype=np.float32)}
    b2 = {"t": np.array([6.0], dtype=np.float32)}
    c2 = {"t": np.array([-1.0], dtype=np.float32)}
    merged_disjoint = merge_tensors_ties([a2, b2, c2], density=1.0)
    np.testing.assert_allclose(merged_disjoint["t"], np.array([8.0], dtype=np.float32), atol=1e-6)


def test_merge_tensors_orthogonal_exact_orthogonality():
    rng = np.random.default_rng(7)
    a_arr = rng.standard_normal((8, 4)).astype(np.float32)
    b_arr = rng.standard_normal((8, 4)).astype(np.float32)

    merged = merge_tensors_orthogonal({"w": a_arr}, {"w": b_arr}, alpha=0.5)
    delta_from_a = merged["w"] - a_arr

    # Added component must be strictly orthogonal to a_arr
    dot_perp = float(np.dot(delta_from_a.ravel(), a_arr.ravel()))
    assert abs(dot_perp) < 1e-4

    # Projection of merged onto a_arr is completely preserved (zero destructive interference)
    dot_merged_a = float(np.dot(merged["w"].ravel(), a_arr.ravel()))
    dot_a_a = float(np.dot(a_arr.ravel(), a_arr.ravel()))
    assert dot_merged_a == pytest.approx(dot_a_a, rel=1e-5)

    # Collinear b produces zero orthogonal complement -> merged == a
    merged_collinear = merge_tensors_orthogonal({"w": a_arr}, {"w": -3.0 * a_arr}, alpha=0.5)
    np.testing.assert_allclose(merged_collinear["w"], a_arr, atol=1e-5)


# ------------------------------------------------------------------ Pareto gate tests


def test_pareto_gate_accepts_dominant_and_rejects_regressive():
    parent_a = {"rust": 0.85, "python": 0.60, "sql": 0.70}  # mean 0.7167
    parent_b = {"rust": 0.62, "python": 0.88, "sql": 0.72}  # mean 0.7400

    # Offspring preserves both strengths (within 0.02) and improves joint mean (0.8167 > 0.74)
    good_offspring = {"rust": 0.84, "python": 0.87, "sql": 0.74}
    passed, reasons = pareto_gate(parent_a, parent_b, good_offspring, max_regression=0.02)
    assert passed is True
    assert reasons == []

    # Regressive offspring drops rust by 0.05 (> 0.02) even though mean improved
    regressive_offspring = {"rust": 0.80, "python": 0.90, "sql": 0.80}
    passed_r, reasons_r = pareto_gate(parent_a, parent_b, regressive_offspring, max_regression=0.02)
    assert passed_r is False
    assert any("rust" in r for r in reasons_r)

    # Offspring that fails to beat best parent mean (0.74) is rejected
    flat_offspring = {"rust": 0.84, "python": 0.65, "sql": 0.71}  # mean 0.7333, also regresses python
    passed_f, reasons_f = pareto_gate(parent_a, parent_b, flat_offspring, max_regression=0.30)
    assert passed_f is False
    assert any("joint mean" in r for r in reasons_f)


# ------------------------------------------------------------------ End-to-end craft crossover


@pytest.mark.parametrize("method", ["ties", "orthogonal", "linear"])
def test_crossover_crafts_end_to_end_verified_v02(tmp_path: Path, method: str):
    base_hash = sc.hash_bytes(b"frozen-base-weights-v1")
    rng = np.random.default_rng(123)

    tensors_a = {
        "layers.0.self_attn.q_proj.lora_a": rng.standard_normal((8, 16)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.standard_normal((16, 8)).astype(np.float32),
    }
    tensors_b = {
        "layers.0.self_attn.q_proj.lora_a": rng.standard_normal((8, 16)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.standard_normal((16, 8)).astype(np.float32),
    }

    craft_a = _make_lora_craft(
        tmp_path / "rust.craft",
        name="rust-nostd",
        version="0.1.0",
        base_hash=base_hash,
        tensors=tensors_a,
        domains=["rust"],
        keywords=["borrow", "nostd"],
        target_modules=["q_proj", "v_proj"],
    )
    craft_b = _make_lora_craft(
        tmp_path / "python.craft",
        name="python-async",
        version="0.2.0",
        base_hash=base_hash,
        tensors=tensors_b,
        domains=["python"],
        keywords=["asyncio", "typing"],
        target_modules=["q_proj", "o_proj"],
    )

    out_dir = tmp_path / f"hybrid-{method}.craft"
    result_dir = crossover_crafts(
        craft_a,
        craft_b,
        out_dir,
        name=f"hybrid-{method}",
        version="0.1.0",
        method=method,
        density=0.6,
    )
    assert result_dir == out_dir

    # Full contract verification (soma.craft/0.2 schema, merge-parents, lora-targets, BLAKE3 hashes)
    doc = sc.verify_craft_dir(out_dir, base_hash=base_hash)
    assert doc["schema"] == "soma.craft/0.2"
    assert doc["provenance"]["method"] == "merge"
    parent_hashes = [p["hash"] for p in doc["provenance"]["parents"]]
    assert parent_hashes == [sc.craft_hash(craft_a), sc.craft_hash(craft_b)]
    assert doc["router"]["domains"] == ["python", "rust"]
    assert doc["router"]["keywords"] == ["asyncio", "borrow", "nostd", "typing"]
    assert set(doc["adapter"]["target_modules"]) == {"q_proj", "v_proj", "o_proj"}

    # Merged safetensors are loadable and match expected shapes
    merged_w = load_safetensors(str(out_dir / "adapters" / "adapters.safetensors"))
    assert set(merged_w.keys()) == set(tensors_a.keys())
    for k in tensors_a:
        assert merged_w[k].shape == tensors_a[k].shape


def test_crossover_crafts_rejects_mismatched_base_hash(tmp_path: Path):
    base_a = sc.hash_bytes(b"base-A")
    base_b = sc.hash_bytes(b"base-B")
    tensors = {"layers.0.q_proj.lora_a": np.ones((4, 4), dtype=np.float32)}

    craft_a = _make_lora_craft(
        tmp_path / "a.craft",
        name="craft-a",
        version="0.1.0",
        base_hash=base_a,
        tensors=tensors,
        domains=["rust"],
        keywords=["rust"],
    )
    craft_b = _make_lora_craft(
        tmp_path / "b.craft",
        name="craft-b",
        version="0.1.0",
        base_hash=base_b,
        tensors=tensors,
        domains=["python"],
        keywords=["python"],
    )

    with pytest.raises(sc.ContractError, match="base.hash mismatch"):
        crossover_crafts(
            craft_a,
            craft_b,
            tmp_path / "merged.craft",
            name="merged",
            version="0.1.0",
        )

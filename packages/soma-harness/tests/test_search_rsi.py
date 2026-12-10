# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 12: Search-to-Weight Frontier RSI & SVD-Space Invariant LoRA Crossover."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tomli_w
from safetensors.numpy import save_file as save_safetensors

import soma_contract as sc
from soma.critic import WorldModelCritic
from soma.crossover import merge_tensors_linear, merge_tensors_orthogonal
from soma.epigenetics import DEFAULT_GENES, EpigeneticScaffold
from soma.plasticity import PlasticityStore
from soma.search_rsi import (
    SearchToWeightRSI,
    attach_epigenetic_lineage,
    merge_lora_svd_invariant,
)


# ------------------------------------------------------------------ Search-to-Weight RSI


def _multistep_propose(prompt: str, prefix: str, step: int) -> list[str]:
    """Deterministic 3-step refinement problem where depth-1 cannot solve the task."""
    if step == 1:
        return [
            "fn parse_header(buf: &[u8]) -> Option<usize> { todo!() }",
            "fn parse_header(buf: &[u8]) -> Option<usize> { Some(buf[0] as usize) }",
            "fn parse_header(buf: &[u8]) -> Option<usize> { loop { } }",
        ]
    if step == 2:
        if "buf[0]" in prefix:
            return [
                "fn parse_header(buf: &[u8]) -> Option<usize> { if buf.is_empty() { return None; } Some(buf[0] as usize) }",
                "fn parse_header(buf: &[u8]) -> Option<usize> { Some(buf.first().unwrap().clone() as usize) }",
            ]
        return [
            prefix + " // still incomplete ...",
            "fn parse_header(buf: &[u8]) -> Option<usize> { panic!(\"bad header\") }",
        ]
    # step >= 3
    if "buf.is_empty()" in prefix:
        return [
            (
                "fn parse_header(buf: &[u8]) -> Option<usize> {\n"
                "    if buf.len() < 4 { return None; }\n"
                "    let n = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;\n"
                "    if n <= buf.len() { Some(n) } else { None }\n"
                "}\n"
                "#[test] fn test_parse_header() { assert_eq!(parse_header(&[4,0,0,0]), Some(4)); }"
            ),
            "fn parse_header(buf: &[u8]) -> Option<usize> { if buf.is_empty() { return None; } Some(buf[99] as usize) }",
        ]
    return [
        "fn parse_header(buf: &[u8]) -> Option<usize> { unimplemented!() }",
    ]


def _multistep_verifier(candidate: str) -> bool:
    """Deterministic verifier requiring bounds check, 4-byte LE header decode, and unit test."""
    return (
        "buf.len() < 4" in candidate
        and "u32::from_le_bytes" in candidate
        and "n <= buf.len()" in candidate
        and "#[test]" in candidate
        and "unwrap" not in candidate
        and "todo!()" not in candidate
    )


def test_tree_search_solves_multistep_where_single_pass_fails():
    prompt = "Implement safe Rust parse_header(buf: &[u8]) -> Option<usize> with 4-byte LE length check and unit test."
    rsi = SearchToWeightRSI()
    critic = WorldModelCritic(seed=7)
    # Give the critic minimal prior intuition to prefer bounds-checked code over panics/todos.
    critic.calibrate(
        [
            {"prompt": prompt, "candidate": "fn f(buf: &[u8]) -> Option<usize> { if buf.is_empty() { return None; } Some(0) }", "passed": True},
            {"prompt": prompt, "candidate": "fn f(buf: &[u8]) -> Option<usize> { panic!(\"bad\") }", "passed": False, "failure_mode": "invariant_violation"},
            {"prompt": prompt, "candidate": "fn f(buf: &[u8]) -> Option<usize> { todo!() }", "passed": False, "failure_mode": "compile_error"},
        ],
        epochs=15,
        lr=0.05,
        seed=7,
    )

    # Single-pass (depth 1) must fail on this multi-step refinement problem.
    res_d1 = rsi.tree_search(
        prompt,
        propose_fn=_multistep_propose,
        verifier_fn=_multistep_verifier,
        critic=critic,
        beam_width=2,
        max_depth=1,
    )
    assert res_d1["solved"] is False
    assert res_d1["depth_found"] is None
    assert res_d1["nodes_explored"] == 3

    # Multi-step Critic-guided beam search (depth 3, beam_width=2) prunes bad branches and solves it.
    res_d3 = rsi.tree_search(
        prompt,
        propose_fn=_multistep_propose,
        verifier_fn=_multistep_verifier,
        critic=critic,
        beam_width=2,
        max_depth=3,
    )
    assert res_d3["solved"] is True
    assert res_d3["depth_found"] == 3
    assert _multistep_verifier(res_d3["best_candidate"]) is True
    assert res_d3["nodes_explored"] > res_d1["nodes_explored"]
    assert any(node["verified"] for node in res_d3["trajectory"])
    assert any(not node["kept_in_beam"] for node in res_d3["trajectory"])


def test_distill_search_to_fast_policy_calibrates_critic_and_plasticity(tmp_path: Path):
    prompt = "Implement safe Rust parse_header(buf: &[u8]) -> Option<usize> with 4-byte LE length check and unit test."
    rsi = SearchToWeightRSI()
    critic = WorldModelCritic(seed=11)
    plasticity = PlasticityStore(tmp_path / "plasticity")

    search_res = rsi.tree_search(
        prompt,
        propose_fn=_multistep_propose,
        verifier_fn=_multistep_verifier,
        critic=critic,
        beam_width=3,
        max_depth=3,
    )
    assert search_res["solved"] is True
    winner = search_res["best_candidate"]
    losers = [
        node["candidate"]
        for node in search_res["trajectory"]
        if not node["verified"] and node["candidate"] != winner
    ]
    assert len(losers) >= 3

    report = rsi.distill_search_to_fast_policy(
        [search_res],
        critic,
        plasticity,
    )
    assert report["distilled_examples"] >= 1 + len(losers)
    assert report["loss_after"] < report["loss_before"]
    assert report["accuracy"] >= 0.9

    # Fast single-pass critic must now immediately recognize the winning path over losing branches.
    win_pred = critic.predict(prompt, winner)
    assert win_pred.pass_prob > 0.75
    for loser in losers:
        lose_pred = critic.predict(prompt, loser)
        assert win_pred.pass_prob > lose_pred.pass_prob

    ranked = critic.rerank(prompt, [losers[0], losers[1], winner, losers[2]])
    assert ranked[0][0] == 2  # winner ranked #1 in single pass

    # PlasticityStore scratchpad must now recall the distilled verified solution.
    hits = plasticity.scratchpad.query(prompt, top_k=3)
    assert len(hits) >= 1
    assert "u32::from_le_bytes" in hits[0][0]


# ------------------------------------------------------------------ SVD-Space Invariant LoRA Crossover


def _random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


@pytest.mark.parametrize("method", ["orthogonal", "ties"])
def test_merge_lora_svd_invariant_basis_permutation_invariance(method: str):
    rng = np.random.default_rng(1234)
    d_out, d_in, r = 12, 16, 4

    # Parent A & Parent B in standard LoRA layout: A=(r, d_in), B=(d_out, r), ΔW = B @ A
    parent_a = {
        "layers.0.self_attn.q_proj.lora_a": rng.normal(0.0, 0.5, size=(r, d_in)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.normal(0.0, 0.5, size=(d_out, r)).astype(np.float32),
        "layers.0.self_attn.v_proj.lora_a": rng.normal(0.0, 0.5, size=(r, d_in)).astype(np.float32),
        "layers.0.self_attn.v_proj.lora_b": rng.normal(0.0, 0.5, size=(d_out, r)).astype(np.float32),
    }
    parent_b = {
        "layers.0.self_attn.q_proj.lora_a": rng.normal(0.0, 0.5, size=(r, d_in)).astype(np.float32),
        "layers.0.self_attn.q_proj.lora_b": rng.normal(0.0, 0.5, size=(d_out, r)).astype(np.float32),
        "layers.0.self_attn.v_proj.lora_a": rng.normal(0.0, 0.5, size=(r, d_in)).astype(np.float32),
        "layers.0.self_attn.v_proj.lora_b": rng.normal(0.0, 0.5, size=(d_out, r)).astype(np.float32),
    }

    # Rotate Parent B's internal LoRA basis by a random orthogonal matrix Q:
    #   A' = Q^T @ A,   B' = B @ Q   ==>   B' @ A' = B @ Q @ Q^T @ A = B @ A (identical ΔW!)
    Q = _random_orthogonal(r, rng)
    parent_b_rot = {}
    for layer in ("layers.0.self_attn.q_proj", "layers.0.self_attn.v_proj"):
        ka, kb = f"{layer}.lora_a", f"{layer}.lora_b"
        a_rot = (Q.T @ parent_b[ka].astype(np.float64)).astype(np.float32)
        b_rot = (parent_b[kb].astype(np.float64) @ Q).astype(np.float32)
        parent_b_rot[ka] = a_rot
        parent_b_rot[kb] = b_rot
        # Sanity check: rotated parent B has identical ΔW to original parent B
        np.testing.assert_allclose(
            b_rot.astype(np.float64) @ a_rot.astype(np.float64),
            parent_b[kb].astype(np.float64) @ parent_b[ka].astype(np.float64),
            atol=1e-5,
        )

    # SVD-space invariant merge must produce identical reconstructed ΔW_merged!
    merged_orig = merge_lora_svd_invariant(parent_a, parent_b, method=method, rank=r, alpha=0.5)
    merged_rot = merge_lora_svd_invariant(parent_a, parent_b_rot, method=method, rank=r, alpha=0.5)

    for layer in ("layers.0.self_attn.q_proj", "layers.0.self_attn.v_proj"):
        ka, kb = f"{layer}.lora_a", f"{layer}.lora_b"
        assert merged_orig[ka].shape == (r, d_in)
        assert merged_orig[kb].shape == (d_out, r)
        dw_orig = merged_orig[kb].astype(np.float64) @ merged_orig[ka].astype(np.float64)
        dw_rot = merged_rot[kb].astype(np.float64) @ merged_rot[ka].astype(np.float64)
        np.testing.assert_allclose(dw_orig, dw_rot, atol=1e-5)

    # Contrast: naive element-wise parameter-space averaging FAILS basis invariance!
    naive_orig = merge_tensors_linear([parent_a, parent_b])
    naive_rot = merge_tensors_linear([parent_a, parent_b_rot])
    dw_naive_orig = (
        naive_orig["layers.0.self_attn.q_proj.lora_b"].astype(np.float64)
        @ naive_orig["layers.0.self_attn.q_proj.lora_a"].astype(np.float64)
    )
    dw_naive_rot = (
        naive_rot["layers.0.self_attn.q_proj.lora_b"].astype(np.float64)
        @ naive_rot["layers.0.self_attn.q_proj.lora_a"].astype(np.float64)
    )
    assert float(np.max(np.abs(dw_naive_orig - dw_naive_rot))) > 1e-2

    # Naive orthogonal in raw (A, B) parameter space also fails basis invariance.
    naive_orth_orig = merge_tensors_orthogonal(parent_a, parent_b, alpha=0.5)
    naive_orth_rot = merge_tensors_orthogonal(parent_a, parent_b_rot, alpha=0.5)
    dw_orth_orig = (
        naive_orth_orig["layers.0.self_attn.q_proj.lora_b"].astype(np.float64)
        @ naive_orth_orig["layers.0.self_attn.q_proj.lora_a"].astype(np.float64)
    )
    dw_orth_rot = (
        naive_orth_rot["layers.0.self_attn.q_proj.lora_b"].astype(np.float64)
        @ naive_orth_rot["layers.0.self_attn.q_proj.lora_a"].astype(np.float64)
    )
    assert float(np.max(np.abs(dw_orth_orig - dw_orth_rot))) > 1e-2


def test_merge_lora_svd_invariant_mlx_layout_and_custom_rank():
    rng = np.random.default_rng(99)
    d_in, d_out, r = 16, 10, 4
    # MLX layout: A=(d_in, r), B=(r, d_out), ΔW = A @ B
    p1 = {
        "layers.0.mlp.gate_proj.lora_a": rng.normal(size=(d_in, r)).astype(np.float32),
        "layers.0.mlp.gate_proj.lora_b": rng.normal(size=(r, d_out)).astype(np.float32),
    }
    p2 = {
        "layers.0.mlp.gate_proj.lora_a": rng.normal(size=(d_in, r)).astype(np.float32),
        "layers.0.mlp.gate_proj.lora_b": rng.normal(size=(r, d_out)).astype(np.float32),
    }
    Q = _random_orthogonal(r, rng)
    p2_rot = {
        "layers.0.mlp.gate_proj.lora_a": (p2["layers.0.mlp.gate_proj.lora_a"].astype(np.float64) @ Q).astype(np.float32),
        "layers.0.mlp.gate_proj.lora_b": (Q.T @ p2["layers.0.mlp.gate_proj.lora_b"].astype(np.float64)).astype(np.float32),
    }

    m1 = merge_lora_svd_invariant(p1, p2, method="orthogonal", rank=6, alpha=0.5)
    m2 = merge_lora_svd_invariant(p1, p2_rot, method="orthogonal", rank=6, alpha=0.5)

    assert m1["layers.0.mlp.gate_proj.lora_a"].shape == (d_in, 6)
    assert m1["layers.0.mlp.gate_proj.lora_b"].shape == (6, d_out)
    dw1 = m1["layers.0.mlp.gate_proj.lora_a"].astype(np.float64) @ m1["layers.0.mlp.gate_proj.lora_b"].astype(np.float64)
    dw2 = m2["layers.0.mlp.gate_proj.lora_a"].astype(np.float64) @ m2["layers.0.mlp.gate_proj.lora_b"].astype(np.float64)
    np.testing.assert_allclose(dw1, dw2, atol=1e-5)


# ------------------------------------------------------------------ Epigenetic Lineage Attachment


def test_attach_epigenetic_lineage_produces_valid_craft_v02(tmp_path: Path):
    # Evolve a winning EpigeneticScaffold
    scaffold = EpigeneticScaffold(tmp_path / "bundle")
    winning_genes = dict(DEFAULT_GENES, replay_ratio=0.55, best_of_n=12, egm_steps=64)
    committed = scaffold.commit_if_improved(
        winning_genes,
        delta_pass_rate=0.15,
        duration_min=2.0,
        passed_gate=True,
        epoch=5,
    )
    assert committed is True

    # Build a valid soma.craft/0.2 craft directory
    craft_dir = tmp_path / "merged_craft"
    adapters_dir = craft_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        {
            "layers.0.self_attn.q_proj.lora_a": np.zeros((4, 8), dtype=np.float32),
            "layers.0.self_attn.q_proj.lora_b": np.zeros((8, 4), dtype=np.float32),
        },
        str(adapters_dir / "adapters.safetensors"),
    )
    files = sc.build_craft_files(craft_dir)
    for f in files:
        if f["path"].endswith(".safetensors"):
            f["role"] = "weights"

    base_hash = "blake3:" + "a" * 64
    craft_doc = {
        "schema": "soma.craft/0.2",
        "name": "systems-search-crossover",
        "version": "0.1.0",
        "kind": "lora",
        "license": "Apache-2.0",
        "created_at": "2026-12-07T03:00:00Z",
        "base": {
            "model_id": "test/base-4bit",
            "hash": base_hash,
            "quantization": "mlx-4bit",
        },
        "adapter": {
            "format": "mlx-lora",
            "rank": 4,
            "alpha": 8.0,
            "target_modules": ["q_proj"],
            "fused": False,
        },
        "files": files,
        "provenance": {
            "method": "lora-sft",
            "tool": "soma-search-rsi 0.1.0",
        },
        "ext": {
            "crossover": {"method": "svd-orthogonal", "alpha": 0.5},
        },
    }

    # Attach raw genes dict (does not mutate input dict)
    enriched = attach_epigenetic_lineage(craft_doc, scaffold.active_genes())
    assert "epigenetics" not in craft_doc["ext"]
    assert enriched["ext"]["crossover"] == {"method": "svd-orthogonal", "alpha": 0.5}
    assert enriched["ext"]["epigenetics"]["schema"] == "soma.epigenetics/0.1"
    assert enriched["ext"]["epigenetics"]["genes"]["replay_ratio"] == pytest.approx(0.55)
    assert enriched["ext"]["epigenetics"]["genes"]["best_of_n"] == 12
    assert enriched["ext"]["epigenetics"]["genes"]["egm_steps"] == 64

    # Verify schema validity via soma_contract.validate and full on-disk verify_craft_dir
    sc.validate(enriched)
    (craft_dir / "craft.toml").write_text(tomli_w.dumps(enriched), encoding="utf-8")
    verified = sc.verify_craft_dir(craft_dir, base_hash=base_hash)
    assert verified["ext"]["epigenetics"]["genes"]["best_of_n"] == 12

    # Also verify attaching full scaffold.toml dict preserves generation/epoch/best_gain_per_minute
    enriched_full = attach_epigenetic_lineage(craft_doc, scaffold.load_scaffold())
    assert enriched_full["ext"]["epigenetics"]["generation"] == 1
    assert enriched_full["ext"]["epigenetics"]["epoch"] == 5
    assert enriched_full["ext"]["epigenetics"]["best_gain_per_minute"] == pytest.approx(0.075)
    sc.validate(enriched_full)

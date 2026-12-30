# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for soma.self_edit_rsi (SELFWRITE + SEAL + DGM)."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soma.self_edit_rsi import (
    GateBudgetExceededError,
    HiddenGateOracle,
    RecursiveSelfWriteEngine,
    RestEmPolicyUpdater,
    SealDirective,
    SealSelfEditPlanner,
    apply_craft_chain,
    dgm_parent_probabilities,
    dgm_parent_select,
    fingerprint_candidate,
)
from soma.weight_surgeon import (
    ReversibleWeightOverlay,
    SurgicalDelta,
    verify_craft_bundle,
)


class _SyntheticLinear:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = np.asarray(weight, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T


class _SyntheticLinearModel:
    """Synthetic multi-layer linear model for multi-generation RSI tests."""

    def __init__(self, dim: int = 16, n_layers: int = 4, target_layer: int = 2) -> None:
        self.dim = dim
        self.target_layer = target_layer
        layers = []
        for idx in range(n_layers):
            w = np.eye(dim, dtype=np.float32)
            if idx == target_layer:
                # Start with suppressed coordinate 0 and strong attractor coordinate 1.
                w[0, 1] = -0.6
                w[1, 1] = 1.6
            layers.append(SimpleNamespace(mlp=SimpleNamespace(down_proj=_SyntheticLinear(w))))
        self.layers = layers

    def forward_target(self, x: np.ndarray) -> np.ndarray:
        return self.layers[self.target_layer].mlp.down_proj(x)


# ---------------------------------------------------------------------------
# 1. HiddenGateOracle single-shot enforcement
# ---------------------------------------------------------------------------


def test_hidden_gate_single_evaluation_enforcement() -> None:
    calls = 0

    def gate_eval(delta: SurgicalDelta) -> float:
        nonlocal calls
        calls += 1
        return float(np.linalg.norm(delta.delta_matrix))

    oracle = HiddenGateOracle(gate_eval, max_evaluations=2)

    d1 = SurgicalDelta(
        target_layer=2,
        target_param="mlp.down_proj",
        delta_matrix=np.eye(4, dtype=np.float32) * 0.25,
        alpha=0.25,
    )
    score1 = oracle.evaluate(d1)
    assert score1 == pytest.approx(0.5)
    assert oracle.evaluations_used == 1
    assert oracle.remaining_budget == 1
    assert oracle.has_evaluated(d1) is True

    # Identical candidate delta fingerprint must fail with GateBudgetExceededError.
    d1_clone = SurgicalDelta(
        target_layer=2,
        target_param="mlp.down_proj",
        delta_matrix=np.eye(4, dtype=np.float32) * 0.25,
        alpha=0.25,
    )
    with pytest.raises(GateBudgetExceededError, match="single-shot"):
        oracle.evaluate(d1_clone)
    assert calls == 1

    # Distinct second delta succeeds; third delta exceeds max_evaluations=2.
    d2 = SurgicalDelta(
        target_layer=2,
        target_param="mlp.down_proj",
        delta_matrix=np.eye(4, dtype=np.float32) * 0.5,
        alpha=0.5,
    )
    assert oracle.evaluate(d2) == pytest.approx(1.0)
    assert oracle.evaluations_used == 2
    assert oracle.remaining_budget == 0

    d3 = SurgicalDelta(
        target_layer=2,
        target_param="mlp.down_proj",
        delta_matrix=np.eye(4, dtype=np.float32) * 0.75,
        alpha=0.75,
    )
    with pytest.raises(GateBudgetExceededError, match="budget exhausted"):
        oracle.evaluate(d3)
    assert calls == 2

    # Baseline evaluation can also be called at most once.
    assert oracle.evaluate_baseline(d1) == pytest.approx(0.5)
    with pytest.raises(GateBudgetExceededError, match="baseline"):
        oracle.evaluate_baseline(d1)


# ---------------------------------------------------------------------------
# 2. Multi-generation monotonic climb + bit-exact Tier-0 rollback invariance
# ---------------------------------------------------------------------------


def test_multigen_monotonic_climb_and_tier0_rollback_invariance(tmp_path: Path) -> None:
    spine_dir = tmp_path / "tier0_spine"
    spine_dir.mkdir()
    (spine_dir / "spine.bin").write_bytes(b"immutable-tier0-spine-payload")

    dim = 16
    layer_idx = 2
    model = _SyntheticLinearModel(dim=dim, n_layers=4, target_layer=layer_idx)
    w0_copy = model.layers[layer_idx].mlp.down_proj.weight.copy()

    rng = np.random.default_rng(11)
    pass_x = np.zeros((10, dim), dtype=np.float32)
    pass_x[:, 0] = 2.0
    pass_x += rng.normal(0.0, 0.03, size=(10, dim)).astype(np.float32)

    # Failing inputs sit along coordinate 1 at varying magnitudes so gradual edits climb monotonically.
    fail_x = np.zeros((12, dim), dtype=np.float32)
    fail_x[:, 1] = np.linspace(1.0, 2.2, 12, dtype=np.float32)
    fail_x += rng.normal(0.0, 0.02, size=(12, dim)).astype(np.float32)

    # Protected reference subspace occupies coordinates 4..7.
    protected_x = np.zeros((6, dim), dtype=np.float32)
    for i in range(4):
        protected_x[i, 4 + i] = 2.5
    protected_x[4, 4] = 1.5
    protected_x[5, 6] = 1.8
    protected_before = model.forward_target(protected_x).copy()

    def hidden_gate_eval(m: _SyntheticLinearModel) -> float:
        h = m.forward_target(fail_x)
        # Smoothly bounded margin score in [0, 1]: fraction of margin closed + pass rate.
        margin = h[:, 0] - h[:, 1]
        pass_rate = float(np.mean(margin > 0.0))
        soft_margin = float(np.mean(1.0 / (1.0 + np.exp(-margin))))
        return 0.5 * pass_rate + 0.5 * soft_margin

    def collect_activations(m: _SyntheticLinearModel) -> tuple[np.ndarray, np.ndarray]:
        return m.forward_target(pass_x), m.forward_target(fail_x)

    oracle = HiddenGateOracle(hidden_gate_eval, max_evaluations=8)
    engine = RecursiveSelfWriteEngine(
        layer_idx=layer_idx,
        target_param="mlp.down_proj",
        rank=2,
        alpha=0.8,
        temperature=0.05,
        max_collateral=0.15,
        min_ufo_score=0.5,
        seed=7,
    )

    craft_dir = tmp_path / "crafts"
    sft_path = tmp_path / "rest_em.jsonl"
    result = engine.run(
        model,
        oracle,
        generations=4,
        activation_fn=collect_activations,
        protected_activations=protected_x,
        craft_out_dir=craft_dir,
        sft_out_path=sft_path,
        spine_path=spine_dir,
        source_context="repair layer-2 loop attractor without perturbing e4..e7",
        directives_per_gen=3,
    )

    # Trace winning DGM lineage chain from root -> best_node_id.
    chain_nodes = []
    cur_id: str | None = result.best_node_id
    while cur_id is not None:
        node = result.lineage[cur_id]
        chain_nodes.append(node)
        cur_id = node.parent_id
    chain_nodes.reverse()

    assert len(chain_nodes) >= 3  # root + at least 2 chained improvements
    chain_scores = [n.score for n in chain_nodes]
    for prev_s, next_s in zip(chain_scores, chain_scores[1:]):
        assert next_s > prev_s
    assert result.best_score == pytest.approx(chain_scores[-1])
    assert result.best_score > result.baseline_score

    # Protected reference subspace remains undisturbed while best overlay is mounted.
    protected_after = model.forward_target(protected_x)
    assert np.allclose(protected_before, protected_after, atol=1e-4)

    # Every step in the winning chain crystallized a valid soma.craft/0.3 bundle.
    accepted_records = [rec for rec in result.history if rec.accepted]
    assert len(result.craft_chain) == len(chain_nodes) - 1
    for idx, cpath in enumerate(result.craft_chain):
        doc, delta = verify_craft_bundle(cpath)
        assert doc["format"] == "soma.craft/0.3"
        assert doc["kind"] == "weight_surgery"
        assert doc["spine_blake3"] == result.tier0_hash_before
        assert delta.metadata["chain_depth"] == idx + 1
        if idx > 0:
            assert delta.metadata["parent_craft"] == str(result.craft_chain[idx - 1])
        manifest = tomllib.loads((cpath / "manifest.toml").read_text(encoding="utf-8"))
        assert manifest["spine_blake3"] == result.tier0_hash_before

    # ReST-EM emitted valid SFT rows for accepted edits.
    assert result.rest_em_summary.accepted_count == len(accepted_records)
    assert sft_path.is_file()
    sft_lines = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sft_lines) == len(accepted_records)
    for row in sft_lines:
        parsed_dir = SealDirective.from_json(row["messages"][-1]["content"])
        assert parsed_dir.target_layer == layer_idx

    # Atomic rollback restores bit-exact Tier-0 weights and BLAKE3 hash.
    assert result.tier0_hash_after_rollback == result.tier0_hash_before
    rollback_ms = result.overlay.rollback()
    assert rollback_ms < 10.0
    assert result.overlay.fingerprint() == result.tier0_hash_before
    assert np.array_equal(model.layers[layer_idx].mlp.down_proj.weight, w0_copy)
    assert (spine_dir / "spine.bin").read_bytes() == b"immutable-tier0-spine-payload"

    # Re-applying the verified craft chain onto a fresh overlay reproduces best_score.
    fresh_overlay = ReversibleWeightOverlay(model, spine_path=spine_dir)
    apply_craft_chain(fresh_overlay, result.craft_chain)
    assert hidden_gate_eval(model) == pytest.approx(result.best_score, abs=1e-5)
    fresh_overlay.rollback()
    assert fresh_overlay.fingerprint() == result.tier0_hash_before


def test_non_improving_edits_rollback_without_crystallizing(tmp_path: Path) -> None:
    dim = 8
    w0 = np.eye(dim, dtype=np.float32)
    weights = {"mlp.down_proj": w0.copy()}

    pass_states = np.zeros((4, dim), dtype=np.float32)
    pass_states[:, 0] = 1.0
    fail_states = np.zeros((4, dim), dtype=np.float32)
    fail_states[:, 1] = 1.0

    def penalize_any_edit(w_dict: dict[str, np.ndarray]) -> float:
        return 1.0 - float(np.linalg.norm(w_dict["mlp.down_proj"] - w0))

    oracle = HiddenGateOracle(penalize_any_edit)
    engine = RecursiveSelfWriteEngine(
        layer_idx=0,
        target_param="mlp.down_proj",
        rank=2,
        alpha=0.3,
        min_ufo_score=0.4,
        allow_unprotected=True,
    )
    result = engine.run(
        weights,
        oracle,
        generations=2,
        pass_states=pass_states,
        fail_states=fail_states,
        craft_out_dir=tmp_path / "no_crafts",
    )

    assert result.best_node_id == "gen0_root"
    assert result.best_score == pytest.approx(1.0)
    assert result.craft_chain == []
    assert all(not rec.accepted for rec in result.history)
    assert all(rec.tier0_hash_verified for rec in result.history)
    assert result.overlay.fingerprint() == result.tier0_hash_before
    assert np.array_equal(weights["mlp.down_proj"], w0)


# ---------------------------------------------------------------------------
# 3. DGM Appendix C.2 parent selection
# ---------------------------------------------------------------------------


def test_dgm_parent_select_nonzero_prob_and_favors_underexplored() -> None:
    nodes = [
        {"id": "low_score_unexplored", "score": -2.0, "children_count": 0, "functional": True},
        {"id": "high_score_saturated", "score": 1.0, "children_count": 10, "functional": True},
        {"id": "high_score_fresh", "score": 1.0, "children_count": 0, "functional": True},
        {"id": "broken_node", "score": 99.0, "children_count": 0, "functional": False},
    ]

    probs = dgm_parent_probabilities(nodes, temperature=1.0)
    # Non-functional node excluded; every functional node gets strictly non-zero probability.
    assert "broken_node" not in probs
    assert set(probs.keys()) == {"low_score_unexplored", "high_score_saturated", "high_score_fresh"}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["low_score_unexplored"] > 0.0

    # Equal-score under-explored branch beats saturated parent by factor (1 + 10) / (1 + 0) = 11.
    assert probs["high_score_fresh"] / probs["high_score_saturated"] == pytest.approx(11.0)

    # Even under extreme score gaps, lower-scoring functional nodes retain strictly positive probability.
    extreme_nodes = [
        {"id": "weak", "score": -2000.0, "children_count": 0},
        {"id": "strong", "score": 2000.0, "children_count": 0},
    ]
    extreme_probs = dgm_parent_probabilities(extreme_nodes, temperature=1.0)
    assert extreme_probs["weak"] > 0.0

    # Empirical sampling check with fixed rng confirms under-explored dominance.
    rng = np.random.default_rng(123)
    counts = {k: 0 for k in probs}
    for _ in range(2000):
        picked = dgm_parent_select(nodes, temperature=1.0, rng=rng)
        counts[picked] += 1

    assert counts["high_score_fresh"] > 5 * counts["high_score_saturated"]
    assert counts["low_score_unexplored"] > 0


# ---------------------------------------------------------------------------
# 4. SEAL directive JSON round-trip & ReST-EM rejection filtering
# ---------------------------------------------------------------------------


def test_seal_directive_roundtrip_validation_and_rest_em(tmp_path: Path) -> None:
    directive = SealDirective(
        source_context="Fix degenerate repetition in layer 14",
        implications=["Increase logit margin on valid token paths", "Suppress loop attractor"],
        augmentation_ops=["restate_implications", "orthogonality_regularize"],
        target_layer=14,
        target_param="mlp.down_proj",
        rank=4,
        alpha=0.05,
        lr=1e-4,
        sft_steps=6,
    )

    payload = directive.to_dict()
    restored = SealDirective.from_json(json.dumps(payload))
    assert restored == directive

    # Fenced JSON blocks parse cleanly too.
    fenced = f"```json\n{directive.to_json()}\n```"
    assert SealDirective.from_json(fenced) == directive

    # Validation checks on invalid inputs.
    bad_missing = dict(payload)
    del bad_missing["rank"]
    with pytest.raises(ValueError, match="missing required"):
        SealDirective.from_json(json.dumps(bad_missing))

    bad_rank = dict(payload, rank=0)
    with pytest.raises(ValueError, match="rank"):
        SealDirective.from_json(json.dumps(bad_rank))

    bad_bool = dict(payload, sft_steps=True)
    with pytest.raises(ValueError, match="sft_steps"):
        SealDirective.from_json(json.dumps(bad_bool))

    bad_lr = dict(payload, lr=-0.01)
    with pytest.raises(ValueError, match="lr"):
        SealDirective.from_json(json.dumps(bad_lr))

    with pytest.raises(ValueError, match="invalid SealDirective JSON"):
        SealDirective.from_json("{not valid json")

    # Planner batch generation + parsing + ReST-EM rejection filtering.
    planner = SealSelfEditPlanner(default_layer=14, default_param="mlp.down_proj", default_rank=4)
    batch = planner.generate_batch("stabilize reasoning branch", n_candidates=4)
    assert len(batch) == 4
    reparsed = planner.parse_batch([d.to_json() for d in batch])
    assert reparsed == batch

    updater = RestEmPolicyUpdater(min_reward=0.25)
    evaluated = [
        (batch[0], 0.40),
        (batch[1], -0.10),
        (batch[2], 0.25),
        (batch[3], 0.10),
    ]
    out_jsonl = tmp_path / "seal_rest_em.jsonl"
    summary = updater.update(evaluated, output_path=out_jsonl)

    assert summary.total_evaluated == 4
    assert summary.accepted_count == 2
    assert summary.rejected_count == 2
    assert summary.mean_accepted_reward == pytest.approx(0.325)
    assert len(summary.sft_rows) == 2
    assert out_jsonl.is_file()

    written_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(written_rows) == 2
    for row in written_rows:
        assert "messages" in row
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
    parsed = SealDirective.from_json(row["messages"][-1]["content"])
    assert parsed in (batch[0], batch[2])


# ---------------------------------------------------------------------------
# 5. Fail-closed oracle fingerprints, baselines, and collateral protection
# ---------------------------------------------------------------------------


def test_hidden_gate_rejects_forged_fingerprint_and_duplicate_composed_state() -> None:
    d1 = SurgicalDelta(
        target_layer=2,
        target_param="mlp.down_proj",
        delta_matrix=np.eye(4, dtype=np.float32) * 0.25,
        alpha=0.25,
    )
    oracle = HiddenGateOracle(lambda _x: 0.5)
    with pytest.raises(ValueError, match="does not match canonical"):
        oracle.evaluate(d1, fingerprint="blake3:" + "0" * 64)
    assert oracle.evaluations_used == 0

    # Same delta under a different parent/state context is a different composed state.
    fp_single = fingerprint_candidate(d1)
    fp_context = fingerprint_candidate(d1, context="tier0:abc")
    assert fp_single != fp_context
    oracle.evaluate(d1, fingerprint=fp_single)
    assert oracle.has_evaluated(d1)
    assert not oracle.has_evaluated(d1, context="tier0:abc")


def test_engine_rejects_injected_baseline_and_missing_protection() -> None:
    dim = 8
    w0 = np.eye(dim, dtype=np.float32)
    weights = {"mlp.down_proj": w0.copy()}
    pass_states = np.zeros((4, dim), dtype=np.float32)
    pass_states[:, 0] = 1.0
    fail_states = np.zeros((4, dim), dtype=np.float32)
    fail_states[:, 1] = 1.0

    def gate_eval(w_dict: dict[str, np.ndarray]) -> float:
        return 1.0 - float(np.linalg.norm(w_dict["mlp.down_proj"] - w0))

    oracle = HiddenGateOracle(gate_eval)
    engine = RecursiveSelfWriteEngine(
        layer_idx=0,
        target_param="mlp.down_proj",
        rank=2,
        alpha=0.3,
        min_ufo_score=0.4,
    )
    with pytest.raises(ValueError, match="does not match the hidden gate baseline"):
        engine.run(
            weights,
            oracle,
            generations=1,
            pass_states=pass_states,
            fail_states=fail_states,
            baseline_score=0.0,
        )

    oracle2 = HiddenGateOracle(gate_eval)
    with pytest.raises(ValueError, match="protected_activations or fisher_mask"):
        engine.run(
            weights,
            oracle2,
            generations=1,
            pass_states=pass_states,
            fail_states=fail_states,
        )

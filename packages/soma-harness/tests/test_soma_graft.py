# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for cross-Spine knowledge capsule grafting (`soma graft`)."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from soma.platos_key import PlatosKey
from soma.soma_graft import (
    CAPSULE_SCHEMA,
    CrossSpineGrafter,
    GraftResult,
    KnowledgeCapsule,
)
from soma.weight_surgeon import verify_craft_bundle


def _make_kimi_to_qwen_bridge(seed: int = 42) -> tuple[np.ndarray, PlatosKey]:
    """Build a synthetic 2048-dim Kimi -> 64-dim Qwen3-8B latent relation and PlatosKey."""
    rng = np.random.default_rng(seed)
    # Orthogonal decoder from 64-dim Qwen space -> 2048-dim Kimi space
    q_up, _ = np.linalg.qr(rng.standard_normal((2048, 64)), mode="reduced")
    q_up = q_up.astype(np.float32)

    # Fit PlatosKey on paired anchor activations
    n_anchors = 128
    qwen_anchors = rng.standard_normal((n_anchors, 64)).astype(np.float32)
    kimi_anchors = (qwen_anchors @ q_up.T).astype(np.float32)

    key = PlatosKey.fit(
        kimi_anchors,
        qwen_anchors,
        source_spine="kimi-k3.1-m5-ultra",
        target_spine="qwen3-8b-rtx3060-proxy",
        method="ridge",
        ridge_lambda=1e-4,
    )
    return q_up, key


def test_knowledge_capsule_roundtrip_and_hash(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    capsule = KnowledgeCapsule(
        capsule_id="cap-rust-borrow-001",
        source_spine_name="kimi-k3.1-m5-ultra",
        source_arch="kimi-moe-2048",
        egm_facts=[
            {"subject": "borrow_checker", "predicate": "requires", "object": "non_overlapping_mut_refs"},
        ],
        handbook_rules=[
            "Avoid holding a mutable borrow across await points.",
        ],
        verified_traces=[
            {
                "prompt": "Fix E0499 mutable borrow conflict in async stream",
                "pass_activation": rng.standard_normal(2048).astype(np.float32).tolist(),
                "fail_activation": rng.standard_normal(2048).astype(np.float32).tolist(),
                "verdict_passed": True,
            }
        ],
        source_dim=2048,
    )
    assert capsule.schema == CAPSULE_SCHEMA
    digest_a = capsule.content_hash()
    assert len(digest_a) == 64

    capsule_file = tmp_path / "capsule.json"
    capsule.save(capsule_file)
    loaded = KnowledgeCapsule.load(capsule_file)
    assert loaded.content_hash() == digest_a
    assert loaded.capsule_id == capsule.capsule_id
    assert loaded.source_dim == 2048
    assert loaded.handbook_rules == capsule.handbook_rules
    assert loaded.egm_facts == capsule.egm_facts

    # Tampering with persisted JSON triggers deterministic hash check failure
    tampered = json.loads(capsule_file.read_text(encoding="utf-8"))
    tampered["handbook_rules"].append("tampered rule")
    capsule_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="content_hash mismatch"):
        KnowledgeCapsule.load(capsule_file)


def test_cross_spine_graft_kimi_2048_to_qwen_64_with_platos_key(tmp_path: Path) -> None:
    q_up, platos_key = _make_kimi_to_qwen_bridge(seed=101)
    assert platos_key.val_cosine > 0.99

    rng = np.random.default_rng(202)
    # Define target 64-dim passing vs failing directions in Qwen3-8B proxy space
    pass_dir = np.zeros(64, dtype=np.float32)
    pass_dir[0] = 1.0
    fail_dir = np.zeros(64, dtype=np.float32)
    fail_dir[1] = 1.0

    # Generate 4 contrastive traces in 2048-dim Kimi space via the shared latent bridge
    traces = []
    for idx in range(4):
        noise_p = 0.05 * rng.standard_normal(64).astype(np.float32)
        noise_f = 0.05 * rng.standard_normal(64).astype(np.float32)
        qwen_pass = (2.0 * pass_dir + noise_p).astype(np.float32)
        qwen_fail = (2.0 * fail_dir + noise_f).astype(np.float32)
        kimi_pass = (qwen_pass @ q_up.T).astype(np.float32)
        kimi_fail = (qwen_fail @ q_up.T).astype(np.float32)
        traces.append(
            {
                "prompt": f"Verify bounded AST rewrite case #{idx}",
                "pass_activation": kimi_pass.tolist(),
                "fail_activation": kimi_fail.tolist(),
                "verdict_passed": True,
            }
        )

    capsule = KnowledgeCapsule(
        capsule_id="kimi-to-qwen-rewrite-v1",
        source_spine_name="kimi-k3.1-m5-ultra",
        source_arch="kimi-moe",
        egm_facts=[
            {
                "subject": "soma_graft",
                "predicate": "aligns_via",
                "object": "platos_key",
                "confidence": 0.99,
            },
            {
                "subject": "rtx3060_8gb",
                "predicate": "mounts",
                "object": "qwen3_8b_craft_overlay",
            },
        ],
        handbook_rules=[
            "Verify AST spans before applying patch hunks.",
            "Pin crystallized .craft bundles to local target_spine_hash.",
        ],
        verified_traces=traces,
        source_dim=2048,
    )
    capsule_path = tmp_path / "kimi_breakthrough.capsule.json"
    capsule.save(capsule_path)
    loaded_capsule = KnowledgeCapsule.load(capsule_path)

    # Local 64-dim RTX 3060 (Qwen3-8B proxy) weights: starts near identity,
    # mapping fail_dir -> fail_dir (bad) and pass_dir -> pass_dir (good).
    target_weights: dict[str, np.ndarray] = {
        "mlp.down_proj": np.eye(64, dtype=np.float32),
    }
    target_spine_hash = "blake3:qwen3_8b_rtx3060_64d_tier0_deadbeef"

    def eval_fn(weights: dict[str, np.ndarray]) -> float:
        w = weights["mlp.down_proj"]
        # Failing activation should be steered toward pass_dir and away from fail_dir,
        # while passing activation remains aligned with pass_dir.
        out_fail = fail_dir @ w.T
        out_pass = pass_dir @ w.T
        fail_recovery = float(np.dot(out_fail, pass_dir - fail_dir))
        pass_retention = float(np.dot(out_pass, pass_dir))
        return fail_recovery + 0.5 * pass_retention

    out_dir = tmp_path / "graft_out"
    grafter = CrossSpineGrafter(layer_idx=0, rank=4, alpha=0.5)
    result: GraftResult = grafter.graft_capsule(
        loaded_capsule,
        target_spine_hash=target_spine_hash,
        target_weights=target_weights,
        target_param="mlp.down_proj",
        eval_fn=eval_fn,
        out_dir=out_dir,
        platos_key=platos_key,
    )

    assert result.accepted is True
    assert result.capsule_id == loaded_capsule.capsule_id
    assert result.target_spine_hash == target_spine_hash
    assert result.grafted_score > result.baseline_score
    assert result.rollback_ms == 0.0
    assert result.handbook_rules_installed == 2
    assert result.egm_facts_installed == 2

    # Symbolic artifacts written cleanly with zero training
    hb_doc = tomllib.loads((out_dir / "grafted_handbook.toml").read_text(encoding="utf-8"))
    for rule in loaded_capsule.handbook_rules:
        assert rule in hb_doc["rules"]

    egm_doc = json.loads((out_dir / "grafted_egm.json").read_text(encoding="utf-8"))
    for fact in loaded_capsule.egm_facts:
        assert fact in egm_doc["facts"]

    # Local .craft bundle minted, verified, and pinned to target_spine_hash
    assert result.craft_path is not None
    assert result.craft_path.is_dir()
    manifest, delta = verify_craft_bundle(result.craft_path)
    assert manifest["target_spine_hash"] == target_spine_hash
    assert manifest["metadata"]["target_spine_hash"] == target_spine_hash
    assert manifest["capsule_id"] == loaded_capsule.capsule_id
    assert manifest["metadata"]["alignment_mode"] == "platos_key:ridge"
    assert delta.delta_matrix.shape == (64, 64)


def test_cross_spine_graft_ortho_bridge_fallback(tmp_path: Path) -> None:
    """Verify deterministic orthogonal random-projection bridge when PlatosKey is omitted."""
    rng = np.random.default_rng(303)
    capsule = KnowledgeCapsule(
        capsule_id="ortho-fallback-01",
        source_spine_name="kimi-k3.1",
        source_arch="kimi-moe",
        egm_facts=[{"subject": "bridge", "predicate": "mode", "object": "orthogonal"}],
        handbook_rules=["Fall back to deterministic orthogonal projection if PlatosKey absent."],
        verified_traces=[
            {
                "prompt": "Fallback alignment trace",
                "pass_activation": rng.standard_normal(256).astype(np.float32).tolist(),
                "fail_activation": rng.standard_normal(256).astype(np.float32).tolist(),
                "verdict_passed": True,
            }
        ],
        source_dim=256,
    )
    target_weights = {"mlp.down_proj": np.eye(32, dtype=np.float32)}
    base_snapshot = target_weights["mlp.down_proj"].copy()

    def eval_fn(weights: dict[str, np.ndarray]) -> float:
        # Reward any Frobenius norm shift cleanly to verify ortho_bridge synthesis runs end-to-end
        return float(np.linalg.norm(weights["mlp.down_proj"] - base_snapshot))

    grafter = CrossSpineGrafter(layer_idx=0, rank=2, alpha=0.1)
    result = grafter.graft_capsule(
        capsule,
        target_spine_hash="blake3:local_32d_spine",
        target_weights=target_weights,
        target_param="mlp.down_proj",
        eval_fn=eval_fn,
        out_dir=tmp_path / "ortho_out",
        platos_key=None,
    )

    assert result.accepted is True
    assert result.grafted_score > result.baseline_score
    assert result.craft_path is not None
    manifest, _ = verify_craft_bundle(result.craft_path)
    assert manifest["metadata"]["alignment_mode"] == "ortho_bridge"


def test_regressing_capsule_rejected_with_sub_5ms_bit_identical_rollback(
    tmp_path: Path,
) -> None:
    _, platos_key = _make_kimi_to_qwen_bridge(seed=404)
    rng = np.random.default_rng(505)

    capsule = KnowledgeCapsule(
        capsule_id="regressing-capsule-999",
        source_spine_name="kimi-k3.1-m5-ultra",
        source_arch="kimi-moe",
        egm_facts=[{"subject": "test", "predicate": "status", "object": "regressing"}],
        handbook_rules=["Reject deltas that lower evaluation score."],
        verified_traces=[
            {
                "prompt": "Adversarial/incompatible trace",
                "pass_activation": rng.standard_normal(2048).astype(np.float32).tolist(),
                "fail_activation": rng.standard_normal(2048).astype(np.float32).tolist(),
                "verdict_passed": True,
            }
        ],
        source_dim=2048,
    )

    orig_matrix = rng.standard_normal((64, 64)).astype(np.float32)
    raw_bytes_before = orig_matrix.tobytes()
    target_weights: dict[str, np.ndarray] = {"mlp.down_proj": orig_matrix.copy()}

    # Eval strictly peaks at original weights; any perturbation regresses score
    def regressing_eval(weights: dict[str, np.ndarray]) -> float:
        diff = float(np.linalg.norm(weights["mlp.down_proj"] - orig_matrix))
        return 1.0 - diff

    grafter = CrossSpineGrafter(layer_idx=0, rank=4, alpha=0.25)
    result = grafter.graft_capsule(
        capsule,
        target_spine_hash="blake3:qwen3_8b_rtx3060_tier0_immutable",
        target_weights=target_weights,
        target_param="mlp.down_proj",
        eval_fn=regressing_eval,
        out_dir=tmp_path / "rejected_out",
        platos_key=platos_key,
    )

    assert result.accepted is False
    assert result.craft_path is None
    assert result.baseline_score == pytest.approx(1.0)
    assert result.grafted_score < result.baseline_score
    assert result.rollback_ms < 5.0
    assert target_weights["mlp.down_proj"].tobytes() == raw_bytes_before
    assert np.array_equal(target_weights["mlp.down_proj"], orig_matrix)

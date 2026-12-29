"""Tests for Megawave Agent X2: Joint LLM-JEPA World-Model Trainer (Tier 1)."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_recover.jepa_world_trainer import (  # noqa: E402
    ActionConditionedJepaPredictor,
    EmaTargetEncoder,
    JointLlmJepaTrainer,
    LatentProjector,
    WorldTransitionSample,
    sigreg_loss,
    verify_tier1_predictor_craft,
)
from mlx_recover.scratch_arch import (  # noqa: E402
    SomaScratchConfig,
    SomaScratchModel,
)


def _make_synthetic_transitions() -> list[WorldTransitionSample]:
    """Build synthetic world transitions across code_exec and blender_3d domains."""
    return [
        WorldTransitionSample(
            state_before_tokens=[11, 12, 13, 14, 15, 16],
            action_tokens=[21, 22, 23, 24],
            state_after_tokens=[31, 32, 33, 34, 35, 36],
            domain="code_exec",
            verifier_passed=True,
            reward=1.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[12, 13, 14, 15, 16, 17],
            action_tokens=[22, 23, 24, 25],
            state_after_tokens=[32, 33, 34, 35, 36, 37],
            domain="code_exec",
            verifier_passed=True,
            reward=1.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[41, 42, 43, 44, 45, 46],
            action_tokens=[51, 52, 53, 54],
            state_after_tokens=[61, 62, 63, 64, 65, 66],
            domain="code_exec",
            verifier_passed=False,
            reward=0.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[42, 43, 44, 45, 46, 47],
            action_tokens=[52, 53, 54, 55],
            state_after_tokens=[62, 63, 64, 65, 66, 67],
            domain="code_exec",
            verifier_passed=False,
            reward=0.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[71, 72, 73, 74, 75, 76],
            action_tokens=[81, 82, 83, 84],
            state_after_tokens=[91, 92, 93, 94, 95, 96],
            domain="blender_3d",
            verifier_passed=True,
            reward=1.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[72, 73, 74, 75, 76, 77],
            action_tokens=[82, 83, 84, 85],
            state_after_tokens=[92, 93, 94, 95, 96, 97],
            domain="blender_3d",
            verifier_passed=True,
            reward=1.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[101, 102, 103, 104, 105, 106],
            action_tokens=[111, 112, 113, 114],
            state_after_tokens=[121, 122, 123, 124, 125, 126],
            domain="blender_3d",
            verifier_passed=False,
            reward=0.0,
        ),
        WorldTransitionSample(
            state_before_tokens=[102, 103, 104, 105, 106, 107],
            action_tokens=[112, 113, 114, 115],
            state_after_tokens=[122, 123, 124, 125, 126, 127],
            domain="blender_3d",
            verifier_passed=False,
            reward=0.0,
        ),
    ]


def test_sigreg_loss_penalizes_collapse_vs_isotropic():
    mx.random.seed(42)
    z_isotropic = mx.random.normal((256, 16))
    z_const_ones = mx.ones((64, 16))
    z_const_zeros = mx.zeros((64, 16))
    base_col = mx.random.normal((128, 1))
    z_rank1 = mx.repeat(base_col, 16, axis=1)

    loss_iso = sigreg_loss(z_isotropic)
    loss_ones = sigreg_loss(z_const_ones)
    loss_zeros = sigreg_loss(z_const_zeros)
    loss_rank1 = sigreg_loss(z_rank1)
    mx.eval(loss_iso, loss_ones, loss_zeros, loss_rank1)

    iso_val = float(loss_iso.item())
    ones_val = float(loss_ones.item())
    zeros_val = float(loss_zeros.item())
    rank1_val = float(loss_rank1.item())

    assert iso_val < 0.3
    assert ones_val > iso_val * 5.0
    assert zeros_val > iso_val * 5.0
    assert rank1_val > iso_val * 10.0


def test_predictor_and_ema_target_encoder_shapes_and_momentum():
    mx.random.seed(11)
    online = LatentProjector(in_dim=32, latent_dim=16)
    ema = EmaTargetEncoder(online, tau=0.99)
    predictor = ActionConditionedJepaPredictor(dim=16, hidden_dim=32)
    mx.eval(online.parameters(), predictor.parameters())

    h_before = mx.random.normal((4, 32))
    h_action = mx.random.normal((4, 32))
    h_after = mx.random.normal((4, 32))

    z_before = online(h_before)
    z_action = online(h_action)
    z_pred, pass_logit = predictor(z_before, z_action)
    z_target = ema.encode(h_after)
    mx.eval(z_pred, pass_logit, z_target)

    assert z_pred.shape == (4, 16)
    assert z_target.shape == (4, 16)
    assert pass_logit.shape == (4,)

    # Perturb online weights and verify EMA shifts smoothly by (1 - tau).
    old_w = mx.array(ema.encoder.fc1.weight)
    online.fc1.weight = online.fc1.weight + 1.0
    mx.eval(online.parameters())
    delta = ema.update(online)
    new_w = mx.array(ema.encoder.fc1.weight)
    mx.eval(old_w, new_w)

    assert delta > 0.0
    step_diff = float(mx.mean(mx.abs(new_w - old_w)).item())
    assert step_diff == pytest.approx(0.01, rel=1e-2)


def test_joint_llm_jepa_trainer_8_steps_and_craft_export(tmp_path: Path):
    mx.random.seed(123)
    cfg = SomaScratchConfig.from_preset(
        "soma-tiny-test",
        num_experts=0,
        num_shared_experts=0,
    )
    spine = SomaScratchModel(cfg)
    trainer = JointLlmJepaTrainer(
        spine,
        latent_dim=32,
        predictor_hidden_dim=64,
        lr=1e-3,
        ema_tau=0.99,
        lambda_ar=0.5,
        lambda_jepa=1.0,
        lambda_outcome=1.0,
        lambda_sigreg=0.25,
    )

    batch = _make_synthetic_transitions()
    ema_init_fc1 = mx.array(trainer.ema_target_encoder.encoder.fc1.weight)
    mx.eval(ema_init_fc1)

    history = [trainer.train_step(batch) for _ in range(8)]

    # Required metric keys are present and finite.
    required_keys = {
        "loss",
        "l_ar",
        "l_jepa",
        "l_outcome",
        "l_sigreg",
        "latent_cosine_sim",
        "latent_cosine_acc",
        "latent_std",
        "outcome_acc",
        "ema_delta",
        "ema_tau",
    }
    for row in history:
        assert required_keys.issubset(row.keys())
        assert all(mx.isfinite(mx.array(v)).item() for v in row.values())

    # L_jepa and L_outcome strictly decrease over the 8 steps.
    assert history[-1]["l_jepa"] < history[0]["l_jepa"]
    assert history[-1]["l_outcome"] < history[0]["l_outcome"]
    assert all(
        history[i + 1]["l_jepa"] < history[i]["l_jepa"] for i in range(len(history) - 1)
    )
    assert all(
        history[i + 1]["l_outcome"] < history[i]["l_outcome"]
        for i in range(len(history) - 1)
    )

    # Non-collapsed latent variance maintained across all steps.
    assert all(row["latent_std"] > 0.3 for row in history)

    # EMA target encoder updated smoothly across steps without large jumps.
    assert all(row["ema_delta"] > 0.0 for row in history)
    assert all(row["ema_delta"] < 0.05 for row in history)
    ema_final_fc1 = mx.array(trainer.ema_target_encoder.encoder.fc1.weight)
    mx.eval(ema_final_fc1)
    total_ema_shift = float(mx.mean(mx.abs(ema_final_fc1 - ema_init_fc1)).item())
    assert 0.0 < total_ema_shift < 0.1

    # Export Tier 1 predictor craft bundle and verify soma.craft/0.2 contract.
    spine_hash = "sha256:" + "a" * 64
    craft_dir = trainer.export_tier1_predictor_craft(
        tmp_path / "tier1-world.craft",
        spine_hash=spine_hash,
    )
    assert (craft_dir / "predictor.safetensors").is_file()
    assert (craft_dir / "craft.toml").is_file()

    raw_toml = tomllib.loads((craft_dir / "craft.toml").read_text(encoding="utf-8"))
    assert raw_toml["schema"] == "soma.craft/0.2"
    assert raw_toml["kind"] == "other"
    assert raw_toml["license"] == "Apache-2.0"
    assert raw_toml["base"]["hash"].startswith("blake3:")
    assert raw_toml["ext"]["jepa"]["spine_hash"] == spine_hash
    expected_hash = raw_toml["files"][0]["hash"]
    assert expected_hash.startswith("blake3:")
    assert raw_toml["ext"]["jepa"]["predictor_blake3"] == expected_hash

    doc, weights = verify_tier1_predictor_craft(craft_dir, expected_spine_hash=spine_hash)
    assert doc["ext"]["jepa"]["train_steps"] == 8
    assert any(k.startswith("predictor.") for k in weights)
    assert any(k.startswith("online_encoder.") for k in weights)
    assert any(k.startswith("ema_target_encoder.") for k in weights)

    # Tampering with predictor.safetensors triggers BLAKE3 verification error.
    (craft_dir / "predictor.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_tier1_predictor_craft(craft_dir, expected_spine_hash=spine_hash)


def test_blake3_helpers_fail_closed_without_blake3_package(monkeypatch):
    from mlx_recover import engram_distill, jepa_world_trainer, organ_foundry

    monkeypatch.setattr(jepa_world_trainer, "_blake3", None)
    monkeypatch.setattr(organ_foundry, "_blake3", None)
    monkeypatch.setattr(engram_distill, "_blake3", None)
    with pytest.raises(RuntimeError, match="blake3"):
        jepa_world_trainer._blake3_digest(b"data")
    with pytest.raises(RuntimeError, match="blake3"):
        organ_foundry.blake3_bytes(b"data")
    with pytest.raises(RuntimeError, match="blake3"):
        engram_distill._compute_digests(b"data")


def test_domain_validation_and_optional_ar_weight():
    with pytest.raises(ValueError, match="Invalid domain"):
        WorldTransitionSample(
            state_before_tokens=[1, 2],
            action_tokens=[3],
            state_after_tokens=[4, 5],
            domain="unknown_domain",
            verifier_passed=True,
        )

    mx.random.seed(99)
    cfg = SomaScratchConfig.from_preset(
        "soma-tiny-test",
        num_experts=0,
        num_shared_experts=0,
    )
    spine = SomaScratchModel(cfg)
    trainer = JointLlmJepaTrainer(spine, lambda_ar=0.0, use_rms_norm=True)
    samples = [
        WorldTransitionSample([1, 2, 3], [4, 5], [6, 7, 8], "os_action", True, 1.0),
        WorldTransitionSample([9, 10, 11], [12, 13], [14, 15, 16], "math", False, 0.0),
    ]
    metrics = trainer.train_step(samples)
    assert metrics["l_ar"] == 0.0
    assert metrics["l_jepa"] > 0.0
    assert metrics["l_outcome"] > 0.0

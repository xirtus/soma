"""Tests for Megawave XVII-3 MLX Contrastive Multi-Backbone EGM Latent Bridge Trainer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_recover.egm_bridge_trainer import (
    CAPSULE_KIND,
    CAPSULE_SCHEMA,
    DEFAULT_EGM_DIM,
    EgmProjectorAdapter,
    MultiBackboneEgmBridgeTrainer,
    info_nce_alignment_loss,
    load_projector_capsule,
    orthogonality_reg,
)


def _make_heterogeneous_paired_anchors(
    *,
    num_train: int = 80,
    num_eval: int = 40,
    semantic_dim: int = 48,
    backbone_dims: dict[str, int],
    seed: int = 1234,
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """Synthesize paired cross-modal anchor activations from shared semantic concepts."""
    rng = np.random.default_rng(seed)
    z_all = rng.standard_normal((num_train + num_eval, semantic_dim), dtype=np.float32)
    z_all /= np.maximum(np.linalg.norm(z_all, axis=-1, keepdims=True), 1e-8)

    train_batch: dict[str, mx.array] = {}
    eval_batch: dict[str, mx.array] = {}

    for idx, (name, dim) in enumerate(backbone_dims.items()):
        # Distinct semi-orthogonal embedding + mild per-backbone nonlinearity & scale.
        raw = rng.standard_normal((dim, semantic_dim), dtype=np.float32)
        q_mat, _ = np.linalg.qr(raw, mode="reduced")  # (dim, semantic_dim)
        scale = np.float32(1.0 + 0.5 * idx)
        proj = (z_all @ q_mat.T) * scale
        proj = proj + np.float32(0.08) * np.tanh(proj)
        noise = rng.standard_normal(proj.shape, dtype=np.float32) * np.float32(0.015)
        h = proj + noise
        train_batch[name] = mx.array(h[:num_train])
        eval_batch[name] = mx.array(h[num_train:])

    return train_batch, eval_batch


def test_orthogonality_reg_and_info_nce_primitives() -> None:
    rng = np.random.default_rng(7)

    # Tall matrix (m >= n): W^T W == I_n -> zero penalty.
    q_tall, _ = np.linalg.qr(rng.standard_normal((16, 8), dtype=np.float32))
    reg_tall = orthogonality_reg(mx.array(q_tall))
    mx.eval(reg_tall)
    assert float(reg_tall.item()) < 1e-6

    # Wide matrix (m < n): W W^T == I_m -> zero penalty.
    q_wide, _ = np.linalg.qr(rng.standard_normal((16, 8), dtype=np.float32))
    reg_wide = orthogonality_reg(mx.array(q_wide.T))
    mx.eval(reg_wide)
    assert float(reg_wide.item()) < 1e-6

    # Non-orthogonal scaled matrix has strictly positive penalty.
    reg_bad = orthogonality_reg(mx.array(q_tall) * 2.0)
    mx.eval(reg_bad)
    assert float(reg_bad.item()) > 1.0

    # Symmetric InfoNCE is much lower for aligned pairs than shuffled pairs.
    mx.random.seed(9)
    z_a = mx.random.normal((24, 64))
    z_b_aligned = z_a + 0.02 * mx.random.normal((24, 64))
    z_b_shuffled = mx.concatenate([z_b_aligned[1:], z_b_aligned[:1]], axis=0)

    loss_aligned = info_nce_alignment_loss(z_a, z_b_aligned, temperature=0.07)
    loss_shuffled = info_nce_alignment_loss(z_a, z_b_shuffled, temperature=0.07)
    mx.eval(loss_aligned, loss_shuffled)
    assert float(loss_aligned.item()) < 0.15
    assert float(loss_shuffled.item()) > float(loss_aligned.item()) + 2.0


def test_egm_projector_adapter_shapes_unit_norm_and_footprint() -> None:
    adapter = EgmProjectorAdapter(
        backbone_dim=1024,
        egm_dim=DEFAULT_EGM_DIM,
        use_mlp_residual=True,
        unit_norm=True,
    )
    mx.eval(adapter.parameters())

    h = mx.random.normal((4, 1024))
    z, h_hat = adapter.reconstruct(h)
    mx.eval(z, h_hat)

    assert z.shape == (4, 512)
    assert h_hat.shape == (4, 1024)
    norms = mx.linalg.norm(z, axis=-1)
    mx.eval(norms)
    assert mx.allclose(norms, mx.ones((4,), dtype=mx.float32), atol=1e-5).item()

    # Orthonormal init yields near-zero initial orthogonality penalty.
    ortho = adapter.orthogonality_penalty()
    mx.eval(ortho)
    assert float(ortho.item()) < 1e-5

    # Lightweight adapter footprint (~2-8 MB for Qwen3 d=1024 -> 512).
    size_mb = adapter.parameter_size_mb()
    assert 2.0 <= size_mb <= 8.0

    # Unnormalized linear-only variant preserves exact zero-residual option.
    linear_adapter = EgmProjectorAdapter(
        backbone_dim=768,
        egm_dim=512,
        use_mlp_residual=False,
        unit_norm=False,
    )
    mx.eval(linear_adapter.parameters())
    assert linear_adapter.project_to_egm(mx.random.normal((2, 768))).shape == (2, 512)
    assert 2.0 <= linear_adapter.parameter_size_mb() <= 8.0


def test_multi_backbone_egm_bridge_aligns_three_heterogeneous_models_and_exports_capsule(
    tmp_path: Path,
) -> None:
    backbone_dims = {
        "qwen_code": 128,
        "soma_spine": 256,
        "smolvla_vision": 96,
    }
    train_anchors, eval_anchors = _make_heterogeneous_paired_anchors(
        num_train=64,
        num_eval=32,
        semantic_dim=32,
        backbone_dims=backbone_dims,
        seed=2026,
    )

    trainer = MultiBackboneEgmBridgeTrainer(
        egm_dim=64,
        temperature=0.07,
        ortho_weight=0.1,
        cycle_weight=0.25,
        learning_rate=2e-2,
        seed=42,
    )
    for name, dim in backbone_dims.items():
        trainer.register_backbone(name, dim)

    report = trainer.train(train_anchors, steps=20)

    assert report.steps == 20
    assert report.egm_dim == 64
    assert report.backbones == backbone_dims
    assert len(report.loss_history) == 20

    # Strictly decreases total loss and InfoNCE loss over 20 steps.
    assert report.loss_after < report.loss_before
    assert report.info_nce_after < report.info_nce_before

    # Achieves >= 0.90 cross-backbone top-1 retrieval across all pairs and Code<->VLA.
    assert report.cross_backbone_retrieval_at_1 >= 0.90
    assert report.pairwise_retrieval_at_1["qwen_code->smolvla_vision"] >= 0.90
    assert report.pairwise_retrieval_at_1["smolvla_vision->qwen_code"] >= 0.90

    # Unseen held-out anchors also generalize at >= 0.90 retrieval@1.
    eval_metrics = trainer.evaluate(eval_anchors)
    assert eval_metrics["cross_backbone_retrieval_at_1"] >= 0.90
    assert eval_metrics["pairwise_retrieval_at_1"]["qwen_code->smolvla_vision"] >= 0.90
    assert eval_metrics["pairwise_retrieval_at_1"]["smolvla_vision->qwen_code"] >= 0.90

    # Adapter sizes reported per backbone and positive/bounded.
    assert set(report.adapter_size_mb.keys()) == set(backbone_dims.keys())
    assert all(0.0 < mb < 1.0 for mb in report.adapter_size_mb.values())
    assert report.total_adapter_size_mb == pytest.approx(
        sum(report.adapter_size_mb.values())
    )

    # Export verified soma.capsule/0.1 projector bundles for each backbone.
    for name, dim in backbone_dims.items():
        bundle_dir = trainer.export_projector_capsule(name, tmp_path / f"{name}_capsule")
        weights_path = bundle_dir / "projector.safetensors"
        manifest_path = bundle_dir / "capsule.json"
        assert weights_path.is_file()
        assert manifest_path.is_file()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema"] == CAPSULE_SCHEMA == "soma.capsule/0.1"
        assert manifest["kind"] == CAPSULE_KIND == "egm_port_projector"
        assert manifest["backbone_name"] == name
        assert manifest["backbone_dim"] == dim
        assert manifest["egm_dim"] == 64
        expected_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        assert manifest["weights_sha256"] == expected_sha
        assert manifest["artifacts"]["projector"]["sha256"] == expected_sha

        loaded_adapter, loaded_manifest = load_projector_capsule(bundle_dir)
        assert loaded_manifest["backbone_name"] == name
        sample = eval_anchors[name][:8]
        z_orig = trainer.project_to_egm(name, sample)
        z_loaded = loaded_adapter.project_to_egm(sample)
        mx.eval(z_orig, z_loaded)
        assert mx.allclose(z_orig, z_loaded, atol=1e-5).item()

    # Tampering with projector.safetensors fails SHA-256 verification.
    tampered_dir = tmp_path / "qwen_code_capsule"
    (tampered_dir / "projector.safetensors").write_bytes(b"corrupted-payload")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_projector_capsule(tampered_dir)


def test_512_dim_production_scale_capsule_export_float16(tmp_path: Path) -> None:
    trainer = MultiBackboneEgmBridgeTrainer(
        egm_dim=512,
        backbone_dims={"qwen3": 1024, "soma_spine_9b": 3072, "smolvla": 768},
        seed=99,
    )
    for name in ("qwen3", "soma_spine_9b", "smolvla"):
        out_dir = trainer.export_projector_capsule(
            name, tmp_path / f"{name}_fp16", export_dtype="float16"
        )
        manifest = json.loads((out_dir / "capsule.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == "soma.capsule/0.1"
        assert manifest["kind"] == "egm_port_projector"
        assert manifest["egm_dim"] == 512
        assert 2.0 <= manifest["adapter_size_mb"] <= 8.0
        loaded, _ = load_projector_capsule(out_dir)
        assert loaded.backbone_dim == trainer.backbone_dims[name]
        assert loaded.egm_dim == 512


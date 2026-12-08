"""Tests for Megawave XXV: EMA-Free LeJEPA + Attention-Graph-to-EGM Distiller."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from safetensors.numpy import load_file as load_safetensors

from mlx_recover.lejepa_distill import (
    LeJepaNoEmaTrainer,
    LeJepaWorldModel,
    distill_attention_graph_to_16kb_egm,
    extract_logit_lens_surprise,
    sketched_epps_pulley_sigreg,
)
from mlx_recover.lora_to_organ import CAPSULE_SCHEMA, EGM_VSA_BYTES, EGM_VSA_DIM, query_vsa_object

QWEN_06B_PATH = Path("/Users/xmacbookm5/Projects/soma/release-publish/Qwen3-0.6B-4bit-fnords")


def test_sketched_epps_pulley_sigreg_distinguishes_gaussian_vs_collapsed() -> None:
    """N(0, I) gives near-zero SIGReg while collapsed/rank-1 embeddings are much higher."""
    key = mx.random.key(42)
    z_iso = mx.random.normal((512, 32), dtype=mx.float32, key=key)

    # Constant collapsed embeddings (all identical nonzero vector)
    z_const = mx.ones((512, 32), dtype=mx.float32) * 0.75
    # Zero-collapsed embeddings
    z_zero = mx.zeros((512, 32), dtype=mx.float32)
    # Rank-1 embeddings along a single direction
    scalars = mx.random.normal((512, 1), dtype=mx.float32, key=mx.random.key(7))
    direction = mx.ones((1, 32), dtype=mx.float32) / (32.0 ** 0.5)
    z_rank1 = scalars @ direction

    loss_iso = float(sketched_epps_pulley_sigreg(z_iso, num_slices=32, seed=11).item())
    loss_const = float(sketched_epps_pulley_sigreg(z_const, num_slices=32, seed=11).item())
    loss_zero = float(sketched_epps_pulley_sigreg(z_zero, num_slices=32, seed=11).item())
    loss_rank1 = float(sketched_epps_pulley_sigreg(z_rank1, num_slices=32, seed=11).item())

    assert loss_iso < 0.005
    assert loss_const > 25.0 * loss_iso
    assert loss_zero > 25.0 * loss_iso
    assert loss_rank1 > 25.0 * loss_iso


def test_lejepa_no_ema_trainer_decreases_loss_without_collapse() -> None:
    """Single-encoder EMA-free LeJEPA reduces loss over 12 steps with latent_std > 0.5."""
    mx.random.seed(123)
    in_dim = 48
    latent_dim = 24
    batch_size = 64

    model = LeJepaWorldModel(in_dim=in_dim, latent_dim=latent_dim, hidden_dim=64)
    assert model.has_ema_copy is False
    param_names = [name for name, _ in tree_flatten(model.parameters())]
    assert not any("ema" in name.lower() or "target" in name.lower() for name in param_names)

    trainer = LeJepaNoEmaTrainer(
        model,
        lr=5e-3,
        lambda_sigreg=0.5,
        lambda_teacher=0.25,
        sigreg_num_slices=32,
        seed=9,
    )
    assert trainer.has_ema_copy is False

    x_before = mx.random.normal((batch_size, in_dim), dtype=mx.float32, key=mx.random.key(1))
    z_action = mx.random.normal((batch_size, latent_dim), dtype=mx.float32, key=mx.random.key(2))
    # Smooth structured transition with an orthogonal action mixing matrix.
    rng = np.random.default_rng(17)
    w_state = mx.array(rng.standard_normal((in_dim, in_dim)).astype(np.float32) * 0.15)
    w_act = mx.array(rng.standard_normal((latent_dim, in_dim)).astype(np.float32) * 0.25)
    x_after = 0.85 * x_before + x_before @ w_state + z_action @ w_act
    teacher_proj = mx.random.normal((batch_size, latent_dim), dtype=mx.float32, key=mx.random.key(3))
    teacher_proj = 0.7 * teacher_proj + 0.3 * x_after[:, :latent_dim]

    history: list[dict[str, object]] = []
    for _ in range(12):
        metrics = trainer.train_step(
            x_before,
            z_action,
            x_after,
            teacher_h_mid_proj=teacher_proj,
        )
        assert metrics["has_ema_copy"] is False
        assert float(metrics["latent_std"]) > 0.5
        history.append(metrics)

    assert float(history[-1]["total_loss"]) < float(history[0]["total_loss"])
    assert float(history[-1]["pred_loss"]) < float(history[0]["pred_loss"])
    # Verify monotonic decrease across start -> mid -> end checkpoints as well.
    assert float(history[6]["total_loss"]) < float(history[0]["total_loss"])
    assert float(history[-1]["total_loss"]) < float(history[6]["total_loss"])


def test_distill_attention_graph_to_16kb_egm(tmp_path: Path) -> None:
    """Distills (4, 8, 8) attention tensor into exact 16384-byte EGM + capsule.json."""
    tokens = ["fn", "add", "a", "i32", "b", "return", "a_plus_b", "end"]
    attn = np.full((4, 8, 8), 0.02, dtype=np.float32)
    # Self-diagonal has high weights that must be masked out.
    for h in range(4):
        np.fill_diagonal(attn[h], 0.95)

    # Plant clear cross-token relational edges.
    attn[:, 1, 0] = 0.42  # ("add", "attends_to", "fn")
    attn[:, 5, 6] = 0.36  # ("return", "attends_to", "a_plus_b")
    attn[:, 2, 3] = 0.24  # ("a", "attends_to", "i32")
    attn[:, 6, 2] = 0.15  # ("a_plus_b", "attends_to", "a")

    out = distill_attention_graph_to_16kb_egm(
        tokens,
        attn,
        tmp_path,
        organ_name="rust_attn_organ",
        top_k_edges=4,
        min_weight=0.08,
    )

    egm_path = Path(out["egm_path"])
    capsule_path = Path(out["capsule_path"])
    assert egm_path.is_file()
    assert capsule_path.is_file()
    assert out["egm_bytes"] == EGM_VSA_BYTES == 16384
    assert out["edges_extracted"] == 4

    top_edges = out["top_edges"]
    assert len(top_edges) == 4
    assert top_edges[0][:3] == ("add", "attends_to", "fn")
    assert top_edges[1][:3] == ("return", "attends_to", "a_plus_b")
    assert all(src != dst for src, _, dst, _ in top_edges)
    weights = [w for _, _, _, w in top_edges]
    assert weights == sorted(weights, reverse=True)

    tensors = load_safetensors(str(egm_path))
    assert "egm.vsa_superposition" in tensors
    vsa_vec = tensors["egm.vsa_superposition"]
    assert vsa_vec.shape == (EGM_VSA_DIM,)
    assert vsa_vec.dtype == np.float32
    assert vsa_vec.nbytes == 16384

    # Verify VSA recall retrieves the strongest planted edge above unrelated objects.
    score_hit = query_vsa_object(vsa_vec, "add", "attends_to", "fn")
    score_miss = query_vsa_object(vsa_vec, "add", "attends_to", "end")
    assert score_hit > score_miss + 0.15

    capsule = json.loads(capsule_path.read_text(encoding="utf-8"))
    assert capsule["schema"] == CAPSULE_SCHEMA == "soma.capsule/0.1"
    assert capsule["egm_16kb_bytes"] == 16384
    assert capsule["edges_extracted"] == 4
    assert capsule["artifacts"]["egm_16kb"]["tensor_key"] == "egm.vsa_superposition"
    assert capsule["artifacts"]["egm_16kb"]["tensor_bytes"] == 16384


def test_extract_logit_lens_surprise() -> None:
    """Symmetric JSD returns ~0.0 on agreement and >0.5 on sharp disagreement."""
    agreed = mx.array([[4.0, 1.0, -2.0, 0.0], [0.5, 2.5, -1.0, 0.2]], dtype=mx.float32)
    jsd_agree = extract_logit_lens_surprise(agreed, agreed)
    assert jsd_agree.shape == (2,)
    assert float(mx.max(jsd_agree).item()) < 1e-5

    early_disagree = mx.array([[10.0, -10.0, -10.0, -10.0]], dtype=mx.float32)
    final_disagree = mx.array([[-10.0, 10.0, -10.0, -10.0]], dtype=mx.float32)
    jsd_disagree = extract_logit_lens_surprise(early_disagree, final_disagree)
    jsd_swapped = extract_logit_lens_surprise(final_disagree, early_disagree)

    val = float(jsd_disagree[0].item())
    assert 0.5 < val <= 1.0
    assert abs(val - float(jsd_swapped[0].item())) < 1e-6


@pytest.mark.skipif(
    not QWEN_06B_PATH.exists(),
    reason=f"Local MLX spine model absent at {QWEN_06B_PATH}",
)
def test_live_qwen3_h_mid_lejepa_no_ema_training() -> None:
    """Extract real h_mid transitions from Qwen3-0.6B-4bit-fnords and train EMA-free LeJEPA."""
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(QWEN_06B_PATH))

    prompts_before = [
        "fn add(a: i32, b: i32) -> i32 { ",
        "struct Point { x: f32, y: f32 } ",
        "let values = vec![1, 2, 3, 4]; ",
        "impl Display for Node { fn fmt(&self",
        "pub fn clamp(val: f64, lo: f64, hi: f64)",
        "match status { Ok(v) => v, Err(e) =>",
        "for idx in 0..items.len() { total +=",
        "async fn fetch(url: &str) -> Result<",
    ]
    prompts_after = [
        "fn add(a: i32, b: i32) -> i32 { a + b }",
        "struct Point { x: f32, y: f32 } impl Point {}",
        "let values = vec![1, 2, 3, 4]; values.iter().sum()",
        "impl Display for Node { fn fmt(&self, f: &mut Formatter)",
        "pub fn clamp(val: f64, lo: f64, hi: f64) -> f64 { val.min(hi).max(lo) }",
        "match status { Ok(v) => v, Err(e) => return Err(e) }",
        "for idx in 0..items.len() { total += items[idx]; }",
        "async fn fetch(url: &str) -> Result<String, Error> { Ok(url.into()) }",
    ]

    def _capture_h_mid_batch(texts: list[str]) -> mx.array:
        pooled: list[mx.array] = []
        try:
            from soma.mlx_hooks import ResidualStreamTap

            with ResidualStreamTap(model) as tap:
                for text in texts:
                    toks = mx.array([tokenizer.encode(text)], dtype=mx.int32)
                    _ = model(toks)
                    assert tap.last_hidden is not None
                    h_mean = mx.mean(tap.last_hidden.astype(mx.float32), axis=1)[0]
                    mx.eval(h_mean)
                    pooled.append(h_mean)
        except ImportError:
            layers = model.model.layers
            mid_idx = len(layers) // 2
            for text in texts:
                toks = mx.array([tokenizer.encode(text)], dtype=mx.int32)
                h = model.model.embed_tokens(toks)
                for layer in layers[: mid_idx + 1]:
                    out = layer(h, mask=None, cache=None)
                    h = out[0] if isinstance(out, tuple) else out
                h_mean = mx.mean(h.astype(mx.float32), axis=1)[0]
                mx.eval(h_mean)
                pooled.append(h_mean)
        return mx.stack(pooled, axis=0)

    h_before = _capture_h_mid_batch(prompts_before)
    h_after = _capture_h_mid_batch(prompts_after)
    mx.eval(h_before, h_after)

    d_model = int(h_before.shape[-1])
    latent_dim = 64
    jepa = LeJepaWorldModel(in_dim=d_model, latent_dim=latent_dim, hidden_dim=128)
    assert jepa.has_ema_copy is False

    trainer = LeJepaNoEmaTrainer(
        jepa,
        lr=1e-3,
        lambda_sigreg=0.5,
        lambda_teacher=0.25,
        sigreg_num_slices=32,
        seed=21,
    )
    assert trainer.has_ema_copy is False

    # Use action delta in residual-stream space; trainer encodes it with the single shared encoder.
    action_delta = h_after - h_before
    losses: list[float] = []
    for _ in range(6):
        metrics = trainer.train_step(
            h_before,
            action_delta,
            h_after,
            teacher_h_mid_proj=h_after,
        )
        assert metrics["has_ema_copy"] is False
        assert float(metrics["latent_std"]) > 0.5
        losses.append(float(metrics["total_loss"]))

    assert losses[-1] < losses[0]

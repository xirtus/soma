"""Tests for Megawave XIV-3: Progressive Loop ILSD Distillation & Relativity Benchmarks."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx_recover.distill_loop import (  # noqa: E402
    ProgressiveLoopCurriculum,
    ProgressiveLoopDistiller,
    compute_lt2_distill_loss,
    run_bidirectional_repair_benchmark,
    run_zero_shot_structural_scaling_benchmark,
)


class _TinyLoopedSpine(nn.Module):
    """Lightweight looped MLX model implementing ``forward_looped`` for ILSD tests."""

    def __init__(self, vocab_size: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.norm = nn.RMSNorm(d_model)
        self.w_up = nn.Linear(d_model, d_model)
        self.w_down = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.lm_head.weight * 4.0

    def forward_looped(
        self,
        tokens: mx.array,
        rel_coords: mx.array | None = None,
        num_loops: int = 2,
        return_all_loops: bool = True,
    ) -> dict:
        h = self.embed(tokens)
        if rel_coords is not None:
            h = h + 0.05 * rel_coords.astype(mx.float32)[..., None]

        loop_logits: list[mx.array] = []
        egm_energy = mx.array(0.0, dtype=mx.float32)
        for _ in range(num_loops):
            h_norm = self.norm(h)
            delta = self.w_down(nn.gelu(self.w_up(h_norm)))
            h_next = h + delta
            egm_energy = egm_energy + 0.5 * mx.mean(delta * delta)
            h = h_next
            if return_all_loops:
                loop_logits.append(self.lm_head(self.norm(h)))

        final_logits = loop_logits[-1] if loop_logits else self.lm_head(self.norm(h))
        return {
            "logits": final_logits,
            "loop_logits": loop_logits if return_all_loops else [final_logits],
            "egm_energy": egm_energy / float(max(1, num_loops)),
        }


def test_progressive_loop_curriculum_ramps_2_4_8():
    curriculum = ProgressiveLoopCurriculum(total_steps=9)
    observed = [curriculum.loops_for_step(step) for step in range(9)]
    assert observed == [2, 2, 2, 4, 4, 4, 8, 8, 8]

    curriculum_100 = ProgressiveLoopCurriculum(total_steps=100)
    assert curriculum_100(0) == 2
    assert curriculum_100(29) == 2
    assert curriculum_100(30) == 4
    assert curriculum_100(64) == 4
    assert curriculum_100(65) == 8
    assert curriculum_100(99) == 8
    assert curriculum_100(100) == 8


def test_compute_lt2_distill_loss_dense_sparse_and_single_loop():
    mx.random.seed(7)
    bsz, seq_len, vocab = 2, 4, 12
    l0 = mx.random.normal((bsz, seq_len, vocab))
    l1 = mx.random.normal((bsz, seq_len, vocab))
    l2 = mx.random.normal((bsz, seq_len, vocab))
    out = {
        "logits": l2,
        "loop_logits": [l0, l1, l2],
        "egm_energy": mx.array(0.4, dtype=mx.float32),
    }
    teacher_dense = mx.random.normal((bsz, seq_len, vocab))

    total, parts = compute_lt2_distill_loss(
        out,
        teacher_dense,
        temperature=2.0,
        lambda_ilsd=0.5,
        lambda_egm=0.05,
    )
    mx.eval(total, parts["l_kl"], parts["l_ilsd"], parts["l_egm"])
    expected_total = (
        float(parts["l_kl"].item())
        + 0.5 * float(parts["l_ilsd"].item())
        + 0.05 * float(parts["l_egm"].item())
    )
    assert float(total.item()) == pytest.approx(expected_total, rel=1e-5, abs=1e-5)
    assert float(parts["l_kl"].item()) > 0.0
    assert float(parts["l_ilsd"].item()) > 0.0
    assert float(parts["l_egm"].item()) == pytest.approx(0.4, rel=1e-6)

    # Sparse top-k teacher logits with loss_mask.
    topk_vals = mx.topk(teacher_dense, k=4, axis=-1)
    topk_idx = mx.argpartition(-teacher_dense, kth=3, axis=-1)[..., :4]
    mask = mx.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=mx.float32)
    sparse_total, sparse_parts = compute_lt2_distill_loss(
        out,
        topk_vals,
        temperature=2.0,
        lambda_ilsd=0.5,
        lambda_egm=0.05,
        teacher_indices=topk_idx,
        loss_mask=mask,
    )
    mx.eval(sparse_total, sparse_parts["l_kl"], sparse_parts["l_ilsd"])
    assert float(sparse_total.item()) > 0.0
    assert float(sparse_parts["l_kl"].item()) > 0.0

    # Single-loop model output yields zero ILSD loss.
    single_out = {"logits": l2, "loop_logits": [l2], "egm_energy": mx.array(0.1)}
    _, single_parts = compute_lt2_distill_loss(single_out, teacher_dense)
    mx.eval(single_parts["l_ilsd"])
    assert float(single_parts["l_ilsd"].item()) == 0.0


def test_progressive_loop_distiller_9_steps_decreases_losses():
    mx.random.seed(123)
    vocab_size = 16
    model = _TinyLoopedSpine(vocab_size=vocab_size, d_model=24)
    tokens = mx.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=mx.int32)

    # Fixed teacher logits peaked on next-token targets so KL + ILSD converge cleanly.
    target_ids = mx.array([[2, 3, 4, 5, 6, 7], [5, 4, 3, 2, 1, 0]], dtype=mx.int32)
    one_hot = mx.eye(vocab_size, dtype=mx.float32)[target_ids]
    teacher_logits = one_hot * 6.0 - 1.0

    distiller = ProgressiveLoopDistiller(
        model=model,
        total_steps=9,
        peak_lr=0.03,
        min_lr=0.005,
        temperature=2.0,
        lambda_ilsd=1.5,
        lambda_egm=0.5,
        weight_decay=0.0,
    )

    history = distiller.train([(tokens, teacher_logits)], num_steps=9)
    assert len(history) == 9
    assert [row["step"] for row in history] == list(range(9))
    assert [row["k_loops"] for row in history] == [2, 2, 2, 4, 4, 4, 8, 8, 8]

    for row in history:
        assert set(row.keys()) >= {"step", "k_loops", "total_loss", "l_kl", "l_ilsd", "l_egm"}

    assert history[-1]["total_loss"] < history[0]["total_loss"]
    assert history[-1]["l_kl"] < history[0]["l_kl"]
    assert history[-1]["l_ilsd"] < history[0]["l_ilsd"]


def test_zero_shot_structural_scaling_benchmark_deterministic():
    res1 = run_zero_shot_structural_scaling_benchmark(train_max_bytes=32, test_max_bytes=128)
    res2 = run_zero_shot_structural_scaling_benchmark(train_max_bytes=32, test_max_bytes=128)

    # Synthetic toy fixture: determinism and valid accuracy ranges, not a
    # model-superiority claim.
    assert res1["synthetic_fixture"] is True
    assert res1["claims_model_superiority"] is False
    assert res1["rel_egm_acc"] >= 0.99
    assert 0.0 <= res1["abs_baseline_acc"] <= 1.0
    assert res1["rel_egm_acc"] == res2["rel_egm_acc"]
    assert res1["abs_baseline_acc"] == res2["abs_baseline_acc"]


def test_bidirectional_repair_benchmark_deterministic():
    res1 = run_bidirectional_repair_benchmark(seq_len=40)
    res2 = run_bidirectional_repair_benchmark(seq_len=40)

    assert res1["synthetic_fixture"] is True
    assert res1["claims_model_superiority"] is False
    assert res1["egm_repair_acc"] >= 0.9
    assert 0.0 <= res1["causal_acc"] <= 1.0
    assert res1["egm_repair_acc"] == res2["egm_repair_acc"]
    assert res1["causal_acc"] == res2["causal_acc"]


def test_progressive_loop_distiller_trains_soma_lt2_egm_model():
    from mlx_recover.soma_spine_config import SomaLt2EgmModel

    mx.random.seed(5)
    model = SomaLt2EgmModel("soma-lt2-tiny")
    tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    teacher_logits = mx.random.normal((1, 6, 512)) * 0.1
    distiller = ProgressiveLoopDistiller(
        model=model,
        total_steps=2,
        peak_lr=1e-3,
        min_lr=1e-4,
        temperature=2.0,
        lambda_ilsd=0.1,
        lambda_egm=0.01,
        weight_decay=0.0,
        grad_clip_norm=1.0,
    )
    history = distiller.train([(tokens, teacher_logits)], num_steps=2)
    assert len(history) == 2
    assert [row["k_loops"] for row in history] == [2, 4]
    assert all(row["total_loss"] == row["total_loss"] for row in history)  # finite (not NaN)
    assert all(float("-inf") < row["total_loss"] < float("inf") for row in history)

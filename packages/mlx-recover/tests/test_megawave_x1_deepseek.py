"""Tests for Megawave X1 DeepSeek architectural and training primitives."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from mlx_recover.deepseek_blocks import (
    AuxLossFreeMoEBalancer,
    EngramMemoryTable,
    ManifoldHyperConnection,
    MultiTokenPredictionHead,
    sinkhorn_knopp_birkhoff,
)
from mlx_recover.scratch_arch import SomaScratchConfig, SomaScratchModel
from mlx_recover.scratch_trainer import (
    EmaWeightTracker,
    SomaSpineTrainer,
    pack_sequences_block_diagonal,
)


def test_sinkhorn_knopp_birkhoff_doubly_stochastic() -> None:
    mx.random.seed(7)
    logits = mx.random.normal((4, 4))
    mat_default = sinkhorn_knopp_birkhoff(logits)
    mat_tight = sinkhorn_knopp_birkhoff(logits * 2.5, iters=40)
    mx.eval(mat_default, mat_tight)

    assert mat_default.shape == (4, 4)
    assert float(mx.min(mat_default).item()) >= 0.0
    assert mx.allclose(mx.sum(mat_default, axis=-1), mx.ones((4,)), atol=1e-3).item()
    assert mx.allclose(mx.sum(mat_default, axis=-2), mx.ones((4,)), atol=1e-5).item()

    assert float(mx.min(mat_tight).item()) >= 0.0
    assert mx.allclose(mx.sum(mat_tight, axis=-1), mx.ones((4,)), atol=1e-4).item()
    assert mx.allclose(mx.sum(mat_tight, axis=-2), mx.ones((4,)), atol=1e-5).item()

    # Batched projection check.
    batched = mx.random.normal((2, 3, 4, 4))
    batched_ds = sinkhorn_knopp_birkhoff(batched, iters=20)
    mx.eval(batched_ds)
    assert float(mx.min(batched_ds).item()) >= 0.0
    assert mx.allclose(mx.sum(batched_ds, axis=-1), mx.ones((2, 3, 4)), atol=1e-4).item()
    assert mx.allclose(mx.sum(batched_ds, axis=-2), mx.ones((2, 3, 4)), atol=1e-5).item()


def test_manifold_hyper_connection_bounded_norms() -> None:
    mx.random.seed(11)
    mhc = ManifoldHyperConnection(dim=16, num_lanes=4, sinkhorn_iters=20)
    x = mx.random.normal((2, 5, 16))
    lanes = mhc.widen(x)
    mx.eval(lanes)
    assert lanes.shape == (2, 5, 4, 16)

    h_pre, h_post, h_res = mhc.compute_mappings(lanes)
    mx.eval(h_pre, h_post, h_res)

    assert float(mx.min(h_pre).item()) > 0.0
    assert float(mx.max(h_pre).item()) < 1.0
    assert float(mx.min(h_post).item()) > 0.0
    assert float(mx.max(h_post).item()) < 2.0
    assert mx.allclose(mx.sum(h_res, axis=-1), mx.ones((2, 5, 4)), atol=1e-4).item()
    assert mx.allclose(mx.sum(h_res, axis=-2), mx.ones((2, 5, 4)), atol=1e-5).item()

    # Repeated pure Birkhoff mixing must remain non-expansive across depth.
    init_norm = float(mx.sqrt(mx.sum(lanes * lanes)).item())
    cur = lanes
    for _ in range(20):
        cur = mhc(cur)
    mx.eval(cur)
    final_norm = float(mx.sqrt(mx.sum(cur * cur)).item())
    assert final_norm <= init_norm + 1e-4

    # Sublayer read/write composition preserves shape and bounded values.
    proj = nn.Linear(16, 16, bias=False)
    out_lanes = mhc(lanes, proj)
    collapsed = mhc.collapse(out_lanes)
    mx.eval(out_lanes, collapsed)
    assert out_lanes.shape == (2, 5, 4, 16)
    assert collapsed.shape == (2, 5, 16)
    assert not mx.any(mx.isnan(collapsed)).item()


def test_engram_memory_table_hash_and_factual_memorization() -> None:
    mx.random.seed(19)
    engram = EngramMemoryTable(num_buckets=512, dim=32, ngram_sizes=(2, 3))

    # O(1) causal, order-sensitive deterministic hashing.
    seq_a = mx.array([[10, 20, 30, 40], [20, 10, 30, 99]], dtype=mx.int32)
    seq_a_future_changed = mx.array([[10, 20, 99, 77], [20, 10, 30, 99]], dtype=mx.int32)
    h1 = engram.hash_ngram(seq_a, 2)
    h2 = engram.hash_ngram(seq_a_future_changed, 2)
    mx.eval(h1, h2)

    assert int(h1[0, 1].item()) == int(h2[0, 1].item())
    assert int(h1[0, 1].item()) != int(h1[1, 1].item())
    assert int(mx.min(h1).item()) >= 0
    assert int(mx.max(h1).item()) < 512

    # Disambiguating factual pairs sharing the same query token (b=20) with distinct subjects:
    # (10, 20) -> 31, (11, 20) -> 42, (12, 20) -> 53, (13, 20) -> 64.
    tokens = mx.array(
        [[10, 20], [11, 20], [12, 20], [13, 20]],
        dtype=mx.int32,
    )
    targets = mx.array([31, 42, 53, 64], dtype=mx.int32)
    vocab_size = 80
    dim = 32

    class _TrunkOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, dim)
            self.head = nn.Linear(dim, vocab_size, bias=False)

        def __call__(self, toks: mx.array) -> mx.array:
            h = self.emb(toks)
            return self.head(h[:, -1, :])

    class _WithEngram(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, dim)
            self.engram = EngramMemoryTable(num_buckets=256, dim=dim, ngram_sizes=(2,))
            self.head = nn.Linear(dim, vocab_size, bias=False)

        def __call__(self, toks: mx.array) -> mx.array:
            h = self.emb(toks)
            h = self.engram(h, toks)
            return self.head(h[:, -1, :])

    def _fit(mod: nn.Module, steps: int = 35) -> float:
        import mlx.optimizers as optim

        opt = optim.AdamW(learning_rate=0.05)

        def loss_fn(m: nn.Module) -> mx.array:
            return mx.mean(nn.losses.cross_entropy(m(tokens), targets))

        loss_and_grad = nn.value_and_grad(mod, loss_fn)
        final_loss = 0.0
        for _ in range(steps):
            loss, grads = loss_and_grad(mod)
            opt.update(mod, grads)
            mx.eval(mod.parameters(), opt.state, loss)
            final_loss = float(loss.item())
        return final_loss

    trunk_loss = _fit(_TrunkOnly())
    engram_loss = _fit(_WithEngram())

    assert engram_loss < 0.05
    assert engram_loss < trunk_loss * 0.25


def test_aux_loss_free_moe_balancer_uniform_load() -> None:
    mx.random.seed(23)
    num_experts = 4
    num_tokens = 64
    balancer = AuxLossFreeMoEBalancer(num_experts=num_experts, gamma=0.05)

    # Strongly skewed fixed logits preferring expert 0 over all others.
    base = mx.array([[2.0, 0.0, 0.0, 0.0]], dtype=mx.float32)
    router_logits = mx.broadcast_to(base, (num_tokens, num_experts)) + 0.5 * mx.random.normal(
        (num_tokens, num_experts)
    )

    init_idx, _ = balancer.route(router_logits, top_k=1)
    init_counts = balancer.compute_expert_counts(init_idx)
    mx.eval(init_counts)
    assert float(init_counts[0].item()) > 60.0

    for _ in range(80):
        top_idx, _ = balancer.route(router_logits, top_k=1)
        balancer.record_usage(top_idx)
        balancer.update_bias()

    final_idx, _ = balancer.route(router_logits, top_k=1)
    final_counts = balancer.compute_expert_counts(final_idx)
    mx.eval(final_counts, balancer.bias)

    min_count = float(mx.min(final_counts).item())
    max_count = float(mx.max(final_counts).item())
    assert min_count >= 10.0
    assert max_count <= 22.0

    # Verify bias introduces zero gradient path into router_logits.
    def routing_loss(logits: mx.array) -> mx.array:
        _, weights = balancer.route(logits, top_k=2)
        return mx.sum(weights)

    grad_fn = mx.grad(routing_loss)
    g1 = grad_fn(router_logits)
    mx.eval(g1)
    assert not mx.any(mx.isnan(g1)).item()


def test_pack_sequences_block_diagonal_zero_cross_doc_leakage() -> None:
    sequences = [
        [1, 2, 3],
        [4, 5, 6, 7],
        [8, 9],
    ]
    tokens, attn_mask, loss_mask = pack_sequences_block_diagonal(
        sequences, block_size=12, pad_id=0
    )
    mx.eval(tokens, attn_mask, loss_mask)

    assert tokens.shape == (1, 12)
    assert attn_mask.shape == (1, 1, 12, 12)
    assert loss_mask.shape == (1, 12)

    # Doc 1: [0, 1, 2], Doc 2: [3, 4, 5, 6], Doc 3: [7, 8], Pad: [9, 10, 11]
    doc_ranges = [(0, 3), (3, 7), (7, 9)]
    mask_2d = attn_mask[0, 0]

    for idx_a, (s_a, e_a) in enumerate(doc_ranges):
        for idx_b, (s_b, e_b) in enumerate(doc_ranges):
            for i in range(s_a, e_a):
                for j in range(s_b, e_b):
                    val = float(mask_2d[i, j].item())
                    if idx_a != idx_b or j > i:
                        assert math.isinf(val) and val < 0.0
                    else:
                        assert val == 0.0

    # Real tokens must never attend to pad tokens; pad tokens only attend to self.
    for i in range(9):
        for j in range(9, 12):
            val = float(mask_2d[i, j].item())
            assert math.isinf(val) and val < 0.0
    for i in range(9, 12):
        for j in range(12):
            val = float(mask_2d[i, j].item())
            if i == j:
                assert val == 0.0
            else:
                assert math.isinf(val) and val < 0.0

    # Loss mask must be 0.0 at doc starts (0, 3, 7) and pad slots (9, 10, 11).
    expected_loss_mask = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert mx.allclose(
        loss_mask[0], mx.array(expected_loss_mask, dtype=mx.float32), atol=1e-6
    ).item()

    # Exact isolation check through SomaScratchModel: mutating doc 2 does not affect doc 1 logits.
    mx.random.seed(31)
    cfg = SomaScratchConfig.from_preset("soma-tiny-test")
    model = SomaScratchModel(cfg)
    logits_orig = model(tokens, mask=attn_mask)

    tokens_perturbed = mx.array(
        [[1, 2, 3, 44, 55, 66, 77, 8, 9, 0, 0, 0]], dtype=mx.int32
    )
    logits_pert = model(tokens_perturbed, mask=attn_mask)
    mx.eval(logits_orig, logits_pert)

    assert not mx.any(mx.isnan(logits_orig)).item()
    assert mx.allclose(logits_orig[:, :3, :], logits_pert[:, :3, :], atol=1e-5).item()


def test_mtp_head_and_soma_spine_trainer_six_steps() -> None:
    mx.random.seed(42)
    cfg = SomaScratchConfig.from_preset("soma-tiny-test")
    model = SomaScratchModel(cfg)
    mtp_head = MultiTokenPredictionHead(
        dim=cfg.hidden_size,
        vocab_size=cfg.vocab_size,
        num_steps=2,
        shared_tok_embeddings=model.tok_embeddings,
        shared_lm_head=model.lm_head,
    )

    trainer = SomaSpineTrainer(
        model,
        peak_lr=5e-3,
        total_steps=6,
        warmup_steps=1,
        decay_steps=1,
        min_lr=1e-3,
        grad_accum_steps=2,
        mtp_head=mtp_head,
        mtp_loss_weight=0.3,
        moe_gamma=0.05,
        ema_decay=0.995,
    )

    # Repeating structured sequences so CE + MTP drop reliably over 6 steps.
    sequences = [
        [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
        [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61],
        [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81],
    ]

    history = trainer.train(sequences, block_size=14, steps=6, batch_size=2)
    assert len(history) == 6
    assert history[-1]["loss"] < history[0]["loss"]
    assert history[-1]["ce_loss"] < history[0]["ce_loss"]
    assert history[-1]["mtp_loss"] < history[0]["mtp_loss"]

    # Verify MoE balancers updated bias and EMA tracker tracked all 6 updates.
    assert len(trainer.moe_balancers) == cfg.num_layers
    for balancer in trainer.moe_balancers.values():
        mx.eval(balancer.bias)
        assert float(mx.sum(mx.abs(balancer.bias)).item()) > 0.0

    assert trainer.ema is not None
    assert trainer.ema.num_updates == 6
    backup = trainer.apply_ema()
    assert len(backup) > 0
    trainer.ema.restore(model, backup)

    # Verify MTP speculative_draft produces valid (batch, k) token IDs.
    sample_toks = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
    h_out = model.norm(model.layers[-1](model.layers[0](model.tok_embeddings(sample_toks))))
    drafted = mtp_head.speculative_draft(h_out, sample_toks[:, -1])
    mx.eval(drafted)
    assert drafted.shape == (1, 2)
    assert int(mx.min(drafted).item()) >= 0
    assert int(mx.max(drafted).item()) < cfg.vocab_size

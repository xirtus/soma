# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for CISPO + Dynamic Frontier Sampling + LoRA+/DoRA in MLX."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from soma.trainers.mlx_cispo import (
    CispoTrainer,
    DoraLinear,
    LoraPlusLinear,
    cispo_policy_loss,
    filter_frontier_groups,
)


def test_filter_frontier_groups_drops_zero_variance_and_normalizes() -> None:
    groups = [
        {"prompt_id": "all_pass", "rewards": [1.0, 1.0, 1.0, 1.0]},
        {"prompt_id": "all_fail", "rewards": [0.0, 0.0, 0.0, 0.0]},
        {"prompt_id": "frontier", "rewards": [0.0, 1.0, 0.0, 1.0]},
    ]
    kept = filter_frontier_groups(groups)
    assert len(kept) == 1
    assert kept[0]["prompt_id"] == "frontier"

    adv = np.asarray(kept[0]["advantages"], dtype=np.float64)
    assert np.allclose(np.mean(adv), 0.0, atol=1e-6)
    assert np.allclose(np.std(adv), 1.0, atol=1e-4)
    assert adv[1] > 0.0 and adv[3] > 0.0
    assert adv[0] < 0.0 and adv[2] < 0.0


def test_filter_frontier_groups_length_penalty_discourages_verbosity() -> None:
    groups = [
        {
            "prompt_id": "verbose_hack",
            "rewards": [1.0, 1.0, 0.0, 0.0],
            "lengths": [16, 128, 16, 16],
        }
    ]
    kept = filter_frontier_groups(groups, length_penalty=0.25, target_length=32.0)
    assert len(kept) == 1
    adv = kept[0]["advantages"]
    # Concise passing rollout (len=16) must outrank verbose passing rollout (len=128).
    assert adv[0] > adv[1]


def test_cispo_policy_loss_preserves_nonzero_gradients_outside_clip_bounds() -> None:
    # Element 0: rho = exp(2.0) ~= 7.39 > 1 + eps_high (1.2)
    # Element 1: rho = exp(-3.0) ~= 0.05 < 1 - eps_low (0.8)
    logp_old = mx.array([-2.0, -2.0], dtype=mx.float32)
    logp_new = mx.array([0.0, -5.0], dtype=mx.float32)
    advantages = mx.array([1.0, -1.0], dtype=mx.float32)

    grad_fn = mx.grad(
        lambda lp: cispo_policy_loss(
            lp,
            logp_old,
            advantages,
            eps_low=0.2,
            eps_high=0.2,
            kl_beta=0.0,
        )
    )
    grads = grad_fn(logp_new)
    mx.eval(grads)
    grad_np = np.asarray(grads)

    # Unlike PPO/GRPO clipping (which zeros gradients outside bounds), CISPO keeps them non-zero.
    assert np.all(np.abs(grad_np) > 0.1)
    assert np.allclose(grad_np[0], -1.2 * 0.5, atol=1e-5)
    assert np.allclose(grad_np[1], 0.8 * 0.5, atol=1e-5)


def test_lora_plus_16x_asymmetric_step_and_dora_unit_column_decomposition() -> None:
    mx.random.seed(42)
    lora = LoraPlusLinear(in_features=8, out_features=6, rank=4, alpha=8.0, lr_ratio=16.0, base_lr=1e-3)
    w0_before = np.asarray(lora.weight).copy()
    a_before = np.asarray(lora.lora_a).copy()
    b_before = np.asarray(lora.lora_b).copy()

    grad_a = mx.ones_like(lora.lora_a)
    grad_b = mx.ones_like(lora.lora_b)
    lora.apply_lora_plus_update(grad_a, grad_b, base_lr=1e-3)
    mx.eval(lora.parameters())

    delta_a = np.abs(np.asarray(lora.lora_a) - a_before)
    delta_b = np.abs(np.asarray(lora.lora_b) - b_before)
    assert np.allclose(delta_a, 1e-3, rtol=1e-5, atol=1e-7)
    assert np.allclose(delta_b, 16e-3, rtol=1e-5, atol=1e-7)
    assert np.allclose(delta_b.mean() / delta_a.mean(), 16.0, rtol=1e-5)
    assert np.allclose(np.asarray(lora.weight), w0_before)

    dora = DoraLinear(in_features=8, out_features=6, rank=4, alpha=8.0)
    # Perturb adapters away from zero so directional update is non-trivial.
    dora.lora_a = mx.random.normal(dora.lora_a.shape)
    dora.lora_b = mx.random.normal(dora.lora_b.shape) * 0.25
    mx.eval(dora.parameters())

    dir_w = np.asarray(dora.directional_weight())
    col_norms = np.linalg.norm(dir_w, axis=1)
    assert np.allclose(col_norms, 1.0, atol=1e-5)

    eff_w = np.asarray(dora.effective_weight())
    eff_norms = np.linalg.norm(eff_w, axis=1)
    assert np.allclose(eff_norms, np.abs(np.asarray(dora.m)), atol=1e-5)


def test_cispo_trainer_increases_high_reward_logprob_over_8_steps() -> None:
    for head_cls in (LoraPlusLinear, DoraLinear):
        mx.random.seed(7)
        in_dim, vocab_size = 6, 4
        policy_head = head_cls(in_features=in_dim, out_features=vocab_size, rank=2, alpha=4.0)
        trainer = CispoTrainer(
            policy_head=policy_head,
            lr=5e-2,
            eps_low=0.2,
            eps_high=0.2,
            kl_beta=0.01,
        )

        # Fixed prompt state: action 2 has reward 1.0, actions 0/1/3 have reward 0.0.
        prompt_feat = mx.array([[0.8, -0.4, 0.5, 0.2, -0.3, 0.6]], dtype=mx.float32)
        frontier_feats = mx.repeat(prompt_feat, repeats=4, axis=0)
        frontier_actions = mx.array([0, 2, 1, 3], dtype=mx.int32)
        frontier_rewards = [0.0, 1.0, 0.0, 0.0]

        def high_reward_logp() -> float:
            lp = nn.log_softmax(policy_head(prompt_feat), axis=-1)
            mx.eval(lp)
            return float(lp[0, 2].item())

        initial_logp = high_reward_logp()
        prev_logp = initial_logp
        last_metrics: dict[str, float] = {}

        for _ in range(8):
            logits_old = policy_head(frontier_feats)
            lp_all_old = nn.log_softmax(logits_old, axis=-1)
            lp_old = mx.stop_gradient(
                mx.take_along_axis(lp_all_old, frontier_actions[..., None], axis=-1).squeeze(-1)
            )
            mx.eval(lp_old)

            batch = [
                # Zero-variance groups that Dynamic Frontier Sampling must drop.
                {
                    "features": frontier_feats,
                    "actions": frontier_actions,
                    "rewards": [1.0, 1.0, 1.0, 1.0],
                    "logp_old": lp_old,
                },
                {
                    "features": frontier_feats,
                    "actions": frontier_actions,
                    "rewards": [0.0, 0.0, 0.0, 0.0],
                    "logp_old": lp_old,
                },
                # Mixed frontier group (25% pass rate -> within 20%-80% frontier).
                {
                    "features": frontier_feats,
                    "actions": frontier_actions,
                    "rewards": frontier_rewards,
                    "logp_old": lp_old,
                },
            ]

            last_metrics = trainer.step(batch)
            cur_logp = high_reward_logp()
            assert cur_logp > prev_logp
            prev_logp = cur_logp

        assert np.isclose(last_metrics["frontier_kept_ratio"], 1.0 / 3.0, atol=1e-6)
        assert last_metrics["step"] == 8.0
        assert prev_logp > initial_logp

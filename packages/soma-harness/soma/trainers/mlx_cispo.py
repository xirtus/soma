# SPDX-License-Identifier: GPL-3.0-or-later
"""CISPO + Dynamic Frontier Sampling + LoRA+/DoRA trainers for Tier 2B Liquid Skill Organs.

Pure MLX (`mlx.core`, `mlx.nn`) + NumPy implementation of:
  - Dynamic Frontier Sampler (`filter_frontier_groups`): drops zero-variance rollout
    groups (all-pass / all-fail) and computes length-normalized group advantages with an
    optional length penalty to keep RL compute focused on the 20%–80% learning frontier.
  - CISPO Objective (`cispo_policy_loss`): Clipped Importance Sampling Policy Optimization,
    which clips the detached importance weight while preserving smooth, non-zero token
    gradients across every token.
  - LoRA+ & DoRA Linear Adapters (`LoraPlusLinear`, `DoraLinear`): asymmetric learning-rate
    low-rank adaptation and weight-decomposed directional/magnitude adaptation.
  - `CispoTrainer`: runs bounded MLX policy-head updates over frontier-filtered rollout groups.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map


def filter_frontier_groups(
    groups: Sequence[Mapping[str, Any] | Sequence[float] | np.ndarray],
    min_std: float = 1e-4,
    eps: float = 1e-6,
    length_penalty: float = 0.0,
    target_length: float | None = None,
) -> list[dict[str, Any]]:
    """Drop zero-variance rollout groups and compute normalized group advantages.

    Groups whose verifier rewards have standard deviation below ``min_std`` (such as
    all-pass or all-fail groups) carry no relative signal and are filtered out. Retained
    groups receive standardized advantages ``(r_eff - mean) / (std + eps)``, optionally
    adjusted by ``length_penalty`` when rollout ``lengths`` are supplied.
    """
    kept: list[dict[str, Any]] = []
    for idx, group in enumerate(groups):
        if isinstance(group, Mapping):
            entry = dict(group)
            rewards = np.asarray(entry["rewards"], dtype=np.float64)
        else:
            rewards = np.asarray(group, dtype=np.float64)
            entry = {"rewards": rewards.tolist()}

        if rewards.size < 2:
            continue

        raw_std = float(np.std(rewards))
        if raw_std < min_std:
            continue

        eff_rewards = rewards.copy()
        if length_penalty > 0.0 and entry.get("lengths") is not None:
            lengths = np.asarray(entry["lengths"], dtype=np.float64)
            if lengths.shape == rewards.shape:
                if target_length is not None and target_length > 0.0:
                    excess = np.maximum(0.0, (lengths - float(target_length)) / float(target_length))
                else:
                    max_len = max(float(np.max(lengths)), 1.0)
                    excess = lengths / max_len
                eff_rewards = eff_rewards - float(length_penalty) * excess

        mean_r = float(np.mean(eff_rewards))
        std_r = float(np.std(eff_rewards))
        if std_r < min_std:
            continue

        adv = (eff_rewards - mean_r) / (std_r + float(eps))
        entry["advantages"] = adv.astype(np.float32)
        entry.setdefault("group_index", idx)
        entry["reward_mean"] = float(np.mean(rewards))
        entry["reward_std"] = raw_std
        kept.append(entry)

    return kept


def cispo_policy_loss(
    logp_new: mx.array,
    logp_old: mx.array,
    advantages: mx.array,
    mask: mx.array | None = None,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_beta: float = 0.01,
    logp_ref: mx.array | None = None,
    return_metrics: bool = False,
) -> mx.array | tuple[mx.array, dict[str, mx.array]]:
    """Compute the Clipped Importance Sampling Policy Optimization (CISPO) loss.

    Computes ``rho = exp(logp_new - logp_old)`` and clips the *detached* importance weight
    ``w = stop_gradient(clip(rho, 1 - eps_low, 1 + eps_high))``, minimizing
    ``-mean(w * advantage * logp_new) + kl_beta * kl_approx``. Because ``w`` is detached and
    multiplies ``logp_new`` directly, gradients remain non-zero even when ``rho`` falls
    outside the clip bounds.
    """
    logp_new_f = logp_new.astype(mx.float32)
    logp_old_sg = mx.stop_gradient(logp_old.astype(mx.float32))

    adv = advantages.astype(mx.float32)
    if adv.ndim >= 1 and adv.ndim < logp_new_f.ndim and adv.shape[0] == logp_new_f.shape[0]:
        while adv.ndim < logp_new_f.ndim:
            adv = adv[..., None]
    adv_sg = mx.stop_gradient(adv)

    # Bounded exponent prevents float32 overflow before clipping the detached weight.
    log_ratio = mx.clip(logp_new_f - logp_old_sg, -30.0, 30.0)
    rho = mx.exp(log_ratio)
    w = mx.stop_gradient(mx.clip(rho, 1.0 - float(eps_low), 1.0 + float(eps_high)))

    pg_loss = -w * adv_sg * logp_new_f

    ref_src = logp_old if logp_ref is None else logp_ref
    ref_lp = mx.stop_gradient(ref_src.astype(mx.float32))
    delta_ref = mx.clip(ref_lp - logp_new_f, -30.0, 30.0)
    kl_approx = mx.exp(delta_ref) - delta_ref - 1.0

    total_loss = pg_loss + float(kl_beta) * kl_approx if kl_beta != 0.0 else pg_loss

    if mask is not None:
        mask_f = mask.astype(mx.float32)
        denom = mx.maximum(mx.sum(mask_f), 1.0)
        loss = mx.sum(total_loss * mask_f) / denom
        mean_w = mx.sum(w * mask_f) / denom
        mean_kl = mx.sum(kl_approx * mask_f) / denom
    else:
        loss = mx.mean(total_loss)
        mean_w = mx.mean(w)
        mean_kl = mx.mean(kl_approx)

    if return_metrics:
        return loss, {
            "mean_clipped_weight": mean_w,
            "kl_div": mean_kl,
        }
    return loss


class LoraPlusLinear(nn.Module):
    """Linear layer with LoRA+ asymmetric learning rates across ``(A, B)`` adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        lr_ratio: float = 16.0,
        base_lr: float = 1e-4,
        bias: bool = False,
        weight: mx.array | None = None,
        bias_array: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(self.rank, 1)
        self.lr_ratio = float(lr_ratio)
        self.lr_a = float(base_lr)
        self.lr_b = float(self.lr_ratio * self.lr_a)

        if weight is not None:
            self.weight = weight.astype(mx.float32)
        else:
            bound = 1.0 / math.sqrt(max(self.in_features, 1))
            self.weight = mx.random.uniform(
                low=-bound,
                high=bound,
                shape=(self.out_features, self.in_features),
            )

        if bias:
            self.bias = (
                bias_array.astype(mx.float32)
                if bias_array is not None
                else mx.zeros((self.out_features,), dtype=mx.float32)
            )
        else:
            self.bias = None

        a_std = 1.0 / math.sqrt(max(self.in_features, 1))
        self.lora_a = mx.random.normal((self.rank, self.in_features)) * a_std
        self.lora_b = mx.zeros((self.out_features, self.rank), dtype=mx.float32)

        freeze_keys = ["weight", "bias"] if self.bias is not None else ["weight"]
        self.freeze(keys=freeze_keys, recurse=False)

    @property
    def A(self) -> mx.array:
        return self.lora_a

    @property
    def B(self) -> mx.array:
        return self.lora_b

    def effective_weight(self) -> mx.array:
        """Return fused weight ``W_0 + scale * (B @ A)``."""
        return self.weight + self.scale * (self.lora_b @ self.lora_a)

    def __call__(self, x: mx.array) -> mx.array:
        out = x @ self.weight.T + self.scale * ((x @ self.lora_a.T) @ self.lora_b.T)
        if self.bias is not None:
            out = out + self.bias
        return out

    def apply_lora_plus_update(
        self,
        grad_a: mx.array,
        grad_b: mx.array,
        base_lr: float | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply asymmetric gradient step ``lr_a`` on ``A`` and ``lr_ratio * lr_a`` on ``B``."""
        lr_a = self.lr_a if base_lr is None else float(base_lr)
        lr_b = self.lr_ratio * lr_a
        self.lr_a = lr_a
        self.lr_b = lr_b
        self.lora_a = self.lora_a - lr_a * grad_a
        self.lora_b = self.lora_b - lr_b * grad_b
        return self.lora_a, self.lora_b


class DoraLinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA) linear layer.

    Decomposes effective weights into learned output-channel magnitudes ``m`` and a
    unit-norm directional matrix: ``W_eff = m * (W_0 + scale * B @ A) / ||W_0 + scale * B @ A||_col``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        bias: bool = False,
        eps: float = 1e-8,
        stop_gradient_norm: bool = True,
        weight: mx.array | None = None,
        bias_array: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(self.rank, 1)
        self.eps = float(eps)
        self.stop_gradient_norm = bool(stop_gradient_norm)

        if weight is not None:
            self.weight = weight.astype(mx.float32)
        else:
            bound = 1.0 / math.sqrt(max(self.in_features, 1))
            self.weight = mx.random.uniform(
                low=-bound,
                high=bound,
                shape=(self.out_features, self.in_features),
            )

        if bias:
            self.bias = (
                bias_array.astype(mx.float32)
                if bias_array is not None
                else mx.zeros((self.out_features,), dtype=mx.float32)
            )
        else:
            self.bias = None

        a_std = 1.0 / math.sqrt(max(self.in_features, 1))
        self.lora_a = mx.random.normal((self.rank, self.in_features)) * a_std
        self.lora_b = mx.zeros((self.out_features, self.rank), dtype=mx.float32)
        self.m = mx.maximum(mx.linalg.norm(self.weight.astype(mx.float32), axis=1), self.eps)

        freeze_keys = ["weight", "bias"] if self.bias is not None else ["weight"]
        self.freeze(keys=freeze_keys, recurse=False)

    @property
    def A(self) -> mx.array:
        return self.lora_a

    @property
    def B(self) -> mx.array:
        return self.lora_b

    def directional_weight(self) -> mx.array:
        """Return unit-column directional weight ``(W_0 + scale * B @ A) / ||...||_col``."""
        adapted = self.weight + self.scale * (self.lora_b @ self.lora_a)
        col_norms = mx.maximum(mx.linalg.norm(adapted, axis=1, keepdims=True), self.eps)
        if self.stop_gradient_norm:
            col_norms = mx.stop_gradient(col_norms)
        return adapted / col_norms

    def effective_weight(self) -> mx.array:
        """Return magnitude-scaled effective weight matrix ``m * directional_weight()``."""
        return self.m[:, None] * self.directional_weight()

    def __call__(self, x: mx.array) -> mx.array:
        w_eff = self.effective_weight()
        out = x @ w_eff.T
        if self.bias is not None:
            out = out + self.bias
        return out


def _clip_grad_tree(grads: dict[str, Any], max_norm: float | None) -> dict[str, Any]:
    if max_norm is None or max_norm <= 0.0:
        return grads
    leaves = [v for _, v in tree_flatten(grads) if isinstance(v, mx.array)]
    if not leaves:
        return grads
    sq_sum = sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves)
    global_norm = mx.sqrt(sq_sum)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), float(max_norm) / (global_norm + 1e-8))
    return tree_map(lambda g: g * scale if isinstance(g, mx.array) else g, grads)


def _apply_module_updates(module: nn.Module, grads: dict[str, Any], lr: float) -> None:
    if isinstance(module, LoraPlusLinear):
        if "lora_a" in grads and "lora_b" in grads:
            module.apply_lora_plus_update(grads["lora_a"], grads["lora_b"], base_lr=lr)
        return

    for key, g_val in grads.items():
        if isinstance(g_val, dict):
            child = getattr(module, key, None)
            if isinstance(child, nn.Module):
                _apply_module_updates(child, g_val, lr)
        elif isinstance(g_val, list):
            child_list = getattr(module, key, None)
            if isinstance(child_list, list):
                for item, item_grad in zip(child_list, g_val):
                    if isinstance(item, nn.Module) and isinstance(item_grad, dict):
                        _apply_module_updates(item, item_grad, lr)
        elif isinstance(g_val, mx.array):
            param = getattr(module, key, None)
            if isinstance(param, mx.array):
                setattr(module, key, param - float(lr) * g_val)


class CispoTrainer:
    """Single-step CISPO trainer over dynamic-frontier rollout batches."""

    def __init__(
        self,
        policy_head: nn.Module,
        lr: float = 1e-3,
        eps_low: float = 0.2,
        eps_high: float = 0.2,
        kl_beta: float = 0.01,
        min_std: float = 1e-4,
        adv_eps: float = 1e-6,
        length_penalty: float = 0.0,
        target_length: float | None = None,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        self.policy_head = policy_head
        self.lr = float(lr)
        self.eps_low = float(eps_low)
        self.eps_high = float(eps_high)
        self.kl_beta = float(kl_beta)
        self.min_std = float(min_std)
        self.adv_eps = float(adv_eps)
        self.length_penalty = float(length_penalty)
        self.target_length = target_length
        self.max_grad_norm = max_grad_norm
        self.step_count = 0

    def _collate_frontier_batch(
        self,
        kept_groups: Sequence[Mapping[str, Any]],
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array | None, mx.array | None]:
        feat_list: list[mx.array] = []
        act_list: list[mx.array] = []
        adv_list: list[mx.array] = []
        logp_old_list: list[mx.array] = []
        mask_list: list[mx.array] = []
        ref_list: list[mx.array] = []
        has_mask = any(g.get("mask") is not None for g in kept_groups)
        has_ref = all(g.get("logp_ref") is not None for g in kept_groups)

        for g in kept_groups:
            feat_raw = g.get("features") if g.get("features") is not None else g.get("hidden_states")
            if feat_raw is None:
                raise ValueError("Each group must provide 'features' or 'hidden_states'.")
            act_raw = g.get("actions") if g.get("actions") is not None else g.get("token_ids")
            if act_raw is None:
                raise ValueError("Each group must provide 'actions' or 'token_ids'.")

            feat = mx.array(feat_raw, dtype=mx.float32)
            act = mx.array(act_raw, dtype=mx.int32)
            adv = mx.array(g["advantages"], dtype=mx.float32)

            if g.get("logp_old") is not None:
                lp_old = mx.array(g["logp_old"], dtype=mx.float32)
            else:
                logits = self.policy_head(feat)
                lp_all = nn.log_softmax(logits, axis=-1)
                lp_old = mx.stop_gradient(
                    mx.take_along_axis(lp_all, act[..., None], axis=-1).squeeze(-1)
                )

            feat_list.append(feat)
            act_list.append(act)
            adv_list.append(adv)
            logp_old_list.append(lp_old)

            if has_mask:
                m_raw = g.get("mask")
                mask_list.append(
                    mx.array(m_raw, dtype=mx.float32)
                    if m_raw is not None
                    else mx.ones(act.shape, dtype=mx.float32)
                )
            if has_ref:
                ref_list.append(mx.array(g["logp_ref"], dtype=mx.float32))

        features = mx.concatenate(feat_list, axis=0)
        actions = mx.concatenate(act_list, axis=0)
        advantages = mx.concatenate(adv_list, axis=0)
        logp_old = mx.concatenate(logp_old_list, axis=0)
        mask = mx.concatenate(mask_list, axis=0) if has_mask else None
        logp_ref = mx.concatenate(ref_list, axis=0) if has_ref else None
        return features, actions, advantages, logp_old, mask, logp_ref

    def step(self, groups: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Run one bounded CISPO update over frontier-filtered rollout groups."""
        kept = filter_frontier_groups(
            groups,
            min_std=self.min_std,
            eps=self.adv_eps,
            length_penalty=self.length_penalty,
            target_length=self.target_length,
        )
        groups_total = len(groups)
        groups_kept = len(kept)
        frontier_kept_ratio = float(groups_kept / groups_total) if groups_total > 0 else 0.0

        if groups_kept == 0:
            return {
                "frontier_kept_ratio": frontier_kept_ratio,
                "cispo_loss": 0.0,
                "mean_clipped_weight": 0.0,
                "kl_div": 0.0,
                "groups_total": float(groups_total),
                "groups_kept": 0.0,
                "step": float(self.step_count),
            }

        features, actions, advantages, logp_old, mask, logp_ref = self._collate_frontier_batch(kept)

        def loss_fn(model: nn.Module) -> tuple[mx.array, dict[str, mx.array]]:
            logits = model(features)
            log_probs = nn.log_softmax(logits, axis=-1)
            logp_new = mx.take_along_axis(log_probs, actions[..., None], axis=-1).squeeze(-1)
            return cispo_policy_loss(
                logp_new=logp_new,
                logp_old=logp_old,
                advantages=advantages,
                mask=mask,
                eps_low=self.eps_low,
                eps_high=self.eps_high,
                kl_beta=self.kl_beta,
                logp_ref=logp_ref,
                return_metrics=True,
            )

        (loss, metrics), grads = nn.value_and_grad(self.policy_head, loss_fn)(self.policy_head)
        grads = _clip_grad_tree(grads, self.max_grad_norm)
        _apply_module_updates(self.policy_head, grads, self.lr)

        mx.eval(self.policy_head.parameters(), loss, metrics["mean_clipped_weight"], metrics["kl_div"])
        self.step_count += 1

        return {
            "frontier_kept_ratio": frontier_kept_ratio,
            "cispo_loss": float(loss.item()),
            "mean_clipped_weight": float(metrics["mean_clipped_weight"].item()),
            "kl_div": float(metrics["kl_div"].item()),
            "groups_total": float(groups_total),
            "groups_kept": float(groups_kept),
            "step": float(self.step_count),
        }


__all__ = [
    "CispoTrainer",
    "DoraLinear",
    "LoraPlusLinear",
    "cispo_policy_loss",
    "filter_frontier_groups",
]

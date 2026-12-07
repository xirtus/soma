# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-Step Action-Conditioned JEPA Rollout & Step-Level Process Reward.

Inspired by JEPA-Pro & ThinkJEPA (2026):
- Encodes state/context and goal into a continuous latent space ``R^d`` (``d=64``).
- Rolls out multi-step action sequences ``(a_1, ..., a_T)`` entirely in
  continuous latent space via a residual action-conditioned transition
  predictor ``step_predict(z_t, action_text) -> z_{t+1}`` with zero
  autoregressive text decoding.
- Scores each latent transition with a learned risk/regression ``cost_head``
  and dense step-level process reward:
  ``r_t = cos(z_{t+1}, z_goal) - cos(z_t, z_goal) - cost_weight * cost_t``.
- Trains on executed ``(context, action, next_state, cost, goal)`` transitions
  using ``mlx.nn.value_and_grad`` + ``mlx.optimizers.Adam`` with SIGReg
  (Sketched Isotropic Gaussian Regularization) anti-collapse loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Mapping, Sequence
import zlib

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_SIGREG_FREQS = (0.5, 1.0, 1.5, 2.0)


@dataclass(frozen=True)
class LatentStepResult:
    """Result of a single imagined latent transition step."""

    step_idx: int
    action: str
    step_reward: float
    step_cost: float
    goal_distance: float
    cumulative_utility: float


def _featurize_text(text: str, feat_dim: int) -> np.ndarray:
    """Fast deterministic signed-hash bag-of-tokens & subword featurizer."""
    vec = np.zeros(feat_dim, dtype=np.float32)
    if not text:
        return vec

    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        tokens = [text.lower()]

    # Whole tokens + underscore-split subtokens + bigrams
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.0))
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    features.append((f"s:{part}", 0.7))
    for a, b in zip(tokens, tokens[1:]):
        features.append((f"bg:{a}>{b}", 0.6))

    for feat, weight in features:
        h = zlib.crc32(feat.encode("utf-8"))
        idx = h % feat_dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _featurize_batch(texts: Sequence[str], feat_dim: int) -> mx.array:
    arr = np.stack([_featurize_text(t, feat_dim) for t in texts], axis=0)
    return mx.array(arr, dtype=mx.float32)


def _cosine_similarity(a: mx.array, b: mx.array, axis: int = -1) -> mx.array:
    num = mx.sum(a * b, axis=axis)
    denom = mx.sqrt(mx.sum(a * a, axis=axis) + 1e-8) * mx.sqrt(mx.sum(b * b, axis=axis) + 1e-8)
    return num / denom


def _sigreg_loss(z: mx.array, proj_matrix: mx.array, target_std: float = 1.0) -> mx.array:
    """Sketched Isotropic Gaussian Regularization (SIGReg) anti-collapse loss.

    Projects latent batch ``z`` of shape ``(B, D)`` onto unit-norm random
    directions ``proj_matrix`` of shape ``(D, K)`` and matches the empirical
    1D characteristic function & moments to ``N(0, target_std^2)`` via Epps-Pulley.
    """
    if int(z.shape[0]) < 2:
        return mx.array(0.0, dtype=mx.float32)

    p = (z @ proj_matrix) / float(target_std)  # (B, K)
    mean_pen = mx.mean(mx.mean(p, axis=0) ** 2)
    std_p = mx.sqrt(mx.var(p, axis=0) + 1e-4)
    var_pen = mx.mean((std_p - 1.0) ** 2)

    ep_loss = mx.array(0.0, dtype=mx.float32)
    for t in _SIGREG_FREQS:
        tp = t * p
        cos_mean = mx.mean(mx.cos(tp), axis=0)
        sin_mean = mx.mean(mx.sin(tp), axis=0)
        target_re = math.exp(-0.5 * t * t)
        ep_loss = ep_loss + mx.mean((cos_mean - target_re) ** 2 + sin_mean ** 2)

    return mean_pen + var_pen + ep_loss / float(len(_SIGREG_FREQS))


class JepaLatentPlanner(nn.Module):
    """Action-conditioned JEPA latent planner with dense step-level process reward.

    All planning rollouts operate purely in continuous latent space ``R^d``
    (default ``d=64``) without any autoregressive text generation.
    """

    def __init__(
        self,
        *,
        feat_dim: int = 128,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        cost_weight: float = 0.5,
        num_sketches: int = 32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if feat_dim < 8:
            raise ValueError(f"feat_dim must be >= 8, got {feat_dim}")
        if latent_dim < 4:
            raise ValueError(f"latent_dim must be >= 4, got {latent_dim}")
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim}")

        self.feat_dim = int(feat_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.cost_weight = float(cost_weight)
        self.num_sketches = int(num_sketches)
        self.seed = int(seed)

        mx.random.seed(self.seed)

        # State / goal encoder: R^feat_dim -> R^latent_dim
        self.state_fc1 = nn.Linear(self.feat_dim, self.hidden_dim)
        self.state_fc2 = nn.Linear(self.hidden_dim, self.latent_dim)
        self.state_norm = nn.LayerNorm(self.latent_dim, affine=False)

        # Action encoder: R^feat_dim -> R^latent_dim
        self.act_fc1 = nn.Linear(self.feat_dim, self.hidden_dim)
        self.act_fc2 = nn.Linear(self.hidden_dim, self.latent_dim)
        self.act_norm = nn.LayerNorm(self.latent_dim, affine=False)

        # Action-conditioned residual transition predictor: (z_t, z_act) -> delta_z
        self.pred_fc1 = nn.Linear(2 * self.latent_dim, self.hidden_dim)
        self.pred_fc2 = nn.Linear(self.hidden_dim, self.latent_dim)

        # Risk / regression cost head: (z_t, z_{t+1}, z_{t+1} - z_t) -> scalar cost >= 0
        self.cost_fc1 = nn.Linear(3 * self.latent_dim, self.hidden_dim // 2)
        self.cost_fc2 = nn.Linear(self.hidden_dim // 2, 1)

        mx.eval(self.parameters())

    def encode_state_tensor(self, x: mx.array) -> mx.array:
        """Encode pre-featurized state tensor(s) into ``R^d``."""
        return self.state_norm(self.state_fc2(nn.tanh(self.state_fc1(x))))

    def encode_action_tensor(self, x: mx.array) -> mx.array:
        """Encode pre-featurized action tensor(s) into ``R^d``."""
        return self.act_norm(self.act_fc2(nn.tanh(self.act_fc1(x))))

    def state_enc(self, context_text: str | mx.array) -> mx.array:
        """Encode state/context or goal text into latent vector ``z in R^d``."""
        if isinstance(context_text, mx.array):
            return self.encode_state_tensor(context_text)
        x = mx.array(_featurize_text(context_text, self.feat_dim), dtype=mx.float32)
        return self.encode_state_tensor(x)

    def action_enc(self, action_text: str | mx.array) -> mx.array:
        """Encode action text into latent vector ``z_act in R^d``."""
        if isinstance(action_text, mx.array):
            return self.encode_action_tensor(action_text)
        x = mx.array(_featurize_text(action_text, self.feat_dim), dtype=mx.float32)
        return self.encode_action_tensor(x)

    def step_predict_latent(self, z_t: mx.array, z_act: mx.array) -> mx.array:
        """Residual MLP transition in ``R^d`` given state and action latents."""
        joint = mx.concatenate([z_t, z_act], axis=-1)
        delta = self.pred_fc2(nn.tanh(self.pred_fc1(joint)))
        return self.state_norm(z_t + delta)

    def step_predict(self, z_t: mx.array, action_text: str | mx.array) -> mx.array:
        """Predict next latent state ``z_{t+1}`` from ``z_t`` and ``action_text``."""
        z_act = self.action_enc(action_text)
        return self.step_predict_latent(z_t, z_act)

    def cost_tensor(self, z_t: mx.array, z_next: mx.array) -> mx.array:
        """Differentiable non-negative risk/regression cost for ``(z_t, z_{t+1})``."""
        feat = mx.concatenate([z_t, z_next, z_next - z_t], axis=-1)
        raw = self.cost_fc2(nn.tanh(self.cost_fc1(feat)))
        return nn.softplus(mx.squeeze(raw, axis=-1))

    def cost_head(self, z_t: mx.array, z_next: mx.array) -> float | mx.array:
        """Compute risk/regression cost for ``(z_t, z_{t+1})``."""
        c = self.cost_tensor(z_t, z_next)
        if z_t.ndim == 1:
            mx.eval(c)
            return float(c.item())
        return c

    def rollout_plan(
        self,
        context: str,
        actions: Sequence[str],
        goal: str,
    ) -> dict[str, Any]:
        """Roll out ``(a_1, ..., a_T)`` in continuous latent space with zero decoding."""
        t0 = time.perf_counter()

        # Batch-featurize context, goal, and all actions in one MLX pass
        z_sg = self.encode_state_tensor(_featurize_batch([context, goal], self.feat_dim))
        z_t = z_sg[0]
        z_goal = z_sg[1]

        action_list = list(actions)
        if action_list:
            z_acts = self.encode_action_tensor(_featurize_batch(action_list, self.feat_dim))
        else:
            z_acts = mx.zeros((0, self.latent_dim), dtype=mx.float32)

        cos_prev = _cosine_similarity(z_t, z_goal, axis=-1)
        step_rewards_mx: list[mx.array] = []
        step_costs_mx: list[mx.array] = []
        goal_dists_mx: list[mx.array] = []

        for idx in range(len(action_list)):
            z_next = self.step_predict_latent(z_t, z_acts[idx])
            cost_t = self.cost_tensor(z_t, z_next)
            cos_next = _cosine_similarity(z_next, z_goal, axis=-1)
            reward_t = (cos_next - cos_prev) - self.cost_weight * cost_t
            dist_t = 1.0 - cos_next

            step_rewards_mx.append(reward_t)
            step_costs_mx.append(cost_t)
            goal_dists_mx.append(dist_t)

            z_t = z_next
            cos_prev = cos_next

        if action_list:
            rewards_arr = mx.stack(step_rewards_mx)
            costs_arr = mx.stack(step_costs_mx)
            dists_arr = mx.stack(goal_dists_mx)
            mx.eval(rewards_arr, costs_arr, dists_arr, cos_prev)
            rewards_np = np.asarray(rewards_arr, dtype=np.float64)
            costs_np = np.asarray(costs_arr, dtype=np.float64)
            dists_np = np.asarray(dists_arr, dtype=np.float64)
            final_sim = float(cos_prev.item())
        else:
            mx.eval(cos_prev)
            rewards_np = np.zeros(0, dtype=np.float64)
            costs_np = np.zeros(0, dtype=np.float64)
            dists_np = np.zeros(0, dtype=np.float64)
            final_sim = float(cos_prev.item())

        steps: list[LatentStepResult] = []
        cum_util = 0.0
        total_cost = 0.0
        for idx, act in enumerate(action_list):
            r_val = float(rewards_np[idx])
            c_val = float(costs_np[idx])
            d_val = float(dists_np[idx])
            cum_util += r_val
            total_cost += c_val
            steps.append(
                LatentStepResult(
                    step_idx=idx,
                    action=act,
                    step_reward=r_val,
                    step_cost=c_val,
                    goal_distance=d_val,
                    cumulative_utility=cum_util,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "steps": steps,
            "total_reward": cum_util,
            "total_cost": total_cost,
            "final_goal_similarity": final_sim,
            "elapsed_ms": elapsed_ms,
        }

    def select_best_plan(
        self,
        context: str,
        candidate_plans: Sequence[Sequence[str]],
        goal: str,
    ) -> dict[str, Any]:
        """Evaluate ``N`` candidate action plans in latent space and pick the best."""
        if not candidate_plans:
            raise ValueError("candidate_plans must be non-empty")

        t0 = time.perf_counter()
        evaluated: list[dict[str, Any]] = []
        best_idx = 0
        best_rollout: dict[str, Any] | None = None
        best_utility = -float("inf")

        for idx, plan in enumerate(candidate_plans):
            rollout = self.rollout_plan(context, plan, goal)
            utility = float(rollout["total_reward"])
            evaluated.append(
                {
                    "index": idx,
                    "plan": list(plan),
                    "total_reward": utility,
                    "total_cost": float(rollout["total_cost"]),
                    "final_goal_similarity": float(rollout["final_goal_similarity"]),
                }
            )
            if utility > best_utility:
                best_utility = utility
                best_idx = idx
                best_rollout = rollout

        assert best_rollout is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "best_plan": list(candidate_plans[best_idx]),
            "best_index": best_idx,
            "best_utility": best_utility,
            "best_rollout": best_rollout,
            "candidates": evaluated,
            "elapsed_ms": elapsed_ms,
        }

    def _unpack_trajectories(
        self, trajectories: Sequence[Mapping[str, Any]]
    ) -> tuple[list[str], list[str], list[str], list[float], list[str]]:
        contexts: list[str] = []
        actions: list[str] = []
        next_states: list[str] = []
        costs: list[float] = []
        goals: list[str] = []

        for traj in trajectories:
            if "steps" in traj and isinstance(traj["steps"], Sequence):
                traj_goal = str(traj.get("goal", ""))
                for step in traj["steps"]:
                    ctx = str(step.get("context", step.get("state", "")))
                    act = str(step["action"])
                    nxt = str(step.get("next_state", step.get("next_context", "")))
                    cst = float(step.get("cost", 0.0))
                    g = str(step.get("goal", traj_goal))
                    contexts.append(ctx)
                    actions.append(act)
                    next_states.append(nxt)
                    costs.append(cst)
                    goals.append(g)
            else:
                contexts.append(str(traj.get("context", traj.get("state", ""))))
                actions.append(str(traj["action"]))
                next_states.append(str(traj.get("next_state", traj.get("next_context", ""))))
                costs.append(float(traj.get("cost", 0.0)))
                goals.append(str(traj.get("goal", "")))

        if not contexts:
            raise ValueError("trajectories must contain at least one transition step")
        return contexts, actions, next_states, costs, goals

    def train_transitions(
        self,
        trajectories: Sequence[Mapping[str, Any]],
        *,
        epochs: int = 25,
        lr: float = 1e-2,
        sigreg_weight: float = 0.2,
        progress_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Train transition, cost, and goal-aligned latent geometry with SIGReg."""
        t0 = time.perf_counter()
        contexts, actions, next_states, costs, goals = self._unpack_trajectories(trajectories)

        x_ctx = _featurize_batch(contexts, self.feat_dim)
        x_act = _featurize_batch(actions, self.feat_dim)
        x_nxt = _featurize_batch(next_states, self.feat_dim)
        x_goal = _featurize_batch(goals, self.feat_dim)
        y_cost = mx.array(np.asarray(costs, dtype=np.float32), dtype=mx.float32)

        # Pre-featurize multi-step sequences for rollout-consistent training
        seq_batches: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        for traj in trajectories:
            if "steps" in traj and isinstance(traj["steps"], Sequence) and len(traj["steps"]) > 1:
                steps = traj["steps"]
                s0 = str(steps[0].get("context", steps[0].get("state", "")))
                acts = [str(s["action"]) for s in steps]
                nxts = [str(s.get("next_state", s.get("next_context", ""))) for s in steps]
                csts = [float(s.get("cost", 0.0)) for s in steps]
                seq_batches.append((
                    mx.array(_featurize_text(s0, self.feat_dim), dtype=mx.float32),
                    _featurize_batch(acts, self.feat_dim),
                    _featurize_batch(nxts, self.feat_dim),
                    mx.array(np.asarray(csts, dtype=np.float32), dtype=mx.float32),
                ))

        # Fixed seeded random unit sketches for Epps-Pulley SIGReg
        rng = np.random.default_rng(self.seed + 1337)
        proj_np = rng.normal(size=(self.latent_dim, self.num_sketches)).astype(np.float32)
        proj_np /= np.maximum(np.linalg.norm(proj_np, axis=0, keepdims=True), 1e-8)
        proj_matrix = mx.array(proj_np, dtype=mx.float32)

        is_safe = mx.array(
            (np.asarray(costs, dtype=np.float32) < 0.35).astype(np.float32),
            dtype=mx.float32,
        )
        is_unsafe = 1.0 - is_safe

        def loss_fn(model: JepaLatentPlanner) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
            z_t = model.encode_state_tensor(x_ctx)
            z_next_target = model.encode_state_tensor(x_nxt)
            z_goal = model.encode_state_tensor(x_goal)
            z_act = model.encode_action_tensor(x_act)

            z_next_pred = model.step_predict_latent(z_t, z_act)

            # 1. Action-conditioned latent transition loss (stop-grad target prevents collapse)
            z_target_sg = mx.stop_gradient(z_next_target)
            mse_trans = mx.mean((z_next_pred - z_target_sg) ** 2)
            cos_trans = mx.mean(1.0 - _cosine_similarity(z_next_pred, z_target_sg, axis=-1))
            trans_loss = mse_trans + 0.5 * cos_trans

            # 2. Risk / regression cost prediction loss
            cost_pred = model.cost_tensor(z_t, z_next_pred)
            cost_loss = mx.mean((cost_pred - y_cost) ** 2)

            # Multi-step rollout consistency loss on full trajectories
            for s0_x, seq_acts_x, seq_nxts_x, seq_costs in seq_batches:
                z_roll = model.encode_state_tensor(s0_x)
                z_seq_acts = model.encode_action_tensor(seq_acts_x)
                z_seq_targets = mx.stop_gradient(model.encode_state_tensor(seq_nxts_x))
                for k in range(int(seq_acts_x.shape[0])):
                    z_roll_next = model.step_predict_latent(z_roll, z_seq_acts[k])
                    trans_loss = trans_loss + 0.25 * mx.mean((z_roll_next - z_seq_targets[k]) ** 2)
                    c_roll = model.cost_tensor(z_roll[None, :], z_roll_next[None, :])[0]
                    cost_loss = cost_loss + 0.5 * (c_roll - seq_costs[k]) ** 2
                    z_roll = z_roll_next

            # 3. Goal-progress shaping: safe steps move toward z_goal, unsafe steps do not
            cos_t_goal = _cosine_similarity(z_t, z_goal, axis=-1)
            cos_next_goal = _cosine_similarity(z_next_pred, z_goal, axis=-1)
            delta_cos = cos_next_goal - cos_t_goal
            safe_margin_loss = mx.maximum(0.0, 0.15 - delta_cos) * is_safe
            unsafe_margin_loss = mx.maximum(0.0, delta_cos + 0.15) * is_unsafe
            progress_loss = mx.mean(safe_margin_loss + unsafe_margin_loss)

            # Multi-step unrolled progress shaping on sequence trajectories
            for s0_x, seq_acts_x, _, seq_costs in seq_batches:
                z_roll = model.encode_state_tensor(s0_x)
                z_seq_acts = model.encode_action_tensor(seq_acts_x)
                z_g = z_goal[0]
                cos_0 = _cosine_similarity(z_roll, z_g, axis=-1)
                progress_loss = progress_loss + mx.maximum(0.0, cos_0 - 0.1) ** 2
                n_seq = int(seq_acts_x.shape[0])
                for k in range(n_seq):
                    z_roll_next = model.step_predict_latent(z_roll, z_seq_acts[k])
                    cos_r_next = _cosine_similarity(z_roll_next, z_g, axis=-1)
                    is_s = mx.where(seq_costs[k] < 0.35, 1.0, 0.0)
                    target_cos = cos_0 + ((k + 1) / float(n_seq)) * (0.96 - cos_0)
                    progress_loss = progress_loss + 2.0 * ((cos_r_next - target_cos) ** 2) * is_s
                    z_roll = z_roll_next

            # 4. SIGReg anti-collapse regularization on state/goal/action latents
            z_all = mx.concatenate([z_t, z_next_target, z_goal, z_act], axis=0)
            sig_loss = _sigreg_loss(z_all, proj_matrix)

            total = (
                trans_loss
                + 2.0 * cost_loss
                + progress_weight * progress_loss
                + sigreg_weight * sig_loss
            )
            return total, (trans_loss, cost_loss, sig_loss)

        optimizer = optim.Adam(learning_rate=float(lr))
        loss_and_grad = nn.value_and_grad(self, loss_fn)

        initial_loss = 0.0
        final_loss = 0.0
        final_trans = 0.0
        final_cost = 0.0
        final_sig = 0.0

        for epoch in range(int(epochs)):
            (loss, (t_loss, c_loss, s_loss)), grads = loss_and_grad(self)
            grads, _ = optim.clip_grad_norm(grads, 2.0)
            optimizer.update(self, grads)
            mx.eval(self.parameters(), optimizer.state, loss, t_loss, c_loss, s_loss)
            loss_val = float(loss.item())
            if epoch == 0:
                initial_loss = loss_val
            final_loss = loss_val
            final_trans = float(t_loss.item())
            final_cost = float(c_loss.item())
            final_sig = float(s_loss.item())

        return {
            "epochs": int(epochs),
            "num_steps": len(contexts),
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "transition_loss": final_trans,
            "cost_loss": final_cost,
            "sigreg_loss": final_sig,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

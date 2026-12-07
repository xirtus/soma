"""Pure MLX Muon + AdamW hybrid optimizer and WSD learning-rate schedule.

Supports both Apple Silicon Metal GPU and Linux ``mlx[cpu]`` using only
``mlx.core`` primitives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

_EXCLUDED_SEGMENTS = frozenset(
    {
        "lm_head",
        "router",
        "gate",
        "embed",
        "embed_tokens",
        "tok_embeddings",
        "wte",
        "wpe",
        "token_embd",
    }
)


def newton_schulz_5(G: mx.array, steps: int = 5, eps: float = 1e-7) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization for 2D weight updates.

    Automatically transposes tall matrices (``rows > cols``) so the inner Gram
    product operates on the smaller dimension, then scales the orthogonalized
    update by ``sqrt(max(1, rows / cols))``.
    """
    if G.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D matrix, got shape {G.shape}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    a, b, c = 3.4445, -4.7750, 2.0315
    rows, cols = G.shape
    X = G.astype(mx.float32)
    transposed = rows > cols
    if transposed:
        X = X.T

    norm = mx.sqrt(mx.sum(X * X)) + eps
    X = X / norm

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T

    scale = math.sqrt(max(1.0, rows / cols))
    return (X * scale).astype(G.dtype)


@dataclass
class WsdScheduler:
    """Warmup -> Stable -> Decay learning-rate schedule.

    Supports linear warmup, a flat stable plateau for unbounded checkpoint
    resumption, and either cosine or linear cooldown annealing.
    """

    peak_lr: float
    total_steps: int
    warmup_steps: int = 0
    decay_steps: int = 0
    min_lr: float = 0.0
    decay_type: str = "cosine"

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("warmup_steps and decay_steps must be >= 0")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + decay_steps ({self.decay_steps}) "
                f"exceeds total_steps ({self.total_steps})"
            )
        if self.decay_type not in ("cosine", "linear"):
            raise ValueError(f"decay_type must be 'cosine' or 'linear', got {self.decay_type!r}")

    @property
    def stable_end(self) -> int:
        return self.total_steps - self.decay_steps

    def phase_at(self, step: int) -> str:
        if step < self.warmup_steps:
            return "warmup"
        if step < self.stable_end or self.decay_steps == 0:
            return "stable"
        return "decay"

    def lr_at(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * (max(0, step) / self.warmup_steps)

        if step < self.stable_end:
            return self.peak_lr

        if step >= self.total_steps or self.decay_steps == 0:
            return self.min_lr if step >= self.total_steps else self.peak_lr

        progress = (step - self.stable_end) / max(1, self.decay_steps)
        if self.decay_type == "cosine":
            return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        return self.peak_lr - (self.peak_lr - self.min_lr) * progress

    def __call__(self, step: int) -> float:
        return self.lr_at(step)


def is_muon_param(path: str, param: mx.array) -> bool:
    """Return True for 2D hidden weight matrices eligible for Muon.

    Excludes 1D norms/biases, embeddings, ``lm_head``, and MoE router/gate
    projections, while preserving SwiGLU ``gate_proj`` hidden weights.
    """
    if param.ndim != 2:
        return False

    segments = [seg.lower() for seg in path.split(".")]
    for seg in segments:
        if seg in _EXCLUDED_SEGMENTS:
            return False
        if "embed" in seg or "router" in seg or seg.endswith("_gate"):
            return False
    return True


class MuonAdamWHybrid:
    """Hybrid optimizer routing 2D hidden weights to Muon and all others to AdamW."""

    def __init__(
        self,
        lr: float = 1e-3,
        scheduler: WsdScheduler | None = None,
        muon_lr_scale: float = 1.0,
        muon_momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.lr = lr
        self.scheduler = scheduler
        self.muon_lr_scale = muon_lr_scale
        self.muon_momentum = muon_momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state: dict[str, dict[str, mx.array]] = {}

    def lr_at(self, step_idx: int) -> float:
        if self.scheduler is not None:
            return self.scheduler.lr_at(step_idx)
        return self.lr

    def partition_params(
        self, model: nn.Module
    ) -> tuple[list[tuple[str, mx.array]], list[tuple[str, mx.array]]]:
        """Split trainable parameters into ``(muon_params, adamw_params)``."""
        muon_params: list[tuple[str, mx.array]] = []
        adamw_params: list[tuple[str, mx.array]] = []
        for name, param in tree_flatten(model.trainable_parameters()):
            if is_muon_param(name, param):
                muon_params.append((name, param))
            else:
                adamw_params.append((name, param))
        return muon_params, adamw_params

    def _muon_update(
        self, name: str, param: mx.array, grad: mx.array, lr: float
    ) -> mx.array:
        entry = self.state.get(name)
        if entry is None:
            m_prev = mx.zeros(param.shape, dtype=mx.float32)
            entry = {"m": m_prev}
            self.state[name] = entry
        else:
            m_prev = entry["m"]

        g_f32 = grad.astype(mx.float32)
        beta = self.muon_momentum
        m_new = beta * m_prev + (1.0 - beta) * g_f32
        u = ((1.0 - beta) * g_f32 + beta * m_new) if self.nesterov else m_new
        orth = newton_schulz_5(u, steps=self.ns_steps)

        p_f32 = param.astype(mx.float32)
        p_new = p_f32 * (1.0 - lr * self.weight_decay) - lr * orth
        entry["m"] = m_new
        return p_new.astype(param.dtype)

    def _adamw_update(
        self, name: str, param: mx.array, grad: mx.array, lr: float, step_idx: int
    ) -> mx.array:
        entry = self.state.get(name)
        if entry is None:
            m_prev = mx.zeros(param.shape, dtype=mx.float32)
            v_prev = mx.zeros(param.shape, dtype=mx.float32)
            entry = {"m": m_prev, "v": v_prev}
            self.state[name] = entry
        else:
            m_prev = entry["m"]
            v_prev = entry["v"]

        beta1, beta2 = self.betas
        t = step_idx + 1
        g_f32 = grad.astype(mx.float32)
        m_new = beta1 * m_prev + (1.0 - beta1) * g_f32
        v_new = beta2 * v_prev + (1.0 - beta2) * (g_f32 * g_f32)

        m_hat = m_new / (1.0 - beta1**t)
        v_hat = v_new / (1.0 - beta2**t)

        p_f32 = param.astype(mx.float32)
        p_new = p_f32 * (1.0 - lr * self.weight_decay) - lr * m_hat / (
            mx.sqrt(v_hat) + self.eps
        )
        entry["m"] = m_new
        entry["v"] = v_new
        return p_new.astype(param.dtype)

    def step(self, model: nn.Module, grads: dict, step_idx: int) -> dict[str, float]:
        """Apply one Muon + AdamW hybrid update to ``model`` in-place."""
        base_lr = self.lr_at(step_idx)
        muon_lr = base_lr * self.muon_lr_scale
        adamw_lr = base_lr

        flat_grads = dict(tree_flatten(grads))
        updates: list[tuple[str, mx.array]] = []

        for name, param in tree_flatten(model.trainable_parameters()):
            grad = flat_grads.get(name)
            if grad is None:
                continue
            if is_muon_param(name, param):
                new_param = self._muon_update(name, param, grad, muon_lr)
            else:
                new_param = self._adamw_update(name, param, grad, adamw_lr, step_idx)
            updates.append((name, new_param))

        if updates:
            model.update(tree_unflatten(updates))

        return {"lr": base_lr, "muon_lr": muon_lr, "adamw_lr": adamw_lr}

    def memory_stats(self, model: nn.Module) -> dict[str, int | float]:
        """Report Muon vs. AdamW parameter counts and optimizer-state byte savings."""
        muon_params_list, adamw_params_list = self.partition_params(model)
        muon_params = sum(p.size for _, p in muon_params_list)
        adamw_params = sum(p.size for _, p in adamw_params_list)
        total_params = muon_params + adamw_params

        # float32 optimizer buffers: Muon stores 1 buffer (m), AdamW stores 2 (m, v).
        muon_state_bytes = 4 * muon_params
        adamw_state_bytes = 8 * adamw_params
        hybrid_state_bytes = muon_state_bytes + adamw_state_bytes
        pure_adamw_state_bytes = 8 * total_params
        saved_bytes = pure_adamw_state_bytes - hybrid_state_bytes
        savings_pct = (
            100.0 * saved_bytes / pure_adamw_state_bytes
            if pure_adamw_state_bytes > 0
            else 0.0
        )

        return {
            "muon_params": muon_params,
            "adamw_params": adamw_params,
            "total_params": total_params,
            "muon_tensors": len(muon_params_list),
            "adamw_tensors": len(adamw_params_list),
            "muon_state_bytes": muon_state_bytes,
            "adamw_state_bytes": adamw_state_bytes,
            "hybrid_state_bytes": hybrid_state_bytes,
            "pure_adamw_state_bytes": pure_adamw_state_bytes,
            "saved_bytes": saved_bytes,
            "savings_pct": savings_pct,
        }

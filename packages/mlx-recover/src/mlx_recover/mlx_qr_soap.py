"""Pure MLX One-Sided QR-SOAP + COSMOS hybrid optimizer.

Complements :class:`~mlx_recover.mlx_muon.MuonAdamWHybrid` for sleep-phase
consolidation and curvature-aware training:

- **One-sided input preconditioning:** tracks only the ``n x n`` input
  covariance ``L = beta_cov * L + (1 - beta_cov) * (G^T @ G)`` (no output-side
  ``R`` matrix).
- **Sign-stabilized QR power iteration:** computes a 1-step QR subspace update
  and aligns column signs via ``sign(diag(R))`` (mapping ``0 -> +1``) to
  prevent basis-flip loss spikes.
- **COSMOS leading subspace + residual Muon:** preconditions the top-``r``
  curvature subspace with rotated first moment and rank-1 factored second
  moment (:class:`FactoredSecondMoment`), and applies 1-step
  :func:`~mlx_recover.mlx_muon.newton_schulz_5` to the orthogonal residual.
- **Hot/offline toggle:** ``freeze_basis=True`` bypasses covariance updates and
  QR decompositions completely for microsecond frozen-basis updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from safetensors.numpy import save_file

from .mlx_muon import WsdScheduler, is_muon_param, newton_schulz_5


def _modified_gram_schmidt_qr(mat: mx.array, eps: float = 1e-12) -> tuple[mx.array, mx.array]:
    """Pure MLX reduced QR via modified Gram-Schmidt for fallback portability."""
    rows, cols = mat.shape
    a = mat.astype(mx.float32)
    q_cols: list[mx.array] = []
    r_rows: list[mx.array] = []

    for j in range(cols):
        v = a[:, j]
        r_col = [mx.array(0.0, dtype=mx.float32)] * cols
        for i in range(j):
            proj = mx.sum(q_cols[i] * v)
            r_col[i] = proj
            v = v - proj * q_cols[i]
        norm = mx.sqrt(mx.sum(v * v))
        r_col[j] = norm
        q_j = mx.where(norm > eps, v / (norm + eps), mx.zeros_like(v))
        q_cols.append(q_j)
        r_rows.append(mx.stack(r_col))

    q = mx.stack(q_cols, axis=1)
    r = mx.stack(r_rows, axis=1)
    return q, r


def sign_stabilized_qr_step(L: mx.array, Q: mx.array) -> tuple[mx.array, mx.array]:
    """Perform 1-step sign-stabilized QR power iteration on ``L @ Q``.

    Args:
        L: Symmetric PSD covariance matrix of shape ``(n, n)``.
        Q: Current orthonormal basis estimate of shape ``(n, r)`` with ``r <= n``.

    Returns:
        Tuple ``(Q_new, eigvals)`` where ``Q_new`` has shape ``(n, r)`` with
        column signs locked via ``sign(diag(R))`` (``0 -> +1``) to prevent
        sign-flip basis shocks, and ``eigvals`` is ``diag(abs(R))`` of shape
        ``(r,)`` estimating the top-``r`` curvature eigenvalues.
    """
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError(f"L must be a square 2D matrix, got shape {L.shape}")
    if Q.ndim != 2 or Q.shape[0] != L.shape[0]:
        raise ValueError(
            f"Q shape {Q.shape} incompatible with L shape {L.shape}"
        )
    if Q.shape[1] > Q.shape[0] or Q.shape[1] < 1:
        raise ValueError(f"Q rank must be in [1, {L.shape[0]}], got {Q.shape[1]}")

    y = L.astype(mx.float32) @ Q.astype(mx.float32)
    try:
        q_raw, r_mat = mx.linalg.qr(y, stream=mx.cpu)
    except (NotImplementedError, RuntimeError):
        q_raw, r_mat = _modified_gram_schmidt_qr(y)

    diag_r = mx.diag(r_mat)
    signs = mx.where(diag_r < 0.0, -1.0, 1.0)
    q_new = q_raw * signs[None, :]
    eigvals = mx.abs(diag_r)
    return q_new, eigvals


@dataclass
class FactoredSecondMoment:
    """Rank-1 row/column second-moment accumulator (Adafactor/FOAM-style).

    Stores row (``m``) and column (``r``) exponential moving averages instead of
    the full ``m x r`` matrix, reconstructing the trace-normalized approximation:
    ``V_hat = (v_row[:, None] * v_col[None, :]) / (mean(v_row) + eps)``.
    """

    v_row: mx.array
    v_col: mx.array
    beta2: float = 0.95
    eps: float = 1e-8

    @classmethod
    def zeros(
        cls, rows: int, cols: int, beta2: float = 0.95, eps: float = 1e-8
    ) -> FactoredSecondMoment:
        """Allocate zero-initialized row and column accumulators."""
        return cls(
            v_row=mx.zeros((rows,), dtype=mx.float32),
            v_col=mx.zeros((cols,), dtype=mx.float32),
            beta2=beta2,
            eps=eps,
        )

    def reconstruct(self, step_idx: int | None = None) -> mx.array:
        """Reconstruct the ``(m, r)`` second-moment estimate from factored state."""
        if step_idx is not None:
            bc = 1.0 - self.beta2 ** (step_idx + 1)
            v_r = self.v_row / bc
            v_c = self.v_col / bc
        else:
            v_r = self.v_row
            v_c = self.v_col
        return (v_r[:, None] * v_c[None, :]) / (mx.mean(v_r) + self.eps)

    def update(self, grad_sub: mx.array, step_idx: int | None = None) -> mx.array:
        """Update row/column accumulators from ``grad_sub`` and return ``V_hat``."""
        if grad_sub.ndim != 2:
            raise ValueError(f"grad_sub must be 2D, got shape {grad_sub.shape}")
        g_sq = grad_sub.astype(mx.float32)
        g_sq = g_sq * g_sq

        row_mean = mx.mean(g_sq, axis=1)
        col_mean = mx.mean(g_sq, axis=0)
        self.v_row = self.beta2 * self.v_row + (1.0 - self.beta2) * row_mean
        self.v_col = self.beta2 * self.v_col + (1.0 - self.beta2) * col_mean
        return self.reconstruct(step_idx=step_idx)

    @property
    def nbytes(self) -> int:
        """Return total byte size of the factored ``v_row`` and ``v_col`` buffers."""
        return int(self.v_row.nbytes + self.v_col.nbytes)


class OneSidedQrSoapCosmos:
    """One-Sided QR-SOAP + COSMOS hybrid optimizer with residual Muon.

    Routes 2D hidden weights (via :func:`is_muon_param`) to one-sided rotated
    factored-Adam on the leading ``r`` input-curvature eigenspace plus 1-step
    :func:`newton_schulz_5` Muon on the orthogonal residual. Routes 1D norms,
    biases, embeddings, ``lm_head``, and MoE router/gate tensors to AdamW.
    """

    def __init__(
        self,
        lr: float = 1e-3,
        scheduler: WsdScheduler | None = None,
        rank: int = 16,
        beta_cov: float = 0.95,
        qr_every: int = 10,
        freeze_basis: bool = False,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        residual_muon_scale: float = 1.0,
        subspace_lr_scale: float = 1.0,
        ns_steps: int = 5,
    ) -> None:
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if qr_every < 1:
            raise ValueError(f"qr_every must be >= 1, got {qr_every}")
        if not (0.0 <= beta_cov < 1.0):
            raise ValueError(f"beta_cov must be in [0, 1), got {beta_cov}")

        self.lr = lr
        self.scheduler = scheduler
        self.rank = rank
        self.beta_cov = beta_cov
        self.qr_every = qr_every
        self.freeze_basis = freeze_basis
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.residual_muon_scale = residual_muon_scale
        self.subspace_lr_scale = subspace_lr_scale
        self.ns_steps = ns_steps
        self.state: dict[str, dict[str, mx.array]] = {}

    def lr_at(self, step_idx: int) -> float:
        """Return scheduled learning rate at ``step_idx``."""
        if self.scheduler is not None:
            return self.scheduler.lr_at(step_idx)
        return self.lr

    def partition_params(
        self, model: nn.Module
    ) -> tuple[list[tuple[str, mx.array]], list[tuple[str, mx.array]]]:
        """Split trainable parameters into ``(qr_soap_params, adamw_params)``."""
        qr_soap_params: list[tuple[str, mx.array]] = []
        adamw_params: list[tuple[str, mx.array]] = []
        for name, param in tree_flatten(model.trainable_parameters()):
            if is_muon_param(name, param):
                qr_soap_params.append((name, param))
            else:
                adamw_params.append((name, param))
        return qr_soap_params, adamw_params

    def _init_qr_soap_entry(self, rows: int, cols: int) -> dict[str, mx.array]:
        r = min(cols, self.rank)
        q_init = mx.eye(cols, m=r, dtype=mx.float32)
        fsm = FactoredSecondMoment.zeros(rows, r, beta2=self.betas[1], eps=self.eps)
        entry: dict[str, mx.array] = {
            "Q": q_init,
            "m_sub": mx.zeros((rows, r), dtype=mx.float32),
            "v_row": fsm.v_row,
            "v_col": fsm.v_col,
            "curvature_eigvals": mx.zeros((r,), dtype=mx.float32),
        }
        if not self.freeze_basis:
            entry["L"] = mx.zeros((cols, cols), dtype=mx.float32)
        return entry

    def _qr_soap_update(
        self, name: str, param: mx.array, grad: mx.array, lr: float, step_idx: int
    ) -> tuple[mx.array, bool]:
        rows, cols = param.shape
        r = min(cols, self.rank)
        entry = self.state.get(name)
        if entry is None:
            entry = self._init_qr_soap_entry(rows, cols)
            self.state[name] = entry

        g_f32 = grad.astype(mx.float32)
        q_cur = entry["Q"]
        m_prev = entry["m_sub"]
        did_qr = False

        if not self.freeze_basis:
            cov_prev = entry.get("L")
            if cov_prev is None:
                cov_prev = mx.zeros((cols, cols), dtype=mx.float32)
            cov_new = self.beta_cov * cov_prev + (1.0 - self.beta_cov) * (g_f32.T @ g_f32)
            entry["L"] = cov_new

            if step_idx % self.qr_every == 0:
                q_new, eigvals = sign_stabilized_qr_step(cov_new, q_cur)
                # Rotate first moment into the updated eigenbasis so momentum tracks smoothly.
                m_prev = m_prev @ (q_cur.T @ q_new)
                q_cur = q_new
                entry["Q"] = q_new
                entry["curvature_eigvals"] = eigvals
                did_qr = True

        # COSMOS leading subspace Adam with rank-1 factored second moment.
        g_sub = g_f32 @ q_cur
        beta1, beta2 = self.betas
        t = step_idx + 1
        m_new = beta1 * m_prev + (1.0 - beta1) * g_sub
        m_hat = m_new / (1.0 - beta1**t)

        fsm = FactoredSecondMoment(
            v_row=entry["v_row"],
            v_col=entry["v_col"],
            beta2=beta2,
            eps=self.eps,
        )
        v_hat = fsm.update(g_sub, step_idx=step_idx)
        entry["m_sub"] = m_new
        entry["v_row"] = fsm.v_row
        entry["v_col"] = fsm.v_col

        u_rot = m_hat / (mx.sqrt(v_hat) + self.eps)
        u_sub = u_rot @ q_cur.T

        # Orthogonal complement routed to 1-step Muon (guarded when r == cols or zero residual).
        if r < cols:
            g_res = g_f32 - g_sub @ q_cur.T
            res_norm_sq = mx.sum(g_res * g_res)
            g_norm_sq = mx.sum(g_f32 * g_f32)
            u_res_raw = newton_schulz_5(g_res, steps=self.ns_steps, eps=self.eps)
            u_res = mx.where(
                res_norm_sq > 1e-10 * g_norm_sq + 1e-20,
                u_res_raw,
                mx.zeros_like(g_res),
            )
        else:
            u_res = mx.zeros_like(g_f32)

        update = u_sub + self.residual_muon_scale * u_res
        p_f32 = param.astype(mx.float32)
        p_new = p_f32 * (1.0 - lr * self.weight_decay) - lr * update
        return p_new.astype(param.dtype), did_qr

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
        """Apply one One-Sided QR-SOAP + COSMOS hybrid update to ``model`` in-place."""
        base_lr = self.lr_at(step_idx)
        subspace_lr = base_lr * self.subspace_lr_scale
        adamw_lr = base_lr

        flat_grads = dict(tree_flatten(grads))
        updates: list[tuple[str, mx.array]] = []
        qr_updates = 0

        for name, param in tree_flatten(model.trainable_parameters()):
            grad = flat_grads.get(name)
            if grad is None:
                continue
            if is_muon_param(name, param):
                new_param, did_qr = self._qr_soap_update(
                    name, param, grad, subspace_lr, step_idx
                )
                if did_qr:
                    qr_updates += 1
            else:
                new_param = self._adamw_update(name, param, grad, adamw_lr, step_idx)
            updates.append((name, new_param))

        if updates:
            model.update(tree_unflatten(updates))

        return {
            "lr": base_lr,
            "subspace_lr": subspace_lr,
            "adamw_lr": adamw_lr,
            "qr_updates": float(qr_updates),
        }

    def export_curvature_state(self, out_path: str | Path) -> Path:
        """Export per-layer ``Q``, ``v_row``, ``v_col``, and ``curvature_eigvals`` as float32 ``.safetensors``."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        arrays_to_eval: list[mx.array] = []
        layer_entries: list[tuple[str, dict[str, mx.array]]] = []
        for name in sorted(self.state):
            entry = self.state[name]
            if "Q" not in entry:
                continue
            layer_entries.append((name, entry))
            for key in ("Q", "v_row", "v_col", "curvature_eigvals"):
                arrays_to_eval.append(entry[key])

        if not layer_entries:
            raise ValueError(
                "No curvature state available to export; run at least one step first."
            )

        mx.eval(*arrays_to_eval)
        tensors: dict[str, np.ndarray] = {}
        for name, entry in layer_entries:
            for key in ("Q", "v_row", "v_col", "curvature_eigvals"):
                arr = np.asarray(entry[key].astype(mx.float32), dtype=np.float32)
                tensors[f"{name}.{key}"] = np.ascontiguousarray(arr)

        metadata = {
            "format": "one_sided_qr_soap_cosmos",
            "rank": str(self.rank),
            "freeze_basis": str(self.freeze_basis).lower(),
            "num_layers": str(len(layer_entries)),
        }
        save_file(tensors, str(path), metadata=metadata)
        return path

    def memory_stats(self, model: nn.Module) -> dict[str, int | float]:
        """Compare optimizer state bytes against full two-sided SOAP and pure AdamW."""
        qr_soap_params_list, adamw_params_list = self.partition_params(model)
        qr_soap_params = sum(p.size for _, p in qr_soap_params_list)
        adamw_params = sum(p.size for _, p in adamw_params_list)
        total_params = qr_soap_params + adamw_params

        qr_soap_state_bytes = 0
        two_sided_soap_2d_bytes = 0
        for name, param in qr_soap_params_list:
            rows, cols = param.shape
            r = min(cols, self.rank)
            include_cov = (not self.freeze_basis) or (
                name in self.state and "L" in self.state[name]
            )
            cov_elems = cols * cols if include_cov else 0
            # float32 buffers: m_sub (m*r), v_row (m), v_col (r), Q (n*r), eigvals (r), optional L (n^2).
            qr_soap_elems = rows * r + rows + r + cols * r + r + cov_elems
            qr_soap_state_bytes += 4 * qr_soap_elems
            # Full two-sided SOAP stores float32 m, v (2*m*n), L, Q_L (2*n^2), R, Q_R (2*m^2).
            two_sided_soap_2d_bytes += 4 * (
                2 * rows * cols + 2 * rows * rows + 2 * cols * cols
            )

        adamw_state_bytes = 8 * adamw_params
        total_state_bytes = qr_soap_state_bytes + adamw_state_bytes
        two_sided_soap_state_bytes = two_sided_soap_2d_bytes + adamw_state_bytes
        pure_adamw_state_bytes = 8 * total_params

        saved_vs_soap = two_sided_soap_state_bytes - total_state_bytes
        ratio_vs_soap = (
            total_state_bytes / two_sided_soap_state_bytes
            if two_sided_soap_state_bytes > 0
            else 0.0
        )
        savings_vs_soap_pct = (
            100.0 * (1.0 - ratio_vs_soap) if two_sided_soap_state_bytes > 0 else 0.0
        )
        saved_vs_adamw = pure_adamw_state_bytes - total_state_bytes
        savings_vs_adamw_pct = (
            100.0 * saved_vs_adamw / pure_adamw_state_bytes
            if pure_adamw_state_bytes > 0
            else 0.0
        )

        return {
            "qr_soap_params": qr_soap_params,
            "adamw_params": adamw_params,
            "total_params": total_params,
            "qr_soap_tensors": len(qr_soap_params_list),
            "adamw_tensors": len(adamw_params_list),
            "qr_soap_state_bytes": qr_soap_state_bytes,
            "adamw_state_bytes": adamw_state_bytes,
            "total_state_bytes": total_state_bytes,
            "two_sided_soap_state_bytes": two_sided_soap_state_bytes,
            "pure_adamw_state_bytes": pure_adamw_state_bytes,
            "saved_vs_two_sided_soap_bytes": saved_vs_soap,
            "ratio_vs_two_sided_soap": ratio_vs_soap,
            "savings_vs_two_sided_soap_pct": savings_vs_soap_pct,
            "saved_vs_adamw_bytes": saved_vs_adamw,
            "savings_vs_adamw_pct": savings_vs_adamw_pct,
        }

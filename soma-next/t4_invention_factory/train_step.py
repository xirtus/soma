"""Modular local-learning training engine for Equilibrium Graph Machines (EGM).

Supports pluggable:
- Local learning rules: exact centered EP, asymmetric EP, one-sided EP
  (exploiting dE/dtheta|_{free} == 0 on DAG/chain graphs), and alternating
  antithetic single-phase EP. ZERO global backprop.
- Preconditioners / optimizers: per-factor Adam (matching egm_struct_bench.py)
  and Muon-EqProp (Newton-Schulz spectral orthogonalization + Nesterov momentum
  applied directly to local node-to-node transition weight updates dW_{i-1,i}).
- Relaxation schedules: exact SVD or fast power-iteration 1/L step sizing, plus
  adaptive relaxation halting when settling velocity/residual drops below tol.
- Batch-gating policies: cheap free-phase surprise estimation per sample and
  skipping clamping/updating on the lowest-surprise 60-80% of samples (fixed
  quantile or dynamic surprise quantile schedule + free-phase residual skip).
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Reuse read-only EGM model and struct benchmark definitions without modifying reap-src/
_EGM_ROOT = str(Path(__file__).resolve().parents[2] / "reap-src" / "egm")
if _EGM_ROOT not in sys.path:
    sys.path.insert(0, _EGM_ROOT)

from egm.model import EGM, _onehot, _softmax  # noqa: E402
from egm.structs import N_ALIGN, N_PAD  # noqa: E402


@dataclass
class TrainConfig:
    """Declarative configuration for one local-learning training engine."""

    name: str = "Baseline_EqProp_SGD"
    # Local learning rule: "ep_baseline" (unmodified egm.train_step) | "ep_local"
    rule: str = "ep_baseline"
    # Relaxation / nudging hyperparameters
    beta_pos: float = 0.05
    beta_neg: float = 0.05  # 0.0 => one-sided EP using free equilibrium (dE/dtheta|_0 == 0)
    alt_sign: bool = False  # If True, alternates +beta_pos / -beta_neg across steps
    ep_steps: int = 30
    neg_ep_steps: int | None = None
    settle_mom: float = 0.7
    step_size_mode: str = "svd"  # "svd" | "power"
    settle_halt_tol: float = 0.0  # Relative-to-peak velocity halt threshold during settling
    min_settle_steps: int = 4
    # Batch-gating policy (free-phase energy / surprise skipping)
    gate_policy: str = "none"  # "none" | "energy_quantile" | "dynamic_quantile"
    surprise_metric: str = "mean_ce"  # "mean_ce" | "total_ce" | "max_ce"
    skip_frac: float = 0.0
    skip_frac_start: float = 0.55
    skip_frac_end: float = 0.78
    skip_ramp_steps: int = 180
    free_residual_tol: float = 0.0  # Skip samples whose free-phase surprise < tol
    min_keep_samples: int = 4
    grad_norm_mode: str = "active"  # "active" | "full"
    # Preconditioner / optimizer
    preconditioner: str = "adam"  # "adam" | "muon"
    adam_lr: float = 2e-3
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    muon_lr: float = 0.03
    muon_mom: float = 0.90
    muon_nesterov: bool = True
    ns_steps: int = 5
    muon_targets: str = "W"  # "W" | "2d"
    muon_wd: float = 0.0
    wcap: float | None = None
    lr_decay_steps: int = 0
    lr_min_mult: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def clone(self, **overrides: Any) -> TrainConfig:
        d = self.to_dict()
        d.update(overrides)
        return TrainConfig(**d)


def fast_spectral_norm(M: np.ndarray, iters: int = 3) -> np.ndarray:
    """Fast batched spectral-norm estimate via power iteration (float32-safe)."""
    K, _, n = M.shape
    v = np.ones((K, n, 1), dtype=M.dtype) / np.float32(math.sqrt(n))
    eps = np.float32(1e-7)
    Mt = np.swapaxes(M, -1, -2)
    for _ in range(iters):
        u = M @ v
        u = u / (np.linalg.norm(u, axis=1, keepdims=True) + eps)
        v = Mt @ u
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + eps)
    return np.linalg.norm(M @ v, axis=(1, 2))


def newton_schulz_batched(G: np.ndarray, steps: int = 5) -> np.ndarray:
    """Muon-style quintic Newton-Schulz spectral orthogonalization on [K, m, n] matrices."""
    if G.shape[0] == 0:
        return G
    a = np.float32(3.4445)
    b = np.float32(-4.7750)
    c = np.float32(2.0315)
    eps = np.float32(1e-7)
    tr = G.shape[1] > G.shape[2]
    X = np.swapaxes(G, -1, -2) if tr else G
    nrm = np.linalg.norm(X, axis=(-2, -1), keepdims=True)
    X = np.where(nrm > eps, X / (nrm + eps), np.float32(0.0))
    for _ in range(steps):
        A = X @ np.swapaxes(X, -1, -2)
        X = a * X + (b * A + c * (A @ A)) @ X
    return np.swapaxes(X, -1, -2) if tr else X


def compute_free_surprise(
    egm: EGM,
    batch: dict[str, np.ndarray],
    metric: str = "mean_ce",
) -> tuple[dict[str, Any], np.ndarray]:
    """Run cheap Gauss-Seidel free phase and compute per-sample output surprise."""
    st0 = egm.free_phase(batch)

    def _ce(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
        z = logits - logits.max(-1, keepdims=True)
        lse = np.log(np.exp(z).sum(-1) + np.float32(1e-12))
        pick = np.take_along_axis(z, targets[..., None], axis=-1)[..., 0]
        return lse - pick

    ce_pad = _ce(st0["Y"], batch["pads"]) * batch["mask"]
    ce_t = _ce(st0["tail"], batch["tail"])
    ce_a = _ce(st0["align"], batch["align"])
    if metric == "total_ce":
        surp = ce_pad.sum(1) + ce_t + ce_a
    elif metric == "max_ce":
        surp = np.maximum(ce_pad.max(1), np.maximum(ce_t, ce_a))
    else:  # "mean_ce": length-normalized surprise per output port
        surp = (ce_pad.sum(1) + ce_t + ce_a) / (batch["nf"].astype(np.float32) + np.float32(2.0))
    return st0, surp


def slice_batch(batch: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Extract active sample subset and trim sequence padding to max active field count."""
    t_act = int(batch["nf"][idx].max())
    return {
        "x": batch["x"][idx, :t_act],
        "mask": batch["mask"][idx, :t_act],
        "pads": batch["pads"][idx, :t_act],
        "tail": batch["tail"][idx],
        "align": batch["align"][idx],
        "rep": batch["rep"][idx],
        "nf": batch["nf"][idx],
    }


def _slice_free_state(st0: dict[str, Any], idx: np.ndarray, t_act: int) -> dict[str, Any]:
    """Slice precomputed free-phase tensors to avoid recomputing free_phase on sub-batch."""
    return {
        "H": st0["H"][idx, : t_act + 1],
        "Y": st0["Y"][idx, :t_act],
        "tail": st0["tail"][idx],
        "align": st0["align"][idx],
        "sel": st0["sel"][idx, : t_act + 1],
        "f": st0["f"][idx, :t_act],
        "e": st0["e"][idx],
    }


class LocalEGMTrainer:
    """Unified local-learning trainer wrapping an EGM factor graph."""

    def __init__(self, egm: EGM, cfg: TrainConfig):
        self.egm = egm
        self.cfg = copy.deepcopy(cfg)
        self.step_count = 0
        self.phase_step_count = 0
        self.muon_buf = {k: np.zeros_like(v) for k, v in egm.p.items()}
        # Telemetry accumulators
        self.samples_seen = 0
        self.samples_settled = 0
        self.total_settle_iters = 0
        self.skipped_batches = 0

    def n_params(self) -> int:
        return self.egm.n_params()

    def predict(self, batch: dict[str, np.ndarray]):
        return self.egm.predict(batch)

    def new_rule(self) -> None:
        """Clone repr(C) factors into packed and packed(2) without altering repr(C)."""
        if self.egm.route:
            self.egm.clone_factors(0, 1)
            self.egm.clone_factors(0, 2)
        self.phase_step_count = 0

    def _step_size(self) -> float:
        if self.cfg.step_size_mode == "svd":
            return float(self.egm.step_size())
        p = self.egm.p
        sn_w = float(fast_spectral_norm(p["W"]).max())
        sn_v = float(fast_spectral_norm(p["V"]).max())
        sn_vt = float(fast_spectral_norm(p["Vt"]).max())
        sn_va = float(fast_spectral_norm(p["Va"]).max())
        field = (sn_w + 1.0) ** 2 + sn_v ** 2
        end = 1.0 + sn_vt ** 2 + sn_va ** 2
        return 1.0 / max(field, end)

    def _settle(
        self,
        batch: dict[str, np.ndarray],
        st0: dict[str, Any],
        seg: dict[str, Any],
        beta: float,
        max_steps: int,
        eta: float,
    ) -> tuple[dict[str, Any], int]:
        """Heavy-ball relaxation on F = E + beta*C with optional adaptive residual halting."""
        if self.cfg.settle_halt_tol <= 0.0 and self.cfg.rule == "ep_baseline":
            return self.egm._settle(batch, st0, seg, beta, max_steps, eta, self.cfg.settle_mom), max_steps

        dt = self.egm.dtype
        mask = batch["mask"].astype(dt)[:, :, None]
        ty = _onehot(batch["pads"], N_PAD, dt)
        tt = _onehot(batch["tail"], N_PAD, dt)
        ta = _onehot(batch["align"], N_ALIGN, dt)
        st = dict(st0)
        vel = {k: np.float32(0.0) for k in ("H", "Y", "tail", "align")}
        eta32 = np.float32(eta)
        mom32 = np.float32(self.cfg.settle_mom)
        beta32 = np.float32(beta)
        halt_tol = self.cfg.settle_halt_tol
        min_steps = self.cfg.min_settle_steps
        r_peak = 0.0
        used = 0
        for s in range(max_steps):
            used = s + 1
            g = self.egm._errors(batch, st, seg)
            gH = g["gH"]
            grad = {
                "H": np.concatenate([np.zeros_like(gH[:, :1]), gH[:, 1:]], 1),
                "Y": g["EY"] + beta32 * (_softmax(st["Y"]) - ty) * mask,
                "tail": g["et"] + beta32 * (_softmax(st["tail"]) - tt),
                "align": g["ea"] + beta32 * (_softmax(st["align"]) - ta),
            }
            for k in vel:
                vel[k] = mom32 * vel[k] - eta32 * grad[k]
                st[k] = st[k] + vel[k]
            if halt_tol > 0.0:
                res = max(float(np.abs(vel["H"]).max()), float(np.abs(vel["Y"]).max()))
                if res > r_peak:
                    r_peak = res
                elif used >= min_steps and (used % 2 == 0) and r_peak > 1e-12:
                    if res < halt_tol * r_peak:
                        break
        return st, used

    def _gate_batch(self, batch: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any] | None, float]:
        """Select boundary-moving samples via cheap free-phase surprise."""
        B = batch["x"].shape[0]
        if self.cfg.gate_policy == "none":
            return batch, None, 0.0

        st0_full, surp = compute_free_surprise(self.egm, batch, metric=self.cfg.surprise_metric)
        mean_surp = float(surp.mean())

        if self.cfg.gate_policy == "dynamic_quantile":
            ramp = max(1, self.cfg.skip_ramp_steps)
            alpha = min(1.0, self.phase_step_count / float(ramp))
            skip_frac = self.cfg.skip_frac_start + (self.cfg.skip_frac_end - self.cfg.skip_frac_start) * alpha
        else:
            skip_frac = self.cfg.skip_frac

        k_q = max(self.cfg.min_keep_samples, int(round(B * (1.0 - skip_frac))))
        k_q = min(B, k_q)

        if self.cfg.free_residual_tol > 0.0:
            above = np.where(surp > self.cfg.free_residual_tol)[0]
            if len(above) == 0:
                return {}, None, mean_surp
            if len(above) <= k_q:
                idx = above
            else:
                # Top-k_q within active surprises
                sub_surp = surp[above]
                top_local = np.argpartition(sub_surp, -k_q)[-k_q:]
                idx = above[top_local]
        else:
            idx = np.argpartition(surp, -k_q)[-k_q:]

        t_act = int(batch["nf"][idx].max())
        sub_batch = {
            "x": batch["x"][idx, :t_act],
            "mask": batch["mask"][idx, :t_act],
            "pads": batch["pads"][idx, :t_act],
            "tail": batch["tail"][idx],
            "align": batch["align"][idx],
            "rep": batch["rep"][idx],
            "nf": batch["nf"][idx],
        }
        sub_st0 = _slice_free_state(st0_full, idx, t_act)
        return sub_batch, sub_st0, mean_surp

    def _lr_multiplier(self) -> float:
        if self.cfg.lr_decay_steps <= 0:
            return 1.0
        prog = min(1.0, self.phase_step_count / float(self.cfg.lr_decay_steps))
        return self.cfg.lr_min_mult + (1.0 - self.cfg.lr_min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _apply_updates(self, grads: dict[str, np.ndarray]) -> None:
        cfg = self.cfg
        egm = self.egm
        lr_mult = self._lr_multiplier()
        adam_lr = np.float32(cfg.adam_lr * lr_mult)
        muon_lr = np.float32(cfg.muon_lr * lr_mult)
        b1 = np.float32(cfg.adam_b1)
        b2 = np.float32(cfg.adam_b2)
        eps = np.float32(1e-8)

        any_w_touched = None
        for k in egm.p:
            if egm.route and k in ("U", "Uy"):
                continue
            gk = grads[k]
            n = gk.shape[0]
            touched = np.abs(gk).reshape(n, -1).sum(1) > 0
            if not np.any(touched):
                continue
            if k == "W":
                any_w_touched = touched

            use_muon = cfg.preconditioner == "muon" and (
                k == "W" or (cfg.muon_targets == "2d" and gk.ndim == 3)
            )
            if use_muon:
                idx_t = np.where(touched)[0]
                mom32 = np.float32(cfg.muon_mom)
                buf = mom32 * self.muon_buf[k][idx_t] + gk[idx_t]
                self.muon_buf[k][idx_t] = buf
                upd = (gk[idx_t] + mom32 * buf) if cfg.muon_nesterov else buf
                orth = newton_schulz_batched(upd, steps=cfg.ns_steps)
                # Aspect-aware RMS matching from Muon (1.0 for square W, sqrt(max(1, m/n)) otherwise)
                aspect = np.float32(math.sqrt(max(1.0, orth.shape[1] / float(orth.shape[2]))))
                if cfg.muon_wd > 0.0:
                    egm.p[k][idx_t] *= np.float32(1.0 - cfg.muon_wd)
                egm.p[k][idx_t] -= muon_lr * aspect * orth
            else:
                egm._steps[k] = egm._steps[k] + touched
                shape = (n,) + (1,) * (gk.ndim - 1)
                on = touched.astype(egm.dtype).reshape(shape)
                t = np.maximum(egm._steps[k], 1).astype(egm.dtype).reshape(shape)
                m_buf, v_buf = egm._adam[k]
                m_buf = on * (b1 * m_buf + (np.float32(1.0) - b1) * gk) + (np.float32(1.0) - on) * m_buf
                v_buf = on * (b2 * v_buf + (np.float32(1.0) - b2) * gk * gk) + (np.float32(1.0) - on) * v_buf
                egm._adam[k] = (m_buf, v_buf)
                mh = m_buf / (np.float32(1.0) - b1 ** t)
                vh = v_buf / (np.float32(1.0) - b2 ** t)
                egm.p[k] = egm.p[k] - on * adam_lr * mh / (np.sqrt(vh) + eps)

        # Apply spectral norm cap ONLY to touched W rows so untouched factors stay bit-identical
        if cfg.wcap and any_w_touched is not None and np.any(any_w_touched):
            idx_w = np.where(any_w_touched)[0]
            if cfg.step_size_mode == "svd":
                sn = np.linalg.norm(egm.p["W"][idx_w], 2, axis=(1, 2))
            else:
                sn = fast_spectral_norm(egm.p["W"][idx_w], iters=3)
            scale = np.minimum(np.float32(1.0), np.float32(cfg.wcap) / (sn + np.float32(1e-12)))
            egm.p["W"][idx_w] *= scale[:, None, None]

    def train_step(self, batch: dict[str, np.ndarray]) -> dict[str, Any]:
        """Execute one strictly local training update step."""
        self.step_count += 1
        self.phase_step_count += 1
        B_orig = int(batch["x"].shape[0])
        self.samples_seen += B_orig

        if self.cfg.rule == "ep_baseline":
            self.egm.train_step(
                batch,
                lr=self.cfg.adam_lr,
                rule="ep",
                wcap=self.cfg.wcap,
                beta=self.cfg.beta_pos,
                steps=self.cfg.ep_steps,
                mom=self.cfg.settle_mom,
            )
            self.samples_settled += B_orig
            self.total_settle_iters += 2 * self.cfg.ep_steps
            return {
                "active_samples": B_orig,
                "skip_rate": 0.0,
                "settle_iters": 2 * self.cfg.ep_steps,
                "mean_surprise": None,
            }

        sub_batch, st0, mean_surp = self._gate_batch(batch)
        if not sub_batch:
            self.skipped_batches += 1
            return {
                "active_samples": 0,
                "skip_rate": 1.0,
                "settle_iters": 0,
                "mean_surprise": mean_surp,
            }

        B_sub = int(sub_batch["x"].shape[0])
        self.samples_settled += B_sub
        if st0 is None:
            st0 = self.egm.free_phase(sub_batch)
        seg = self.egm._segments(sub_batch, st0["f"])
        eta = self._step_size()
        denom_B = B_orig if self.cfg.grad_norm_mode == "full" else B_sub

        if self.cfg.alt_sign:
            b = self.cfg.beta_pos if (self.step_count % 2 == 1) else -(self.cfg.beta_neg or self.cfg.beta_pos)
            s1, iters = self._settle(sub_batch, st0, seg, b, self.cfg.ep_steps, eta)
            g1 = self.egm._dE_dtheta(sub_batch, s1, seg)
            grads = {k: g1[k] / np.float32(b * denom_B) for k in g1}
        elif self.cfg.beta_neg == 0.0:
            # Exploits dE/dtheta|_{free} == 0 identically on the EGM chain graph
            s1, iters = self._settle(sub_batch, st0, seg, +self.cfg.beta_pos, self.cfg.ep_steps, eta)
            g1 = self.egm._dE_dtheta(sub_batch, s1, seg)
            grads = {k: g1[k] / np.float32(self.cfg.beta_pos * denom_B) for k in g1}
        else:
            neg_steps = self.cfg.neg_ep_steps if self.cfg.neg_ep_steps is not None else self.cfg.ep_steps
            sp, u1 = self._settle(sub_batch, st0, seg, +self.cfg.beta_pos, self.cfg.ep_steps, eta)
            sm, u2 = self._settle(sub_batch, st0, seg, -self.cfg.beta_neg, neg_steps, eta)
            iters = u1 + u2
            gp = self.egm._dE_dtheta(sub_batch, sp, seg)
            gm = self.egm._dE_dtheta(sub_batch, sm, seg)
            scale = np.float32((self.cfg.beta_pos + self.cfg.beta_neg) * denom_B)
            grads = {k: (gp[k] - gm[k]) / scale for k in gp}

        self.total_settle_iters += iters
        self._apply_updates(grads)
        return {
            "active_samples": B_sub,
            "skip_rate": 1.0 - (B_sub / float(B_orig)),
            "settle_iters": iters,
            "mean_surprise": mean_surp,
        }


def preset_configs() -> dict[str, TrainConfig]:
    """Return canonical benchmark regimes 1-4 (Regime 5 is discovered by run_factory.py)."""
    return {
        "Baseline_EqProp_SGD": TrainConfig(
            name="Baseline_EqProp_SGD",
            rule="ep_baseline",
            beta_pos=0.05,
            beta_neg=0.05,
            ep_steps=30,
            settle_mom=0.7,
            step_size_mode="svd",
            gate_policy="none",
            preconditioner="adam",
            adam_lr=2e-3,
            wcap=None,
        ),
        "Muon_EqProp": TrainConfig(
            name="Muon_EqProp",
            rule="ep_local",
            beta_pos=0.05,
            beta_neg=0.05,
            ep_steps=30,
            settle_mom=0.7,
            step_size_mode="power",
            gate_policy="none",
            preconditioner="muon",
            muon_targets="W",
            ns_steps=5,
            muon_lr=0.03,
            muon_mom=0.90,
            muon_nesterov=True,
            adam_lr=3e-3,
            wcap=2.5,
        ),
        "Energy_Gated_Skipping": TrainConfig(
            name="Energy_Gated_Skipping",
            rule="ep_local",
            beta_pos=0.05,
            beta_neg=0.05,
            ep_steps=30,
            settle_mom=0.7,
            step_size_mode="power",
            gate_policy="energy_quantile",
            surprise_metric="mean_ce",
            skip_frac=0.65,
            preconditioner="adam",
            adam_lr=3e-3,
            wcap=None,
        ),
        "Muon_EqProp_Plus_EnergyGate": TrainConfig(
            name="Muon_EqProp_Plus_EnergyGate",
            rule="ep_local",
            beta_pos=0.05,
            beta_neg=0.05,
            ep_steps=30,
            settle_mom=0.7,
            step_size_mode="power",
            gate_policy="energy_quantile",
            surprise_metric="mean_ce",
            skip_frac=0.65,
            preconditioner="muon",
            muon_targets="W",
            ns_steps=5,
            muon_lr=0.03,
            muon_mom=0.90,
            muon_nesterov=True,
            adam_lr=3e-3,
            wcap=2.5,
        ),
    }


def verify_local_invariants() -> dict[str, bool]:
    """Quick self-check verifying bit-exact baseline parity & zero-update locality."""
    from egm.structs import make_batch

    rng = np.random.default_rng(7)
    batch_c = make_batch(rng, 16, 16, 32, reprs=(0,))
    batch_p = make_batch(rng, 16, 16, 32, reprs=(1,))

    # 1. Exact baseline parity between ep_baseline and ep_local configured identically
    m1 = EGM(d=16, seed=1, route=True)
    m2 = EGM(d=16, seed=1, route=True)
    t1 = LocalEGMTrainer(m1, preset_configs()["Baseline_EqProp_SGD"])
    t2 = LocalEGMTrainer(m2, preset_configs()["Baseline_EqProp_SGD"].clone(rule="ep_local"))
    t1.train_step(batch_c)
    t2.train_step(batch_c)
    parity_diff = max(float(np.abs(m1.p[k] - m2.p[k]).max()) for k in m1.p)

    # 2. Unused repr(C) factor types remain bit-identical under Muon + EnergyGate on repr(packed)
    m3 = EGM(d=16, seed=1, route=True)
    before = {k: np.array(v).copy() for k, v in m3.p.items()}
    cfg = preset_configs()["Muon_EqProp_Plus_EnergyGate"]
    t3 = LocalEGMTrainer(m3, cfg)
    for _ in range(3):
        t3.train_step(batch_p)
    zero_forgetting = all(
        np.array_equal(m3.p[k][m3.fid[0]], before[k][m3.fid[0]])
        for k in ("W", "b", "V", "c")
    ) and all(
        np.array_equal(m3.p[k][m3.eid[0]], before[k][m3.eid[0]])
        for k in ("Vt", "ct", "Va", "ca")
    )
    return {"ep_baseline_parity_ok": parity_diff < 1e-6, "unused_factor_zero_update_ok": zero_forgetting}


if __name__ == "__main__":
    print(verify_local_invariants())

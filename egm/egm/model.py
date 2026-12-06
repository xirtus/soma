"""Equilibrium Graph Machine (EGM) for struct layout.

Graph
-----
Variable nodes
    h_0 .. h_n   STATE nodes, one per field boundary (R^d). h_0 is clamped to 0.
    y_1 .. y_n   PAD nodes, one per field (R^8 logits).
    tail, align  struct-level output nodes (R^8, R^4 logits).

Typed factors (weights are shared by every instance of a type, so the same
parameters run on a struct of any size)
    FIELD<repr, T>  one factor *type* per (repr, field type), ports
                    (prev: h_{i-1}, next: h_i, pad: y_i)
                    E = 1/2 |h_i - W rho(h_{i-1}) - b|^2
                      + 1/2 |y_i - V rho(h_{i-1}) - c|^2
    END<repr>       ports (state: h_n, tail, align)
                    E = 1/2 |tail - Vt rho(h_n) - ct|^2 + 1/2 |align - Va rho(h_n) - ca|^2

The total energy is the sum of factor energies (a predictive-coding energy).

Inference
---------
Minimise E over the free nodes with the field types clamped.  On a chain that
minimum is E = 0 and is reached exactly by one Gauss-Seidel sweep in port
order (`free_phase`).  This is, plainly, an RNN forward pass.

Learning (no backprop through the graph)
----------------------------------------
Centered ("symmetric") Equilibrium Propagation.  From the free equilibrium,
settle the states by gradient descent on  F = E +/- beta * C  (C = cross
entropy at the output nodes), then update each factor from the contrast of
its own local energy gradient at the two nudged equilibria:

    dtheta_f  ~  ( dE_f/dtheta_f |_{+beta}  -  dE_f/dtheta_f |_{-beta} ) / (2 beta)

Every quantity a factor needs (its prediction errors and the activity of the
node on its prev port) lives on that factor's own ports.  A factor type that
is not instantiated in a graph receives exactly zero update.

Backend: plain array ops only (matmul, gather, concatenate), so `xp` can be
numpy or mlx.core (EGM_BACKEND=mlx).  Both run in CI; see README.
"""
from __future__ import annotations

import os

import numpy as np

from .structs import N_ALIGN, N_PAD, N_REPRS, N_TYPES

BACKEND = os.environ.get("EGM_BACKEND", "numpy")
if BACKEND == "mlx":
    import mlx.core as xp

    # EGM_MLX_DEVICE=cpu|gpu picks the device; default is MLX's own (Metal on a Mac).
    if os.environ.get("EGM_MLX_DEVICE"):
        xp.set_default_device(xp.Device({"cpu": xp.cpu, "gpu": xp.gpu}[os.environ["EGM_MLX_DEVICE"]]))

    def _dt(dtype):
        return getattr(xp, np.dtype(dtype).name)

    def _arr(a):
        """numpy -> mlx keeping the dtype (mx.array alone turns float64 into float32)."""
        a = np.asarray(a)
        return xp.array(a, dtype=_dt(a.dtype))

    def _eval(*a):
        """MLX is lazy: force the settling state each step so the graph stays small."""
        xp.eval(*a)

    def float64_ok():
        """Metal has no float64; MLX only runs it on the CPU device."""
        return xp.default_device() == xp.Device(xp.cpu)
else:
    xp = np

    def _dt(dtype):
        return dtype

    _arr = np.array

    def _eval(*a):
        pass

    def float64_ok():
        return True


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = xp.exp(z)
    return e / e.sum(-1, keepdims=True)


def _onehot(idx, n, dtype):
    return _arr(np.eye(n, dtype=dtype)[np.asarray(idx)])


class EGM:
    def __init__(self, d=64, seed=0, route=True, dtype=np.float32):
        """route=True : one FIELD factor type per (repr, field type) and one END
                        factor per repr (hard routing by type).
        route=False: FIELD factors keyed by field type only; the repr is a
                        clamped node feeding an additive port (U*) on every factor.
        """
        if np.dtype(dtype) == np.float64 and not float64_ok():
            raise ValueError("float64 needs the CPU: Metal has none (set EGM_MLX_DEVICE=cpu or use float32)")
        rng = np.random.default_rng(seed)
        self.d, self.route, self.dtype = d, route, dtype
        nr = N_REPRS if route else 1
        self.fid = np.arange(nr * N_TYPES).reshape(nr, N_TYPES)
        if not route:
            self.fid = np.repeat(self.fid, N_REPRS, 0)
        self.eid = np.arange(N_REPRS) if route else np.zeros(N_REPRS, dtype=np.int64)
        F, E = nr * N_TYPES, nr

        def orth():
            q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            return q

        s = 1.0 / np.sqrt(d)
        p = dict(
            W=np.stack([orth() for _ in range(F)]),
            b=0.1 * rng.standard_normal((F, d)),
            V=s * rng.standard_normal((F, N_PAD, d)),
            c=np.zeros((F, N_PAD)),
            Vt=s * rng.standard_normal((E, N_PAD, d)),
            ct=np.zeros((E, N_PAD)),
            Va=s * rng.standard_normal((E, N_ALIGN, d)),
            ca=np.zeros((E, N_ALIGN)),
            # additive repr port, only used when route=False
            U=np.zeros((N_REPRS, d)),
            Uy=np.zeros((N_REPRS, N_PAD)),
        )
        self.p = {k: _arr(v.astype(dtype)) for k, v in p.items()}
        self._adam = {k: (xp.zeros_like(v), xp.zeros_like(v)) for k, v in self.p.items()}
        self._steps = {k: np.zeros(v.shape[0]) for k, v in self.p.items()}

    def n_params(self):
        skip = () if not self.route else ("U", "Uy")
        return int(sum(np.prod(v.shape) for k, v in self.p.items() if k not in skip))

    def clone_factors(self, src_repr, dst_repr):
        """New rule = new factor types, initialised as copies of existing ones."""
        assert self.route
        for k in ("W", "b", "V", "c"):
            a = np.array(self.p[k])
            a[self.fid[dst_repr]] = a[self.fid[src_repr]]
            self.p[k] = _arr(a)
        for k in ("Vt", "ct", "Va", "ca"):
            a = np.array(self.p[k])
            a[self.eid[dst_repr]] = a[self.eid[src_repr]]
            self.p[k] = _arr(a)

    # ------------------------------------------------------------------ free
    def free_phase(self, batch):
        """Exact minimiser of E with inputs clamped (Gauss-Seidel sweep)."""
        p, dt = self.p, self.dtype
        x, rep = batch["x"], batch["rep"]
        B, T = x.shape
        f = self.fid[rep[:, None], x]  # [B,T] factor type of each FIELD instance
        h = xp.zeros((B, self.d), dtype=_dt(dt))
        H, Y = [h], []
        U, Uy = p["U"][_arr(rep)], p["Uy"][_arr(rep)]
        for t in range(T):
            ft = _arr(f[:, t])
            r = xp.tanh(h)[:, :, None]
            Y.append((p["V"][ft] @ r)[:, :, 0] + p["c"][ft] + Uy)
            h = (p["W"][ft] @ r)[:, :, 0] + p["b"][ft] + U
            H.append(h)
        H = xp.stack(H, 1)  # [B,T+1,d]
        Y = xp.stack(Y, 1)  # [B,T,8]
        sel = _onehot(batch["nf"], T + 1, dt)  # picks h_n for the END factor
        rn = xp.tanh((sel[:, :, None] * H).sum(1))[:, :, None]
        e = _arr(self.eid[rep])
        tail = (p["Vt"][e] @ rn)[:, :, 0] + p["ct"][e]
        align = (p["Va"][e] @ rn)[:, :, 0] + p["ca"][e]
        return dict(H=H, Y=Y, tail=tail, align=align, sel=sel, f=f, e=e)

    def predict(self, batch):
        s = self.free_phase(batch)
        return (np.array(s["Y"]).argmax(-1), np.array(s["tail"]).argmax(-1),
                np.array(s["align"]).argmax(-1))

    # ------------------------------------------------- local energy gradients
    def _segments(self, batch, f):
        """Group FIELD instances by factor type so each type is one matmul."""
        m = batch["mask"].reshape(-1) > 0
        ff = np.where(m, f.reshape(-1), -1)
        perm = np.argsort(ff, kind="stable")
        perm = perm[len(perm) - int(m.sum()):]  # masked instances sort first; drop them
        ids, starts = np.unique(ff[perm], return_index=True)
        ends = list(starts[1:]) + [len(perm)]
        inv = np.zeros(len(ff), dtype=np.int64)
        inv[perm] = np.arange(len(perm))
        # masked instances point at a zero row appended after the real ones
        inv[~m] = len(perm)
        return dict(perm=_arr(perm), inv=_arr(inv),
                    segs=[(int(i), int(a), int(b)) for i, a, b in zip(ids, starts, ends)])

    def _errors(self, batch, st, seg):
        """Prediction errors on every factor, and dE/d(state) for every node."""
        p, dt = self.p, self.dtype
        H, Y = st["H"], st["Y"]
        B, T1, d = H.shape
        T = T1 - 1
        R = xp.tanh(H)
        Rp = R[:, :-1].reshape(B * T, d)[seg["perm"]]  # prev-port activity
        Hn = H[:, 1:].reshape(B * T, d)[seg["perm"]]
        Yn = Y.reshape(B * T, N_PAD)[seg["perm"]]
        repf = _arr(np.repeat(batch["rep"], T))[seg["perm"]]
        eh, ey, back = [], [], []
        for k, a, b in seg["segs"]:
            r = Rp[a:b]
            e_h = Hn[a:b] - (r @ p["W"][k].T + p["b"][k] + p["U"][repf[a:b]])
            e_y = Yn[a:b] - (r @ p["V"][k].T + p["c"][k] + p["Uy"][repf[a:b]])
            eh.append(e_h)
            ey.append(e_y)
            back.append(e_h @ p["W"][k] + e_y @ p["V"][k])
        eh, ey, back = xp.concatenate(eh), xp.concatenate(ey), xp.concatenate(back)

        def unsort(a):
            a = xp.concatenate([a, xp.zeros((1, a.shape[1]), dtype=_dt(dt))])
            return a[seg["inv"]].reshape(B, T, a.shape[1])

        EH, EY, BK = unsort(eh), unsort(ey), unsort(back)
        # END factor
        sel = st["sel"]
        rn = xp.tanh((sel[:, :, None] * H).sum(1))
        Vt, Va = p["Vt"][st["e"]], p["Va"][st["e"]]
        et = st["tail"] - ((Vt @ rn[:, :, None])[:, :, 0] + p["ct"][st["e"]])
        ea = st["align"] - ((Va @ rn[:, :, None])[:, :, 0] + p["ca"][st["e"]])
        bk_end = (et[:, None, :] @ Vt)[:, 0] + (ea[:, None, :] @ Va)[:, 0]
        z = xp.zeros((B, 1, d), dtype=_dt(dt))
        gH = (xp.concatenate([z, EH], 1)
              - (1 - R * R) * (xp.concatenate([BK, z], 1) + sel[:, :, None] * bk_end[:, None, :]))
        return dict(eh=eh, ey=ey, Rp=Rp, repf=repf, EY=EY, et=et, ea=ea, rn=rn, gH=gH)

    def _settle(self, batch, st0, seg, beta, steps, eta, mom=0.0):
        """Heavy-ball gradient descent on F = E + beta*C over the free nodes."""
        dt = self.dtype
        m = _arr(batch["mask"].astype(dt))[:, :, None]
        ty = _onehot(batch["pads"], N_PAD, dt)
        tt = _onehot(batch["tail"], N_PAD, dt)
        ta = _onehot(batch["align"], N_ALIGN, dt)
        st = dict(st0)
        vel = {k: 0.0 for k in ("H", "Y", "tail", "align")}
        for _ in range(steps):
            g = self._errors(batch, st, seg)
            gH = g["gH"]
            # h_0 is clamped
            grad = dict(
                H=xp.concatenate([xp.zeros_like(gH[:, :1]), gH[:, 1:]], 1),
                Y=g["EY"] + beta * (_softmax(st["Y"]) - ty) * m,
                tail=g["et"] + beta * (_softmax(st["tail"]) - tt),
                align=g["ea"] + beta * (_softmax(st["align"]) - ta))
            for k in vel:
                vel[k] = mom * vel[k] - eta * grad[k]
                st[k] = st[k] + vel[k]
            _eval(*vel.values(), *(st[k] for k in vel))
        return st

    def _dE_dtheta(self, batch, st, seg):
        """Local dE_f/dtheta_f for every factor, summed over its instances."""
        p = self.p
        g = self._errors(batch, st, seg)
        out = {k: [xp.zeros_like(v[i]) for i in range(v.shape[0])] for k, v in p.items()}
        for k, a, b in seg["segs"]:
            eh, ey, r = g["eh"][a:b], g["ey"][a:b], g["Rp"][a:b]
            out["W"][k] = -(eh.T @ r)
            out["b"][k] = -eh.sum(0)
            out["V"][k] = -(ey.T @ r)
            out["c"][k] = -ey.sum(0)
        if not self.route:
            oh = _onehot(np.array(g["repf"]), N_REPRS, self.dtype)
            U, Uy = -(oh.T @ g["eh"]), -(oh.T @ g["ey"])
            out["U"] = [U[i] for i in range(N_REPRS)]
            out["Uy"] = [Uy[i] for i in range(N_REPRS)]
        e = np.array(st["e"])
        for i in np.unique(e):
            w = _arr((e == i).astype(self.dtype))[:, None]
            et, ea, rn = g["et"] * w, g["ea"] * w, g["rn"]
            out["Vt"][i] = -(et.T @ rn)
            out["ct"][i] = -et.sum(0)
            out["Va"][i] = -(ea.T @ rn)
            out["ca"][i] = -ea.sum(0)
        return {k: xp.stack(v) for k, v in out.items()}

    # -------------------------------------------------------------------- EP
    def step_size(self):
        """1/L for the settling dynamics, L an upper bound on the curvature of
        E in the states: each STATE node sits on its own prediction error (1)
        plus the errors it feeds through one FIELD or END factor."""
        p = self.p
        nrm = lambda a: float(np.linalg.norm(np.array(a), 2, axis=(-2, -1)).max())
        field = (nrm(p["W"]) + 1.0) ** 2 + nrm(p["V"]) ** 2
        end = 1.0 + nrm(p["Vt"]) ** 2 + nrm(p["Va"]) ** 2
        return 1.0 / max(field, end)

    def ep_gradient(self, batch, beta=0.05, steps=30, eta=None, mom=0.7):
        eta = eta or self.step_size()
        st0 = self.free_phase(batch)
        seg = self._segments(batch, st0["f"])
        B = batch["x"].shape[0]
        gp = self._dE_dtheta(batch, self._settle(batch, st0, seg, +beta, steps, eta, mom), seg)
        gm = self._dE_dtheta(batch, self._settle(batch, st0, seg, -beta, steps, eta, mom), seg)
        return {k: (gp[k] - gm[k]) / (2 * beta * B) for k in gp}

    # ---------------------------------------------------------------- PC-ALM
    def alm_gradient(self, batch, steps=30, rho=1.0, alpha=1.0, eta=None):
        """Augmented-Lagrangian predictive coding (PC-ALM, arXiv 2605.31022)
        adapted to this graph.

        Constraint per FIELD factor: r = h_next - (W rho(h_prev) + b) = 0.
        The output ports carry the loss at full weight (targets clamped, no
        nudging).  Each settling step is one local primal step on the states
        and one local dual step  lam += alpha * r  on each factor's multiplier.
        Weights then move along  -(lam + rho r) (x) rho(h_prev): still a product
        of quantities on the factor's own ports.  At the KKT point this equals
        the backprop gradient.
        """
        p, dt = self.p, self.dtype
        st = self.free_phase(batch)
        seg = self._segments(batch, st["f"])
        eta = eta or self.step_size()
        H = st["H"]
        B, T1, d = H.shape
        T = T1 - 1
        perm, inv, sel, e = seg["perm"], seg["inv"], st["sel"], st["e"]
        repf = _arr(np.repeat(batch["rep"], T))[perm]
        ty = _onehot(batch["pads"], N_PAD, dt).reshape(B * T, N_PAD)[perm]
        tt = _onehot(batch["tail"], N_PAD, dt)
        ta = _onehot(batch["align"], N_ALIGN, dt)
        Vt, Va = p["Vt"][e], p["Va"][e]
        lam = None
        z = xp.zeros((B, 1, d), dtype=_dt(dt))

        def unsort(a):
            a = xp.concatenate([a, xp.zeros((1, a.shape[1]), dtype=_dt(dt))])
            return a[inv].reshape(B, T, a.shape[1])

        for it in range(steps + 1):
            R = xp.tanh(H)
            Rp = R[:, :-1].reshape(B * T, d)[perm]
            Hn = H[:, 1:].reshape(B * T, d)[perm]
            res, dy = [], []
            for k, a, b in seg["segs"]:
                r = Rp[a:b]
                res.append(Hn[a:b] - (r @ p["W"][k].T + p["b"][k] + p["U"][repf[a:b]]))
                dy.append(_softmax(r @ p["V"][k].T + p["c"][k] + p["Uy"][repf[a:b]]) - ty[a:b])
            res, dy = xp.concatenate(res), xp.concatenate(dy)
            lam = xp.zeros_like(res) if lam is None else lam + alpha * res  # dual step
            q = rho * res + lam
            rn = xp.tanh((sel[:, :, None] * H).sum(1))
            d_t = _softmax((Vt @ rn[:, :, None])[:, :, 0] + p["ct"][e]) - tt
            d_a = _softmax((Va @ rn[:, :, None])[:, :, 0] + p["ca"][e]) - ta
            if it == steps:
                break
            back = xp.concatenate([q[a:b] @ p["W"][k] - dy[a:b] @ p["V"][k] for k, a, b in seg["segs"]])
            bk_end = -((d_t[:, None, :] @ Vt)[:, 0] + (d_a[:, None, :] @ Va)[:, 0])
            gH = (xp.concatenate([z, unsort(q)], 1)
                  - (1 - R * R) * (xp.concatenate([unsort(back), z], 1) + sel[:, :, None] * bk_end[:, None, :]))
            H = xp.concatenate([H[:, :1], H[:, 1:] - eta * gH[:, 1:]], 1)  # primal step, h_0 clamped
            _eval(H, lam)

        out = {k: [xp.zeros_like(v[i]) for i in range(v.shape[0])] for k, v in p.items()}
        for k, a, b in seg["segs"]:
            out["W"][k] = -(q[a:b].T @ Rp[a:b]) / B
            out["b"][k] = -q[a:b].sum(0) / B
            out["V"][k] = (dy[a:b].T @ Rp[a:b]) / B
            out["c"][k] = dy[a:b].sum(0) / B
        if not self.route:
            oh = _onehot(np.array(repf), N_REPRS, dt)
            U, Uy = -(oh.T @ q) / B, (oh.T @ dy) / B
            out["U"] = [U[i] for i in range(N_REPRS)]
            out["Uy"] = [Uy[i] for i in range(N_REPRS)]
        en = np.array(e)
        for i in np.unique(en):
            w = _arr((en == i).astype(dt))[:, None]
            out["Vt"][i] = ((d_t * w).T @ rn) / B
            out["ct"][i] = (d_t * w).sum(0) / B
            out["Va"][i] = ((d_a * w).T @ rn) / B
            out["ca"][i] = (d_a * w).sum(0) / B
        return {k: xp.stack(v) for k, v in out.items()}

    def sweep_gradient(self, batch):
        """Port-order error sweep: visit STATE nodes from the END factor back to
        the start and let each one take its local stationarity step once,
            eps_j = rho'(h_j) * (W^T eps_{j+1} + V^T eps_y),
        recording each factor's error as the sweep passes it.  Every step uses
        only quantities on one node's ports, but the visiting order is global,
        and on a DAG this is exactly backprop (tests/test_ep.py).  It is here
        to make that equivalence explicit, not as a new learning rule."""
        p, dt = self.p, self.dtype
        st = self.free_phase(batch)
        H, f, e, sel = st["H"], st["f"], st["e"], st["sel"]
        B, T1, d = H.shape
        T = T1 - 1
        m = _arr(batch["mask"].astype(dt))
        R = xp.tanh(H)
        ey = -(_softmax(st["Y"]) - _onehot(batch["pads"], N_PAD, dt)) * m[:, :, None]
        et = -(_softmax(st["tail"]) - _onehot(batch["tail"], N_PAD, dt))
        ea = -(_softmax(st["align"]) - _onehot(batch["align"], N_ALIGN, dt))
        end = (et[:, None, :] @ p["Vt"][e])[:, 0] + (ea[:, None, :] @ p["Va"][e])[:, 0]
        eh = [None] * T1
        nxt = xp.zeros((B, d), dtype=_dt(dt))
        for j in range(T, 0, -1):
            down = sel[:, j:j + 1] * end
            if j < T:
                fj = _arr(f[:, j])
                down = down + m[:, j:j + 1] * ((nxt[:, None, :] @ p["W"][fj])[:, 0]
                                               + (ey[:, j][:, None, :] @ p["V"][fj])[:, 0])
            nxt = eh[j] = (1 - R[:, j] ** 2) * down
        out = {k: xp.zeros_like(v) for k, v in p.items()}
        g = {k: np.zeros(v.shape, dtype=dt) for k, v in p.items()}
        Rn, EH, EY, fn = np.array(R), np.stack([np.array(x) for x in eh[1:]], 1), np.array(ey), f
        mm = batch["mask"] > 0
        for k in np.unique(fn[mm]):
            w = mm & (fn == k)
            r, a, b = Rn[:, :-1][w], EH[w], EY[w]
            g["W"][k], g["b"][k] = -(a.T @ r) / B, -a.sum(0) / B
            g["V"][k], g["c"][k] = -(b.T @ r) / B, -b.sum(0) / B
        if not self.route:
            for r_ in np.unique(batch["rep"]):
                w = mm & (batch["rep"][:, None] == r_)
                g["U"][r_], g["Uy"][r_] = -EH[w].sum(0) / B, -EY[w].sum(0) / B
        rn = np.tanh((np.array(sel)[:, :, None] * np.array(H)).sum(1))
        en, et_, ea_ = np.array(e), np.array(et), np.array(ea)
        for i in np.unique(en):
            w = en == i
            g["Vt"][i], g["ct"][i] = -(et_[w].T @ rn[w]) / B, -et_[w].sum(0) / B
            g["Va"][i], g["ca"][i] = -(ea_[w].T @ rn[w]) / B, -ea_[w].sum(0) / B
        return {k: _arr(v) for k, v in g.items()}

    def train_step(self, batch, lr=2e-3, rule="ep", wcap=None, **ep):
        """Adam on the EP estimate.  Moments are kept per factor and only
        advance for factors that were instantiated in this batch, so an unused
        factor type really does stay bit-identical."""
        g = {"ep": self.ep_gradient, "alm": self.alm_gradient, "sweep": self.sweep_gradient}[rule](batch, **ep)
        b1, b2 = 0.9, 0.999
        for k in self.p:
            if self.route and k in ("U", "Uy"):
                continue
            gk = g[k]
            n = gk.shape[0]
            touched = np.abs(np.array(gk)).reshape(n, -1).sum(1) > 0
            self._steps[k] = self._steps[k] + touched
            shape = (n,) + (1,) * (gk.ndim - 1)
            on = _arr(touched.astype(self.dtype)).reshape(shape)
            t = _arr(np.maximum(self._steps[k], 1).astype(self.dtype)).reshape(shape)
            m, v = self._adam[k]
            m = on * (b1 * m + (1 - b1) * gk) + (1 - on) * m
            v = on * (b2 * v + (1 - b2) * gk * gk) + (1 - on) * v
            self._adam[k] = (m, v)
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            self.p[k] = self.p[k] - on * lr * mh / (xp.sqrt(vh) + 1e-8)
        if wcap:
            # per-factor spectral cap: keeps the settling problem well conditioned
            W = np.array(self.p["W"])
            sn = np.linalg.norm(W, 2, axis=(1, 2))
            self.p["W"] = _arr((W * np.minimum(1.0, wcap / sn)[:, None, None]).astype(self.dtype))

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
numpy or mlx.core.  Only numpy has been run; see README.
"""
from __future__ import annotations

import os

import numpy as np

from .structs import N_ALIGN, N_PAD, N_REPRS, N_TYPES

if os.environ.get("EGM_BACKEND", "numpy") == "mlx":  # pragma: no cover
    import mlx.core as xp
else:
    xp = np


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = xp.exp(z)
    return e / e.sum(-1, keepdims=True)


def _onehot(idx, n, dtype):
    return xp.array(np.eye(n, dtype=dtype)[np.asarray(idx)])


class EGM:
    def __init__(self, d=64, seed=0, route=True, dtype=np.float32):
        """route=True : one FIELD factor type per (repr, field type) and one END
                        factor per repr (hard routing by type).
        route=False: FIELD factors keyed by field type only; the repr is a
                        clamped node feeding an additive port (U*) on every factor.
        """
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
        self.p = {k: xp.array(v.astype(dtype)) for k, v in p.items()}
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
            self.p[k] = xp.array(a)
        for k in ("Vt", "ct", "Va", "ca"):
            a = np.array(self.p[k])
            a[self.eid[dst_repr]] = a[self.eid[src_repr]]
            self.p[k] = xp.array(a)

    # ------------------------------------------------------------------ free
    def free_phase(self, batch):
        """Exact minimiser of E with inputs clamped (Gauss-Seidel sweep)."""
        p, dt = self.p, self.dtype
        x, rep = batch["x"], batch["rep"]
        B, T = x.shape
        f = self.fid[rep[:, None], x]  # [B,T] factor type of each FIELD instance
        h = xp.zeros((B, self.d), dtype=dt)
        H, Y = [h], []
        U, Uy = p["U"][xp.array(rep)], p["Uy"][xp.array(rep)]
        for t in range(T):
            ft = xp.array(f[:, t])
            r = xp.tanh(h)[:, :, None]
            Y.append((p["V"][ft] @ r)[:, :, 0] + p["c"][ft] + Uy)
            h = (p["W"][ft] @ r)[:, :, 0] + p["b"][ft] + U
            H.append(h)
        H = xp.stack(H, 1)  # [B,T+1,d]
        Y = xp.stack(Y, 1)  # [B,T,8]
        sel = _onehot(batch["nf"], T + 1, dt)  # picks h_n for the END factor
        rn = xp.tanh((sel[:, :, None] * H).sum(1))[:, :, None]
        e = xp.array(self.eid[rep])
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
        return dict(perm=xp.array(perm), inv=xp.array(inv),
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
        repf = xp.array(np.repeat(batch["rep"], T))[seg["perm"]]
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
            a = xp.concatenate([a, xp.zeros((1, a.shape[1]), dtype=dt)])
            return a[seg["inv"]].reshape(B, T, a.shape[1])

        EH, EY, BK = unsort(eh), unsort(ey), unsort(back)
        # END factor
        sel = st["sel"]
        rn = xp.tanh((sel[:, :, None] * H).sum(1))
        Vt, Va = p["Vt"][st["e"]], p["Va"][st["e"]]
        et = st["tail"] - ((Vt @ rn[:, :, None])[:, :, 0] + p["ct"][st["e"]])
        ea = st["align"] - ((Va @ rn[:, :, None])[:, :, 0] + p["ca"][st["e"]])
        bk_end = (et[:, None, :] @ Vt)[:, 0] + (ea[:, None, :] @ Va)[:, 0]
        z = xp.zeros((B, 1, d), dtype=dt)
        gH = (xp.concatenate([z, EH], 1)
              - (1 - R * R) * (xp.concatenate([BK, z], 1) + sel[:, :, None] * bk_end[:, None, :]))
        return dict(eh=eh, ey=ey, Rp=Rp, repf=repf, EY=EY, et=et, ea=ea, rn=rn, gH=gH)

    def _settle(self, batch, st0, seg, beta, steps, eta, mom=0.0):
        """Heavy-ball gradient descent on F = E + beta*C over the free nodes."""
        dt = self.dtype
        m = xp.array(batch["mask"].astype(dt))[:, :, None]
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
            w = xp.array((e == i).astype(self.dtype))[:, None]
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

    def train_step(self, batch, lr=2e-3, **ep):
        """Adam on the EP estimate.  Moments are kept per factor and only
        advance for factors that were instantiated in this batch, so an unused
        factor type really does stay bit-identical."""
        g = self.ep_gradient(batch, **ep)
        b1, b2 = 0.9, 0.999
        for k in self.p:
            if self.route and k in ("U", "Uy"):
                continue
            gk = g[k]
            n = gk.shape[0]
            touched = np.abs(np.array(gk)).reshape(n, -1).sum(1) > 0
            self._steps[k] = self._steps[k] + touched
            shape = (n,) + (1,) * (gk.ndim - 1)
            on = xp.array(touched.astype(self.dtype)).reshape(shape)
            t = xp.array(np.maximum(self._steps[k], 1).astype(self.dtype)).reshape(shape)
            m, v = self._adam[k]
            m = on * (b1 * m + (1 - b1) * gk) + (1 - on) * m
            v = on * (b2 * v + (1 - b2) * gk * gk) + (1 - on) * v
            self._adam[k] = (m, v)
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            self.p[k] = self.p[k] - on * lr * mh / (xp.sqrt(vh) + 1e-8)

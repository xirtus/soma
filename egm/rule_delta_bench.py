#!/usr/bin/env python3
"""How fast can a routed EGM pick up a new rule?

Phase A trains repr(C) factors (port-order sweep, i.e. backprop-equivalent, so
the comparison is not confounded by EP's gradient quality).  Phase B then
teaches packed + packed(2) with the repr(C) factors untouched, comparing

  clone      new FIELD<repr,type> factors = full copies of the repr(C) ones
  lowrank-r  new factor = frozen repr(C) core + rank-r delta on W and V
             (plus free biases and END factor)

Reports packed(2) whole-struct exact match on 16-32B after k steps, and on
64-128B at the end.
"""
import argparse
import json

import numpy as np

from egm.model import EGM
from egm.structs import make_batch, score

KS = (0, 10, 30, 100, 300, 1000)


class Adam:
    def __init__(self, lr):
        self.lr, self.s = lr, {}

    def step(self, key, x, g):
        m, v, t = self.s.get(key, (0.0, 0.0, 0))
        m, v, t = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g, t + 1
        self.s[key] = (m, v, t)
        return x - self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)


def ev(egm, rng_seed, rid, lo, hi, n=1000):
    rng = np.random.default_rng(rng_seed)
    out = []
    for _ in range(n // 250):
        b = make_batch(rng, 250, lo, hi, reprs=(rid,))
        out.append(score(b, *egm.predict(b))["struct_exact"])
    return float(np.mean(out))


def phase_b(egm, mode, rank, lr, seed, steps):
    egm.clone_factors(0, 1)
    egm.clone_factors(0, 2)
    rng = np.random.default_rng(1000 + seed)
    new_f = np.concatenate([egm.fid[1], egm.fid[2]])
    new_e = np.array([egm.eid[1], egm.eid[2]])
    opt = Adam(lr)
    core = {k: egm.p[k].copy() for k in ("W", "V")}
    if mode == "lowrank":
        lr_p = {}
        for k in ("W", "V"):
            o, d = core[k].shape[1:]
            lr_p[k] = (np.zeros((len(new_f), o, rank), np.float32),
                       (rng.standard_normal((len(new_f), rank, d)) / np.sqrt(d)).astype(np.float32))
    curve = {}
    for i in range(steps + 1):
        if i in KS:
            curve[i] = ev(egm, 77, 2, 16, 32)
        if i == steps:
            break
        g = egm.sweep_gradient(make_batch(rng, 64, 16, 32, reprs=(1, 2)))
        for k in ("b", "c"):
            egm.p[k][new_f] = opt.step(k, egm.p[k][new_f], g[k][new_f])
        for k in ("Vt", "ct", "Va", "ca"):
            egm.p[k][new_e] = opt.step(k, egm.p[k][new_e], g[k][new_e])
        for k in ("W", "V"):
            gk = g[k][new_f]
            if mode == "clone":
                egm.p[k][new_f] = opt.step(k, egm.p[k][new_f], gk)
            else:
                A, Bm = lr_p[k]
                gA, gB = gk @ Bm.transpose(0, 2, 1), A.transpose(0, 2, 1) @ gk
                lr_p[k] = (opt.step(k + "A", A, gA), opt.step(k + "B", Bm, gB))
                egm.p[k][new_f] = core[k][new_f] + lr_p[k][0] @ lr_p[k][1]
    n_new = (sum(a.size + b.size for a, b in lr_p.values()) if mode == "lowrank"
             else sum(core[k][new_f].size for k in ("W", "V")))
    return dict(curve=curve, packed2_ood=ev(egm, 78, 2, 64, 128), packed_ood=ev(egm, 79, 1, 64, 128),
                new_matrix_params=int(n_new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps-a", type=int, default=3000)
    ap.add_argument("--out", default="results/round2/rule_delta.json")
    args = ap.parse_args()
    variants = [("clone", 0, 2e-3), ("clone", 0, 1e-2), ("lowrank", 2, 1e-2), ("lowrank", 8, 1e-2)]
    res = {}
    for seed in range(args.seeds):
        base = EGM(d=64, seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(args.steps_a):
            base.train_step(make_batch(rng, 64, 16, 32), rule="sweep")
        c_before = (ev(base, 80, 0, 16, 32), ev(base, 81, 0, 64, 128))
        for mode, rank, lr in variants:
            egm = EGM(d=64, seed=seed)
            egm.p = {k: np.array(v).copy() for k, v in base.p.items()}
            r = phase_b(egm, mode, rank, lr, seed, max(KS))
            r["C_before"], r["C_after"] = c_before, (ev(egm, 80, 0, 16, 32), ev(egm, 81, 0, 64, 128))
            name = f"{mode}{'-r%d' % rank if rank else ''} lr={lr:g}"
            res.setdefault(name, []).append(r)
            print(seed, name, r["curve"], "ood", r["packed2_ood"], "C", r["C_before"], r["C_after"], flush=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

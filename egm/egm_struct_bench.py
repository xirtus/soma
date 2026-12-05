#!/usr/bin/env python3
"""EGM struct-layout benchmark.

Experiment 1 (size generalisation)
    Train every model on #[repr(C)] structs of 16-32 bytes, test zero-shot on
    33-63 and 64-128 byte structs.

Experiment 2 (new rule without forgetting)
    Continue training each phase-1 model on #[repr(packed)] and
    #[repr(packed(2))] structs only (16-32 bytes, no replay of repr(C)), then
    re-test repr(C) and test the new rules, including at 64-128 bytes.

Every model sees the same training batches in the same order.

    python egm_struct_bench.py                 # full run, 3 seeds
    python egm_struct_bench.py --quick         # smoke test
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from egm.baselines import (EGMBackprop, GRUBaseline, MLPBaseline, TransformerBaseline,
                           loss_fn, predict, to_torch)
from egm.model import EGM
from egm.structs import make_batch, score

BUCKETS = {"16-32B (train dist)": (16, 32), "33-63B": (33, 63), "64-128B": (64, 128)}
EP = dict(beta=0.05, steps=30, mom=0.7)
RULE = dict(rule="ep", wcap=None)  # local learning rule for the EGM rows: ep | alm | sweep


class TorchRunner:
    def __init__(self, model, lr):
        self.model, self.opt = model, torch.optim.Adam(model.parameters(), lr=lr)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def step(self, batch):
        self.opt.zero_grad()
        loss_fn(self.model, to_torch(batch)).backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.opt.step()

    def predict(self, batch):
        return predict(self.model, batch)

    def new_rule(self):
        pass


class EGMRunner:
    def __init__(self, egm, lr):
        self.egm, self.lr = egm, lr

    def n_params(self):
        return self.egm.n_params()

    def step(self, batch):
        kw = EP if RULE["rule"] == "ep" else {} if RULE["rule"] == "sweep" else {"steps": EP["steps"]}
        self.egm.train_step(batch, lr=self.lr, rule=RULE["rule"], wcap=RULE["wcap"], **kw)

    def predict(self, batch):
        return self.egm.predict(batch)

    def new_rule(self):
        # A new rule is a new set of factor types, cloned from the repr(C) ones.
        if self.egm.route:
            self.egm.clone_factors(0, 1)
            self.egm.clone_factors(0, 2)


class EGMBackpropRunner(TorchRunner):
    def step(self, batch):
        super().step(batch)
        if RULE["wcap"]:  # same per-factor spectral cap as the local rules get
            with torch.no_grad():
                sn = torch.linalg.matrix_norm(self.model.W, 2)
                self.model.W.mul_(torch.clamp(RULE["wcap"] / sn, max=1.0)[:, None, None])

    def new_rule(self):
        # fresh Adam moments, otherwise stale momentum keeps moving the
        # repr(C) factors even though their gradient is exactly zero
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.opt.param_groups[0]["lr"])
        with torch.no_grad():
            m = self.model
            for dst in (1, 2):
                for k in ("W", "b", "V", "c"):
                    getattr(m, k)[m.fid[dst]] = getattr(m, k)[m.fid[0]]
                for k in ("Vt", "ct", "Va", "ca"):
                    getattr(m, k)[m.eid[dst]] = getattr(m, k)[m.eid[0]]


def build(name, seed, d):
    torch.manual_seed(seed)
    if name == "EGM (EP, routed factors)":
        return EGMRunner(EGM(d=d, seed=seed, route=True), 2e-3)
    if name == "EGM (EP, shared factors + repr port)":
        return EGMRunner(EGM(d=d, seed=seed, route=False), 2e-3)
    if name == "EGM graph, backprop (ablation)":
        return EGMBackpropRunner(EGMBackprop(EGM(d=d, seed=seed, route=True)), 2e-3)
    if name == "GRU (backprop)":
        return TorchRunner(GRUBaseline(d), 2e-3)
    if name == "Transformer, learned pos (backprop)":
        return TorchRunner(TransformerBaseline(d, pos="learned"), 1e-3)
    if name == "Transformer, no pos (backprop)":
        return TorchRunner(TransformerBaseline(d, pos="none"), 1e-3)
    if name == "MLP (backprop)":
        return TorchRunner(MLPBaseline(), 1e-3)
    raise KeyError(name)


MODELS = [
    "EGM (EP, routed factors)",
    "EGM (EP, shared factors + repr port)",
    "EGM graph, backprop (ablation)",
    "GRU (backprop)",
    "Transformer, learned pos (backprop)",
    "Transformer, no pos (backprop)",
    "MLP (backprop)",
]


def evaluate(runner, evalsets):
    out = {}
    for key, batches in evalsets.items():
        ms = [score(b, *runner.predict(b)) for b in batches]
        out[key] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    return out


def make_evalsets(seed, n_eval):
    rng = np.random.default_rng(10_000 + seed)
    sets = {}
    for rname, rid in [("C", 0), ("packed", 1), ("packed(2)", 2)]:
        for bname, (lo, hi) in BUCKETS.items():
            sets[f"{rname} | {bname}"] = [make_batch(rng, 250, lo, hi, reprs=(rid,))
                                          for _ in range(n_eval // 250)]
    return sets


def run_seed(seed, args, models):
    evalsets = make_evalsets(seed, args.n_eval)
    res = {}
    for name in models:
        t0 = time.time()
        runner = build(name, seed, args.d)
        # identical batch stream for every model
        rng = np.random.default_rng(seed)
        for _ in range(args.steps_a):
            runner.step(make_batch(rng, args.batch, 16, 32, reprs=(0,)))
        after_a = evaluate(runner, {k: v for k, v in evalsets.items() if k.startswith("C ")})
        t_a = time.time() - t0
        runner.new_rule()
        curve = []
        probe = {k: evalsets[k] for k in ("packed(2) | 16-32B (train dist)",)}
        for i in range(args.steps_b):
            if i in (0, 10, 30, 100, 300):
                curve.append((i, evaluate(runner, probe)["packed(2) | 16-32B (train dist)"]["struct_exact"]))
            runner.step(make_batch(rng, args.batch, 16, 32, reprs=(1, 2)))
        after_b = evaluate(runner, evalsets)
        res[name] = dict(params=runner.n_params(), after_a=after_a, after_b=after_b,
                         packed2_curve=curve, sec_a=t_a, sec_total=time.time() - t0)
        c = "C | 64-128B"
        print(f"[seed {seed}] {name:38s} A: id={after_a['C | 16-32B (train dist)']['struct_exact']:.3f} "
              f"ood={after_a[c]['struct_exact']:.3f} | B: C-ood={after_b[c]['struct_exact']:.3f} "
              f"packed2-ood={after_b['packed(2) | 64-128B']['struct_exact']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps-a", type=int, default=3000)
    ap.add_argument("--steps-b", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--ep-steps", type=int, default=EP["steps"], help="settling steps per nudged phase")
    ap.add_argument("--rule", default="ep", choices=["ep", "alm", "sweep"])
    ap.add_argument("--wcap", type=float, default=None, help="spectral-norm cap on FIELD factor W")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on model names")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.steps_a, args.steps_b, args.n_eval = 1, 300, 100, 500
    EP["steps"] = args.ep_steps
    RULE.update(rule=args.rule, wcap=args.wcap)
    torch.set_num_threads(1)
    models = [m for m in MODELS if not args.only or args.only in m]
    out = dict(config=vars(args), ep=EP, seeds={})
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        out["seeds"][seed] = run_seed(seed, args, models)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

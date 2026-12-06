#!/usr/bin/env python3
"""Nested-struct benchmark: tree EGM (one sweep forward, one back) vs BiGRU.

Train: outer structs of 16-48 bytes, nesting depth <= 1.
Test : same distribution; 64-128 bytes depth <= 1; 64-128 bytes depth exactly 2
       (a nested struct inside a nested struct, never seen in training).
Also records training steps and seconds until the model first reaches 99%
whole-struct exact match in distribution (the "how fast does a verified
example stream turn into competence" number).
"""
import argparse
import json
import time

import numpy as np
import torch

from egm.nested import sample_nested
from egm.tree_alm import alm_step
from egm.tree import BiGRU, TreeEGM, flatten, seq_loss_and_correct, tokenize, tree_loss_and_correct

SETS = {"16-48B depth<=1 (train dist)": dict(lo=16, hi=48, max_depth=1),
        "64-128B depth<=1": dict(lo=64, hi=128, max_depth=1),
        "64-128B depth=2": dict(lo=64, hi=128, max_depth=2, exact_depth=2)}


def run(name, seed, args, evalsets):
    torch.manual_seed(seed)
    if name.startswith("Tree EGM"):
        model, prep, lf = TreeEGM(args.d, args.m), flatten, tree_loss_and_correct
    else:
        model, prep, lf = BiGRU(args.d), (lambda s: (tokenize(s), len(s))), seq_loss_and_correct
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    @torch.no_grad()
    def ev(key):
        return float(np.mean([lf(model, *prep(b))[1].float().mean().item() for b in evalsets[key]]))

    rng = np.random.default_rng(seed)
    train_sec, to99, curve = 0.0, None, []
    for step in range(1, args.steps + 1):
        batch = [sample_nested(rng, **SETS["16-48B depth<=1 (train dist)"]) for _ in range(args.batch)]
        t0 = time.time()
        if "PC-ALM" in name:  # local learning: settle nodes and multipliers, no backprop through the graph
            alm_step(model, opt, *prep(batch), steps=args.alm_steps, rho=args.alm_rho, alpha=args.alm_alpha,
                     mom=args.alm_mom, eta_u=args.alm_eta_u, cap_outputs=args.cap_outputs)
        else:
            loss, _ = lf(model, *prep(batch))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if hasattr(model, "cap"):
                model.cap(outputs=args.cap_outputs)
        train_sec += time.time() - t0
        if step % 100 == 0:
            acc = ev("16-48B depth<=1 (train dist)")
            curve.append((step, acc))
            if to99 is None and acc >= 0.99:
                to99 = dict(steps=step, examples=step * args.batch, seconds=round(train_sec, 1))
    res = dict(params=sum(p.numel() for p in model.parameters()), final={k: ev(k) for k in SETS},
               to99=to99, curve=curve, train_sec=round(train_sec, 1))
    print(f"[seed {seed}] {name:28s} " + " ".join(f"{v:.3f}" for v in res["final"].values())
          + f" | to99={to99} | {train_sec:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--m", type=int, default=16, help="soft field types a nested struct can present as")
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--only", default="Tree EGM (sweep),BiGRU (backprop)",
                    help="comma list; add 'Tree EGM (PC-ALM)' for local learning")
    ap.add_argument("--alm-steps", type=int, default=30)
    ap.add_argument("--alm-rho", type=float, default=1.0)
    ap.add_argument("--alm-alpha", type=float, default=1.0)
    ap.add_argument("--alm-mom", type=float, default=0.0)
    ap.add_argument("--alm-eta-u", type=float, default=1.0, help="step of summary nodes relative to state nodes")
    ap.add_argument("--cap-outputs", action="store_true", help="spectral cap on output maps and END too")
    ap.add_argument("--out", default="results/round3/nested.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = {}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        er = np.random.default_rng(10_000 + seed)
        evalsets = {k: [[sample_nested(er, **kw) for _ in range(250)] for _ in range(args.n_eval // 250)]
                    for k, kw in SETS.items()}
        out[seed] = {n: run(n, seed, args, evalsets) for n in args.only.split(",")}
        json.dump(dict(config=vars(args), seeds=out), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

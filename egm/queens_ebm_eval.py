#!/usr/bin/env python3
"""Evaluate a QueensEBM checkpoint across board sizes and settling budgets."""
import argparse
import json

import numpy as np
import torch

from egm.queens import all_solutions, make_puzzles
from egm.queens_ebm import QueensEBM, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--sizes", default="10,12,14,16")
    ap.add_argument("--budgets", default="24,48,96,192")
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--pool", default="sum", choices=["sum", "top2"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model = QueensEBM(args.d, pool=args.pool)
    model.load_state_dict(torch.load(args.ckpt))
    rng = np.random.default_rng(12345)  # fresh puzzles; larger boards are never seen in training
    res = {}
    for n in [int(x) for x in args.sizes.split(",")]:
        ss = [all_solutions(n, limit=1, rng=rng)[0] for _ in range(args.n_test // 3 + 1)]
        p = torch.as_tensor(make_puzzles(ss, 3, rng)[: args.n_test])
        for b in [int(x) for x in args.budgets.split(",")]:
            r = evaluate(model, p, n, b, args.samples if b == 96 else 1)
            res[f"{n}x{n} | {b} steps"] = r
            print(n, b, {k: round(v, 3) for k, v in r.items()}, flush=True)
    if args.out:
        json.dump(dict(config=vars(args), results=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

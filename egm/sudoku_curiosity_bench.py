#!/usr/bin/env python3
"""Checker-driven restarts on Sudoku-hard: plain restarts vs a curiosity term
that pushes each new restart away from answers the rule checker already
rejected (see egm.sudoku_ebm.solve_restarts)."""
import argparse
import json
import time

import torch

from egm.sudoku_ebm import SudokuEBM, load_csv, solve_restarts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--givens", default="17,18,19,20")
    ap.add_argument("--per-givens", type=int, default=50)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--etas", default="0,0.5,2,8")
    ap.add_argument("--where", default="all,broken")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = SudokuEBM()
    model.load_state_dict(torch.load(args.ckpt))
    clue, ans = load_csv(f"{args.data}/test.csv")
    g = (clue != 0).sum(1)
    idx = torch.cat([torch.nonzero(g == int(k))[:, 0][: args.per_givens] for k in args.givens.split(",")])
    clue, ans = clue[idx], ans[idx]
    res = {}
    for eta in [float(x) for x in args.etas.split(",")]:
        for where in (args.where.split(",") if eta else ["all"]):
            t0 = time.time()
            pred, used = solve_restarts(model, clue, args.steps, args.samples, eta, where)
            r = dict(solved=(pred == ans).all(1).float().mean().item(), mean_restarts=used.float().mean().item(),
                     sec=time.time() - t0)
            res[f"eta={eta} {where}"] = r
            print(f"eta={eta} {where}", {k: round(v, 3) for k, v in r.items()}, flush=True)
            if args.out:
                json.dump(dict(config=vars(args), n=len(clue), results=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

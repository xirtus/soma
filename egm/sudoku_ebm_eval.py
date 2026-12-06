#!/usr/bin/env python3
"""Evaluate a SudokuEBM checkpoint on the sudoku-hard test split.

Reports whole-puzzle exact match overall and by number of givens (17..34).
"""
import argparse
import json

import torch

from egm.sudoku_ebm import SudokuEBM, evaluate, load_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--m", type=int, default=96)
    ap.add_argument("--budgets", default="64,128,256")
    ap.add_argument("--samples", type=int, default=1, help="restarts, used at the last budget only")
    ap.add_argument("--per-givens", type=int, default=None, help="puzzles per givens count (default all)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = SudokuEBM(args.d, args.m)
    model.load_state_dict(torch.load(args.ckpt))
    clue, ans = load_csv(f"{args.data}/test.csv")
    givens = (clue != 0).sum(1)
    res = {}
    budgets = [int(x) for x in args.budgets.split(",")]
    for b in budgets:
        samples = args.samples if b == budgets[-1] else 1
        rows, n = {}, 0
        tot = dict(single=0.0, energy_pick=0.0, verifier_pick=0.0, cell=0.0)
        for g in sorted(givens.unique().tolist()):
            idx = torch.nonzero(givens == g)[:, 0][: args.per_givens]
            r = evaluate(model, clue[idx], ans[idx], b, samples)
            rows[g] = r
            n += len(idx)
            for k in tot:
                tot[k] += r[k] * len(idx)
            print(b, "givens", g, len(idx), {k: round(v, 3) for k, v in r.items()}, flush=True)
        res[f"{b} steps x{samples}"] = dict(n=n, overall={k: v / n for k, v in tot.items()}, by_givens=rows)
        print(b, "OVERALL", n, {k: round(v / n, 4) for k, v in tot.items()}, flush=True)
    if args.out:
        json.dump(dict(config=vars(args), results=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

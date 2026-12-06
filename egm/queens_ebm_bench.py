#!/usr/bin/env python3
"""N-Queens with learned factor energies (v3). Train 10x10, test larger boards."""
import argparse
import json
import time

import numpy as np
import torch

from egm.queens import all_solutions, make_puzzles, orbit_key, to_board
from egm.queens_ebm import QueensEBM, evaluate, train_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--settle", type=int, default=24)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--sizes", default="10,12,14,16")
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=None, help="stop training after this long")
    ap.add_argument("--train-sizes", default="10")
    ap.add_argument("--select-size", type=int, default=12, help="board size used to pick the checkpoint")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pool", default="sum", choices=["sum", "top2"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fix-alpha", action="store_true", help="do not learn the settling step size")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_sizes = [int(x) for x in args.train_sizes.split(",")]
    train_p, sols, tests = {}, {}, {}
    for n in train_sizes:  # every training size gets its own symmetry-orbit split
        all_s = all_solutions(n)
        orbits = sorted({orbit_key(s) for s in all_s})
        held = set(rng.permutation(len(orbits))[: len(orbits) * 15 // 100].tolist())
        okey = {o: i for i, o in enumerate(orbits)}
        train_p[n] = make_puzzles([s for s in all_s if okey[orbit_key(s)] not in held], 24, rng)
        sols[n] = torch.as_tensor(np.stack([to_board(s).reshape(-1) for s in all_s]))
        if n == 10:
            tests[10] = make_puzzles([s for s in all_s if okey[orbit_key(s)] in held], 24, rng)[: args.n_test]
    for n in [int(x) for x in args.sizes.split(",") if int(x) != 10]:
        ss = [all_solutions(n, limit=1, rng=rng)[0] for _ in range(args.n_test // 3 + 1)]
        tests[n] = make_puzzles(ss, 3, rng)[: args.n_test]
    # checkpoint selection set: a larger board than any trained on, own puzzle sample
    vs = [all_solutions(args.select_size, limit=1, rng=rng)[0] for _ in range(40)]
    val_p = torch.as_tensor(make_puzzles(vs, 3, rng)[:100])
    model = QueensEBM(args.d, pool=args.pool)
    ema = QueensEBM(args.d, pool=args.pool)  # averaged weights, used for evaluation
    ema.load_state_dict(model.state_dict())
    model.alpha.requires_grad_(not args.fix_alpha)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print("params", n_params, "train puzzles", {n: len(p) for n, p in train_p.items()}, flush=True)
    best = -1.0
    t0, curve = time.time(), []
    for step in range(1, args.steps + 1):
        n = train_sizes[int(rng.integers(len(train_sizes)))]
        clue = torch.as_tensor(train_p[n][rng.integers(len(train_p[n]), size=args.batch)])
        loss = train_step(model, opt, clue, sols[n], n)
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
        if args.minutes:  # linear learning-rate decay over the time budget
            for gr in opt.param_groups:
                gr["lr"] = args.lr * max(0.05, 1 - (time.time() - t0) / (60 * args.minutes))
        if step % 250 == 0:
            r = evaluate(ema, val_p, args.select_size, 2 * args.settle)["single"]
            curve.append((step, r, loss))
            if r > best and args.ckpt:
                best = r
                torch.save(ema.state_dict(), args.ckpt)
            print(f"step {step} loss {loss:.4f} {args.select_size}x{args.select_size} val single={r:.3f} "
                  f"best={best:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if args.minutes and time.time() - t0 > 60 * args.minutes:
            break
    if args.ckpt:
        ema.load_state_dict(torch.load(args.ckpt))  # the selected checkpoint
    res = {}
    for n, p in tests.items():
        res[n] = evaluate(ema, torch.as_tensor(p), n, int(args.settle * n / 10), args.samples)
        print(n, {k: round(v, 3) for k, v in res[n].items()}, flush=True)
    if args.out:
        json.dump(dict(config=vars(args), params=n_params, steps_done=step, curve=curve, results=res,
                       train_sec=time.time() - t0), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

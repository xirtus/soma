#!/usr/bin/env python3
"""Sudoku-hard (Palm et al. 2018 split) with learned factor energies.

Baseline to compare with: Circular Predictive Coding (arXiv 2611.27610),
85.7% single view / 99.3% with 1024 views, whole-puzzle exact, 105k params.
"""
import argparse
import json
import time

import numpy as np
import torch

from egm.sudoku_ebm import SudokuEBM, augment, contrastive_step, evaluate, load_csv, train_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train.csv / valid.csv / test.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--m", type=int, default=96)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--seg-steps", type=int, default=4)
    ap.add_argument("--settle", type=int, default=64, help="settling steps for validation")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=1, help="restarts at validation (for energy/checker pick)")
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--contrast", type=float, default=0.0,
                    help="weight of the verifier-shaped contrastive step after each supervised step (0 = off)")
    ap.add_argument("--contrast-k", type=int, default=4)
    ap.add_argument("--init", default=None, help="checkpoint to continue from")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tr_c, tr_a = load_csv(f"{args.data}/train.csv")
    va_c, va_a = load_csv(f"{args.data}/valid.csv", limit=args.n_val)
    model, ema = SudokuEBM(args.d, args.m), SudokuEBM(args.d, args.m)
    if args.init:
        model.load_state_dict(torch.load(args.init))
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    opt_c = torch.optim.Adam(model.parameters(), lr=args.lr * args.contrast) if args.contrast else None
    n_params = sum(p.numel() for p in model.parameters())
    print("params", n_params, "train", len(tr_c), flush=True)
    best, t0, curve, step = -1.0, time.time(), [], 0
    while time.time() - t0 < 60 * args.minutes:
        step += 1
        i = torch.as_tensor(rng.integers(len(tr_c), size=args.batch))
        clue, ans = augment(tr_c[i], tr_a[i], rng)
        loss = train_step(model, opt, clue, ans, args.segments, args.seg_steps)
        if args.contrast:
            # own optimizer: Adam is scale-free, so the weight has to act on the step size
            closs, pairs = contrastive_step(model, opt_c, clue[: max(8, args.batch // args.contrast_k)],
                                            args.contrast_k)
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
        for gr in opt.param_groups:  # linear decay over the time budget
            gr["lr"] = args.lr * max(0.05, 1 - (time.time() - t0) / (60 * args.minutes))
        if step % args.val_every == 0:
            r = evaluate(ema, va_c, va_a, args.settle, samples=args.val_samples)
            score = r["single"] + 1e-3 * r["cell"]  # cell accuracy breaks ties early on
            curve.append((step, time.time() - t0, loss, r["single"], r["cell"], r["energy_pick"], r["verifier_pick"]))
            if score > best and args.ckpt:
                best = score
                torch.save(ema.state_dict(), args.ckpt)
            print(f"step {step} loss {loss:.4f} val puzzle={r['single']:.3f} cell={r['cell']:.3f} "
                  f"epick={r['energy_pick']:.3f} vpick={r['verifier_pick']:.3f} "
                  f"alpha={model.alpha.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    if args.out:
        json.dump(dict(config=vars(args), params=n_params, steps_done=step, curve=curve,
                       train_sec=time.time() - t0), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

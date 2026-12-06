#!/usr/bin/env python3
"""N-Queens size transfer: train on 10x10, test zero-shot on larger boards."""
import argparse
import json
import time

import numpy as np
import torch

from egm.queens import (QueensEGM, all_solutions, bptt_step, ep_step, is_valid, make_puzzles,
                        orbit_key, to_board)


@torch.no_grad()
def evaluate(model, puzzles, n, sweeps, noise, samples=1):
    """Single pass, and best-of-`samples` chosen by lowest energy (no verifier)."""
    clue = torch.as_tensor(puzzles)
    gen = torch.Generator().manual_seed(0)
    best_e, best_ok, any_ok = None, None, torch.zeros(len(clue), dtype=torch.bool)
    for i in range(samples):
        s = model.settle(clue, n, sweeps, noise, gen)
        ok = is_valid((s["y"] > 0.5).float(), clue, n)
        e = model.energy(s, clue, n)
        if i == 0:
            first, best_e, best_ok = ok.clone(), e, ok.clone()
        else:
            better = e < best_e
            best_e, best_ok = torch.where(better, e, best_e), torch.where(better, ok, best_ok)
        any_ok |= ok
    return dict(single=first.float().mean().item(), energy_pick=best_ok.float().mean().item(),
                verifier_pick=any_ok.float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="ep", choices=["ep", "bptt"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=60)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--sizes", default="10,12,14,16")
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    sols10 = all_solutions(10)
    orbits = sorted({orbit_key(s) for s in sols10})
    held = set(rng.permutation(len(orbits))[: len(orbits) * 15 // 100].tolist())
    okey = {o: i for i, o in enumerate(orbits)}
    train_s = [s for s in sols10 if okey[orbit_key(s)] not in held]
    test_s = [s for s in sols10 if okey[orbit_key(s)] in held]
    train_p = make_puzzles(train_s, 24, rng)
    tests = {10: make_puzzles(test_s, 24, rng)[: args.n_test]}
    for n in [int(x) for x in args.sizes.split(",") if int(x) != 10]:
        ss = [all_solutions(n, limit=1, rng=rng)[0] for _ in range(args.n_test // 3 + 1)]
        tests[n] = make_puzzles(ss, 3, rng)[: args.n_test]
    sols = torch.as_tensor(np.stack([to_board(s).reshape(-1) for s in sols10]))
    print(f"train puzzles {len(train_p)}, test " + str({n: len(p) for n, p in tests.items()}), flush=True)

    model = QueensEGM(args.d)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    t0, curve = time.time(), []
    for step in range(1, args.steps + 1):
        clue = torch.as_tensor(train_p[rng.integers(len(train_p), size=64)])
        if args.rule == "ep":
            ep_step(model, opt, clue, sols, 10, args.sweeps, beta=args.beta, noise=args.noise)
        else:
            bptt_step(model, opt, clue, sols, 10, args.sweeps, noise=args.noise)
        if step % 250 == 0:
            r = evaluate(model, tests[10][:200], 10, args.sweeps, args.noise)
            curve.append((step, r["single"]))
            print(f"step {step} 10x10 single={r['single']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for n, p in tests.items():
        sw = int(args.sweeps * n / 10)  # settle longer on bigger boards
        res[n] = evaluate(model, p, n, sw, args.noise, args.samples)
        print(n, {k: round(v, 3) for k, v in res[n].items()}, flush=True)
    if args.out:
        json.dump(dict(config=vars(args), params=sum(p.numel() for p in model.parameters()),
                       curve=curve, results=res, train_sec=time.time() - t0), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Two-way inference: run the layout model backwards.

Task: a #[repr(C)] struct with k field types hidden.  Observed: the padding
before every field, the tail padding and the alignment.  Find types for the
hidden fields.  Any answer that reproduces the observed layout exactly under
the real rules counts (checked by the verifier, egm.structs.layout), since
several answers can be consistent.

Methods
  EGM + settling     chain EGM trained ONLY on the forward task (types ->
                     layout).  Clamp the observed outputs, then settle the
                     hidden types by coordinate descent on the energy (the
                     summed output-port energy after a forward sweep), with
                     random restarts.  No inverse training at all.
  GRU + settling     same search, driven by a forward-trained causal GRU's
                     negative log-likelihood.  Shows what the search owes to
                     the model behind it.
  BiGRU (inverse)    bidirectional GRU trained directly on the inverse task
                     (same 16-32B training sizes), one shot, no search.
  random             uniform random types (floor).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from egm.baselines import GRUBaseline, loss_fn, to_torch
from egm.model import EGM
from egm.structs import N_ALIGN, N_PAD, N_TYPES, layout, make_batch

BUCKETS = {"16-32B": (16, 32), "64-128B": (64, 128)}


def _nll(pad, tail, align, b):
    """[N] energy of the clamped observations given logits."""
    def ce(z, y):
        z = z - z.max(-1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        return -np.take_along_axis(lp, y[..., None], -1)[..., 0]
    return (ce(pad, b["pads"]) * b["mask"]).sum(1) + ce(tail, b["tail"]) + ce(align, b["align"])


def egm_energy(egm):
    def f(b):
        s = egm.free_phase(b)
        return _nll(np.array(s["Y"]), np.array(s["tail"]), np.array(s["align"]), b)
    return f


def gru_energy(gru):
    @torch.no_grad()
    def f(b):
        tb = to_torch(b)
        pad, tail, align = gru(tb["x"], tb["rep"], tb["nf"])
        return _nll(pad.numpy(), tail.numpy(), align.numpy(), b)
    return f


def settle_types(energy, b, hid, rng, restarts=3, rounds=4):
    """Coordinate descent over the hidden types, lowest-energy restart wins.

    hid [B,k] positions of hidden fields (-1 = unused slot)."""
    B, k = hid.shape
    rows = np.arange(B)
    best_x, best_e = None, np.full(B, np.inf)
    rep8 = {key: np.repeat(v, N_TYPES, 0) for key, v in b.items()}
    for _ in range(restarts):
        x = b["x"].copy()
        for j in range(k):
            ok = hid[:, j] >= 0
            x[rows[ok], hid[ok, j]] = rng.integers(N_TYPES, size=ok.sum())
        for _ in range(rounds):
            changed = False
            for j in range(k):
                ok = hid[:, j] >= 0
                cand = np.repeat(x, N_TYPES, 0)  # [8B,T], candidate c for struct i at row 8i+c
                pos = np.repeat(np.where(ok, hid[:, j], 0), N_TYPES)
                keep = cand[np.arange(B * N_TYPES), pos]
                cand[np.arange(B * N_TYPES), pos] = np.where(np.repeat(ok, N_TYPES),
                                                             np.tile(np.arange(N_TYPES), B), keep)
                e = energy({**rep8, "x": cand}).reshape(B, N_TYPES)
                new = e.argmin(1)
                old = x[rows, np.where(ok, hid[:, j], 0)]
                upd = ok & (new != old)
                x[rows[upd], hid[upd, j]] = new[upd]
                changed |= bool(upd.any())
            if not changed:
                break
        e = energy({**b, "x": x})
        better = e < best_e
        best_e = np.where(better, e, best_e)
        best_x = x.copy() if best_x is None else np.where(better[:, None], x, best_x)
    return best_x


def consistent(b, x):
    """Verifier: does x reproduce the observed layout under the real rules?"""
    out = np.zeros(len(x), dtype=bool)
    for i in range(len(x)):
        n = int(b["nf"][i])
        L = layout(list(x[i, :n]), 0)
        out[i] = (L["pads"] == list(b["pads"][i, :n]) and L["tail"] == b["tail"][i]
                  and int(np.log2(L["align"])) == b["align"][i])
    return out


def hide(b, k, rng):
    B = len(b["nf"])
    hid = np.full((B, k), -1, dtype=np.int64)
    for i in range(B):
        kk = min(k, int(b["nf"][i]))
        hid[i, :kk] = rng.choice(int(b["nf"][i]), size=kk, replace=False)
    return hid


class InverseBiGRU(nn.Module):
    MASK = N_TYPES

    def __init__(self, d=64):
        super().__init__()
        self.te, self.pe = nn.Embedding(N_TYPES + 1, d), nn.Embedding(N_PAD, d)
        self.tl, self.al = nn.Embedding(N_PAD, d), nn.Embedding(N_ALIGN, d)
        self.gru = nn.GRU(d, d, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d, N_TYPES)

    def forward(self, x, b):
        z = self.te(x) + self.pe(b["pads"]) + (self.tl(b["tail"]) + self.al(b["align"]))[:, None]
        p = nn.utils.rnn.pack_padded_sequence(z, b["nf"], batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(p)[0], batch_first=True, total_length=x.shape[1])
        return self.out(h)


def masked_input(b, hid):
    x = b["x"].copy()
    for j in range(hid.shape[1]):
        ok = hid[:, j] >= 0
        x[np.arange(len(x))[ok], hid[ok, j]] = InverseBiGRU.MASK
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--out", default="results/round4/inverse.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    res = {}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        torch.manual_seed(seed)
        egm = EGM(d=64, seed=seed)
        gru, inv = GRUBaseline(64), InverseBiGRU(64)
        og, oi = torch.optim.Adam(gru.parameters(), 2e-3), torch.optim.Adam(inv.parameters(), 2e-3)
        rng = np.random.default_rng(seed)
        for _ in range(args.steps):
            b = make_batch(rng, 64, 16, 32)
            egm.train_step(b, rule="sweep", wcap=2.5)  # forward task only
            og.zero_grad(); loss_fn(gru, to_torch(b)).backward(); og.step()  # forward task only
            hid = hide(b, int(rng.integers(1, 4)), rng)  # inverse task, k in 1..3
            tb = to_torch(b)
            xm = torch.as_tensor(masked_input(b, hid))
            tgt = torch.where(xm == InverseBiGRU.MASK, tb["x"], torch.full_like(xm, -100))
            oi.zero_grad()
            F.cross_entropy(inv(xm, tb).flatten(0, 1), tgt.flatten(), ignore_index=-100).backward()
            oi.step()
        r = {}
        er = np.random.default_rng(20_000 + seed)
        for bname, (lo, hi) in BUCKETS.items():
            for k in (1, 2, 3):
                acc = {m: [] for m in ("EGM + settling", "GRU + settling", "BiGRU (inverse-trained)", "random")}
                t0 = time.time()
                for _ in range(args.n_eval // 250):
                    b = make_batch(er, 250, lo, hi)
                    hid = hide(b, k, er)
                    acc["EGM + settling"].append(consistent(b, settle_types(egm_energy(egm), b, hid, er)))
                    acc["GRU + settling"].append(consistent(b, settle_types(gru_energy(gru), b, hid, er)))
                    xm = masked_input(b, hid)
                    with torch.no_grad():
                        pred = inv(torch.as_tensor(xm), to_torch(b)).argmax(-1).numpy()
                    acc["BiGRU (inverse-trained)"].append(consistent(b, np.where(xm == InverseBiGRU.MASK, pred, xm)))
                    xr = np.where(xm == InverseBiGRU.MASK, er.integers(N_TYPES, size=xm.shape), xm)
                    acc["random"].append(consistent(b, xr))
                r[f"{bname} | k={k}"] = {m: float(np.concatenate(v).mean()) for m, v in acc.items()}
                print(f"[seed {seed}] {bname} k={k} " + " ".join(f"{m}={v:.3f}" for m, v in r[f'{bname} | k={k}'].items())
                      + f" ({time.time() - t0:.0f}s)", flush=True)
        res[seed] = r
        json.dump(dict(config=vars(args), seeds=res), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Teach a running organ a new rule, in the file it runs from.

    python learn_in_place.py ORGAN.egm.safetensors --repr packed [--steps 60] [--out NEW]

The file is the one Zebra serves (`zebra serve --organ struct_layout=ORGAN.egm.safetensors`).
The new rule gets its own factor types, started as copies of repr(C)'s and trained on
the new rule only. Factor types that are not in a training graph receive exactly zero
update, so everything the organ already knew stays bit-identical: this prints the
proof (old tensors' rows compared bit by bit) and the accuracy before and after.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from egm.format import load_struct_egm, save_struct_egm
from egm.model import _arr
from egm.structs import REPRS, make_batch


def exact(egm, repr_id, lo, hi, n=500, seed=10_000):
    b = make_batch(np.random.default_rng(seed + repr_id), n, lo, hi, reprs=(repr_id,))
    pad, tail, al = egm.predict(b)
    m = b["mask"] > 0
    return float(((((pad == b["pads"]) | ~m).all(1)) & (tail == b["tail"]) & (al == b["align"])).mean())


def learn(path, repr_name, steps=60, lr=1e-2, seed=0, out=None):
    egm, graph = load_struct_egm(path)
    new = REPRS.index(repr_name)
    before = {k: np.array(v).copy() for k, v in egm.p.items()}
    acc0 = {r: {"16-32B": exact(egm, i, 16, 32), "64-128B": exact(egm, i, 64, 128)} for i, r in enumerate(REPRS)}
    egm.clone_factors(0, new)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for _ in range(steps):
        egm.train_step(make_batch(rng, 64, 16, 32, reprs=(new,)), lr=lr, rule="sweep")
        # spectral cap on the new rule's factors only (train_step's own cap rescales every
        # factor, which can move an old one in its last bit)
        W = np.array(egm.p["W"])
        rows = egm.fid[new]
        sn = np.linalg.norm(W[rows], 2, axis=(1, 2))
        W[rows] = (W[rows] * np.minimum(1.0, 2.5 / sn)[:, None, None]).astype(W.dtype)
        egm.p["W"] = _arr(W)
    secs = time.time() - t0
    acc1 = {r: {"16-32B": exact(egm, i, 16, 32), "64-128B": exact(egm, i, 64, 128)} for i, r in enumerate(REPRS)}
    # rows of every tensor that belong to other rules must not have moved by one bit
    keep_f = np.concatenate([egm.fid[i] for i in range(len(REPRS)) if i != new])
    keep_e = np.array([egm.eid[i] for i in range(len(REPRS)) if i != new])
    untouched = all(
        np.array_equal(before[k][rows], np.array(egm.p[k])[rows])
        for ks, rows in ((("W", "b", "V", "c"), keep_f), (("Vt", "ct", "Va", "ca"), keep_e))
        for k in ks
    )
    train = dict(graph.get("train") or {})
    train.setdefault("history", []).append({"rule": "sweep", "wcap": 2.5, "lr": lr, "steps": steps, "seed": seed,
                                            "data": f"repr({repr_name}) only, 16-32B", "init": "factor types cloned from repr(C)"})
    receipt = dict(graph.get("receipt") or {})
    for r in REPRS:
        if r != "C":
            receipt[f"forward_exact_64_128/{r}"] = acc1[r]["64-128B"]
    save_struct_egm(egm, out or path, train=train, receipt=receipt)
    return {"learned": repr_name, "steps": steps, "seconds": round(secs, 2), "before": acc0, "after": acc1,
            "other_rules_bit_identical": bool(untouched), "wrote": str(out or path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--repr", default="packed", choices=REPRS[1:])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    print(json.dumps(learn(a.path, a.repr, a.steps, a.lr, a.seed, a.out), indent=1))

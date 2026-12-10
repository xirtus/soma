# SPDX-License-Identifier: GPL-3.0-or-later
"""How much can a typed relational graph store, against a dense net of the
same size, as the data goes from pure relations to pure noise?

World: E entities with hidden coordinates in Z_p^k, R relations. Each relation
is one typed rule (add a fixed offset to the coordinates). A fact is
(entity, relation) -> entity. Knob rho = share of facts that follow the rule;
the rest are overwritten with random targets ("exceptions"). Entity ids are
shuffled, so the structure has to be discovered.

  graph   entity vectors + ONE small factor per relation type, shared by every
          entity:  score(e, r, e') = <M_r z_e, z_e'>
  dense   ordinary MLP on [entity embedding ; relation embedding]

Stored information is counted as in Morris et al. 2025: bits = sum over facts
of (log2 E - model code length of the fact), clipped at 0 per fact.
"""
import sys, json, math, itertools, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)


def world(p, k, R, rho, seed):
    g = np.random.default_rng(seed); E = p ** k
    coords = np.array(list(itertools.product(range(p), repeat=k)))
    perm = g.permutation(E); inv = np.argsort(perm)        # id -> coordinate row
    off = g.integers(0, p, size=(R, k))
    e = np.repeat(np.arange(E), R); r = np.tile(np.arange(R), E)
    tgt_c = (coords[perm[e]] + off[r]) % p
    tgt = inv[(tgt_c * p ** np.arange(k - 1, -1, -1)).sum(1)]
    exc = g.random(len(e)) > rho
    tgt[exc] = g.integers(0, E, exc.sum())
    return E, torch.tensor(e), torch.tensor(r), torch.tensor(tgt), torch.tensor(exc)


class Graph(nn.Module):
    def __init__(s, E, R, d):
        super().__init__()
        s.z = nn.Parameter(torch.randn(E, d) / math.sqrt(d))
        s.M = nn.Parameter(torch.eye(d).repeat(R, 1, 1) + 0.1 * torch.randn(R, d, d))
        s.b = nn.Parameter(torch.zeros(E)); s.t = nn.Parameter(torch.tensor(3.0))
    def forward(s, e, r):
        h = torch.einsum("nij,nj->ni", s.M[r], s.z[e])
        return s.t.exp() * h @ s.z.T + s.b


class Dense(nn.Module):
    def __init__(s, E, R, de, h):
        super().__init__()
        s.e = nn.Embedding(E, de); s.r = nn.Embedding(R, de)
        s.net = nn.Sequential(nn.Linear(2 * de, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, E))
    def forward(s, e, r):
        return s.net(torch.cat([s.e(e), s.r(r)], -1))


def fit(model, E, e, r, tgt, mask=None, steps=1200, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    tr = torch.ones_like(e, dtype=torch.bool) if mask is None else mask
    for s in range(steps):
        opt.zero_grad(); F.cross_entropy(model(e[tr], r[tr]), tgt[tr]).backward(); opt.step(); sched.step()
    with torch.no_grad():
        lg = model(e, r); nll = F.cross_entropy(lg, tgt, reduction="none") / math.log(2)
        ok = lg.argmax(1) == tgt
    return nll, ok


def quantize_(model, bits):
    """Round every stored number to `bits` bits (per-tensor min/max grid)."""
    with torch.no_grad():
        for x in model.parameters():
            if x.numel() < 2: continue
            lo, hi = x.min(), x.max(); sc = (hi - lo) / (2 ** bits - 1)
            x.copy_(torch.round((x - lo) / sc) * sc + lo)


def run(p, k, R, rho, kind, size, seed=0, holdout=0.0, qbits=()):
    torch.manual_seed(seed)
    E, e, r, tgt, exc = world(p, k, R, rho, seed)
    model = Graph(E, R, size) if kind == "graph" else Dense(E, R, size[0], size[1])
    P = sum(x.numel() for x in model.parameters())
    mask = None
    if holdout:
        mask = torch.rand(len(e), generator=torch.Generator().manual_seed(seed)) > holdout
    nll, ok = fit(model, E, e, r, tgt, mask)
    tr = mask if mask is not None else torch.ones_like(ok)
    bits = (math.log2(E) - nll[tr]).clamp_min(0).sum().item()
    rec = dict(E=E, R=R, rho=rho, kind=kind, size=size, params=P, facts=int(tr.sum()),
               raw_bits=int(tr.sum()) * math.log2(E), stored_bits=bits, bits_per_param=bits / P,
               recall=ok[tr].float().mean().item())
    if holdout:
        rec["heldout_recall"] = ok[~mask].float().mean().item()
    state = {k_: v.clone() for k_, v in model.state_dict().items()}
    for b in qbits:      # low-bit edges: recall after rounding, no retraining
        model.load_state_dict(state); quantize_(model, b)
        with torch.no_grad(): rec[f"recall_{b}bit"] = (model(e, r).argmax(1) == tgt)[tr].float().mean().item()
    return rec


if __name__ == "__main__":
    out = open(sys.argv[1], "a")
    def emit(rec):
        out.write(json.dumps(rec) + "\n"); out.flush(); print(json.dumps(rec), flush=True)
    part = sys.argv[3] if len(sys.argv) > 3 else "all"
    p, k, R = 4, 4, 64            # 256 entities x 64 relations = 16,384 facts, 131k raw bits
    graphs = [4, 8, 12, 16, 32]
    denses = [(8, 24), (12, 40), (24, 96), (32, 128), (64, 256)]
    rhos = {"all": (1.0, 0.9, 0.5, 0.0), "a": (1.0, 0.9), "b": (0.5, 0.0)}[part]
    for rho in rhos:
        for d in graphs: emit(run(p, k, R, rho, "graph", d))
        for s in denses: emit(run(p, k, R, rho, "dense", s))
    if part in ("all", "b"):
        # low-bit storage of the graph and the dense net
        for d in (12, 32): emit(run(p, k, R, 1.0, "graph", d, qbits=(8, 4, 3, 2)))
        emit(run(p, k, R, 1.0, "dense", (24, 96), qbits=(8, 4, 3, 2)))
        emit(run(p, k, R, 0.0, "dense", (64, 256), qbits=(8, 4, 3, 2)))
    if part in ("all", "a"):
        # more relations per entity: the rule is reused more often
        for R2 in (16, 256):
            emit(run(p, k, R2, 1.0, "graph", 12))
            emit(run(p, k, R2, 1.0, "dense", (24, 96)))
        # show only part of the table: does the store hold facts it was never given?
        for ho in (0.5, 0.8):
            emit(run(p, k, R, 1.0, "graph", 12, holdout=ho))
            emit(run(p, k, R, 1.0, "dense", (24, 96), holdout=ho))

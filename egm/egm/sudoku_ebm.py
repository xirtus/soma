"""Loopy EGM for Sudoku: learned factor energies on the 27 row/column/box factors.

    E(z; clues) = sum_cells u(z_c, clue_c) + sum_groups phi_type( pool_{c in group} psi_type(z_c) )

Same energy family and descent settling as the N-Queens model
(queens_ebm.py): one Deep Sets energy network per factor TYPE (row, column,
box), shared by the nine factors of that type.  Every cell is a port of
exactly three factors, so the graph is loopy and inference is iterative
descent, not one sweep.  Training is backprop through short unrolled descent
segments with deep supervision (NOT local learning).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def _groups():
    cells = torch.arange(81).view(9, 9)
    rows = cells
    cols = cells.t()
    boxes = cells.view(3, 3, 3, 3).permute(0, 2, 1, 3).reshape(9, 9)
    return torch.stack([rows, cols, boxes])  # [3 types, 9 groups, 9 cells]


GROUPS = _groups()


def load_csv(path, limit=None):
    """Palm et al. sudoku-hard csv: 'question,answer' per line, '0' = blank.
    Returns (clues [N,81] uint8 with 0 blank, answers [N,81] uint8 in 1..9)."""
    q, a = [], []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            x, y = line.strip().split(",")
            q.append(np.frombuffer(x.encode(), dtype=np.uint8) - 48)
            a.append(np.frombuffer(y.encode(), dtype=np.uint8) - 48)
    return torch.as_tensor(np.stack(q)), torch.as_tensor(np.stack(a))


def is_valid(pred, clue):
    """Verifier that needs no answer key: pred [B,81] in 1..9 respects the
    clues and every row, column and box holds nine different digits."""
    ok = ((clue == 0) | (pred == clue)).all(1)
    onehot = F.one_hot(pred.long() - 1, 9)  # [B,81,9]
    for t in range(3):
        ok &= (onehot[:, GROUPS[t]].sum(2) == 1).all((1, 2))
    return ok


def violations(pred, clue):
    """Number of broken constraints (0 = valid); used to pick among restarts."""
    v = ((clue != 0) & (pred != clue)).sum(1)
    onehot = F.one_hot(pred.long() - 1, 9)
    for t in range(3):
        v = v + (onehot[:, GROUPS[t]].sum(2) != 1).sum((1, 2))
    return v


class SudokuEBM(nn.Module):
    def __init__(self, d=32, m=96):
        super().__init__()
        self.d = d
        self.clue = nn.Embedding(10, d)
        self.u = mlp(2 * d, m, 1)
        self.psi = nn.ModuleList([mlp(2 * d, m, m) for _ in range(3)])
        self.phi = nn.ModuleList([mlp(m, m, 1) for _ in range(3)])
        self.dec = nn.Linear(d, 9)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def energy(self, z, clue):
        zc = torch.cat([z, self.clue(clue.long())], -1)
        e = self.u(zc).sum((1, 2))
        for t in range(3):
            pooled = self.psi[t](zc)[:, GROUPS[t]].sum(2)  # [B, 9 groups, m]
            e = e + self.phi[t](pooled).sum((1, 2))
        return e

    @staticmethod
    def norm(z):
        return z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()

    def descend(self, z, clue, steps, noise=0.0, create_graph=False):
        for _ in range(steps):
            if noise:
                z = z + noise * torch.randn_like(z)
            z = self.norm(z)
            if not z.requires_grad:
                z = z.requires_grad_(True)
            (g,) = torch.autograd.grad(self.energy(z, clue).sum(), z, create_graph=create_graph)
            z = self.norm(z - self.alpha * g)
        return z

    def solve(self, clue, steps, gen=None, noise=0.0):
        z = torch.randn(clue.shape[0], 81, self.d, generator=gen)
        with torch.enable_grad():
            z = self.descend(z, clue, steps, noise)
        return z.detach()

    def decode(self, z):
        return self.dec(z).argmax(-1) + 1


def augment(clue, ans, rng):
    """Symmetries of Sudoku: relabel digits, permute rows inside bands, bands,
    same for columns, transpose.  Applied identically to puzzle and answer."""
    B = clue.shape[0]
    out_c, out_a = torch.empty_like(clue), torch.empty_like(ans)
    for i in range(B):
        perm = np.concatenate([[0], rng.permutation(9) + 1])
        r = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
        c = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
        gc, ga = clue[i].numpy().reshape(9, 9), ans[i].numpy().reshape(9, 9)
        gc, ga = gc[r][:, c], ga[r][:, c]
        if rng.random() < 0.5:
            gc, ga = gc.T, ga.T
        out_c[i] = torch.as_tensor(perm[gc].reshape(-1).astype(np.uint8))
        out_a[i] = torch.as_tensor(perm[ga].reshape(-1).astype(np.uint8))
    return out_c, out_a


def train_step(model, opt, clue, ans, segments=8, seg_steps=4, noise=0.05):
    z = torch.randn(clue.shape[0], 81, model.d)
    target = ans.long() - 1
    total = 0.0
    for _ in range(segments):
        z = model.descend(z, clue, seg_steps, noise, create_graph=True)
        loss = F.cross_entropy(model.dec(z).flatten(0, 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        z = z.detach()
        total += loss.item()
    return total / segments


@torch.no_grad()
def evaluate(model, clue, ans, steps, samples=1, batch=500, seed=0):
    """single = first restart; energy_pick = lowest-energy restart;
    verifier_pick = restart with fewest broken constraints (first one with
    zero wins).  All scored as whole-puzzle exact match with the answer."""
    gen = torch.Generator().manual_seed(seed)
    tot = dict(single=0, energy_pick=0, verifier_pick=0, cell=0.0)
    for s in range(0, len(clue), batch):
        c, a = clue[s : s + batch], ans[s : s + batch]
        best_e = best_v = None
        for i in range(samples):
            z = model.solve(c, steps, gen)
            pred = model.decode(z)
            e, v = model.energy(z, c), violations(pred, c)
            if i == 0:
                first, pe, pv, best_e, best_v = pred, pred.clone(), pred.clone(), e, v
            else:
                b = e < best_e
                best_e, pe = torch.where(b, e, best_e), torch.where(b[:, None], pred, pe)
                b = v < best_v
                best_v, pv = torch.where(b, v, best_v), torch.where(b[:, None], pred, pv)
        tot["single"] += (first == a).all(1).sum().item()
        tot["energy_pick"] += (pe == a).all(1).sum().item()
        tot["verifier_pick"] += (pv == a).all(1).sum().item()
        tot["cell"] += (first == a).float().mean(1).sum().item()
    return {k: v / len(clue) for k, v in tot.items()}


@torch.no_grad()
def solve_restarts(model, clue, steps, samples, eta=0.0, where="all", seed=0):
    """Restarts driven by the rule checker, with an optional curiosity term.

    A puzzle stops as soon as one settled answer passes the checker (so compute
    is only spent where constraints are still broken).  For the others, restart
    i settles on   E(z) + eta * overlap(z, earlier rejected answers),
    where overlap is the decoder's probability of reproducing a rejected
    answer's digit, summed over cells (where='all') or only over the cells that
    sat in a broken row/column/box of that answer (where='broken').
    eta=0 is plain independent restarts.

    -> best prediction by the checker [B,81], restarts used per puzzle [B]."""
    gen = torch.Generator().manual_seed(seed)
    B = clue.shape[0]
    best = torch.zeros(B, 81, dtype=torch.long)
    best_v = torch.full((B,), 10 ** 6)
    used = torch.zeros(B, dtype=torch.long)
    open_ = torch.ones(B, dtype=torch.bool)
    rejected = torch.zeros(B, 81, 9)  # per cell: how often each digit was in a rejected answer
    for i in range(samples):
        idx = torch.nonzero(open_)[:, 0]
        if len(idx) == 0:
            break
        c, rej = clue[idx], rejected[idx]
        z = torch.randn(len(idx), 81, model.d, generator=gen)
        with torch.enable_grad():
            for _ in range(steps):
                z = model.norm(z).requires_grad_(True)
                e = model.energy(z, c).sum()
                if eta and i:
                    e = e + eta * (torch.softmax(model.dec(z), -1) * rej).sum() / i
                (g,) = torch.autograd.grad(e, z)
                z = model.norm(z - model.alpha * g).detach()
        pred = model.decode(z)
        v = violations(pred, c)
        better = v < best_v[idx]
        best[idx[better]], best_v[idx[better]] = pred[better], v[better]
        used[idx] += 1
        open_[idx[v == 0]] = False
        bad = v > 0
        if eta and bad.any():
            oh = F.one_hot(pred[bad] - 1, 9).float() * (c[bad] == 0)[:, :, None]
            if where == "broken":
                oh = oh * broken_cells(pred[bad], c[bad])[:, :, None]
            rejected[idx[bad]] += oh
    return best, used


def broken_cells(pred, clue):
    """[B,81] bool: cell lies in a row/column/box that does not hold nine different digits."""
    onehot = F.one_hot(pred.long() - 1, 9)
    out = torch.zeros(pred.shape, dtype=torch.bool)
    for t in range(3):
        bad = (onehot[:, GROUPS[t]].sum(2) != 1).any(2)  # [B, 9 groups]
        out |= bad[:, :, None].expand(-1, -1, 9).reshape(len(pred), 81).gather(1, GROUPS[t].reshape(1, 81).argsort(1).expand(len(pred), -1))
    return out


def contrastive_step(model, opt, clue, K=4, steps=32, noise=0.05, weight=1.0):
    """Verifier-shaped energy.  Settle each puzzle K times with noise (no
    gradient), let the rule checker count broken constraints for each settled
    answer, then for every pair of answers to the same puzzle where one breaks
    fewer constraints than the other, push the better one's energy below the
    worse one's:   loss = softplus(E(better) - E(worse)).
    Uses only the checker, never the answer key.  -> (loss, pairs used)."""
    B = clue.shape[0]
    c = clue.repeat_interleave(K, 0)
    with torch.no_grad():
        z = torch.randn(B * K, 81, model.d)
        with torch.enable_grad():
            z = model.descend(z, c, steps, noise).detach()
        v = violations(model.decode(z), c).view(B, K)
    e = model.energy(z, c).view(B, K)
    better = v[:, :, None] < v[:, None, :]  # [B,K,K]: answer i breaks fewer constraints than answer j
    n = int(better.sum())
    if n == 0:
        return 0.0, 0
    loss = weight * (F.softplus(e[:, :, None] - e[:, None, :]) * better).sum() / n
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item(), n

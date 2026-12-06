"""Loopy EGM v3 for N-Queens: learned factor energies, descent settling.

    E(z; clues) = sum_cells u(z_c, clue_c) + sum_lines phi_type( sum_{c in line} psi_type(z_c) )

Each LINE factor's energy is a small permutation-invariant network (Deep Sets)
of the states on its ports, one network per line type, so nothing depends on
N.  Inference is noisy gradient descent on E from a random start with a
per-cell RMS normalisation (as in Energy-Based Reasoners, arXiv 2611.08977).
Training here is backprop through short unrolled descent segments with deep
supervision.  That is NOT local learning; it is the "can this energy family
solve the task at all" check that has to pass before EP / PC-ALM is worth
trying on it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .queens import is_valid, line_index, nearest_solution


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


_LINES = {}


def line_members(n):
    """Per line type: padded cell ids [L, n] and a validity mask, for pooling
    that needs the individual cells of a line rather than their sum."""
    if n not in _LINES:
        idx, _ = line_index(n)
        out = []
        for t in range(4):
            ids = idx[:, t]
            lines = [torch.nonzero(ids == f)[:, 0] for f in ids.unique().tolist()]
            mem = torch.zeros(len(lines), n, dtype=torch.long)
            ok = torch.zeros(len(lines), n, dtype=torch.bool)
            for i, c in enumerate(lines):
                mem[i, : len(c)], ok[i, : len(c)] = c, True
            out.append((mem, ok))
        _LINES[n] = out
    return _LINES[n]


class QueensEBM(nn.Module):
    """pool='sum'  : phi(sum of psi over the line)            (rounds 5-7a)
       pool='top2' : phi(largest and second-largest psi per feature).  The
                     input range of phi no longer grows with the line length."""

    def __init__(self, d=16, m=32, pool="sum"):
        super().__init__()
        self.d, self.pool = d, pool
        self.clue = nn.Embedding(2, d)
        self.u = mlp(2 * d, m, 1)
        self.psi = nn.ModuleList([mlp(2 * d, m, m) for _ in range(4)])
        self.phi = nn.ModuleList([mlp(m if pool == "sum" else 2 * m, m, 1) for _ in range(4)])
        self.dec = nn.Linear(d, 1)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def energy(self, z, clue, n):
        idx, Fn = line_index(n)
        zc = torch.cat([z, self.clue(clue.long())], -1)
        e = self.u(zc).sum((1, 2))
        if self.pool == "top2":
            for t, (mem, ok) in enumerate(line_members(n)):
                p = self.psi[t](zc)[:, mem]  # [B, lines, n, m]
                p = p.masked_fill(~ok[None, :, :, None], float("-inf"))
                top = p.topk(2, dim=2).values  # [B, lines, 2, m]
                top = torch.where(torch.isinf(top), torch.zeros_like(top), top)  # length-1 diagonals
                e = e + self.phi[t](top.flatten(2)).sum((1, 2))
            return e
        for t in range(4):
            pooled = torch.zeros(z.shape[0], Fn, self.psi[t][-1].out_features).index_add(1, idx[:, t], self.psi[t](zc))
            used = torch.zeros(Fn).index_add(0, idx[:, t], torch.ones(n * n)) > 0
            e = e + self.phi[t](pooled[:, used]).sum((1, 2))
        return e

    @staticmethod
    def norm(z):
        return z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()

    def descend(self, z, clue, n, steps, noise=0.0, create_graph=False):
        for _ in range(steps):
            if noise:
                z = z + noise * torch.randn_like(z)
            z = self.norm(z)
            if not z.requires_grad:
                z = z.requires_grad_(True)
            (g,) = torch.autograd.grad(self.energy(z, clue, n).sum(), z, create_graph=create_graph)
            z = self.norm(z - self.alpha * g)
        return z

    def solve(self, clue, n, steps, gen=None):
        z = torch.randn(clue.shape[0], n * n, self.d, generator=gen)
        with torch.enable_grad():
            z = self.descend(z, clue, n, steps)
        return z.detach()


def train_step(model, opt, clue, sols, n, segments=6, seg_steps=4, noise=0.05, pos_weight=4.0):
    z = torch.randn(clue.shape[0], n * n, model.d)
    total = 0.0
    for _ in range(segments):
        z = model.descend(z, clue, n, seg_steps, noise, create_graph=True)
        logit = model.dec(z)[..., 0]
        target = nearest_solution(torch.sigmoid(logit).detach(), clue, sols)
        loss = F.binary_cross_entropy_with_logits(logit, target, pos_weight=torch.tensor(pos_weight))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        z = z.detach()
        total += loss.item()
    return total / segments


@torch.no_grad()
def evaluate(model, clue, n, steps, samples=1):
    gen = torch.Generator().manual_seed(0)
    first, anyok, best_e, best_ok = None, torch.zeros(len(clue), dtype=torch.bool), None, None
    for i in range(samples):
        z = model.solve(clue, n, steps, gen)
        ok = is_valid((model.dec(z)[..., 0] > 0).float(), clue, n)
        e = model.energy(z, clue, n)
        if i == 0:
            first, best_e, best_ok = ok.clone(), e, ok.clone()
        else:
            b = e < best_e
            best_e, best_ok = torch.where(b, e, best_e), torch.where(b, ok, best_ok)
        anyok |= ok
    return dict(single=first.float().mean().item(), energy_pick=best_ok.float().mean().item(),
                verifier_pick=anyok.float().mean().item())

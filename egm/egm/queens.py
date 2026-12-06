"""N-Queens completion as a loopy factor graph, solved by energy settling.

Protocol follows Tiny Recursive Message Passing (arXiv 2610.18649): puzzles
are full solutions with all but 1-3 queens removed; any valid completion that
keeps the clues counts; train on 10x10, test zero-shot on larger boards.

Graph (no parameter depends on N)
    CELL node per square: state h_c in [0,1]^d and a scalar answer node y_c.
    LINE factor node per row, column, diagonal and anti-diagonal: g_f in [0,1]^d.
    Every cell has exactly four ports, one per line type, with weights W_type.

Energy (states live in the box [0,1], rho = identity)
    E = sum_c 1/2|h_c|^2 - 1/2 h_c^T S h_c - b[clue_c].h_c      CELL: learned self-coupling
      + sum_f 1/2 |g_f - a[type_f] - sum_{c in f} W[type_f]^T h_c|^2   LINE: prediction error
      + sum_c 1/2 (y_c - w_o.h_c - b_o)^2                        answer readout

Why this shape.  A first version used a purely bilinear (Hopfield) coupling
-h^T W g between cells and lines.  With weights shared along a line, that
makes the energy a *concave* function of the line's summed activity, so two
queens on a line can only ever attract; "at most one per line" is not
expressible and it solved 0% of boards.  A squared prediction error on a
box-constrained line state is a convex hinge on the line sum (repulsion), and
the learned cell self-coupling S supplies the concavity that pushes answers to
0/1 corners instead of a blurry average.  This is a Hopfield-Tank network with
learned d-dimensional features.

One settling sweep: every LINE state jumps to its exact minimiser, every CELL
takes a projected gradient step, every answer node jumps to its minimiser.
The graph is loopy: no visiting order finishes in one pass.
"""
from __future__ import annotations

import numpy as np
import torch


# ----------------------------------------------------------------- puzzles
def all_solutions(n, limit=None, rng=None):
    """Backtracking.  With rng, columns are tried in random order (for sampling)."""
    out, cols, d1, d2, cur = [], set(), set(), set(), []

    def rec(r):
        if limit and len(out) >= limit:
            return
        if r == n:
            out.append(tuple(cur))
            return
        order = rng.permutation(n) if rng is not None else range(n)
        for c in order:
            c = int(c)
            if c in cols or (r - c) in d1 or (r + c) in d2:
                continue
            cols.add(c); d1.add(r - c); d2.add(r + c); cur.append(c)
            rec(r + 1)
            cols.remove(c); d1.remove(r - c); d2.remove(r + c); cur.pop()

    rec(0)
    return out


def to_board(sol):
    n = len(sol)
    b = np.zeros((n, n), dtype=np.float32)
    b[np.arange(n), list(sol)] = 1
    return b


def orbit_key(sol):
    b = to_board(sol)
    forms = []
    for k in range(4):
        r = np.rot90(b, k)
        forms += [r.tobytes(), np.fliplr(r).tobytes()]
    return min(forms)


def make_puzzles(sols, per_solution, rng):
    """Clue boards [P, n*n] with 1-3 queens kept, deduplicated."""
    seen, out = set(), []
    for s in sols:
        n = len(s)
        for i in range(per_solution):
            k = 1 + i % 3
            rows = sorted(rng.choice(n, size=k, replace=False).tolist())
            key = tuple((r, s[r]) for r in rows)
            if key in seen:
                continue
            seen.add(key)
            b = np.zeros((n, n), dtype=np.float32)
            for r, c in key:
                b[r, c] = 1
            out.append(b.reshape(-1))
    return np.stack(out)


def line_index(n):
    """[n*n, 4] factor id of each cell's row, column, diagonal, anti-diagonal; F."""
    r, c = np.divmod(np.arange(n * n), n)
    idx = np.stack([r, n + c, 2 * n + (r - c + n - 1), 2 * n + (2 * n - 1) + (r + c)], 1)
    return torch.as_tensor(idx), 2 * n + 2 * (2 * n - 1)


def is_valid(q, clue, n):
    """q, clue [B, n*n] {0,1}.  N queens, no shared line, clues kept."""
    idx, F = line_index(n)
    ok = (q.sum(1) == n) & ((clue * (1 - q)).sum(1) == 0)
    for t in range(4):
        cnt = torch.zeros(q.shape[0], F).index_add_(1, idx[:, t], q)
        ok &= cnt.max(1).values <= 1
    return ok


# ------------------------------------------------------------------- model
class QueensEGM(torch.nn.Module):
    def __init__(self, d=8):
        super().__init__()
        P = torch.nn.Parameter
        self.d = d
        self.W = P(torch.randn(4, d, d) * (0.3 / d ** 0.5))  # per line type
        self.a = P(torch.zeros(4, d))
        self.b = P(torch.zeros(2, d))  # clue: unknown / queen
        self.S_ = P(torch.zeros(d, d))
        self.wo = P(torch.randn(d) / d ** 0.5)
        self.bo = P(torch.zeros(()))

    @property
    def S(self):
        return 0.5 * (self.S_ + self.S_.T)

    def ftype(self, n):
        return torch.cat([torch.zeros(n), torch.ones(n), torch.full((2 * n - 1,), 2), torch.full((2 * n - 1,), 3)]).long()

    def step_size(self, n):
        sn = lambda m: torch.linalg.matrix_norm(m, 2)
        L = 1 + sn(self.S) + n * sum(sn(self.W[t]) ** 2 for t in range(4)) + (self.wo ** 2).sum()
        return float((1.0 / L).detach())

    def init_state(self, clue, n, noise, gen=None):
        B, C = clue.shape
        _, F = line_index(n)
        h = noise * torch.rand(B, C, self.d, generator=gen)
        return dict(h=h, g=torch.zeros(B, F, self.d), y=torch.zeros(B, C))

    def _pred(self, h, n):
        idx, F = line_index(n)
        acc = self.a[self.ftype(n)][None].expand(h.shape[0], -1, -1)
        for t in range(4):
            acc = acc.index_add(1, idx[:, t], h @ self.W[t])
        return acc

    def sweep(self, s, clue, n, beta=0.0, target=None, weight=None, eta=None):
        """One settling sweep on E + beta*C."""
        idx, F = line_index(n)
        eta = eta or self.step_size(n)
        h, y = s["h"], s["y"]
        pred = self._pred(h, n)
        g = pred.clamp(0, 1)  # LINE states: exact minimiser
        err = pred - g  # how far each line's summed input is outside the box
        grad = h - h @ self.S - self.b[clue.long()] - (y - h @ self.wo - self.bo)[:, :, None] * self.wo
        for t in range(4):
            grad = grad + err[:, idx[:, t]] @ self.W[t].T
        h = (h - eta * grad).clamp(0, 1)  # CELL states: projected gradient step
        y = h @ self.wo + self.bo  # answer nodes: exact minimiser
        if beta != 0.0:
            y = (y + beta * weight * target) / (1 + beta * weight)
        return dict(h=h, g=g, y=y)

    def energy(self, s, clue, n):
        h, g, y = s["h"], s["g"], s["y"]
        e = 0.5 * (h ** 2).sum((1, 2)) - 0.5 * ((h @ self.S) * h).sum((1, 2)) - (self.b[clue.long()] * h).sum((1, 2))
        e = e + 0.5 * ((g - self._pred(h, n)) ** 2).sum((1, 2))
        return e + 0.5 * ((y - h @ self.wo - self.bo) ** 2).sum(1)

    def settle(self, clue, n, sweeps, noise=0.1, gen=None):
        s = self.init_state(clue, n, noise, gen)
        eta = self.step_size(n)
        for _ in range(sweeps):
            s = self.sweep(s, clue, n, eta=eta)
        return s


POS_WEIGHT = 4.0  # queens are 1 cell in N: weight them up in the cost


def nearest_solution(y, clue, sols):
    """Target = the consistent full solution closest to the current answer.
    sols [S, C] float.  -> [B, C]"""
    consistent = (clue @ sols.T) == clue.sum(1, keepdim=True)
    dist = (y ** 2).sum(1, keepdim=True) - 2 * y @ sols.T + sols.sum(1)[None]
    dist = dist.masked_fill(~consistent, float("inf"))
    return sols[dist.argmin(1)]


def ep_step(model, opt, clue, sols, n, sweeps=60, nudge_sweeps=20, beta=0.5, noise=0.1):
    """Centered Equilibrium Propagation.  autograd is only used to differentiate
    the energy at fixed states (a sum of local terms), never through sweeps."""
    with torch.no_grad():
        s0 = model.settle(clue, n, sweeps, noise)
        target = nearest_solution(s0["y"], clue, sols)
        w = 1 + (POS_WEIGHT - 1) * target
        sp, sm, eta = s0, s0, model.step_size(n)
        for _ in range(nudge_sweeps):
            sp = model.sweep(sp, clue, n, +beta, target, w, eta)
            sm = model.sweep(sm, clue, n, -beta, target, w, eta)
    loss = (model.energy(sp, clue, n) - model.energy(sm, clue, n)).mean() / (2 * beta)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return s0


def bptt_step(model, opt, clue, sols, n, sweeps=60, noise=0.1, last=10):
    """Ablation: same energy and settling, trained by backprop through the
    unrolled sweeps (loss on the last `last` sweeps)."""
    s = model.init_state(clue, n, noise)
    eta = model.step_size(n)
    loss, target = 0.0, None
    for i in range(sweeps):
        s = model.sweep(s, clue, n, eta=eta)
        if i >= sweeps - last:
            if target is None:
                target = nearest_solution(s["y"].detach(), clue, sols)
                w = 1 + (POS_WEIGHT - 1) * target
            loss = loss + (w * (s["y"] - target) ** 2).sum(1).mean() / last
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return s

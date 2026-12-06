"""PC-ALM local learning for the tree EGM (nested structs).

Port of `EGM.alm_gradient` (egm/model.py, after PC-ALM, arXiv 2605.31022) from
the chain to the tree of egm/tree.py.

Free nodes   every STATE node h (all structs, all nesting levels) and every
             nested struct's summary node u (logits over the m soft types).
Constraints  FIELD / NEST factor :  r_h = h_t - (W_a rho(h_{t-1}) + b_a) = 0
             END factor          :  r_u = u - S rho(h_end)             = 0
             where a is one-hot for a leaf and softmax(u_child) for a nested
             struct.  Output ports (pads, tail, align) carry the cross-entropy
             loss C at full weight.

    L = C + sum_f  lam_f . r_f + rho/2 |r_f|^2

Every term of L touches one factor and the nodes on its ports.  A settling
step is: dual step lam += alpha * r on every factor, then one gradient step
on every node, all in parallel (no visiting order, unlike the sweep).  The
weight update of a factor is dL/dtheta_f with nodes and multipliers held
fixed, i.e. a product of quantities on that factor's own ports.

torch.autograd is used below only to differentiate L with respect to leaf
tensors (nodes, or weights with nodes fixed).  Nodes are leaves, so no
gradient ever flows from one factor through a node into another factor:
there is no backprop through the graph.  At the KKT point the update equals
the backprop gradient (tests/test_tree_alm.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .structs import N_ALIGN, N_PAD, N_TYPES


@torch.no_grad()
def free_phase(model, levels):
    """One sweep in dependency order -> node values H (per level) and U."""
    K = N_TYPES + model.m
    H, U = [], []
    for lv in levels:
        n, T = lv["types"].shape
        a = F.one_hot(lv["types"], K).float()
        if lv["is_nest"].any():
            soft = F.pad(torch.softmax(torch.cat(U)[lv["child"][lv["is_nest"]]], -1), (N_TYPES, 0))
            a = a.masked_scatter(lv["is_nest"][:, :, None].expand(-1, -1, K), soft)
        h, hs = torch.zeros(n, model.d), []
        for t in range(T):
            at = a[:, t]
            Wt = (at @ model.W.view(K, -1)).view(n, model.d, model.d)
            h = (Wt @ torch.tanh(h)[:, :, None])[:, :, 0] + at @ model.b
            hs.append(h)
        Hl = torch.stack(hs, 1)
        hn = Hl.gather(1, (lv["nf"] - 1)[:, None, None].expand(-1, 1, model.d))[:, 0]
        H.append(Hl)
        U.append(model.end(torch.tanh(hn))[:, N_PAD + N_ALIGN:])
    return H, U


def local_terms(model, levels, H, U):
    """Loss at the output ports and every factor's residual, given node values.

    -> C (summed cross entropy), residuals [r_h per level..., r_u per level...],
       per-level predictions (pad, tail, align logits)."""
    K = N_TYPES + model.m
    C, res_h, res_u, outs = 0.0, [], [], []
    for li, lv in enumerate(levels):
        n, T = lv["types"].shape
        a = F.one_hot(lv["types"], K).float()
        if lv["is_nest"].any():
            soft = F.pad(torch.softmax(torch.cat(U[:li])[lv["child"][lv["is_nest"]]], -1), (N_TYPES, 0))
            a = a.masked_scatter(lv["is_nest"][:, :, None].expand(-1, -1, K), soft)
        Hl = H[li]
        r = torch.tanh(torch.cat([torch.zeros(n, 1, model.d), Hl[:, :-1]], 1))  # prev-port activity
        Wt = (a @ model.W.view(K, -1)).view(n, T, model.d, model.d)
        Vt = (a @ model.V.view(K, -1)).view(n, T, N_PAD, model.d)
        pred = (Wt @ r[..., None])[..., 0] + a @ model.b
        pad = (Vt @ r[..., None])[..., 0] + a @ model.c
        res_h.append((Hl - pred) * lv["mask"][:, :, None])
        hn = Hl.gather(1, (lv["nf"] - 1)[:, None, None].expand(-1, 1, model.d))[:, 0]
        o = model.end(torch.tanh(hn))
        tail, align = o[:, :N_PAD], o[:, N_PAD:N_PAD + N_ALIGN]
        res_u.append(U[li] - o[:, N_PAD + N_ALIGN:])
        lp = F.cross_entropy(pad.flatten(0, 1), lv["pads"].flatten(), reduction="none")
        C = C + (lp * lv["mask"].flatten()).sum() + F.cross_entropy(tail, lv["tail"], reduction="sum") \
            + F.cross_entropy(align, lv["align"], reduction="sum")
        outs.append((pad, tail, align))
    return C, res_h + res_u, outs


def step_size(model):
    """1/L for the node dynamics, same bound as EGM.step_size on the chain."""
    nrm = lambda a: float(torch.linalg.matrix_norm(a.detach(), 2).max())
    return 1.0 / ((nrm(model.W) + 1.0) ** 2 + nrm(model.V) ** 2 + nrm(model.end.weight) ** 2)


def alm_gradient(model, levels, n_roots, steps=30, rho=1.0, alpha=1.0, eta=None, mom=0.0, eta_u=1.0):
    """-> dict name -> gradient for every model parameter (mean over roots)."""
    eta = eta or step_size(model)
    H, U = free_phase(model, levels)
    nodes = [x.clone().requires_grad_(True) for x in H + U]
    nH = len(H)
    lam, vel = None, None
    params = list(model.parameters())
    for it in range(steps + 1):
        C, res, _ = local_terms(model, levels, nodes[:nH], nodes[nH:])
        lam = [torch.zeros_like(r) for r in res] if lam is None else [l + alpha * r.detach() for l, r in zip(lam, res)]
        L = C + sum((l * r).sum() + 0.5 * rho * r.pow(2).sum() for l, r in zip(lam, res))
        if it == steps:
            g = torch.autograd.grad(L, params, allow_unused=True)  # nodes fixed: local to each factor
            break
        g = torch.autograd.grad(L, nodes)
        with torch.no_grad():  # heavy-ball step on every node (momentum is a per-node quantity)
            et = [eta] * nH + [eta * eta_u] * (len(nodes) - nH)  # summary nodes may take a smaller step
            vel = [-e * gx for e, gx in zip(et, g)] if vel is None else [mom * v - e * gx for v, e, gx in zip(vel, et, g)]
            for x, v in zip(nodes, vel):
                x += v
    return {n: (torch.zeros_like(p) if gp is None else gp / n_roots)
            for (n, p), gp in zip(model.named_parameters(), g)}


def alm_step(model, opt, levels, n_roots, clip=5.0, wcap=2.5, cap_outputs=False, **kw):
    g = alm_gradient(model, levels, n_roots, **kw)
    opt.zero_grad()
    for n, p in model.named_parameters():
        p.grad = g[n]
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    if wcap:
        model.cap(wcap, outputs=cap_outputs)

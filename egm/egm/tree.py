"""Tree EGM for nested structs, and a bidirectional GRU baseline (PyTorch).

Graph: every struct (outer or nested) is a chain of STATE nodes joined by
factors, ending in an END factor.  Two kinds of chain factor:

  FIELD<type>  as before: one weight set per leaf type.
  NEST         a nested struct's END factor emits a summary a = softmax(S rho(h_end))
               over m learned "soft field types"; the parent's NEST factor then
               acts as the mixture  sum_k a_k (M_k rho(h_prev) + b_k).
               A leaf FIELD is the special case where a is one-hot.

Inference is one sweep in dependency order (inner structs first).  Learning
here uses autograd, which on this loop-free graph is the port-order error
sweep of egm/model.py (one local step per node, visited in reverse order;
shown equal to backprop in tests/test_ep.py).  PC-ALM local learning for this
tree is in egm/tree_alm.py (EP is not ported).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nested import layout_nested
from .structs import N_ALIGN, N_PAD, N_TYPES


def flatten(structs):
    """Batch of nested structs -> struct nodes grouped by height (leaves-only first).

    Node ids are assigned in height order, so a child's id is always smaller
    than its parent's and its summary is ready when the parent is processed.
    """
    nodes = []  # dict(items, L, root, height)

    def walk(items, L, root):
        kids, h, ci = [], 0, 0
        for it in items:
            if isinstance(it, list):
                k = walk(it, L["children"][ci], root)
                ci += 1
                kids.append(k)
                h = max(h, nodes[k]["height"] + 1)
            else:
                kids.append(None)
        nodes.append(dict(items=items, kids=kids, L=L, root=root, height=h))
        return len(nodes) - 1

    roots = [walk(s, layout_nested(s), i) for i, s in enumerate(structs)]
    order = sorted(range(len(nodes)), key=lambda i: nodes[i]["height"])
    new_id = {old: new for new, old in enumerate(order)}
    levels, start = [], 0
    for h in sorted({n["height"] for n in nodes}):
        grp = [i for i in order if nodes[i]["height"] == h]
        T = max(len(nodes[i]["items"]) for i in grp)
        z = lambda dt=np.int64: np.zeros((len(grp), T), dtype=dt)
        lv = dict(types=z(), child=z(), is_nest=z(bool), mask=z(np.float32), pads=z(),
                  tail=np.zeros(len(grp), np.int64), align=np.zeros(len(grp), np.int64),
                  nf=np.zeros(len(grp), np.int64), root=np.zeros(len(grp), np.int64), start=start)
        for r, i in enumerate(grp):
            n = nodes[i]
            k = len(n["items"])
            for t, (it, kid) in enumerate(zip(n["items"], n["kids"])):
                if kid is None:
                    lv["types"][r, t] = it
                else:
                    lv["is_nest"][r, t], lv["child"][r, t] = True, new_id[kid]
            lv["mask"][r, :k], lv["pads"][r, :k] = 1.0, n["L"]["pads"]
            lv["tail"][r], lv["align"][r] = n["L"]["tail"], int(np.log2(n["L"]["align"]))
            lv["nf"][r], lv["root"][r] = k, n["root"]
        levels.append({k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v) for k, v in lv.items()})
        start += len(grp)
    return levels, len(structs)


class TreeEGM(nn.Module):
    def __init__(self, d=64, m=16):
        super().__init__()
        K = N_TYPES + m  # leaf factor types, then the m soft types of NEST
        q = torch.stack([torch.linalg.qr(torch.randn(d, d))[0] for _ in range(K)])
        self.W, self.b = nn.Parameter(q), nn.Parameter(0.1 * torch.randn(K, d))
        self.V, self.c = nn.Parameter(torch.randn(K, N_PAD, d) / d ** 0.5), nn.Parameter(torch.zeros(K, N_PAD))
        self.end = nn.Linear(d, N_PAD + N_ALIGN + m)  # END factor: tail, align, summary
        self.d, self.m = d, m

    def cap(self, wcap=2.5, outputs=False):
        """Spectral cap on every FIELD factor's W.  outputs=True also caps the
        output maps V and the END factor, which keeps node settling
        well-conditioned for local learning (egm/tree_alm.py)."""
        with torch.no_grad():
            self.W.mul_(torch.clamp(wcap / torch.linalg.matrix_norm(self.W, 2), max=1.0)[:, None, None])
            if outputs:
                self.V.mul_(torch.clamp(wcap / torch.linalg.matrix_norm(self.V, 2), max=1.0)[:, None, None])
                self.end.weight.mul_(torch.clamp(wcap / torch.linalg.matrix_norm(self.end.weight, 2), max=1.0))

    def forward(self, levels):
        """-> per level (pad logits [n,T,8], tail [n,8], align [n,4])."""
        summ, outs = None, []
        K = N_TYPES + self.m
        for lv in levels:
            n, T = lv["types"].shape
            a = F.one_hot(lv["types"], K).float()  # [n,T,K]
            if lv["is_nest"].any():
                soft = F.pad(summ[lv["child"][lv["is_nest"]]], (N_TYPES, 0))
                a = a.masked_scatter(lv["is_nest"][:, :, None].expand(-1, -1, K), soft)
            h = torch.zeros(n, self.d)
            hs, ys = [], []
            for t in range(T):
                r, at = torch.tanh(h), a[:, t]
                Wt = (at @ self.W.view(K, -1)).view(n, self.d, self.d)
                Vt = (at @ self.V.view(K, -1)).view(n, N_PAD, self.d)
                ys.append((Vt @ r[:, :, None])[:, :, 0] + at @ self.c)
                h = (Wt @ r[:, :, None])[:, :, 0] + at @ self.b
                hs.append(h)
            H = torch.stack(hs, 1)
            hn = H.gather(1, (lv["nf"] - 1)[:, None, None].expand(-1, 1, self.d))[:, 0]
            o = self.end(torch.tanh(hn))
            s = torch.softmax(o[:, N_PAD + N_ALIGN:], -1)
            summ = s if summ is None else torch.cat([summ, s])
            outs.append((torch.stack(ys, 1), o[:, :N_PAD], o[:, N_PAD:N_PAD + N_ALIGN]))
        return outs


def tree_loss_and_correct(model, levels, n_roots):
    loss, ok = 0.0, torch.ones(n_roots, dtype=torch.bool)
    for lv, (pad, tail, align) in zip(levels, model(levels)):
        lp = F.cross_entropy(pad.flatten(0, 1), lv["pads"].flatten(), reduction="none")
        loss = loss + (lp * lv["mask"].flatten()).sum() + F.cross_entropy(tail, lv["tail"], reduction="sum") \
            + F.cross_entropy(align, lv["align"], reduction="sum")
        good = (((pad.argmax(-1) == lv["pads"]) | (lv["mask"] == 0)).all(1)
                & (tail.argmax(-1) == lv["tail"]) & (align.argmax(-1) == lv["align"]))
        bad = torch.zeros(n_roots).index_add_(0, lv["root"], (~good).float())
        ok = ok & (bad == 0)
    return loss / n_roots, ok


# ------------------------------------------------------------ BiGRU baseline
OPEN, CLOSE, EOS = N_TYPES, N_TYPES + 1, N_TYPES + 2


def tokenize(structs):
    """Bracketed token sequence.  Pad label sits on a leaf token or on OPEN
    (padding before the nested struct); tail and align sit on CLOSE / EOS."""
    seqs = []

    def walk(items, L, out):
        ci = 0
        for it, pad in zip(items, L["pads"]):
            if isinstance(it, list):
                out.append((OPEN, pad, -1, -1))
                walk(it, L["children"][ci], out)
                c = L["children"][ci]
                out.append((CLOSE, -1, c["tail"], int(np.log2(c["align"]))))
                ci += 1
            else:
                out.append((it, pad, -1, -1))

    for s in structs:
        L, out = layout_nested(s), []
        walk(s, L, out)
        out.append((EOS, -1, L["tail"], int(np.log2(L["align"]))))
        seqs.append(out)
    T = max(len(s) for s in seqs)
    arr = np.full((len(seqs), T, 4), -1, dtype=np.int64)
    arr[:, :, 0] = EOS + 1  # padding token
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = s
    t = torch.as_tensor(arr)
    return dict(tok=t[:, :, 0], pad=t[:, :, 1], tail=t[:, :, 2], align=t[:, :, 3],
                len=torch.tensor([len(s) for s in seqs]))


class BiGRU(nn.Module):
    def __init__(self, d=64, layers=2):
        super().__init__()
        self.emb = nn.Embedding(EOS + 2, d)
        self.gru = nn.GRU(d, d, layers, batch_first=True, bidirectional=True)
        self.pad, self.tail, self.align = nn.Linear(2 * d, N_PAD), nn.Linear(2 * d, N_PAD), nn.Linear(2 * d, N_ALIGN)

    def forward(self, tb):
        x = nn.utils.rnn.pack_padded_sequence(self.emb(tb["tok"]), tb["len"], batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(x)[0], batch_first=True, total_length=tb["tok"].shape[1])
        return self.pad(h), self.tail(h), self.align(h)


def seq_loss_and_correct(model, tb, _n=None):
    outs = model(tb)
    loss, ok = 0.0, torch.ones(tb["tok"].shape[0], dtype=torch.bool)
    for o, key in zip(outs, ("pad", "tail", "align")):
        y = tb[key]
        loss = loss + F.cross_entropy(o.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="sum")
        ok &= ((o.argmax(-1) == y) | (y < 0)).all(1)
    return loss / tb["tok"].shape[0], ok

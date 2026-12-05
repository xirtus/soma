"""Backprop-trained baselines (PyTorch, CPU is fine).

All models see the same inputs (field types + repr id) and emit the same
outputs (pad logits per field, tail logits, align logits) as the EGM.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .structs import N_ALIGN, N_PAD, N_REPRS, N_TYPES


def _last(h, nf):
    """h [B,T,d] -> h at the last real field."""
    idx = (nf - 1).clamp(min=0)[:, None, None].expand(-1, 1, h.shape[-1])
    return h.gather(1, idx)[:, 0]


class GRUBaseline(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.te, self.re = nn.Embedding(N_TYPES, d), nn.Embedding(N_REPRS, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.pad, self.tail, self.align = nn.Linear(d, N_PAD), nn.Linear(d, N_PAD), nn.Linear(d, N_ALIGN)

    def forward(self, x, rep, nf):
        h, _ = self.gru(self.te(x) + self.re(rep)[:, None])
        hl = _last(h, nf)
        return self.pad(h), self.tail(hl), self.align(hl)


class TransformerBaseline(nn.Module):
    """Small causal pre-LN transformer. pos = 'learned' | 'none'."""

    def __init__(self, d=64, layers=3, heads=4, pos="learned", t_max=160):
        super().__init__()
        self.te, self.re = nn.Embedding(N_TYPES, d), nn.Embedding(N_REPRS, d)
        self.pe = nn.Embedding(t_max, d) if pos == "learned" else None
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.pad, self.tail, self.align = nn.Linear(d, N_PAD), nn.Linear(d, N_PAD), nn.Linear(d, N_ALIGN)

    def forward(self, x, rep, nf):
        T = x.shape[1]
        z = self.te(x) + self.re(rep)[:, None]
        if self.pe is not None:
            z = z + self.pe(torch.arange(T))[None]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = self.enc(z, mask=causal)
        hl = _last(h, nf)
        return self.pad(h), self.tail(hl), self.align(hl)


class MLPBaseline(nn.Module):
    """Flat MLP over a fixed number of field slots (no weight sharing)."""

    def __init__(self, t_max=128, width=256):
        super().__init__()
        self.t_max = t_max
        self.net = nn.Sequential(
            nn.Linear(t_max * (N_TYPES + 1) + N_REPRS, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, t_max * N_PAD + N_PAD + N_ALIGN))

    def forward(self, x, rep, nf):
        B, T = x.shape
        tok = torch.where(torch.arange(T)[None] < nf[:, None], x, torch.full_like(x, N_TYPES))
        tok = F.pad(tok, (0, self.t_max - T), value=N_TYPES)
        inp = torch.cat([F.one_hot(tok, N_TYPES + 1).float().flatten(1), F.one_hot(rep, N_REPRS).float()], 1)
        o = self.net(inp)
        pad = o[:, : self.t_max * N_PAD].view(B, self.t_max, N_PAD)[:, :T]
        return pad, o[:, -N_PAD - N_ALIGN: -N_ALIGN], o[:, -N_ALIGN:]


class EGMBackprop(nn.Module):
    """The exact EGM forward computation, trained by backprop through the chain.

    Ablation: same graph, same parameters, different credit assignment.
    """

    def __init__(self, egm):
        super().__init__()
        self.fid, self.eid = torch.tensor(egm.fid), torch.tensor(egm.eid)
        self.route = egm.route
        for k, v in egm.p.items():
            t = torch.tensor(np.array(v))
            if egm.route and k in ("U", "Uy"):
                self.register_buffer(k, t)
            else:
                setattr(self, k, nn.Parameter(t))

    def forward(self, x, rep, nf):
        B, T = x.shape
        f = self.fid[rep[:, None], x]
        h = torch.zeros(B, self.W.shape[-1], dtype=self.W.dtype)
        H, Y = [h], []
        for t in range(T):
            r = torch.tanh(h)[:, :, None]
            Y.append((self.V[f[:, t]] @ r)[:, :, 0] + self.c[f[:, t]] + self.Uy[rep])
            h = (self.W[f[:, t]] @ r)[:, :, 0] + self.b[f[:, t]] + self.U[rep]
            H.append(h)
        H = torch.stack(H, 1)
        hn = torch.tanh(H.gather(1, nf[:, None, None].expand(-1, 1, H.shape[-1]))[:, 0])[:, :, None]
        e = self.eid[rep]
        return (torch.stack(Y, 1), (self.Vt[e] @ hn)[:, :, 0] + self.ct[e],
                (self.Va[e] @ hn)[:, :, 0] + self.ca[e])


def to_torch(batch):
    return {k: torch.as_tensor(v) for k, v in batch.items()}


def loss_fn(model, tb):
    """Sum of cross entropies over fields + tail + align, mean over the batch."""
    pad, tail, align = model(tb["x"], tb["rep"], tb["nf"])
    lp = F.cross_entropy(pad.flatten(0, 1), tb["pads"].flatten(), reduction="none")
    lp = (lp * tb["mask"].flatten().to(lp.dtype)).sum()
    B = tb["x"].shape[0]
    return (lp + F.cross_entropy(tail, tb["tail"], reduction="sum")
            + F.cross_entropy(align, tb["align"], reduction="sum")) / B


@torch.no_grad()
def predict(model, batch):
    tb = to_torch(batch)
    pad, tail, align = model(tb["x"], tb["rep"], tb["nf"])
    return pad.argmax(-1).numpy(), tail.argmax(-1).numpy(), align.argmax(-1).numpy()

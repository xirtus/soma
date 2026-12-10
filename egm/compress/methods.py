# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot (no training) re-expressions of the 84 MLP matrices of Qwen3-0.6B.

Every method returns (new_weights, bits) where bits is the full storage cost of
the MLP matrices, so bpw = bits / (number of original MLP weights).
"""
import sys, math, numpy as np, torch
from common import *

FP = 16  # bits for a float kept as fp16


def rtn_mat(w, bits, group=64):
    """MLX-style affine quantisation in groups of 64 along the input axis."""
    sh = w.shape; g = w.reshape(-1, group)
    lo, hi = g.min(1, keepdim=True).values, g.max(1, keepdim=True).values
    sc = (hi - lo).clamp_min(1e-12) / (2**bits - 1)
    return (torch.round((g - lo) / sc) * sc + lo).reshape(sh), w.numel() * (bits + 2 * FP / group)


def rtn(ws, bits):
    out = {}; tot = 0
    for k, w in ws.items():
        out[k], b = rtn_mat(w, bits); tot += b
    return out, tot


def in_cov(acts, layer, ws):
    x = torch.from_numpy(np.asarray(acts[layer], dtype=np.float32))
    cin = x.T @ x / len(x)
    g = F.silu(x @ ws[(layer, "gate_proj")].T) * (x @ ws[(layer, "up_proj")].T)
    return cin.double(), (g.T @ g / len(g)).double()


def whiten(c, eps=1e-2):
    c = c + eps * c.diag().mean() * torch.eye(len(c), dtype=c.dtype)
    s = torch.linalg.cholesky(c)
    return s, torch.linalg.inv(s)


def svd_own(ws, acts, r, aware=True):
    """Per-layer rank-r, activation-whitened (as in SVD-LLM). fp16 factors."""
    out = {}; tot = 0; L = max(k[0] for k in ws) + 1
    for l in range(L):
        cin, cmid = in_cov(acts, l, ws)
        for t in TYPES:
            w = ws[(l, t)].double()
            if aware:
                s, si = whiten(cmid if t == "down_proj" else cin)
                u, sv, vh = torch.linalg.svd(w @ s, full_matrices=False)
                out[(l, t)] = ((u[:, :r] * sv[:r]) @ vh[:r] @ si).float()
            else:
                u, sv, vh = torch.linalg.svd(w, full_matrices=False)
                out[(l, t)] = ((u[:, :r] * sv[:r]) @ vh[:r]).float()
            tot += r * (w.shape[0] + w.shape[1]) * FP
    return out, tot


def shared_basis(ws, acts, r, group):
    """Basis Sharing (Wang et al. 2025) on the residual-stream side: layers in
    a group of `group` share one rank-r basis; each keeps its own coefficients."""
    out = {}; tot = 0; L = max(k[0] for k in ws) + 1
    for g0 in range(0, L, group):
        ls = list(range(g0, min(L, g0 + group)))
        cin = sum(in_cov(acts, l, ws)[0] for l in ls) / len(ls)
        s, si = whiten(cin)
        for t in TYPES:
            if t == "down_proj":   # shared OUTPUT basis in the residual stream
                # basis of the MLPs' pooled OUTPUT covariance (plain weight SVD
                # ignores Qwen3's outlier channels and is catastrophic)
                gram = sum(ws[(l, t)].double() @ in_cov(acts, l, ws)[1] @ ws[(l, t)].double().T for l in ls)
                ev, evec = torch.linalg.eigh(gram); u = evec[:, -r:]
                for l in ls: out[(l, t)] = (u @ (u.T @ ws[(l, t)].double())).float()
            else:                  # shared INPUT basis, activation-whitened
                gram = sum((ws[(l, t)].double() @ s).T @ (ws[(l, t)].double() @ s) for l in ls)
                ev, evec = torch.linalg.eigh(gram); v = evec[:, -r:]
                for l in ls: out[(l, t)] = (ws[(l, t)].double() @ s @ v @ v.T @ si).float()
            tot += (r * 1024 + len(ls) * r * 3072) * FP
    return out, tot


def kmeans(x, k, iters=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        a = assign(x, c)
        sums = torch.zeros_like(c).index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=k).clamp_min(1)[:, None]
        c = sums / cnt
    return c


def assign(x, c, chunk=200_000):
    cn = (c * c).sum(1)
    return torch.cat([(cn[None] - 2 * x[i:i + chunk] @ c.T).argmin(1)
                      for i in range(0, len(x), chunk)])


def vq(ws, d, k, sample=400_000):
    """Vector quantisation: rows scaled to unit RMS, split into d-vectors,
    one k-entry codebook per matrix. Cost = indices + codebook + row scales."""
    out = {}; tot = 0
    for key, w in ws.items():
        sc = w.pow(2).mean(1, keepdim=True).sqrt()
        x = (w / sc).reshape(-1, d)
        g = torch.Generator().manual_seed(0)
        c = kmeans(x[torch.randperm(len(x), generator=g)[:sample]], k)
        out[key] = (c[assign(x, c)].reshape(w.shape) * sc)
        tot += len(x) * math.log2(k) + k * d * FP + w.shape[0] * FP
    return out, tot


def tie_layers(ws, group):
    """ALBERT-style: every group of layers uses the mean of its MLP matrices."""
    out = {}; L = max(k[0] for k in ws) + 1; tot = 0
    for g0 in range(0, L, group):
        ls = list(range(g0, min(L, g0 + group)))
        for t in TYPES:
            m = sum(ws[(l, t)] for l in ls) / len(ls)
            for l in ls: out[(l, t)] = m
            tot += m.numel() * FP
    return out, tot


def rel_err(ws, new):
    num = sum((ws[k] - new[k]).pow(2).sum().item() for k in ws)
    return num / sum(ws[k].pow(2).sum().item() for k in ws)


def main():
    which = sys.argv[1:]
    m = load_model(); lp = teacher_logprobs(m); acts = calib_acts(m)
    orig = {k: v.clone() for k, v in mlp_weights(m).items()}
    n = sum(v.numel() for v in orig.values())
    base = float(open(f"{CACHE}/float_nll.txt").read()) if os.path.exists(f"{CACHE}/float_nll.txt") else None
    if base is None:
        base = evaluate(m, lp)["nll"]; open(f"{CACHE}/float_nll.txt", "w").write(str(base))
    jobs = {
        "rtn8": lambda: rtn(orig, 8), "rtn4": lambda: rtn(orig, 4), "rtn3": lambda: rtn(orig, 3),
        "rtn2": lambda: rtn(orig, 2),
        "svd_r512": lambda: svd_own(orig, acts, 512), "svd_r256": lambda: svd_own(orig, acts, 256),
        "svd_r128": lambda: svd_own(orig, acts, 128),
        "svd_plain_r256": lambda: svd_own(orig, acts, 256, aware=False),
        "share2_r512": lambda: shared_basis(orig, acts, 512, 2),
        "share4_r512": lambda: shared_basis(orig, acts, 512, 4),
        "share28_r512": lambda: shared_basis(orig, acts, 512, 28),
        "share4_r256": lambda: shared_basis(orig, acts, 256, 4),
        "vq_d2_k256": lambda: vq(orig, 2, 256), "vq_d4_k256": lambda: vq(orig, 4, 256),
        "vq_d4_k4096": lambda: vq(orig, 4, 4096), "vq_d8_k256": lambda: vq(orig, 8, 256),
        "vq_d8_k4096": lambda: vq(orig, 8, 4096),
        "tie2": lambda: tie_layers(orig, 2), "tie4": lambda: tie_layers(orig, 4),
    }
    for name in (which or jobs):
        t0 = time.time()
        new, bits = jobs[name]()
        set_mlp_weights(m, new)
        r = evaluate(m, lp)
        log_result(name, dict(bpw_mlp=round(bits / n, 3), ppl_ratio=math.exp(r["nll"] - base),
                              kl=r["kl"], ppl=r["ppl"], weight_rel_err=rel_err(orig, new),
                              secs=round(time.time() - t0)))
        set_mlp_weights(m, orig)


if __name__ == "__main__":
    main()

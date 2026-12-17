# SPDX-License-Identifier: GPL-3.0-or-later
"""Trained re-expressions of the Qwen3-0.6B MLP blocks, all given the same
training: block-output distillation on cached WikiText-2 train activations.

  tucker   the "typed factor graph": per matrix type ONE neuron-side basis and
           ONE residual-side basis shared by all 28 layers, plus a small core
           per layer  (W_l = A_type @ C_l @ B_type)
  sharev   milder sharing: one residual-side basis per type, per-layer factor
           on the neuron side  (W_l = P_l @ S_type)
  lowrank  per-layer U_l @ V_l, nothing shared (dense of the same size, v1)
  prune    per-layer narrower MLP, nothing shared (dense of the same size, v2)
  ste      dense weights at k bits, straight-through training (low-bit baseline)

usage: distill.py KIND SIZE [steps] [batch] [lr]
"""
import sys, math, numpy as np, torch, torch.nn as nn
from common import *
from methods import rtn_mat, FP, in_cov, whiten

L = 28


def topvecs(gram, r):
    ev, evec = torch.linalg.eigh(gram.double())
    return evec[:, -r:].float()


class Tucker(nn.Module):
    """Init is activation-aware on the residual-stream side (pooled input
    covariance for gate/up, pooled MLP-output covariance for down)."""
    def __init__(self, ws, rn, rr, covs):
        super().__init__()
        self.A = nn.ParameterDict(); self.B = nn.ParameterDict(); self.C = nn.ParameterDict()
        s, si = whiten(sum(c[0] for c in covs) / L)
        for t in TYPES:
            mats = [ws[(l, t)].double() for l in range(L)]
            if t == "down_proj":      # [1024 out(resid), 3072 in(neuron)]
                a = topvecs(sum(m @ covs[l][1] @ m.T for l, m in enumerate(mats)), rr).double()
                b = topvecs(sum(m.T @ m for m in mats), rn).double().T
            else:                     # [3072 out(neuron), 1024 in(resid)]
                a = topvecs(sum(m @ m.T for m in mats), rn).double()
                v = topvecs(sum((m @ s).T @ (m @ s) for m in mats), rr).double()
                b = v.T @ si; binv = s @ v          # b @ binv = I
            self.A[t] = nn.Parameter(a.float()); self.B[t] = nn.Parameter(b.float().contiguous())
            for l in range(L):
                c = a.T @ mats[l] @ (b.T if t == "down_proj" else binv)
                self.C[f"{t}{l}"] = nn.Parameter(c.float())
    def parts(self, l, t, q=None):
        ps = [self.A[t], self.C[f"{t}{l}"], self.B[t]]
        return [rtn_mat(p.data, q)[0] for p in ps] if q else ps
    def apply(self, l, t, x):
        a, c, b = self.parts(l, t)
        return ((x @ b.T) @ c.T) @ a.T
    def weight(self, l, t, q=None):
        a, c, b = self.parts(l, t, q)
        return a @ c @ b
    def nparams(self):
        return sum(p.numel() for p in self.parameters())


class LowRank(nn.Module):
    def __init__(self, ws, r, covs):
        super().__init__()
        self.U = nn.ParameterDict(); self.V = nn.ParameterDict()
        for (l, t), w in ws.items():
            s, si = whiten(covs[l][1] if t == "down_proj" else covs[l][0])
            u, sv, vh = torch.linalg.svd(w.double() @ s, full_matrices=False)
            self.U[f"{t}{l}"] = nn.Parameter((u[:, :r] * sv[:r].sqrt()).float())
            self.V[f"{t}{l}"] = nn.Parameter((sv[:r].sqrt()[:, None] * vh[:r] @ si).float())
    def parts(self, l, t, q=None):
        ps = [self.U[f"{t}{l}"], self.V[f"{t}{l}"]]
        return [rtn_mat(p.data, q)[0] for p in ps] if q else ps
    def apply(self, l, t, x):
        u, v = self.parts(l, t); return (x @ v.T) @ u.T
    def weight(self, l, t, q=None):
        u, v = self.parts(l, t, q); return u @ v
    def nparams(self):
        return sum(p.numel() for p in self.parameters())


class ShareV(nn.Module):
    """Milder sharing (Basis Sharing, trained): ONE residual-side basis per
    matrix type for all layers, a full per-layer factor on the neuron side."""
    def __init__(self, ws, r, covs):
        super().__init__()
        self.S = nn.ParameterDict(); self.P = nn.ParameterDict()
        s, si = whiten(sum(c[0] for c in covs) / L)
        for t in TYPES:
            mats = [ws[(l, t)].double() for l in range(L)]
            if t == "down_proj":
                a = topvecs(sum(m @ covs[l][1] @ m.T for l, m in enumerate(mats)), r).double()
                self.S[t] = nn.Parameter(a.float())
                for l in range(L): self.P[f"{t}{l}"] = nn.Parameter((a.T @ mats[l]).float())
            else:
                v = topvecs(sum((m @ s).T @ (m @ s) for m in mats), r).double()
                self.S[t] = nn.Parameter((v.T @ si).float().contiguous())
                for l in range(L): self.P[f"{t}{l}"] = nn.Parameter((mats[l] @ s @ v).float())
    def parts(self, l, t, q=None):
        ps = [self.S[t], self.P[f"{t}{l}"]] if t == "down_proj" else [self.P[f"{t}{l}"], self.S[t]]
        return [rtn_mat(p.data, q)[0] for p in ps] if q else ps
    def apply(self, l, t, x):
        u, v = self.parts(l, t); return (x @ v.T) @ u.T
    def weight(self, l, t, q=None):
        u, v = self.parts(l, t, q); return u @ v
    def nparams(self):
        return sum(p.numel() for p in self.parameters())


class Prune(nn.Module):
    def __init__(self, ws, n, acts):
        super().__init__()
        self.W = nn.ParameterDict(); self.keep = {}
        for l in range(L):
            x = torch.from_numpy(np.asarray(acts[l][:4096], dtype=np.float32))
            h = F.silu(x @ ws[(l, "gate_proj")].T) * (x @ ws[(l, "up_proj")].T)
            score = h.pow(2).mean(0) * ws[(l, "down_proj")].pow(2).sum(0)
            k = score.topk(n).indices.sort().values; self.keep[l] = k
            self.W[f"gate_proj{l}"] = nn.Parameter(ws[(l, "gate_proj")][k].clone())
            self.W[f"up_proj{l}"] = nn.Parameter(ws[(l, "up_proj")][k].clone())
            self.W[f"down_proj{l}"] = nn.Parameter(ws[(l, "down_proj")][:, k].clone())
    def apply(self, l, t, x):
        return x @ self.W[f"{t}{l}"].T
    def weight(self, l, t, q=None):
        w = self.W[f"{t}{l}"].data
        w = rtn_mat(w, q)[0] if q and w.numel() % 64 == 0 else w
        full = torch.zeros(3072, 1024) if t != "down_proj" else torch.zeros(1024, 3072)
        if t == "down_proj": full[:, self.keep[l]] = w
        else: full[self.keep[l]] = w
        return full
    def nparams(self):
        return sum(p.numel() for p in self.parameters())


class STE(nn.Module):
    def __init__(self, ws, bits):
        super().__init__()
        self.bits = bits
        self.W = nn.ParameterDict({f"{t}{l}": nn.Parameter(w.clone()) for (l, t), w in ws.items()})
    def q(self, w):
        return w + (rtn_mat(w.detach(), self.bits)[0] - w).detach()
    def apply(self, l, t, x):
        return x @ self.q(self.W[f"{t}{l}"]).T
    def weight(self, l, t, q=None):
        return rtn_mat(self.W[f"{t}{l}"].data, self.bits)[0]
    def nparams(self):
        return sum(p.numel() for p in self.parameters())


def block(f, l, x):
    return f(l, "down_proj", F.silu(f(l, "gate_proj", x)) * f(l, "up_proj", x))


def main():
    kind, size = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
    torch.manual_seed(0)
    m = load_model(); lp = teacher_logprobs(m); acts = calib_acts(m, 128, 256)
    orig = {k: v.clone() for k, v in mlp_weights(m).items()}
    n = sum(v.numel() for v in orig.values())
    base = float(open(f"{CACHE}/float_nll.txt").read())
    covs = [in_cov(acts, l, orig) for l in range(L)] if kind in ("tucker", "lowrank", "sharev") else None
    if kind == "tucker":
        rn, rr = map(int, size.split("x")); st = Tucker(orig, rn, rr, covs)
    elif kind == "lowrank": st = LowRank(orig, int(size), covs)
    elif kind == "sharev": st = ShareV(orig, int(size), covs)
    elif kind == "prune": st = Prune(orig, int(size), acts)
    elif kind == "ste": st = STE(orig, int(size))
    name = f"{kind}_{size}"

    def score(tag, q=None, step=steps):
        with torch.no_grad():
            set_mlp_weights(m, {(l, t): st.weight(l, t, q) for l in range(L) for t in TYPES})
            r = evaluate(m, lp)
            set_mlp_weights(m, orig)
        bits = n * (st.bits + 0.5) if kind == "ste" else st.nparams() * ((q + 0.5) if q else FP)
        log_result(f"{name}_{tag}", dict(bpw_mlp=round(bits / n, 3), params_frac=round(st.nparams() / n, 4),
                   ppl_ratio=math.exp(r["nll"] - base), kl=r["kl"], steps=step, batch=batch, lr=lr),
                   path=f"{WORK}/distill.jsonl")

    score("init_fp16", step=0)
    opt = torch.optim.Adam(st.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    tf = lambda l, t, x: x @ orig[(l, t)].T
    rng = np.random.default_rng(0); N = acts.shape[1]; t0 = time.time()
    for s in range(steps):
        opt.zero_grad(); tot = 0.0
        for l in range(L):
            idx = np.sort(rng.choice(N, batch, replace=False))
            x = torch.from_numpy(np.asarray(acts[l][idx], dtype=np.float32))
            with torch.no_grad(): y = block(tf, l, x)
            loss = (block(st.apply, l, x) - y).pow(2).mean() / y.pow(2).mean()
            loss.backward(); tot += loss.item()
        opt.step(); sched.step()
        if s % 10 == 0 or s == steps - 1:
            print(f"{name} step {s} rel_out_err {tot / L:.4f} {time.time() - t0:.0f}s", flush=True)
    score("trained_fp16")
    if kind != "ste":
        score("trained_q4", q=4)
    torch.save(st.state_dict(), f"{WORK}/{name}.pt")


if __name__ == "__main__":
    main()

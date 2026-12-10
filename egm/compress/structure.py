# SPDX-License-Identifier: GPL-3.0-or-later
"""How much shared structure do the raw MLP weights of Qwen3-0.6B have?

For each MLP matrix type (gate/up/down) across the 28 layers:
  * own-rank energy: share of squared norm kept by a layer's own top-r SVD
  * shared-basis energy: share kept when all layers must use ONE rank-r basis
    on the residual-stream side (1024-dim), the only side with a common basis
  * the same two numbers for i.i.d. Gaussian matrices (no structure at all)
  * neuron reuse: best cosine match of a neuron's input vector in the next
    layer, against the chance level
  * entropy of plain 4-bit codes (what lossless coding could still save)
"""
import json, lzma, numpy as np, torch
from common import *

def energies(mats, side, ranks):
    # mats: list of [out,in]; side='in' -> basis in input space (W^T W)
    grams = [(m.T @ m if side == "in" else m @ m.T).double() for m in mats]
    tot = sum(g.trace() for g in grams).item()
    own = {r: 0.0 for r in ranks}
    for g in grams:
        ev = torch.linalg.eigvalsh(g).flip(0)
        for r in ranks: own[r] += ev[:r].sum().item()
    ev = torch.linalg.eigvalsh(sum(grams)).flip(0)
    return ({r: own[r] / tot for r in ranks},
            {r: ev[:r].sum().item() / tot for r in ranks})

def quant4_entropy(w, group=64, bits=4):
    w = w.reshape(-1, group)
    lo, hi = w.min(1, keepdim=True).values, w.max(1, keepdim=True).values
    q = torch.round((w - lo) / (hi - lo).clamp_min(1e-12) * (2**bits - 1)).to(torch.uint8)
    p = torch.bincount(q.flatten().long(), minlength=2**bits).double(); p /= p.sum()
    h0 = -(p[p > 0] * p[p > 0].log2()).sum().item()
    raw = q.flatten()[:4_000_000].numpy()
    packed = (raw[0::2] << 4 | raw[1::2]).tobytes()
    return h0, 8 * len(lzma.compress(packed, preset=6)) / len(raw)

def main():
    torch.manual_seed(0)
    m = load_model(); ws = mlp_weights(m); L = len(m.model.layers)
    ranks = [64, 128, 256, 512]
    out = {}
    for t in TYPES:
        mats = [ws[(i, t)] for i in range(L)]
        side = "out" if t == "down_proj" else "in"   # the residual-stream side
        rnd = [torch.randn_like(x) * x.std() for x in mats]
        own, shared = energies(mats, side, ranks)
        rown, rshared = energies(rnd, side, ranks)
        # neuron reuse between neighbouring layers
        cos = []; cos_r = []
        for i in range(0, L - 1, 3):
            a, b = mats[i], mats[i + 1]
            if t == "down_proj": a, b = a.T, b.T
            a = F.normalize(a[:512], dim=1); b = F.normalize(b, dim=1)
            cos.append((a @ b.T).abs().max(1).values.mean().item())
            r = F.normalize(torch.randn_like(b), dim=1)
            cos_r.append((a @ r.T).abs().max(1).values.mean().item())
        h0, lz = quant4_entropy(mats[L // 2])
        out[t] = dict(own=own, shared=shared, gauss_own=rown, gauss_shared=rshared,
                      best_match_cos=float(np.mean(cos)), chance_cos=float(np.mean(cos_r)),
                      code_entropy_bits=h0, lzma_bits_per_weight=lz,
                      kurtosis=float(((mats[L//2]-mats[L//2].mean())**4).mean()/mats[L//2].var()**2))
        print(t, json.dumps(out[t], indent=1), flush=True)
    json.dump(out, open(f"{WORK}/structure.json", "w"), indent=1)

if __name__ == "__main__":
    main()

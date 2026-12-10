# SPDX-License-Identifier: GPL-3.0-or-later
"""Associative memories: how many bits per stored number, and do relations
(correlations between items) help or hurt?

  1. classic Hopfield (Hebbian), random patterns        -> bits per weight
  2. classic Hopfield, correlated patterns (k hidden causes) -> capacity drops
  3. the same correlated patterns stored as "causes + shared dictionary"
  4. modern Hopfield (softmax over stored patterns)     -> a table: 1 bit/number
  5. holographic binding (role * filler, superposed in one vector) against
     writing the same items down directly
"""
import json, math, sys, numpy as np

g = np.random.default_rng(0)
H2 = lambda p: 0.0 if p <= 0 or p >= 1 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def hopfield_err(P, flips=0.05, iters=8):
    """Mean bit error after recall from a 5%-corrupted cue."""
    M, N = P.shape
    W = (P.T @ P).astype(np.float32) / N; np.fill_diagonal(W, 0)
    idx = g.choice(M, min(M, 100), replace=False); X = P[idx].copy().astype(np.float32)
    X[g.random(X.shape) < flips] *= -1
    for _ in range(iters): X = np.where(X @ W >= 0, 1, -1).astype(np.float32)
    return float((X != P[idx]).mean())


def capacity(make, N, grid):
    best = None; rows = []
    for M in grid:
        e = hopfield_err(make(M, N)); rows.append((M, e))
        if e <= 0.01: best = (M, e)
    return best, rows


def random_patterns(M, N): return g.choice([-1, 1], size=(M, N)).astype(np.int8)


def correlated(k):
    def make(M, N):
        A = make.A if getattr(make, "A", None) is not None and make.A.shape[0] == N else g.standard_normal((N, k))
        make.A = A
        S = g.choice([-1, 1], size=(M, k))
        return np.where(S @ A.T >= 0, 1, -1).astype(np.int8)
    make.A = None
    return make


def modern_hopfield(N, M, beta=8.0, flips=0.15):
    P = random_patterns(M, N).astype(np.float32)
    idx = g.choice(M, 200, replace=False); X = P[idx].copy(); X[g.random(X.shape) < flips] *= -1
    a = beta * X @ P.T / math.sqrt(N); a -= a.max(1, keepdims=True); w = np.exp(a); w /= w.sum(1, keepdims=True)
    return float((np.sign(w @ P) != P[idx]).mean())


def hrr(d, F, K, trials=30, one_bit=False):
    """Bind K role-filler pairs into one d-vector; read each filler back."""
    roles = g.choice([-1, 1], size=(K, d)).astype(np.float32)
    book = g.choice([-1, 1], size=(F, d)).astype(np.float32)
    ok = 0
    for _ in range(trials):
        f = g.integers(0, F, K)
        trace = (roles * book[f]).sum(0)
        if one_bit: trace = np.sign(trace + 0.5 * g.choice([-1, 1], size=d))
        ok += ((roles * trace) @ book.T).argmax(1).__eq__(f).sum()
    return ok / (trials * K)


def main():
    out = {}
    N = 1000; nw = N * (N - 1) / 2
    best, rows = capacity(random_patterns, N, [50, 80, 100, 120, 130, 140, 150, 170, 200])
    out["hopfield_random"] = dict(N=N, rows=rows, max_patterns=best[0],
                                  bits_per_weight=best[0] * N * (1 - H2(best[1])) / nw)
    for k in (40, 20):
        mk = correlated(k)
        best, rows = capacity(mk, N, [5, 10, 15, 20, 30, 40, 60, 80, 120])
        out[f"hopfield_correlated_k{k}"] = dict(rows=rows, max_patterns=best[0] if best else 0)
        # structured store of the SAME kind of data: dictionary (N x k floats at 16 bits) + k bits per item
        M = 100_000
        out[f"structured_store_k{k}"] = dict(
            items=M, raw_bits=M * N, stored_bits=N * k * 16 + M * k,
            ratio=M * N / (N * k * 16 + M * k))
    out["modern_hopfield"] = {f"M={M}": dict(bit_err=modern_hopfield(N, M), stored_numbers=M * N,
                                             bits_per_stored_number=1.0) for M in (1000, 10_000, 50_000)}
    d, Fb = 1024, 1024
    rows = []
    for K in (10, 20, 25, 30, 40, 60, 80, 100, 140, 200):
        a, a1 = hrr(d, Fb, K), hrr(d, Fb, K, one_bit=True)
        rows.append(dict(K=K, acc_real=a, acc_1bit=a1))
    k99 = max([r["K"] for r in rows if r["acc_real"] >= 0.99] or [0])
    k99b = max([r["K"] for r in rows if r["acc_1bit"] >= 0.99] or [0])
    out["holographic"] = dict(d=d, fillers=Fb, rows=rows, pairs_at_99=k99, pairs_at_99_1bit=k99b,
        bits_recalled=k99 * math.log2(Fb), trace_bits_real=d * math.ceil(math.log2(2 * k99 + 1)) if k99 else None,
        bits_recalled_1bit=k99b * math.log2(Fb), trace_bits_1bit=d,
        direct_items_in_same_1bit_space=d // int(math.log2(Fb)))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""D12-01 SomaSplat eval stage: reads the saved h_mid dump and runs 5-shot baselines."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

OUTDIR = Path("/content/d12_01_somasplat")
z = np.load(OUTDIR / "hmid_layer14.npz")
Xm = z["h_last"].astype(np.float32)
labels = z["skill_idx"].astype(int)
meta = json.loads((OUTDIR / "hmid_layer14_meta.json").read_text())["records"]
N, D = Xm.shape
LAYER = 14
t0 = time.time()
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

labels = np.array([m["skill_idx"] for m in meta])  # 0..31, 10 each
N, D = Xm.shape


def gaussian_diag_scores(Xtr, ytr, Xte):
    """Class-conditioned diagonal Gaussian with shrinkage to pooled diagonal."""
    gvar = Xtr.var(axis=0, ddof=1)
    out = np.zeros((len(Xte), 32), dtype=np.float64)
    for k in range(32):
        Xk = Xtr[ytr == k]
        mu = Xk.mean(0); var = Xk.var(0, ddof=1)
        v = 0.5 * var + 0.5 * gvar + 1e-5
        q = Xte - mu
        out[:, k] = -0.5 * (np.log(v).sum() + (q * q / v).sum(1))
    return out


def gaussian_rank4_scores(Xtr, ytr, Xte):
    """Class-conditioned Gaussian: mu + shared-diagonal + class-specific rank-4 covariance."""
    gvar = float(Xtr.var(0).mean())
    lam0 = 0.02 * gvar + 1e-6
    out = np.zeros((len(Xte), 32), dtype=np.float64)
    for k in range(32):
        Xk = Xtr[ytr == k].astype(np.float64); mu = Xk.mean(0); C = Xk - mu
        # top 4 principal components of the class covariance
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        U = Vt[:4]  # (4,D) row eigenvectors
        lam = (S[:4] ** 2) / max(1, len(Xk) - 1)
        Q = Xte.astype(np.float64) - mu
        q2 = (Q * Q).sum(1)
        proj = Q @ U.T
        quad = q2 / lam0 - (1.0 / lam0 ** 2) * ((proj ** 2) * (lam / (1.0 + lam / lam0))).sum(1)
        logdet = D * np.log(lam0) + np.log1p(lam / lam0).sum()
        out[:, k] = -0.5 * (logdet + quad)
    return out


def run_split(rng, X):
    """One random 5-shot split; return accuracy per method."""
    tr, te = [], []
    for k in range(32):
        idx = np.where(labels == k)[0]
        rng.shuffle(idx)
        tr.extend(idx[:5]); te.extend(idx[5:])
    tr = np.array(tr); te = np.array(te)
    sc = StandardScaler().fit(X[tr])
    Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])

    # Means / Euclidean / cosine baselines (use standardized vectors)
    mus = np.stack([Xtr[labels[tr] == k].mean(0) for k in range(32)])
    euc = -((Xte[:, None, :] - mus[None]) ** 2).sum(-1)
    Xte_n = Xte / np.clip(np.linalg.norm(Xte, axis=1, keepdims=True), 1e-9, None)
    mus_n = mus / np.clip(np.linalg.norm(mus, axis=1, keepdims=True), 1e-9, None)
    cos = Xte_n @ mus_n.T

    gd = gaussian_diag_scores(Xtr, labels[tr], Xte)
    gr = gaussian_rank4_scores(Xtr, labels[tr], Xte)

    clf = LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")
    clf.fit(Xtr, labels[tr])
    lg = clf.decision_function(Xte)

    M = {"mean_cosine": cos, "euclidean": euc, "gaussian_diag": gd,
         "gaussian_rank4": gr, "logistic": lg}
    acc = {}
    for name, S in M.items():
        pred = S.argmax(1); top2 = np.argsort(-S, axis=1)[:, :2]
        acc[name] = {"top1": float((pred == labels[te]).mean()),
                     "top2": float((top2 == labels[te][:, None]).any(1).mean())}
    return acc, M, labels[te]


splits = 5
results = {k: {"top1": [], "top2": []} for k in ["mean_cosine", "euclidean", "gaussian_diag", "gaussian_rank4", "logistic"]}
for seed in range(splits):
    rng = np.random.RandomState(20261219 + seed)
    a, _M, _ = run_split(rng, Xm)
    print("split", seed, {k: round(v["top1"], 3) for k, v in a.items()}, flush=True)
    for k, v in a.items():
        results[k]["top1"].append(v["top1"]); results[k]["top2"].append(v["top2"])

summary = {k: {"top1_mean": float(np.mean(v["top1"])), "top1_sd": float(np.std(v["top1"], ddof=1)),
               "top2_mean": float(np.mean(v["top2"])), "top2_sd": float(np.std(v["top2"], ddof=1))}
           for k, v in results.items()}
# "best baseline" = best of mean-cosine / euclid / logistic; Gaussian = best of diag/rank4
base_names = ["mean_cosine", "euclidean", "logistic"]
best_base_name = max(base_names, key=lambda k: summary[k]["top1_mean"])
best_gauss_name = max(["gaussian_diag", "gaussian_rank4"], key=lambda k: summary[k]["top1_mean"])
gate_pass = ((summary[best_gauss_name]["top1_mean"] >= summary[best_base_name]["top1_mean"] + 0.05) or
             (summary[best_gauss_name]["top2_mean"] >= summary[best_gauss_name]["top1_mean"] + 0.02))

out = {"schema": "soma.d12_01.somasplat/0.1", "wave": "D12-01", "n": N, "n_skills": 32,
       "layer": LAYER, "feature_primary": "h_last_layer14",
       "results": summary, "best_baseline": best_base_name,
       "best_gaussian": best_gauss_name,
       "gate_pass": bool(gate_pass), "gate": "best gaussian top1 >= best baseline +5pp OR top2 >= top1+2pp",
       "elapsed_s": round(time.time() - t0, 1),
       "note": "5-shots per class, 5 splits; random seed 20261219+split; StandardScaler fit on train split. "
               "Gaussian rank4 uses shared diagonal lam0=0.02*mean_global_var plus top4 class covariance eigens."}
(OUTDIR / "d12_01_results_last.json").write_text(json.dumps(out, indent=2))
print("D12-01 SUMMARY", json.dumps(summary), "best_base", best_base_name, "gate", gate_pass, flush=True)

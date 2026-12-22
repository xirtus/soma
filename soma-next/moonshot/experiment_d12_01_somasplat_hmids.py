#!/usr/bin/env python3
"""D12-01 SomaSplat: Gaussian-splat field vs 5-shot routing baselines.

Data: Wave-300's exact 32-skill x 10-task panel (ARMS_16 + EXTRA_16 = 320).
Feature: one fixed h_mid summary per task = mean-pooled prompt-token hidden
state at layer 14 (of Qwen2.5-Coder-1.5B-Instruct after QERA heal), from the
template prompt (system+user). We also store the last-token state as a
secondary diagnostic but primary is h_mean layer14.

Audit: 5 random 5-shot-per-skill splits (5 train / 5 test per class, 160 train
and 160 test every split). Methods: diagonal Gaussian, rank-4 Gaussian,
mean-cosine, Euclidean-to-mean, regularized multinomial logistic.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave300_super_cart_32skill import ARMS_16, EXTRA_16  # noqa: E402

HOST = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
LAYER = 14
OUTDIR = Path("/content/d12_01_somasplat")
OUTDIR.mkdir(exist_ok=True, parents=True)

# ---------- Phase 1: collect the 320 h_mid features -------------------------
t0 = time.time()
all32 = list(ARMS_16) + list(EXTRA_16)
assert len(all32) == 32 and all(len(x[3]) == 10 for x in all32)

tok = AutoTokenizer.from_pretrained(HOST)
model = AutoModelForCausalLM.from_pretrained(HOST, dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True, device_map={"": 0})
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
qera_heal_attn(model, tok, torch.device("cuda"))

meta = []
hm, hl = [], []
with torch.no_grad():
    for si, entry in enumerate(all32):
        skill, _fb, sysp, items = entry[:4]
        for ti, item in enumerate(items):
            user = item[0] if isinstance(item, (list, tuple)) else item
            txt = tok.apply_chat_template(
                [{"role": "system", "content": sysp}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
            out = model(**enc, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[LAYER][0].float()  # all prompt tokens
            hm.append(h.mean(dim=0).cpu().numpy().astype("float16"))
            hl.append(h[-1].cpu().numpy().astype("float16"))
            meta.append({"skill": skill, "skill_idx": si, "task_idx": ti,
                         "n_prompt_tokens": int(enc["input_ids"].shape[1]),
                         "prompt_sha256": __import__("hashlib").sha256(txt.encode()).hexdigest()})
        print(f"  [{si+1}/32] {skill} done", flush=True)

Xm = np.stack(hm); Xl = np.stack(hl)
np.savez_compressed(OUTDIR / "hmid_layer14.npz", h_mean=Xm, h_last=Xl,
                    skills=np.array([m["skill"] for m in meta]),
                    skill_idx=np.array([m["skill_idx"] for m in meta]),
                    task_idx=np.array([m["task_idx"] for m in meta]))
(OUTDIR / "hmid_layer14_meta.json").write_text(json.dumps(
    {"schema": "soma.d12_01.hmid/0.1", "model": HOST, "layer": LAYER,
     "n": len(meta), "n_skills": 32, "n_per_skill": 10,
     "summary_primary": "h_mean(layer14 over all prompt tokens)",
     "secondary": "h_last(layer14 at final prompt token)",
     "elapsed_s": round(time.time() - t0, 1), "records": meta}, indent=2))
print("hmid dump done", Xm.shape, Xl.shape, "elapsed", round(time.time() - t0, 1), flush=True)


# ---------- Phase 2: 5-shot routing baselines and Gaussian splats ----------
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
        Xk = Xtr[ytr == k]; mu = Xk.mean(0); C = Xk - mu
        # top 4 principal components of the class covariance
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        U = Vt[:4]  # (4,D) row eigenvectors
        lam = (S[:4] ** 2) / max(1, len(Xk) - 1)
        Q = Xte - mu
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
       "layer": LAYER, "feature_primary": "h_mean_layer14",
       "results": summary, "best_baseline": best_base_name,
       "best_gaussian": best_gauss_name,
       "gate_pass": bool(gate_pass), "gate": "best gaussian top1 >= best baseline +5pp OR top2 >= top1+2pp",
       "elapsed_s": round(time.time() - t0, 1),
       "note": "5-shots per class, 5 splits; random seed 20261219+split; StandardScaler fit on train split. "
               "Gaussian rank4 uses shared diagonal lam0=0.02*mean_global_var plus top4 class covariance eigens."}
(OUTDIR / "d12_01_results.json").write_text(json.dumps(out, indent=2))
print("D12-01 SUMMARY", json.dumps(summary), "best_base", best_base_name, "gate", gate_pass, flush=True)

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Train and test the smallest world model on collected experience (design doc section 4a).

The encoder is the frozen language model (vectors from collect.py). Per held-out fold:

  1. each kind of state is reduced to --rank whitened principal directions (fitted on the
     training tasks only);
  2. predictor: affine map (before, action, patched) -> outcome latent, ridge regression.
     This is one `pc_affine` factor: energy 1/2 |outcome - W x - b|^2;
  3. read-out: affine map outcome latent -> "the verifier accepts", fitted on REAL outcome
     latents of the training tasks, then applied to PREDICTED latents of held-out tasks.

The verifier's words reach the model only as a training target. On a held-out task it sees
the prompt and the candidate answers, nothing else.

Pick-of-k per held-out task, compared on what the real verifier said about the pick:

  jepa      highest read-out of the predicted outcome latent
  probe     same inputs, straight ridge regression to the label (no outcome latent)
  logprob   highest mean token log-probability (the model's own confidence)
  random    expected value of a uniform pick
  oracle    best candidate (ceiling)

    python3 egm/jepa/fit.py runs/struct --out runs/struct/result.json --save runs/struct/predictor.egm.safetensors
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

STATES = ("before", "action", "patched", "outcome")
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def load(run_dir):
    run_dir = Path(run_dir)
    rows = [json.loads(l) for l in (run_dir / "rows.jsonl").read_text().splitlines()]
    vecs = dict(np.load(run_dir / "vectors.npz"))
    n = min(len(rows), *(len(v) for v in vecs.values()))
    return rows[:n], {k: v[:n].astype(np.float64) for k, v in vecs.items()}


def pca_fit(x, rank):
    """(mean, projection d x r) so that (x - mean) @ proj has unit variance per direction on x."""
    mu = x.mean(0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    r = int(min(rank, (s > 1e-8 * s[0]).sum()))
    return mu, vt[:r].T / (s[:r] / math.sqrt(len(x)))


def ridge(x, y, lam):
    """(W, b) minimising |y - x W - b|^2 + lam * n * |W|^2."""
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    w = np.linalg.solve(xc.T @ xc + lam * len(x) * np.eye(x.shape[1]), xc.T @ (y - ym))
    return w, ym - xm @ w


def group_folds(groups, k, seed):
    names = sorted(set(groups))
    np.random.default_rng(seed).shuffle(names)
    fold_of = {g: i % k for i, g in enumerate(names)}
    return np.array([fold_of[g] for g in groups])


def ridge_cv(x, y, groups, seed):
    """Ridge with the penalty chosen by 3-fold cross-validation over tasks (squared error)."""
    folds = group_folds(groups, 3, seed)
    best = (math.inf, LAMBDAS[0])
    for lam in LAMBDAS:
        err = 0.0
        for f in range(3):
            tr, te = folds != f, folds == f
            if tr.sum() < 2 or te.sum() == 0:
                continue
            w, b = ridge(x[tr], y[tr], lam)
            err += ((x[te] @ w + b - y[te]) ** 2).sum()
        best = min(best, (err, lam))
    return (*ridge(x, y, best[1]), best[1])


def fit_model(vecs, y, groups, rank, seed=0):
    """Everything learned from one set of training rows."""
    enc = {s: pca_fit(vecs[s], rank) for s in STATES}
    z = {s: (vecs[s] - enc[s][0]) @ enc[s][1] for s in STATES}
    x = np.concatenate([z["before"], z["action"], z["patched"]], 1)
    w, b, lam_p = ridge_cv(x, z["outcome"], groups, seed)
    rw, rb, lam_r = ridge_cv(z["outcome"], y[:, None], groups, seed)
    pw, pb, lam_d = ridge_cv(x, y[:, None], groups, seed)
    return dict(enc=enc, W=w, b=b, read_w=rw, read_b=rb, probe_w=pw, probe_b=pb,
                lambdas=dict(predictor=lam_p, readout=lam_r, probe=lam_d))


def apply_model(m, vecs):
    z = {s: (vecs[s] - m["enc"][s][0]) @ m["enc"][s][1] for s in STATES}
    x = np.concatenate([z["before"], z["action"], z["patched"]], 1)
    pred = x @ m["W"] + m["b"]
    resid = ((z["outcome"] - pred) ** 2).sum(), ((z["outcome"] - z["outcome"].mean(0)) ** 2).sum()
    return dict(jepa=(pred @ m["read_w"] + m["read_b"])[:, 0], probe=(x @ m["probe_w"] + m["probe_b"])[:, 0],
                energy=0.5 * ((z["outcome"] - pred) ** 2).sum(1), resid=resid)


def sign_test(a, b):
    """(wins of a, wins of b, two-sided exact binomial p) over paired per-task values."""
    w, l = int((a > b).sum()), int((a < b).sum())
    n = w + l
    if n == 0:
        return w, l, 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(w, l) + 1)) / 2 ** n
    return w, l, min(1.0, 2 * tail)


def evaluate(rows, vecs, rank=64, folds=10, seed=0, threshold=2):
    tasks = np.array([r["task"] for r in rows])
    level = np.array([r["level"] for r in rows], dtype=np.float64)
    y = (level >= threshold).astype(np.float64)
    lp = np.array([r["logprob"] if r["logprob"] is not None else -math.inf for r in rows])
    names = sorted(set(tasks))
    res = dict(rows=len(rows), tasks=len(names), accept_rate=float(y.mean()), rank=rank, folds=folds,
               level_counts=np.bincount(level.astype(int), minlength=4).tolist())
    mixed = [t for t in names if 0 < y[tasks == t].sum() < (tasks == t).sum()]
    res["tasks_with_mixed_outcomes"] = len(mixed)
    if len(names) < 4 or y.min() == y.max():
        res["verdict"] = "no signal: every answer got the same verdict, or there are too few tasks"
        return res
    folds = min(folds, len(names))
    fold = group_folds(list(tasks), folds, seed)
    scores = dict(jepa=np.zeros(len(rows)), probe=np.zeros(len(rows)), logprob=lp)
    num = den = 0.0
    for f in range(folds):
        tr, te = fold != f, fold == f
        m = fit_model({s: v[tr] for s, v in vecs.items()}, y[tr], list(tasks[tr]), rank, seed)
        out = apply_model(m, {s: v[te] for s, v in vecs.items()})
        scores["jepa"][te], scores["probe"][te] = out["jepa"], out["probe"]
        num, den = num + out["resid"][0], den + out["resid"][1]
    res["outcome_latent_r2"] = float(1 - num / den)
    picks = {k: {} for k in ("jepa", "probe", "logprob", "random", "oracle")}
    lvl = {k: {} for k in picks}
    for t in names:
        idx = np.flatnonzero(tasks == t)
        for k, s in scores.items():
            j = idx[int(np.argmax(s[idx]))]
            picks[k][t], lvl[k][t] = y[j], level[j]
        picks["random"][t], lvl["random"][t] = y[idx].mean(), level[idx].mean()
        picks["oracle"][t], lvl["oracle"][t] = y[idx].max(), level[idx].max()
    res["pick"] = {k: dict(accept=float(np.mean(list(v.values()))), level=float(np.mean(list(lvl[k].values()))),
                           accept_on_mixed=float(np.mean([v[t] for t in mixed])) if mixed else None)
                   for k, v in picks.items()}
    arr = {k: np.array([v[t] for t in names]) for k, v in picks.items()}
    res["sign_tests"] = {}
    for a, b in (("jepa", "logprob"), ("probe", "logprob"), ("jepa", "probe")):
        w, l, p = sign_test(arr[a], arr[b])
        res["sign_tests"][f"{a} vs {b}"] = dict(wins=w, losses=l, p=p)
    # Does each score rank candidates at all? Share of (accepted, rejected) pairs inside a task put in the right order.
    res["within_task_auc"] = {}
    for k, s in scores.items():
        good = tot = 0.0
        for t in mixed:
            idx = np.flatnonzero(tasks == t)
            pos, neg = s[idx][y[idx] == 1], s[idx][y[idx] == 0]
            d = pos[:, None] - neg[None, :]
            good += (d > 0).sum() + 0.5 * (d == 0).sum()
            tot += d.size
        res["within_task_auc"][k] = float(good / tot) if tot else None
    w, l, p = (res["sign_tests"]["jepa vs logprob"][k] for k in ("wins", "losses", "p"))
    res["verdict"] = ("jepa beats logprob" if w > l and p < 0.05 else
                      "logprob beats jepa" if l > w and p < 0.05 else
                      "no difference the sign test can see")
    return res


def save_predictor(path, rows, vecs, rank, threshold, result):
    """The predictor trained on every row, as an .egm.safetensors file (soma.egm/0.3)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from egm.format import SCHEMA, write_safetensors

    y = (np.array([r["level"] for r in rows]) >= threshold).astype(np.float64)
    m = fit_model(vecs, y, [r["task"] for r in rows], rank)
    d, r = vecs["before"].shape[1], m["W"].shape[1]
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)[None]  # first axis: the one instance of the factor type
    tensors = {"predict.W": f32(m["W"].T), "predict.b": f32(m["b"]),
               "read.W": f32(m["read_w"].T), "read.b": f32(m["read_b"])}
    nodes = [{"type": "LATENT_IN", "space": "real", "dim": int(m["W"].shape[0])},
             {"type": "OUTCOME", "space": "real", "dim": int(r)},
             {"type": "ACCEPT", "space": "real", "dim": 1}]
    factors = [{"type": "PREDICT", "count": 1, "energy": "pc_affine",
                "ports": [{"name": "before_action_patched", "node": "LATENT_IN"},
                          {"name": "outcome", "node": "OUTCOME", "weight": "predict.W", "bias": "predict.b"}]},
               {"type": "READ", "count": 1, "energy": "pc_affine",
                "ports": [{"name": "outcome", "node": "OUTCOME"},
                          {"name": "accept", "node": "ACCEPT", "weight": "read.W", "bias": "read.b"}]}]
    for s in STATES:
        mu, proj = m["enc"][s]
        tensors[f"encode.{s}.W"], tensors[f"encode.{s}.b"] = f32(proj.T), f32(-mu @ proj)
        nodes.append({"type": f"SPINE_{s.upper()}", "space": "real", "dim": int(d)})
        nodes.append({"type": f"Z_{s.upper()}", "space": "real", "dim": int(proj.shape[1])})
        factors.append({"type": f"ENCODE_{s.upper()}", "count": 1, "energy": "pc_affine",
                        "ports": [{"name": "spine", "node": f"SPINE_{s.upper()}"},
                                  {"name": "z", "node": f"Z_{s.upper()}", "weight": f"encode.{s}.W", "bias": f"encode.{s}.b"}]})
    graph = {"schema": SCHEMA, "task": "outcome_predictor", "topology": "general", "nodes": nodes, "factors": factors,
             "settle": {"hidden": "forward", "note": "LATENT_IN is Z_BEFORE, Z_ACTION, Z_PATCHED joined; OUTCOME is predicted, never observed, when choosing"},
             "verifier": {"id": rows[0]["source"]},
             "vocab": {"spine": {"model": rows[0].get("model"), "states": {
                 "before": "last token after the prompt", "action": "mean over the answer",
                 "patched": "last token after prompt and answer", "outcome": "last token after prompt, answer and the verifier's words"}}},
             "precision": {"role": "master", "dtype": "F32"},
             "train": {"history": [{"rule": "pca + ridge regression, closed form", "rows": len(rows),
                                    "tasks": len({r["task"] for r in rows}), "lambdas": m["lambdas"]}]},
             "receipt": {"tasks": result["tasks"], "answers": result["rows"],
                         **{f"held_out_accept_{k}": v["accept"] for k, v in result["pick"].items()},
                         "sign_test_p_jepa_vs_logprob": result["sign_tests"]["jepa vs logprob"]["p"]}}
    write_safetensors(path, tensors, {"format": SCHEMA, "egm": json.dumps(graph, separators=(",", ":"))})
    return graph


def table(name, res):
    if "pick" not in res:
        return f"### {name}\n\n{res['rows']} answers on {res['tasks']} tasks. {res['verdict']}.\n"
    out = [f"### {name}\n", f"{res['rows']} answers on {res['tasks']} tasks; the verifier accepted {100 * res['accept_rate']:.1f}% "
           f"of all answers; {res['tasks_with_mixed_outcomes']} tasks had both accepted and rejected answers "
           "(only there can a picker matter).\n",
           "| pick by | accepted | on mixed tasks | mean level (0-3) | right order inside a task |", "|---|---|---|---|---|"]
    for k, v in res["pick"].items():
        auc = res["within_task_auc"].get(k)
        mixed = "" if v["accept_on_mixed"] is None else f"{100 * v['accept_on_mixed']:.1f}%"
        out.append(f"| {k} | {100 * v['accept']:.1f}% | {mixed} | {v['level']:.2f} | {'' if auc is None else f'{auc:.2f}'} |")
    out.append("")
    for k, v in res["sign_tests"].items():
        out.append(f"- {k}: {v['wins']} tasks better, {v['losses']} worse, two-sided sign test p = {v['p']:.3f}")
    out.append(f"- held-out R2 of the predicted outcome latent: {res['outcome_latent_r2']:.2f}")
    out.append(f"- verdict: **{res['verdict']}**\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder written by collect.py")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--also-ranks", default="16,256", help="reported as a sensitivity check; the verdict uses --rank")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=int, default=2, help="level from which an answer counts as accepted")
    ap.add_argument("--out", help="result JSON (a .md table is written next to it)")
    ap.add_argument("--save", help="write the predictor trained on all rows as .egm.safetensors")
    ap.add_argument("--reduced-out", help="write the vectors cut to their top 256 directions (float16), small enough "
                    "to keep with the results and fit again elsewhere; use the folder like a collect.py run")
    a = ap.parse_args()
    rows, vecs = load(a.run)
    res = evaluate(rows, vecs, a.rank, a.folds, a.seed, a.threshold)
    res["sensitivity"] = {}
    for r in [int(x) for x in a.also_ranks.split(",") if x]:
        s = evaluate(rows, vecs, r, a.folds, a.seed, a.threshold)
        res["sensitivity"][f"rank {r}"] = {k: s.get(k) for k in ("pick", "sign_tests", "verdict", "outcome_latent_r2")}
    name = f"{rows[0]['source']} ({rows[0].get('model')}, k={1 + max(r['cand'] for r in rows)}, T={rows[0].get('temperature')})"
    md = table(name, res)
    for k, s in res["sensitivity"].items():
        if s.get("pick"):
            md += (f"- {k}: jepa {100 * s['pick']['jepa']['accept']:.1f}%, probe {100 * s['pick']['probe']['accept']:.1f}%, "
                   f"logprob {100 * s['pick']['logprob']['accept']:.1f}% ({s['verdict']})\n")
    print(md)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        Path(a.out).with_suffix(".md").write_text(md)
    if a.reduced_out:
        out = Path(a.reduced_out)
        out.mkdir(parents=True, exist_ok=True)
        small = {}
        for k, v in vecs.items():
            _, _, vt = np.linalg.svd(v - v.mean(0), full_matrices=False)
            small[k] = ((v - v.mean(0)) @ vt[:256].T).astype(np.float16)
        np.savez_compressed(out / "vectors.npz", **small)
        (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.save and "pick" in res:
        save_predictor(a.save, rows, vecs, a.rank, a.threshold, res)
        print(f"wrote {a.save}")


if __name__ == "__main__":
    main()

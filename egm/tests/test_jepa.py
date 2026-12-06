# SPDX-License-Identifier: GPL-3.0-or-later
"""The world-model experiment's own arithmetic, on made-up experience with a planted signal."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jepa"))
import fit  # noqa: E402
import tasks  # noqa: E402
from egm.format import read_safetensors  # noqa: E402


def planted(n_tasks=60, k=4, d=48, seed=0, signal=1.0):
    """Answers whose quality is one direction in the action state; the outcome state shows the verdict."""
    rng = np.random.default_rng(seed)
    good_dir, verdict_dir = rng.normal(size=d), rng.normal(size=d)
    rows, vecs = [], {s: [] for s in fit.STATES}
    for t in range(n_tasks):
        base = rng.normal(size=d)
        for c in range(k):
            q = rng.normal()
            ok = q > 0.3
            act = rng.normal(size=d) + signal * q * good_dir
            vecs["before"].append(base)
            vecs["action"].append(act)
            vecs["patched"].append(base + 0.5 * act + 0.3 * rng.normal(size=d))
            vecs["outcome"].append(base + 0.5 * act + 4.0 * (1 if ok else -1) * verdict_dir + 0.3 * rng.normal(size=d))
            rows.append(dict(source="planted", task=f"t{t}", cand=c, level=2 if ok else 1,
                             logprob=float(rng.normal()), model="none", temperature=0.8))
    return rows, {s: np.stack(v) for s, v in vecs.items()}


def test_planted_signal_is_found():
    rows, vecs = planted()
    res = fit.evaluate(rows, vecs, rank=16, folds=5)
    p = res["pick"]
    assert p["oracle"]["accept"] >= p["jepa"]["accept"] > p["random"]["accept"] + 0.15
    assert p["jepa"]["accept"] > p["logprob"]["accept"]
    assert res["verdict"] == "jepa beats logprob"
    assert res["within_task_auc"]["jepa"] > 0.8 and abs(res["within_task_auc"]["logprob"] - 0.5) < 0.15


def test_no_signal_is_not_a_win():
    rows, vecs = planted(signal=0.0, seed=1)
    res = fit.evaluate(rows, vecs, rank=16, folds=5)
    assert res["verdict"] == "no difference the sign test can see"


def test_same_verdict_everywhere_says_no_signal():
    rows, vecs = planted(n_tasks=8)
    for r in rows:
        r["level"] = 0
    assert fit.evaluate(rows, vecs)["verdict"].startswith("no signal")


def test_sign_test():
    a, b = np.array([1, 1, 1, 1, 1, 1, 0, 1.0]), np.array([0, 0, 0, 0, 0, 0, 1, 1.0])
    w, l, p = fit.sign_test(a, b)
    assert (w, l) == (6, 1) and abs(p - 0.125) < 1e-12


def test_predictor_file_is_a_valid_egm(tmp_path):
    rows, vecs = planted(n_tasks=20)
    res = fit.evaluate(rows, vecs, rank=8, folds=4)
    path = tmp_path / "p.egm.safetensors"
    graph = fit.save_predictor(path, rows, vecs, 8, 2, res)
    tensors, meta = read_safetensors(path)
    assert json.loads(meta["egm"]) == graph
    named = {p[k] for f in graph["factors"] for p in f["ports"] for k in ("weight", "bias") if k in p}
    assert named == set(tensors)
    # The file alone reproduces the scores: encode, predict, read out.
    m = fit.fit_model(vecs, (np.array([r["level"] for r in rows]) >= 2).astype(float), [r["task"] for r in rows], 8)
    want = fit.apply_model(m, vecs)["jepa"]
    z = [vecs[s] @ tensors[f"encode.{s}.W"][0].T + tensors[f"encode.{s}.b"][0] for s in ("before", "action", "patched")]
    pred = np.concatenate(z, 1) @ tensors["predict.W"][0].T + tensors["predict.b"][0]
    got = (pred @ tensors["read.W"][0].T + tensors["read.b"][0])[:, 0]
    assert np.allclose(got, want, atol=1e-3)
    try:
        import soma_contract as sc
    except ImportError:
        return
    assert sc.validate(graph, allow_draft=True) == "egm"  # soma.egm/0.3 is a draft of the contract


def test_struct_verifier():
    t = tasks.make_tasks(6, seed=3)[5]
    right = json.dumps({"types": [tasks.NAMES[i] for i in t["types"]]})
    assert tasks.verify(right, t) == (3, "PASS: offsets, size and alignment all match.")
    assert tasks.verify("no idea", t)[0] == 0
    wrong = list(t["types"])
    wrong[t["hidden"][0]] = (wrong[t["hidden"][0]] + 3) % 8
    level, msg = tasks.verify(json.dumps({"types": [tasks.NAMES[i] for i in wrong]}), t)
    assert level in (1, 2) and (level == 2 or msg.startswith("FAIL"))
    assert tasks.make_tasks(6, seed=3)[5] == t


def test_one_field_verifier():
    t = tasks.make_tasks(6, seed=3, ks=(1,))[2]
    i = t["hidden"][0]
    assert "?" in tasks.one_prompt(t) and tasks.one_prompt(t).count(": ?") == 1
    assert tasks.one_verify(f"It is {tasks.NAMES[t['types'][i]]}.", t)[0] == 3
    assert tasks.one_verify("a float", t)[0] == 0
    levels = [tasks.one_verify(n, t)[0] for n in tasks.NAMES]
    assert 1 in levels and all(l in (1, 2, 3) for l in levels)
    assert tasks.one_verify("[u16; 3]", t)[0] == tasks.one_verify("[u16;3]", t)[0]

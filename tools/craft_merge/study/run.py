# SPDX-License-Identifier: Apache-2.0
"""Run the merge study: build every merge of the four slice crafts, score them, apply the gate.

  python run.py --base DIR --data DIR --crafts DIR --work DIR

--crafts holds one adapter directory per slice (train.py output). Writes merges under
<work>/merges/, scores to <work>/scores.json and the table to <work>/results.md + results.json.

Gate (brief H2): a merged craft keeps >= 90% of each source craft's gain on that craft's own slice
(gain = base loss - craft loss on held-out tasks), and the base suite gets no worse than the bare
base by more than --base-tol (relative loss).
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLICES = ["struct-aligned", "struct-packed", "frame-ck8", "frame-ck16"]

W4 = ["--weights", "0.25,0.25,0.25,0.25"]
W2 = ["--weights", "0.5,0.5,0.5,0.5"]
MERGES = [  # (name, method, rank, extra args); weights default to 1 per source
    ("concat-r64", "concat", 64, []),                 # exact sum of the four updates
    ("mean-r64", "concat", 64, W4),                   # exact mean
    ("ta05-r64", "concat", 64, W2),                   # task arithmetic, lambda 0.5, exact
    ("linear", "linear", 16, W4),                     # PEFT 'linear' averaging of factors
    ("ta05-r16", "ta", 16, W2),
    ("ties-r16", "ties", 16, ["--density", "0.2"]),   # TIES disjoint mean, lambda 1
    ("dare-r16", "dare", 16, ["--density", "0.3", *W4]),
    ("nu-ta-r16", "nu-ta", 16, []),
    ("nu-ta-r32", "nu-ta", 32, []),
    ("nu-ta05-r16", "nu-ta", 16, W2),
    ("nu-ties-r16", "nu-ties", 16, ["--density", "0.2"]),
    ("ta-mean-r16", "ta", 16, W4),                    # uniform rank 16, mean weights
    ("nu-mean-r16", "nu-ta", 16, W4),                 # same budget and weights, Net Utility allocation
    ("nu-dare-r16", "nu-dare", 16, ["--density", "0.3", *W4]),
    ("ta033-r64", "concat", 64, ["--weights", "0.33,0.33,0.33,0.33"]),  # weight picked on the val split
]


def table(scores, merges, base_tol):
    base = scores["base"]
    gain = {s: base[s]["nll"] - scores[s][s]["nll"] for s in SLICES}
    rows, out = [], {"gain": gain, "configs": {}}
    for name in SLICES + [m[0] for m in merges]:
        if name not in scores:
            continue
        sc = scores[name]
        ret = {s: (base[s]["nll"] - sc[s]["nll"]) / gain[s] if gain[s] > 0 else None for s in SLICES}
        breg = sc["base"]["nll"] / base["base"]["nll"] - 1
        passed = all(r is not None and r >= 0.9 for r in ret.values()) and breg <= base_tol
        out["configs"][name] = {"retention": ret, "base_suite_rel_change": breg,
                                "nll": {s: sc[s]["nll"] for s in SLICES + ["base"]},
                                "gate": passed if name not in SLICES else None}
        cells = " | ".join(f"{sc[s]['nll']:.4f} ({100 * ret[s]:.0f}%)" for s in SLICES)
        g = "—" if name in SLICES else ("PASS" if passed else "fail")
        rows.append(f"| {name} | {cells} | {sc['base']['nll']:.4f} ({100 * breg:+.1f}%) | {g} |")
    head = ("| config | " + " | ".join(SLICES) + " | base suite | gate |\n|" + "---|" * (len(SLICES) + 3) + "\n"
            + f"| bare base | " + " | ".join(f"{base[s]['nll']:.4f}" for s in SLICES) + f" | {base['base']['nll']:.4f} | |\n")
    return head + "\n".join(rows) + "\n", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--crafts", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--base-tol", type=float, default=0.01)
    ap.add_argument("--only", help="comma-separated merge names")
    a = ap.parse_args()
    work = Path(a.work)
    (work / "merges").mkdir(parents=True, exist_ok=True)
    srcs = [str(Path(a.crafts) / s) for s in SLICES]
    merges = [m for m in MERGES if not a.only or m[0] in a.only.split(",")]
    for name, method, rank, extra in merges:
        out = work / "merges" / name
        if not (out / "adapters.safetensors").is_file():
            subprocess.run([sys.executable, str(HERE.parent / "craft_merge.py"), *srcs, "--method", method,
                            "--rank", str(rank), "--out", str(out), *extra], check=True, stdout=subprocess.DEVNULL)
    scores_p = work / "scores.json"
    have = json.loads(scores_p.read_text()) if scores_p.is_file() else {}
    todo = [] if "base" in have else []
    adapters = [(s, Path(a.crafts) / s) for s in SLICES] + [(m[0], work / "merges" / m[0]) for m in merges]
    args = [f"{n}={d}" for n, d in adapters if n not in have]
    cmd = [sys.executable, str(HERE / "score.py"), "--base", a.base, "--data", a.data, "--out", str(scores_p)]
    if "base" in have:
        cmd.append("--no-base")
    if args or "base" not in have:
        subprocess.run(cmd + sum((["--adapter", x] for x in args), []), check=True)
    scores = json.loads(scores_p.read_text())
    md, res = table(scores, merges, a.base_tol)
    for name, *_ in merges:
        mj = json.loads((work / "merges" / name / "merge.json").read_text())
        res["configs"][name]["mean_rank"] = mj["mean_rank"]
        res["configs"][name]["net_utility"] = mj.get("net_utility")
    (work / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (work / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

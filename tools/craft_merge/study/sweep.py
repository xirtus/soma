# SPDX-License-Identifier: Apache-2.0
"""Pick the merge weight (lambda, same for every source) on the validation split only.

  python sweep.py --base DIR --val DIR --crafts DIR --work DIR --method concat --rank 64 \\
      --lambdas 0.25,0.33,0.4,0.5 [--extra "--density 0.3"]

Scores the bare base and each craft on the val slices (once, cached), then every lambda, and prints
the minimum retention over slices for each. The best lambda is then run on the eval split by run.py.
"""
import argparse, json, shlex, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLICES = ["struct-aligned", "struct-packed", "frame-ck8", "frame-ck16"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--crafts", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lambdas", required=True)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    sp = work / "val_scores.json"
    srcs = [str(Path(a.crafts) / s) for s in SLICES]
    todo = []
    have = json.loads(sp.read_text()) if sp.is_file() else {}
    todo += [f"{s}={Path(a.crafts) / s}" for s in SLICES if s not in have]
    names = []
    for lam in a.lambdas.split(","):
        name = f"{a.method}-r{a.rank}-l{lam}"
        names.append((name, float(lam)))
        out = work / "merges" / name
        if not (out / "adapters.safetensors").is_file():
            subprocess.run([sys.executable, str(HERE.parent / "craft_merge.py"), *srcs, "--method", a.method,
                            "--rank", str(a.rank), "--weights", ",".join([lam] * len(srcs)), "--out", str(out),
                            *shlex.split(a.extra)], check=True, stdout=subprocess.DEVNULL)
        if name not in have:
            todo.append(f"{name}={out}")
    cmd = [sys.executable, str(HERE / "score.py"), "--base", a.base, "--data", a.val, "--out", str(sp),
           "--slices", ",".join(SLICES)]
    if "base" in have:
        cmd.append("--no-base")
    if todo or "base" not in have:
        subprocess.run(cmd + sum((["--adapter", x] for x in todo), []), check=True)
    sc = json.loads(sp.read_text())
    gain = {s: sc["base"][s]["nll"] - sc[s][s]["nll"] for s in SLICES}
    for name, lam in names:
        ret = {s: (sc["base"][s]["nll"] - sc[name][s]["nll"]) / gain[s] for s in SLICES}
        print(f"{name}: min {min(ret.values()):.3f} " + " ".join(f"{s} {r:.3f}" for s, r in ret.items()))


if __name__ == "__main__":
    main()

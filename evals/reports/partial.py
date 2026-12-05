# SPDX-License-Identifier: Apache-2.0
"""Finer-grained view of --transcripts folders than pass/fail, for models that pass ~nothing.

    python evals/reports/partial.py NAME=TRANSCRIPT_DIR [NAME=DIR ...]

Per task: failure class and hidden tests passed / run (summed over cargo's `test result:` lines).
Not part of soma.eval_report and not a gate on its own: tests that pass on the broken workspace
count too, so compare models on the same tasks only.
"""
import json, re, sys
from pathlib import Path

RES = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed")


def load(d):
    rows = {}
    for f in sorted(Path(d).glob("*.json")):
        s = json.loads(f.read_text())[0]
        p = t = 0
        for m in RES.finditer(s.get("log") or ""):
            p += int(m[1]); t += int(m[1]) + int(m[2])
        rows[f.stem] = ("pass" if s["pass"] else s["failure"], p, t)
    return rows


def main(args):
    runs = [(a.split("=", 1)[0], load(a.split("=", 1)[1])) for a in args]
    tasks = sorted(set().union(*[r.keys() for _, r in runs]))
    print("| task | " + " | ".join(n for n, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for t in tasks:
        cells = []
        for _, r in runs:
            f, p, n = r.get(t, ("-", 0, 0))
            cells.append(f"{f} {p}/{n}" if n else f)
        print(f"| {t} | " + " | ".join(cells) + " |")
    cells = []
    for _, r in runs:
        v = list(r.values())
        built = sum(f in ("pass", "test_failed") for f, _, _ in v)
        p = sum(x[1] for x in v); n = sum(x[2] for x in v)
        passed = sum(f == "pass" for f, _, _ in v)
        cells.append(f"**{passed} pass, {built} build, tests {p}/{n}**")
    print("| total | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])

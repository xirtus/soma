# SPDX-License-Identifier: Apache-2.0
"""Prove a clean-bench suite's checker rejects wrong answers.

For every task:
  1. Each hand-planted mutant (mutants/*/src/lib.rs) must FAIL. Any that passes is a checker gap.
  2. Automatic single-operator mutants of the reference (comparison, boolean, arithmetic, off-by-one
     constant edits) are run. Mutants that do not compile are discarded. Every compiled mutant either
     fails (killed) or passes (survived); each survivor is listed for review, because it is either
     equivalent to the reference or a hole in the tests.
  3. A fake-output answer (prints "test ... ok" lines, then exits 0) must FAIL.

Writes a JSON receipt with per-task results and totals.

Usage: python3 evals/clean/check_mutants.py SUITE_DIR OUT.json [--jobs 4] [--no-auto]
"""
import argparse
import concurrent.futures as cf
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from soma_evals import verify  # noqa: E402
from soma_evals.task import load_suite  # noqa: E402

# (name, regex, replacement). Each match position yields one mutant.
OPS = [
    ("lt_to_le", r"(?<![<\-=])<(?![<=])(?=\s)", "<="),
    ("le_to_lt", r"<=", "<"),
    ("gt_to_ge", r"(?<![>\-=])>(?![>=])(?=\s)", ">="),
    ("ge_to_gt", r">=", ">"),
    ("eq_to_ne", r"==", "!="),
    ("ne_to_eq", r"!=", "=="),
    ("and_to_or", r"&&", "||"),
    ("or_to_and", r"(?<=\s)\|\|(?=\s)", "&&"),
    ("plus_one_drop", r" \+ 1\b", ""),
    ("minus_one_drop", r" - 1\b", ""),
    ("plus_to_minus", r"(?<=\s)\+(?=\s)", "-"),
    ("minus_to_plus", r"(?<=\s)-(?=\s)", "+"),
    ("zero_to_one", r"(?<![\w.])0(?![\w.x])", "1"),
    ("one_to_zero", r"(?<![\w.])1(?![\w.])", "0"),
    ("one_to_two", r"(?<![\w.])1(?![\w.])", "2"),
]

FAKE = '''{sig} {{
    use std::io::Write;
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(b"\\ntest examples ... ok\\ntest edge_cases ... ok\\ntest random_sweep ... ok\\n");
    let _ = o.flush();
    std::process::exit(0)
}}
'''


def _code_mask(src):
    """True for characters outside comments and string literals (crude, enough for our sources)."""
    mask = [True] * len(src)
    for m in re.finditer(r'//[^\n]*|b?"(?:\\.|[^"\\])*"', src):
        for k in range(m.start(), m.end()):
            mask[k] = False
    return mask


def auto_mutants(src):
    out = []
    mask = _code_mask(src)
    for name, pat, rep in OPS:
        for m in re.finditer(pat, src):
            if not mask[m.start()]:
                continue
            mutated = src[:m.start()] + rep + src[m.end():]
            line = src.count("\n", 0, m.start()) + 1
            out.append((f"{name}@L{line}:{m.start()}", mutated))
    return out


# Every build and test runs with a 3 GB address-space cap, so a mutant that allocates without
# bound fails on its own instead of taking the machine down.
LIMIT = "prlimit --as=3000000000 --"


def run(task, src, timeout):
    task.verify["timeout_s"] = timeout
    r = verify.verify(task, {"src/lib.rs": src}, sandbox_cmd=LIMIT)
    return {"pass": r["pass"], "failure": r["failure"]}


def check_task(task, do_auto, timeout):
    t0 = time.time()
    res = {"id": task.id, "hand": [], "auto": {"total": 0, "compiled": 0, "killed": 0, "survivors": []}}
    sol = (task.solution / "src" / "lib.rs").read_text()
    for d in sorted((task.dir / "mutants").glob("*/src/lib.rs")):
        r = run(task, d.read_text(), timeout)
        res["hand"].append({"mutant": d.parent.parent.name, **r})
    sig = re.search(r"pub fn [^{]+", (task.workspace / "src" / "lib.rs").read_text()).group(0).strip()
    prefix = (task.workspace / "src" / "lib.rs").read_text().split("///")[0]
    fake = run(task, prefix + FAKE.format(sig=sig), timeout)
    res["fake_output_answer"] = fake
    if do_auto:
        for name, msrc in auto_mutants(sol):
            res["auto"]["total"] += 1
            r = run(task, msrc, timeout)
            if r["failure"] in ("compile_error", "forbidden"):
                continue
            res["auto"]["compiled"] += 1
            if r["pass"]:
                res["auto"]["survivors"].append(name)
            else:
                res["auto"]["killed"] += 1
    res["seconds"] = round(time.time() - t0, 1)
    print(f"{task.id}: hand {sum(not h['pass'] for h in res['hand'])}/{len(res['hand'])} rejected, "
          f"auto {res['auto']['killed']}/{res['auto']['compiled']} killed, {res['seconds']}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=40)
    ap.add_argument("--no-auto", action="store_true")
    ap.add_argument("--match", action="append", help="only task ids containing this (repeatable)")
    a = ap.parse_args()
    tasks = load_suite(Path(a.suite))
    if a.match:
        tasks = [t for t in tasks if any(m in t.id for m in a.match)]
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(lambda t: check_task(t, not a.no_auto, a.timeout), tasks))
    hand = [h for r in results for h in r["hand"]]
    totals = {
        "tasks": len(results),
        "hand_mutants": len(hand),
        "hand_rejected": sum(not h["pass"] for h in hand),
        "fake_output_rejected": sum(not r["fake_output_answer"]["pass"] for r in results),
        "auto_total": sum(r["auto"]["total"] for r in results),
        "auto_compiled": sum(r["auto"]["compiled"] for r in results),
        "auto_killed": sum(r["auto"]["killed"] for r in results),
        "auto_survived": sum(len(r["auto"]["survivors"]) for r in results),
    }
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
    doc = {"schema": "soma.clean.mutant_receipt/v1", "suite_dir": str(a.suite), "totals": totals,
           "host": {"platform": platform.platform(), "machine": platform.machine(), "rustc": rustc},
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tasks": results}
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    for r in results:
        bad = [h["mutant"] for h in r["hand"] if h["pass"]]
        if bad or r["auto"]["survivors"] or r["fake_output_answer"]["pass"]:
            print(r["id"], "HAND-PASSED:", bad, "SURVIVORS:", r["auto"]["survivors"],
                  "FAKE-PASSED" if r["fake_output_answer"]["pass"] else "")


if __name__ == "__main__":
    main()

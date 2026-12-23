#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apply the Clean Bench v1 Step C1 H1 gate to two held-out reports.

Usage:
  python3 score_h1_gate.py --baseline P2/greedy/report.json --h1 P3/report.json \
      [--out receipt.json]

This is a mechanical gate calculator, not a promotion. No new metric is introduced.
KEEP iff (paired greedy outcomes):
  H1 solves >= baseline + 5 held-out tasks
  exact one-sided McNemar p <= 0.05 (discordant pairs only)
  H1 pass count >= baseline pass count on the 22-task family-free subset.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SUITE_HASH = "blake3:9b4622f21aa4141264ae74689c0e863a9a9d6fb1e39c53ad6ab6f4260880d1dd"
FAMILY_FREE = [
    "ho-01", "ho-02", "ho-03", "ho-14", "ho-20", "ho-21", "ho-23", "ho-28",
    "ho-31", "ho-32", "ho-34", "ho-35", "ho-44", "ho-45", "ho-46", "ho-48",
    "ho-51", "ho-54", "ho-57", "ho-61", "ho-65", "ho-66",
]
_FAMILY_FREE_RE = re.compile(r"(?:^|[-_/])(" + "|".join(re.escape(x) for x in FAMILY_FREE) + r")(?:$|[-_/])")


def load_pass_map(path: Path) -> tuple[dict[str, bool], dict]:
    report = json.loads(path.read_text())
    if report.get("suite", {}).get("hash") != SUITE_HASH:
        raise SystemExit(f"{path}: suite hash is not the frozen held-out hash")
    tasks = report.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 64:
        raise SystemExit(f"{path}: expected 64 task rows (--hidden-detail), got "
                         f"{len(tasks) if isinstance(tasks, list) else type(tasks).__name__}")
    out = {}
    for row in tasks:
        tid = row.get("id")
        if not tid or tid in out:
            raise SystemExit(f"{path}: missing or duplicate task id")
        out[tid] = float(row.get("score", 0.0)) > 0.0
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--h1", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()

    base, br = load_pass_map(Path(a.baseline))
    h1, hr = load_pass_map(Path(a.h1))
    if set(base) != set(h1):
        raise SystemExit("reports have different task ids; not a paired comparison")
    ids = sorted(base)
    ff_ids = [i for i in ids if _FAMILY_FREE_RE.search(i)]
    found_ff = {m.group(1) for i in ids for m in _FAMILY_FREE_RE.finditer(i)}
    if len(ff_ids) != 22 or found_ff != set(FAMILY_FREE):
        raise SystemExit("could not resolve exactly the 22 family-free task ids in these reports")

    b = sum(base[i] and not h1[i] for i in ids)
    c = sum(h1[i] and not base[i] for i in ids)
    n = b + c
    p = 1.0 if n == 0 else sum(math.comb(n, k) for k in range(c, n + 1)) / (2 ** n)

    base_pass = sum(base.values())
    h1_pass = sum(h1.values())
    ff_base = sum(base[i] for i in ff_ids)
    ff_h1 = sum(h1[i] for i in ff_ids)
    net = h1_pass - base_pass
    keep = net >= 5 and p <= 0.05 and ff_h1 >= ff_base
    receipt = {
        "arm": "H1-Rust-hygiene-preamble",
        "suite_hash": SUITE_HASH,
        "baseline": {"passes": base_pass, "total": len(ids), "model": br.get("target", {}).get("model")},
        "h1": {"passes": h1_pass, "total": len(ids), "model": hr.get("target", {}).get("model")},
        "net_solves": net,
        "discordant": {"baseline_only": b, "h1_only": c},
        "mcnemar_one_sided_p": p,
        "family_free": {"baseline_passes": ff_base, "h1_passes": ff_h1, "tasks": len(ff_ids)},
        "criteria": {"net_ge_plus5": net >= 5, "p_le_0.05": p <= 0.05,
                     "family_free_not_worse": ff_h1 >= ff_base},
        "gate_verdict": "KEEP" if keep else "KILL",
        "note": "Mechanical gate calculation; signed receipt and independent review still required.",
    }
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

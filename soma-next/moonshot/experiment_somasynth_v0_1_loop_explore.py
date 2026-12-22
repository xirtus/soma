#!/usr/bin/env python3
"""SomaSynth v0.1 LOOP EXPLORATION -- EXPLORATORY ONLY, not part of the fresh-10 claim.

Loop-bearing contracts W01 (isqrt16) and W03 (slab_alloc_u32) from the frozen SomaWitness
trial task file.  v0/v0.1's main CEGIS pipeline covers loop-free contracts only; there is
no invariant synthesis there.  This add-on does a bounded loop-sketch / invariant-candidate
search:

  * the loop BODY is a hand-written sketch (binary search for W01, bit-scan for W03),
    taken by stripping the annotations from the SomaWitness reference algorithms;
  * the search variable is the set of candidate loop invariants: the atom library is the
    reference's invariant atoms (4 for W01, 3 for W03).  We test the full set, the full
    set without the decreases clause, and then proper non-empty subsets in
    subset-size-descending order under a fixed CBMC timeout and a wall budget;
  * acceptance is the FROZEN SomaWitness CBMC scorer (goto-cc -> apply-loop-contracts ->
    enforce-contract -> cbmc), ACCEPTED + 0 failed properties.

This is NOT a fresh-10 result and CANNOT contribute to the fresh-10 gate.  It is a
feasibility look at the next mechanism (invariant-candidate completion), not a claim of
loop-invariant synthesis or automatic invariant discovery: the atoms come from the
SomaWitness reference annotations.

Run:  python3 experiment_somasynth_v0_1_loop_explore.py --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "somawitness_v0_trial_tasks.json"
OUT = HERE / "somasynth_v0_1_loop_explore_results.json"
DESIGN = "docs/soma-journal/SOMASYNTH_V0_1_FRESH10_DESIGN_2026-12-21.md"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------- hand-written loop sketches (no annotations) -------------------------
SKETCH = {
    "W01": """  uint32_t lo = 0, hi = 255u;
  while (lo < hi)
{INV}
  {
    uint32_t mid = lo + (hi - lo + 1u) / 2u;
    if (mid * mid <= (uint32_t)x)
      lo = mid;
    else
      hi = mid - 1u;
  }
  return (uint16_t)lo;
""",
    "W03": """  uint32_t b = *bitmap;
  uint32_t i = 0;

  while (i < 32u)
{INV}
  {
    if (((b >> i) & 1u) == 0u) break;
    i++;
  }

  if (i == 32u) return -1;

  *bitmap = b | (1u << i);
  return (int)i;
""",
}

# ------------------------- invariant atom library (from SomaWitness reference annotations) -------------------------
ATOMS = {
    "W01": ["lo <= hi",
            "hi <= 255u",
            "lo * lo <= (uint32_t)x",
            "(hi + 1u) * (hi + 1u) > (uint32_t)x"],
    "W03": ["i <= 32u",
            "i == 32u || (b & ((1u << i) - 1u)) == ((1u << i) - 1u)",
            "i == 32u ==> b == 0xFFFFFFFFu"],
}
DECREASES = {"W01": "hi - lo", "W03": "32u - i"}


def inv_block(atoms):
    return "\n".join("  __CPROVER_loop_invariant(%s)" % a for a in atoms)


def make_source(task, atoms, use_decreases):
    inv = inv_block(atoms)
    if use_decreases:
        inv += "\n  __CPROVER_decreases(%s)" % DECREASES[task["task_id"]]
    body = SKETCH[task["task_id"]].replace("{INV}", inv)
    return task["prefix"] + "\n" + body + "\n" + task["suffix"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cbmc-timeout", type=int, default=20)
    ap.add_argument("--budget-s", type=float, default=300.0,
                    help="wall budget for the proper-subset sweep per task")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(HERE))
    import experiment_somawitness_v0_trial as swt  # frozen scorer

    doc = json.loads(TASKS.read_text(encoding="utf-8"))
    by = {t["task_id"]: t for t in doc["tasks"]}
    tmp = tempfile.mkdtemp(prefix="somasynth_loop_explore_")
    records = []
    for tid in ("W01", "W03"):
        t = by[tid]
        atoms = ATOMS[tid]
        rec = {"task_id": tid, "name": t["name"], "fn": t["fn"],
               "label": "EXPLORATORY_LOOP_INVARIANT_SEARCH_NOT_FRESH10_CLAIM",
               "atom_library": atoms, "n_atoms": len(atoms), "sweep": []}
        # baseline: full atom set, with and without decreases
        for ud in (True, False):
            src = make_source(t, atoms, ud)
            r = swt.score_one(t, src, tmp, timeout=120)
            rec.setdefault("baseline", []).append({
                "atoms": "ALL", "use_decreases": ud, "verdict": r.get("verdict"),
                "properties_total": r.get("properties_total"),
                "properties_failed": r.get("properties_failed"),
                "cbmc_wall_seconds": r.get("cbmc_wall_seconds"),
                "failed_property_names": r.get("failed_property_names", [])[:10],
            })
            print("[%s] full set dec=%s -> %s (%s/%s, %ss)" % (
                tid, ud, r.get("verdict"), r.get("properties_total"),
                r.get("properties_failed"), r.get("cbmc_wall_seconds")), flush=True)

        # proper non-empty subsets, largest first (closest to sufficient)
        subsets = []
        for k in range(len(atoms) - 1, 0, -1):
            for idx in __import__("itertools").combinations(range(len(atoms)), k):
                subsets.append(idx)
        t0 = time.monotonic()
        accepted_subset = None
        timed_out = 0
        for idx in subsets:
            if time.monotonic() - t0 > args.budget_s:
                rec["sweep_truncated"] = True
                break
            aa = [atoms[i] for i in idx]
            src = make_source(t, aa, False)
            r = swt.score_one(t, src, tmp, timeout=args.cbmc_timeout)
            verdict = r.get("verdict")
            rec["sweep"].append({
                "atom_indices": list(idx), "n_atoms": len(idx), "use_decreases": False,
                "verdict": verdict, "properties_total": r.get("properties_total"),
                "properties_failed": r.get("properties_failed"),
                "cbmc_wall_seconds": r.get("cbmc_wall_seconds"),
            })
            print("[%s subset %s -> %s" % (tid, list(idx), verdict), flush=True)
            if verdict == "TIMEOUT":
                timed_out += 1
            if verdict == "ACCEPTED" and accepted_subset is None:
                accepted_subset = list(idx)
        rec["subset_sweep_seconds"] = round(time.monotonic() - t0, 3)
        rec["subset_sweep_counts"] = {
            "tested": len(rec["sweep"]),
            "accepted": sum(1 for x in rec["sweep"] if x["verdict"] == "ACCEPTED"),
            "rejected": sum(1 for x in rec["sweep"] if x["verdict"] == "REJECTED"),
            "timeout": timed_out,
            "other": sum(1 for x in rec["sweep"] if x["verdict"] not in
                         ("ACCEPTED", "REJECTED", "TIMEOUT")),
        }
        rec["proper_subset_accepted"] = accepted_subset
        rec["full_set_accepted"] = any(b["verdict"] == "ACCEPTED"
                                       for b in rec.get("baseline", []))
        records.append(rec)

    out = {
        "schema": "soma.somasynth.v0_1.loop_explore/1",
        "created_utc": utcnow(),
        "label": "EXPLORATORY — NOT PART OF THE FRESH-10 PRE-REGISTERED CLAIM",
        "design": DESIGN,
        "tasks_path": str(TASKS),
        "tasks_sha256": sha256_file(TASKS),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "cbmc_timeout_per_candidate_s": args.cbmc_timeout,
        "budget_s_per_task": args.budget_s,
        "records": records,
        "summary": {
            "exploratory_full_atom_set_accepted": [r["task_id"] for r in records
                                                   if r.get("full_set_accepted")],
            "proper_subset_accepted": {r["task_id"]: r.get("proper_subset_accepted")
                                       for r in records},
            "note": ("Loop sketch bodies are hand-written; invariant atoms are the "
                     "SomaWitness reference annotations. This is a feasibility look at "
                     "invariant-candidate completion, not automatic invariant synthesis."),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.out)
    print("SUMMARY", json.dumps(out["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

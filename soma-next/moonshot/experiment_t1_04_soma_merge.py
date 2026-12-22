#!/usr/bin/env python3
"""T1-04 FOLS — Phase-0 CPU preflight / cheap-kill gate (NOT the GPU screen).

Mechanism (proposal id ``fp32_orthogonal_lobe_superposition_v1``):
for one ordered arm pair (primary a, secondary b) add, per block, the fp32
product-space addend of b *outside* the column and row subspaces of a's raw
rank-4 addend, on top of a's unchanged deployed DoRA numerator; then re-apply
the same row-norm DoRA.  Both orientations are built, so the two merged arms
are task-conditioned (a task routed to a sees a + orthogonal(b), and vice
versa).  No scalar alpha is introduced or swept and no other arm changes.

This file is only the *free* preflight that can kill the candidate before any
GPU spend:

  1. runs the failure-wiki citation gate on the proposal JSON;
  2. reads roster_v2 + the T1-02R null-control per-task pass states and lists
     exactly which canary/frontier records a pair-local merge can touch;
  3. enumerates the exact one-sided McNemar promotion paths that remain
     possible for that fixed pair (wins/losses are bounded by the baseline
     fail/pass counts of the affected frontier records);
  4. reads the decoded rebuilt bundle and computes the share of the raw
     secondary rank-4 addend that survives double-sided orthogonalisation
     against the primary.  Values near 1 mean the "orthogonal" operator is
     nearly a no-op for that pair and the real intervention is full-strength
     additive superposition (reported, not hidden).

It does NOT run a model, does NOT modify any existing file, and does NOT
implement the 120-record GPU screen.  The screen protocol is specified in
docs/soma-journal/T1_04_MERGE_CANDIDATE_DESIGN_2026-12-20.md.  The caller must
independently confirm the current matched-verifier T1 reconstruction gate
returned PASS, and that failure_wiki.py verify still returns ok=true, before
any launch.

Typical (read-only apart from --out):

  cd /Users/xmacbookm5/Projects/soma
  soma-repo/.venv-fnords/bin/python \
      soma-next/moonshot/experiment_t1_04_soma_merge.py

Exit code 0 = PREFLIGHT_OK (not a promotion, not a run); 1 = PREFLIGHT_KILL.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve()
HERE = FILE.parent
ROOT = FILE.parents[2]


def exact_mcnemar_one_sided(wins: int, losses: int) -> float:
    """Exact P(X >= wins | X ~ Binomial(wins+losses, 0.5)); same as shadow_gate."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(wins, n + 1))
    return min(1.0, tail / float(1 << n))


def _affected(roster: dict, records: dict, pair: set):
    """Use the arm ACTUALLY run for each roster task: the T1-02R task record's
    ``arm`` (= router pred15), not the gold arm in roster.arm_map.  They are
    identical for all seven sql/matrix records but differ for one roster task
    (94: router proto, gold c99)."""
    canary = [int(i) for i in roster["sets"]["canary35"] if records[int(i)]["arm"] in pair]
    frontier = [int(i) for i in roster["sets"]["frontier85"] if records[int(i)]["arm"] in pair]
    f_fail = [i for i in frontier if not bool(records[i]["champion_pass"])]
    f_pass = [i for i in frontier if bool(records[i]["champion_pass"])]
    return canary, frontier, f_fail, f_pass


def _promotion_paths(n_fail: int, n_pass: int):
    """Enumerate (wins, losses) outcomes physically reachable for this pair
    that satisfy shadow_gate.promotion_rule's McNemar branch (delta_lp is 0.0,
    so the continuous branch cannot fire)."""
    paths = []
    for w in range(0, n_fail + 1):
        for l in range(0, n_pass + 1):
            if w == 0 and l == 0:
                continue
            p = exact_mcnemar_one_sided(w, l)
            if w > l and p <= 0.10:
                paths.append({"wins": w, "losses": l, "p": p})
    paths.sort(key=lambda x: (x["p"], x["wins"] + x["losses"]))
    return paths


def _load_n103():
    spec = importlib.util.spec_from_file_location(
        "experiment_n1_03_soma_angle", HERE / "experiment_n1_03_soma_angle.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _retained(carts: dict, primary: str, secondary: str):
    """Share of ||D_secondary||_F^2 left after removing the column AND row
    subspaces of the raw primary addend (fp64 SVD, rank 4 per block)."""
    tot = res = 0.0
    per_block = []
    for key in sorted(carts[primary].keys()):
        A, B = carts[primary][key]
        A2, B2 = carts[secondary][key]
        D = np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)
        E = np.asarray(A2, dtype=np.float64) @ np.asarray(B2, dtype=np.float64)
        U, s, Vt = np.linalg.svd(D, full_matrices=False)
        tol = max(float(s[0]) * 1e-9, 1e-30)
        r = int((s > tol).sum())
        U = U[:, :r]
        Vt = Vt[:r]
        P = E - U @ (U.T @ E)
        P = P - (P @ Vt.T) @ Vt
        e = float(np.sum(E * E))
        p = float(np.sum(P * P))
        tot += e
        res += p
        per_block.append(p / e if e > 0 else 1.0)
    return {
        "retained_energy_fraction": res / tot if tot > 0 else 0.0,
        "block_min": min(per_block),
        "block_max": max(per_block),
        "n_blocks": len(per_block),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proposal", default=str(ROOT / ".soma/tier1/t1_04_merge_proposal.json"))
    ap.add_argument("--wiki", default=str(ROOT / ".soma/failure_wiki"))
    ap.add_argument("--roster", default=str(ROOT / ".soma/tier1/roster_v2.json"))
    ap.add_argument("--null-results", default=str(ROOT / ".soma/tier1/t1_02r_roster_v2_results.json"))
    ap.add_argument("--task-records", default=str(ROOT / ".soma/tier1/t1_02r_task_records.jsonl"))
    ap.add_argument("--pairs-csv", default=str(HERE / "n1_03_soma_angle_pairs.csv"))
    ap.add_argument("--bundle", default=str(ROOT / ".soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade"))
    ap.add_argument("--out", default=None, help="optional path for a JSON copy of the report")
    ap.add_argument("--skip-geometry", action="store_true", help="skip the ~1-2 min bundle SVD diagnostic")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(HERE))
    from failure_wiki import verify_proposal_citations  # noqa: E402

    proposal = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
    verdict = verify_proposal_citations(proposal, Path(args.wiki))

    roster = json.loads(Path(args.roster).read_text(encoding="utf-8"))
    null = json.loads(Path(args.null_results).read_text(encoding="utf-8"))
    null_records = {int(r["task_id"]): r for r in null.get("frontier_records", [])}
    records = {}
    for line in Path(args.task_records).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[int(r["task_id"])] = r
    fp = proposal.get("knob_fingerprint") or {}
    pair = sorted({str(p) for p in (fp.get("adapter_set") or proposal.get("merge_pair") or [])})
    pair_set = set(pair)

    canary_aff, frontier_aff, f_fail, f_pass = _affected(roster, records, pair_set)
    # report router-arm disagreements vs the gold arm map, so the affected list
    # is auditable (only task 94 differs among the 120 roster records).
    arm_map = {int(k): v for k, v in roster["arm_map"].items()}
    disagreements = [{"task_id": i, "router_arm": records[i]["arm"], "gold_arm": arm_map[i]}
                     for i in sorted(records) if records[i]["arm"] != arm_map[i]]
    paths = _promotion_paths(len(f_fail), len(f_pass))
    p_all_fail_flip = exact_mcnemar_one_sided(len(f_fail), 0) if f_fail else 1.0

    reasons = []
    if not verdict.get("ok"):
        reasons.append("failure_wiki_proposal_verify_not_ok")
    if len(pair) != 2:
        reasons.append("adapter_set_is_not_a_pair")
    if len(f_fail) < 4:
        reasons.append("unpromotable_lt4_affected_frontier_baseline_failures")
    if not paths:
        reasons.append("no_reachable_mcnemar_promotion_path")

    geo = {"skipped": True}
    if not args.skip_geometry:
        n103 = _load_n103()
        rd = n103.read_cascade(Path(args.bundle).resolve())
        carts = rd["carts"]
        gp = rd["duplicate_1p5b_payload_groups"]
        in_dup = any(all(any(f"1p5b_{a}." in fn for fn in grp) for a in pair) for grp in gp)
        if in_dup:
            reasons.append("pair_contains_identical_payload_arms")
        # n1_03 pair row (primary overlap + full-delta cosine)
        row = None
        with open(args.pairs_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if {r["skill_a"], r["skill_b"]} == pair_set:
                    row = r
                    break
        geo = {
            "bundle_sha256": rd["sha256"],
            "n_arms": rd["n_arms"],
            "distinct_payload_arms": rd["n_arms"] - sum(len(g) - 1 for g in gp),
            "duplicate_payload_groups": gp,
            "pair_contains_identical_payloads": bool(in_dup),
            "primary_overlap_O": float(row["primary_overlap"]) if row else None,
            "full_delta_frobenius_cosine": float(row["full_delta_frobenius_cosine"]) if row else None,
            "directions": {},
        }
        for a, b in ((pair[0], pair[1]), (pair[1], pair[0])):
            geo["directions"][f"{a}__primary__{b}__secondary"] = _retained(carts, a, b)

    ok = not reasons
    report = {
        "schema": "soma.tier1.t1_04_preflight/0.1",
        "candidate": proposal.get("candidate"),
        "mechanism_id": fp.get("mechanism"),
        "merge_pair": pair,
        "proposal_verify": {
            "ok": bool(verdict.get("ok")),
            "wiki_root": verdict.get("wiki_root"),
            "epoch": verdict.get("epoch"),
            "missing_relevant": verdict.get("missing_relevant"),
            "dead_region_hits": verdict.get("dead_region_hits"),
            "reasons": verdict.get("reasons"),
        },
        "roster": {
            "roster_sha256": roster.get("roster_sha256"),
            "null_control_verdict": null.get("verdict"),
            "task_records_sha256": null.get("task_records_sha256"),
            "router_arm_equals_gold_arm_except": disagreements,
            "affected_arm_source": "T1-02R task record field `arm` (router pred15), the weights actually loaded",
            "affected_canary35": canary_aff,
            "affected_frontier85": frontier_aff,
            "affected_frontier_baseline_fail": f_fail,
            "affected_frontier_baseline_pass": f_pass,
        },
        "power": {
            "delta_lp_by_construction": 0.0,
            "continuous_lp_arm_reachable": False,
            "max_wins": len(f_fail),
            "max_losses": len(f_pass),
            "p_if_all_affected_failures_flip_no_loss": p_all_fail_flip,
            "reachable_mcnemar_promotion_paths": paths,
        },
        "geometry": geo,
        "preflight_verdict": "PREFLIGHT_OK" if ok else "PREFLIGHT_KILL",
        "kill_reasons": reasons,
        "not_a_gpu_run": True,
        "gate_precondition": "caller must confirm the live matched-verifier T1 reconstruction gate returned PASS; this preflight cannot certify it",
    }
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print("T1_04_PREFLIGHT:", report["preflight_verdict"], "| reasons:", reasons, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

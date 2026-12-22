#!/usr/bin/env python3
"""T1-01: build the frozen Tier-1 roster_v1 from the surviving per-task arrays.

Inputs:
  .soma/tier1/failure_sets_v412_v415_v416.json

Outputs:
  .soma/tier1/roster_v1.json
  .soma/tier1/roster_v1.sha256

Sets (48 task ids are 0-based indices in the canonical eval item order):
  canary35   -- 35 of the 333 tasks that passed Stage-1 in all three baseline runs
                (w350/351/352); 35 distinct arms chosen by hash from the 44.
  frontier85 -- all 45 baseline Stage-1 flippers (union minus 3-way intersection)
                + the 13 wave352 residual ids + 27 other hashed persistent misses
                = 40 of the 70 3-way baseline Stage-1 misses.
  residual13 -- the 13 wave352 final failures. This is a subset of frontier85.

NOTE: The issue-70 T1-01 wording says both "frontier85 ... forcing in all 7
common final residuals" and "make all three disjoint". These are logically
incompatible because residual13 contains those 7. We follow the operative
T1-02 requirement ("save raw outputs/verifier errors for residual13"): canary35
is disjoint from frontier85; residual13 is a subset of frontier85, and all 7
common final residuals are forced into frontier85. This is recorded explicitly
in the JSON and summary.

Run: python3 soma-next/moonshot/tier1_build_roster.py
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIER1 = ROOT / ".soma" / "tier1"
SRC = TIER1 / "failure_sets_v412_v415_v416.json"
OUT = TIER1 / "roster_v1.json"
SEED = "soma-tier1-roster-v1-20261219"


def hkey(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_json(obj) -> str:
    b = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    d = json.loads(SRC.read_text())
    e = d["exact_per_task_ids"]
    layout = d["arm_layout"]
    arm_of = {}
    for block in layout:
        for i in range(block["start"], block["end"]):
            arm_of[i] = block["arm"]
    if sorted(arm_of) != list(range(448)):
        raise SystemExit("arm_layout does not cover 0..447 exactly")

    st1 = {w: set(e[f"wave{w}_stage1_fail_ids_before"]) for w in (350, 351, 352)}
    union = st1[350] | st1[351] | st1[352]
    inter = st1[350] & st1[351] & st1[352]
    alwayspass = set(range(448)) - union
    flippers = union - inter
    residual13 = set(e["wave352_final_fail_ids_after_extra3b"])
    common7 = set(d["derived_sets"]["common_final_fail_ids_after_extra3b_350_351_352"])

    assert len(alwayspass) == 333, len(alwayspass)
    assert len(flippers) == 45, len(flippers)
    assert len(inter) == 70, len(inter)
    assert len(residual13) == 13, len(residual13)
    assert len(common7) == 7, len(common7)
    assert residual13 <= inter
    assert common7 <= residual13

    by_arm = defaultdict(list)
    for i in sorted(alwayspass):
        by_arm[arm_of[i]].append(i)
    assert len(by_arm) == 44
    assert min(len(v) for v in by_arm.values()) >= 3

    # canary35: deterministic hash sample of 35 arms, then one task from each arm.
    arms_canary = sorted(by_arm, key=lambda a: hkey(SEED, "canary-arm", a))[:35]
    canary35 = sorted(min(by_arm[a], key=lambda i: hkey(SEED, "canary-task", str(i)))
                      for a in arms_canary)
    assert len(canary35) == 35 and len(set(canary35)) == 35

    # frontier = 45 flippers + residual13 + 27 extra persistent misses.
    need = set(residual13)
    rest = sorted(inter - need, key=lambda i: hkey(SEED, "persistent-extra", str(i)))
    extra27 = rest[:27]
    frontier85 = sorted(flippers | need | set(extra27))
    assert len(frontier85) == 85 and len(set(frontier85)) == 85
    assert residual13 <= set(frontier85)
    assert common7 <= set(frontier85)
    assert set(canary35).isdisjoint(frontier85)

    used = sorted(set(canary35) | set(frontier85) | residual13)
    arm_map = {str(i): arm_of[i] for i in used}
    all3 = sorted(set(canary35) & set(frontier85) & residual13)
    assert not all3

    obj = {
        "schema": "soma.tier1.roster/0.1",
        "roster_id": "roster_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "builder": "soma-next/moonshot/tier1_build_roster.py",
        "seed": SEED,
        "source": {
            "path": str(SRC.relative_to(ROOT)),
            "sha256": sha256_file(SRC),
        },
        "master_size": 448,
        "counts": {"always_pass": len(alwayspass), "flippers": len(flippers),
                   "persistent": len(inter), "common_final7": len(common7),
                   "residual13": len(residual13), "canary35": len(canary35),
                   "frontier85": len(frontier85),
                   "alwayspass_per_arm_min": min(len(v) for v in by_arm.values()),
                   "alwayspass_per_arm_max": max(len(v) for v in by_arm.values())},
        "sets": {
            "canary35": canary35,
            "frontier85": frontier85,
            "residual13": sorted(residual13),
            "flippers45": sorted(flippers),
            "common_final7": sorted(common7),
            "frontier_persistent40": sorted(set(frontier85) - flippers),
            "persistent_extra27": sorted(extra27),
            "canary_arms35": arms_canary,
            "canary_arms_not_sampled": sorted(set(by_arm) - set(arms_canary)),
        },
        "disjointness": {
            "canary35_x_frontier85": 0,
            "residual13_subset_of_frontier85": True,
            "note": "Issue T1-01 says all-three-disjoint but also forces the 7 common residuals into frontier and defines residual13 as a subset; cannot both hold. Resolved in favour of actual T1-02 usage: canary is disjoint; residual13 sits inside frontier85."
        },
        "arm_map": arm_map,
        "arm_counts": {
            "canary35": dict(sorted(Counter(arm_of[i] for i in canary35).items())),
            "frontier85": dict(sorted(Counter(arm_of[i] for i in frontier85).items())),
            "residual13": dict(sorted(Counter(arm_of[i] for i in residual13).items())),
        },
        "criteria": {
            "canary35": "35 distinct arms chosen by sha256; one always-pass (w350/351/352) task per arm; pool per arm >=3",
            "frontier85": "all 45 flippers + residual13 (13) + 27 hashed from remaining persistent; 40 persistent in total",
            "residual13": "wave352 final failures after 48-extra protocol",
        },
    }
    # Canonical roster hash excludes the hash field itself.
    digest = sha256_json(obj)
    obj["roster_sha256"] = digest
    OUT.write_text(json.dumps(obj, indent=2) + "\n")
    (TIER1 / "roster_v1.sha256").write_text(digest + "\n")

    print("roster written", OUT)
    print("sha256", digest)
    print("counts", {k: len(obj["sets"][k]) for k in ("canary35", "frontier85", "residual13", "flippers45", "common_final7", "frontier_persistent40", "persistent_extra27")})
    print("canary arms", len(arms_canary), "unsampled arms", len(set(by_arm) - set(arms_canary)))
    print("canary_x_frontier", len(set(canary35) & set(frontier85)))
    print("canary35", canary35)
    print("residual13", sorted(residual13))


if __name__ == "__main__":
    main()

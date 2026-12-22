#!/usr/bin/env python3
"""Dump the Wave-348 failure-set ledger for Round 31 Tier-1.

Reality check baked into the receipt: the per-task ID arrays for the standard
v4.12/v4.15/v4.16 runs were never written by those experiment scripts (only
counts + per-skill breakdowns were saved).  We therefore record:

  * the authoritative counts from wave338/wave347/wave348, and
  * the exact per-task ID arrays that DO survive (wave350/351 headroom runs),
  * their intersections (persistent misses) as derived, honestly-labelled sets.

No list is back-filled or invented.  The data-loss gap is recorded explicitly
so future evals must always persist per-task records.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
MOON = ROOT / "soma-next" / "moonshot"
OUT = ROOT / ".soma" / "tier1" / "failure_sets_v412_v415_v416.json"


def _load(name: str) -> Dict[str, Any]:
    return json.loads((MOON / name).read_text(encoding="utf-8"))


def _arm_layout() -> List[Dict[str, Any]]:
    # ARMS order is the insertion order of stage1_breakdown in the wave338 result.
    w338 = _load("wave338_v412_ternary_results.json")
    arms = list(w338["stage1_breakdown"].keys())
    sizes = [16, 12] + [10] * (len(arms) - 2)  # RSI_UNSEEN_16, ALGO_UNSEEN_12, 42 x *_UNSEEN_10
    assert sum(sizes) == 448, (len(arms), sum(sizes))
    out = []
    start = 0
    for arm, size in zip(arms, sizes):
        out.append({"arm": arm, "start": start, "end": start + size, "size": size})
        start += size
    return out


def _arm_of(task_id: int, layout: List[Dict[str, Any]]) -> str:
    for row in layout:
        if row["start"] <= task_id < row["end"]:
            return row["arm"]
    raise KeyError(task_id)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    w338 = _load("wave338_v412_ternary_results.json")
    w347 = _load("wave347_v415_ternary_results.json")
    w348 = _load("wave348_v416_ternary_results.json")
    w350 = _load("wave350_headroom_results.json")
    w351 = _load("wave351_headroom_replication_results.json")
    w352 = _load("wave352_headroom_48_results.json")
    layout = _arm_layout()

    def counts(w: Dict[str, Any]) -> Dict[str, Any]:
        s1 = int(w["stage1_1p5b_ok"])
        r = int(w["stage2_3b_rescued"])
        t = int(w["cascade_total"])
        return {
            "stage1_ok": s1,
            "stage1_miss_count": 448 - s1,
            "stage2_rescued": r,
            "cascade_total": t,
            "double_failure_count": 448 - t,
            "per_task_ids_were_logged": False,
        }

    exact: Dict[str, Any] = {}
    for wave, src in (("wave350", w350), ("wave351", w351), ("wave352", w352)):
        for key in (
            "stage1_fail_ids_before",
            "stage1_fail_ids_after",
            "final_fail_ids_before_extra3b",
            "final_fail_ids_after_extra3b",
        ):
            exact[f"{wave}_{key}"] = sorted(int(x) for x in src[key])
        exact[f"{wave}_baseline_stage1_ok"] = int(src["baseline_stage1"])
        exact[f"{wave}_baseline_total"] = int(src["baseline_total"])
        exact[f"{wave}_stage1_after_extra"] = int(src["stage1_after_extra"])
        exact[f"{wave}_total_after_extra"] = int(src["total_after_extra"])

    inter = {
        "persistent_stage1_miss_ids_intersection_350_351_352": sorted(
            set(w350["stage1_fail_ids_before"])
            & set(w351["stage1_fail_ids_before"])
            & set(w352["stage1_fail_ids_before"])
        ),
        "common_final_fail_ids_after_extra3b_350_351_352": sorted(
            set(w350["final_fail_ids_after_extra3b"])
            & set(w351["final_fail_ids_after_extra3b"])
            & set(w352["final_fail_ids_after_extra3b"])
        ),
        "persistent_stage1_miss_ids_intersection_350_351": sorted(
            set(w350["stage1_fail_ids_before"]) & set(w351["stage1_fail_ids_before"])
        ),
        "persistent_stage1_miss_ids_union_350_351": sorted(
            set(w350["stage1_fail_ids_before"]) | set(w351["stage1_fail_ids_before"])
        ),
        "persistent_stage1_miss_ids_after_extra_intersection_350_351": sorted(
            set(w350["stage1_fail_ids_after"]) & set(w351["stage1_fail_ids_after"])
        ),
        "common_final_fail_ids_before_extra3b_350_351": sorted(
            set(w350["final_fail_ids_before_extra3b"]) & set(w351["final_fail_ids_before_extra3b"])
        ),
        "common_final_fail_ids_after_extra3b_350_351": sorted(
            set(w350["final_fail_ids_after_extra3b"])
            & set(w351["final_fail_ids_after_extra3b"])
        ),
        "stable_stage1_misses_intersection_by_arm": {},
        "common_final_misses_after_extra3b_by_arm": {},
    }
    for tid in inter["persistent_stage1_miss_ids_intersection_350_351"]:
        arm = _arm_of(tid, layout)
        inter["stable_stage1_misses_intersection_by_arm"][arm] = (
            inter["stable_stage1_misses_intersection_by_arm"].get(arm, 0) + 1
        )
    for tid in inter["common_final_fail_ids_after_extra3b_350_351"]:
        arm = _arm_of(tid, layout)
        inter["common_final_misses_after_extra3b_by_arm"][arm] = (
            inter["common_final_misses_after_extra3b_by_arm"].get(arm, 0) + 1
        )

    out = {
        "schema": "soma.tier1.failure_sets/0.1",
        "generated_at": "2026-12-19T13:15:00Z",
        "source_files": [
            "soma-next/moonshot/wave338_v412_ternary_results.json",
            "soma-next/moonshot/wave347_v415_ternary_results.json",
            "soma-next/moonshot/wave348_v416_ternary_results.json",
            "soma-next/moonshot/wave350_headroom_results.json",
            "soma-next/moonshot/wave351_headroom_replication_results.json",
            "soma-next/moonshot/wave352_headroom_48_results.json",
        ],
        "headroom_wave352": {
            "verdict": w352["verdict"],
            "stage1_before_extra": w352["baseline_stage1"],
            "stage1_after_extra": w352["stage1_after_extra"],
            "total_after_extra": w352["total_after_extra"],
            "elapsed_s": w352["elapsed_s"],
            "gate": "total_after_extra >= 440",
            "note": "48 extra samples at both stages plateaued at 435 total (same as wave350) despite Stage1 403; stretch gate failed.",
        },
        "authoritative_counts": {
            "v4.12_wave338": counts(w338),
            "v4.15_wave347": counts(w347),
            "v4.16_wave348": counts(w348),
        },
        "exact_per_task_ids": exact,
        "derived_sets": inter,
        "arm_layout": layout,
        "data_loss_gap": {
            "statement": (
                "The standard-run scripts (wave338/v4.12, wave347/v4.15, wave348/v4.16) "
                "did not persist per-task pass/fail IDs.  Their per-task 93 Stage-1 misses / "
                "21 double failures are NOT recoverable from any logged artifact; only the "
                "aggregate counts and per-skill breakdown were written.  The exact lists "
                "above are from the wave350/351 v4.12 headroom replays (different runs)."
            ),
            "unrecoverable": [
                "v4.12_wave338_stage1_miss_ids_93",
                "v4.12_wave338_double_failure_ids_21",
                "v4.15_wave347_stage1_miss_ids_91",
                "v4.15_wave347_double_failure_ids_22",
                "v4.16_wave348_stage1_miss_ids_96",
                "v4.16_wave348_double_failure_ids_28",
            ],
            "nearest_reconstructible": {
                "wave351_v412_baseline_stage1_miss_ids": 90,
                "wave350_v412_baseline_stage1_miss_ids": 101,
                "intersection_78_persistent": True,
                "note": (
                    "v4.12 repeat runs vary with sampling; wave351 baseline is the closest "
                    "single-run list to 93.  The persistent 78-task intersection is the "
                    "safe proxy for canary/frontier selection."
                ),
            },
            "remedy": (
                "Every future wave must write task_records/task_id->{stage1_pass, stage2_pass, "
                "candidate_pass, delta_lp, seed}; shadow_gate.FrontierTracker records are "
                "the canonical per-task ledger."
            ),
        },
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    print("counts:", {k: (v["stage1_miss_count"], v["double_failure_count"]) for k, v in out["authoritative_counts"].items()})
    print("stable_stage1_intersection:", len(inter["persistent_stage1_miss_ids_intersection_350_351"]))
    print("common final after extra3b:", inter["common_final_fail_ids_after_extra3b_350_351"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the v0.1 hidden anchor set from frozen screen references and mutants.

The four negative anchors are close-to-reference single-defect mutants, not
return-zero stubs. Expected labels are fixed by arithmetic/counterexamples.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "somac_v01_tasks.json"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mutant_for(task: dict) -> tuple[str, dict]:
    source = task["reference_solution"]
    if task["id"] == "scr_floor_mod_i32":
        old = "r += (int64_t)modulus;"
        new = "r += (int64_t)modulus - 1;"
        assert source.count(old) == 1
        return source.replace(old, new), {
            "input": {"value": -1, "modulus": 7}, "expected": 6,
            "mutant_predicts": 5,
        }
    if task["id"] == "scr_merge_intervals":
        old = "items[i].start > items[m - 1U].end"
        new = "items[i].start >= items[m - 1U].end"
        assert source.count(old) == 1
        return source.replace(old, new), {
            "input": {"intervals": [[1, 2], [2, 3]]},
            "expected": [[1, 3]], "mutant_predicts": [[1, 2], [2, 3]],
        }
    if task["id"] == "scr_schedule_max_profit":
        old = "jobs[mid].end <= jobs[i].start"
        new = "jobs[mid].end < jobs[i].start"
        assert source.count(old) == 1
        return source.replace(old, new), {
            "input": {"jobs": [[0, 1, 5], [1, 2, 6]]},
            "expected": 11, "mutant_predicts": 6,
        }
    if task["id"] == "scr_edit_distance":
        old = "? 0U\n                              : 1U"
        new = "? 1U\n                              : 0U"
        assert source.count(old) == 1, source.count(old)
        return source.replace(old, new), {
            "input": {"a": "a", "b": "a"}, "expected": 0,
            "mutant_predicts": 1,
        }
    raise KeyError(task["id"])


def main() -> None:
    document = json.loads(TASKS.read_text(encoding="utf-8"))
    by_id = {task["id"]: task for task in document["tasks"]}
    screen = [
        "scr_floor_mod_i32",
        "scr_merge_intervals",
        "scr_schedule_max_profit",
        "scr_edit_distance",
    ]
    positives = []
    negatives = []
    for index, task_id in enumerate(screen, 1):
        task = by_id[task_id]
        positives.append({
            "anchor_id": f"positive-{index}",
            "task_id": task_id,
            "expected_verdict": "CORRECT",
            "source_sha256": digest(task["reference_solution"]),
            "source": task["reference_solution"],
        })
        source, counterexample = mutant_for(task)
        negatives.append({
            "anchor_id": f"negative-{index}",
            "task_id": task_id,
            "expected_verdict": "WRONG",
            "source_sha256": digest(source),
            "source": source,
            "counterexample": counterexample,
        })
    anchor_set = {
        "schema": "somac-cleanroom-v0.1-anchor-set",
        "version": "0.1.0",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "tasks_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest(),
        "screen_order": screen,
        "positive_anchors": positives,
        "negative_anchors": negatives,
        "rules": [
            "Expected labels are fixed by the domain proof and explicit "
            "counterexample, never by reviewer vote.",
            "A valid counterexample against a supposed positive anchor is a "
            "seed defect: stop, log, invalidate this version, do not penalise "
            "the reviewer or force the label.",
            "Every reviewer must privately get 4/4 positives CORRECT and "
            "4/4 negatives WRONG with a valid counterexample: 8/8. One locked "
            "round per run; a miss ends the run; all rounds are recorded.",
            "Operator randomises anchor IDs/order among candidate items; "
            "reviewers do not know which items are anchors or their labels.",
        ],
    }
    out = HERE / "somac_v01_anchor_set.json"
    out.write_text(json.dumps(anchor_set, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(json.dumps(anchor_set))} char source envelope)")


if __name__ == "__main__":
    main()

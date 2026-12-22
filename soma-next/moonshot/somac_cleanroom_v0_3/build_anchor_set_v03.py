#!/usr/bin/env python3
"""Build the v0.3 hidden anchor set from frozen screen references and mutants.

Four positive anchors are the four screen-task reference solutions. Four
negative anchors are close-to-reference single-defect mutants with explicit
witnesses, not return-zero stubs.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE / "somac_v03_tasks.json"

SCREEN_IDS = [
    "sc3_product_except_self_i64",
    "sc3_max_chunks_sorted_i32",
    "sc3_euler_totient_u32",
    "sc3_utf8_validate",
]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mutant_for(task: dict) -> tuple[str, dict]:
    source = task["reference_solution"]
    if task["id"] == "sc3_product_except_self_i64":
        old = ("    if (n == 0U) {\n        return;\n    }\n"
               "    prefix = (int64_t *)malloc(n * sizeof(int64_t));")
        new = ("    if (n == 0U) {\n        return;\n    }\n"
               "    if (n == 1U) {\n        out[0] = 0;\n        return;\n    }\n"
               "    prefix = (int64_t *)malloc(n * sizeof(int64_t));")
        assert source.count(old) == 1
        return source.replace(old, new), {
            "input": {"a": [7]}, "expected": [1], "mutant_predicts": [0],
        }
    if task["id"] == "sc3_max_chunks_sorted_i32":
        old = "        if (furthest == i) {\n            ++chunks;\n        }"
        new = "        if (pairs[i].index == i) {\n            ++chunks;\n        }"
        assert source.count(old) == 1
        return source.replace(old, new), {
            "input": {"a": [2, 1, 3, 4]}, "expected": 3, "mutant_predicts": 2,
        }
    if task["id"] == "sc3_euler_totient_u32":
        old = "    if (m > 1U) {\n        result -= result / m;\n    }\n"
        assert source.count(old) == 1
        return source.replace(old, ""), {
            "input": {"n": 7}, "expected": 6, "mutant_predicts": 7,
        }
    if task["id"] == "sc3_utf8_validate":
        old = ("            if (c == 0xE0U && data[i + 1U] < 0xA0U) {\n"
               "                return 0;\n            }\n")
        assert source.count(old) == 1
        return source.replace(old, ""), {
            "input": {"data": [224, 128, 175]}, "expected": 0, "mutant_predicts": 1,
        }
    raise KeyError(task["id"])


def main() -> None:
    document = json.loads(TASKS.read_text(encoding="utf-8"))
    by_id = {task["id"]: task for task in document["tasks"]}
    positives = []
    negatives = []
    for index, task_id in enumerate(SCREEN_IDS, 1):
        task = by_id[task_id]
        positives.append({
            "anchor_id": f"positive-{index}",
            "task_id": task_id,
            "expected_verdict": "CORRECT",
            "source_sha256": digest(task["reference_solution"]),
            "source": task["reference_solution"],
        })
        source, witness = mutant_for(task)
        negatives.append({
            "anchor_id": f"negative-{index}",
            "task_id": task_id,
            "expected_verdict": "WRONG",
            "source_sha256": digest(source),
            "source": source,
            "witness": witness,
        })
    anchor_set = {
        "schema": "somac-cleanroom-v0.3-anchor-set",
        "version": "0.3.0",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "tasks_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest(),
        "screen_order": SCREEN_IDS,
        "positive_anchors": positives,
        "negative_anchors": negatives,
        "rules": [
            "Expected labels are fixed by the domain proof and an explicit counterexample, never by reviewer vote.",
            "A valid counterexample against a supposed positive anchor is a seed defect: stop, log, invalidate this version, do not penalise the reviewer or force the label.",
            "Every reviewer must privately get 4/4 positives CORRECT and 4/4 negatives WRONG with a valid counterexample: 8/8. One locked round per run; a miss ends the run; all rounds are recorded.",
            "Operator randomises anchor IDs/order among candidate items; reviewers do not know which items are anchors or their labels.",
            "Anchor items are not candidate attempts and are not capability evidence.",
        ],
    }
    out = HERE / "somac_v03_anchor_set.json"
    out.write_text(json.dumps(anchor_set, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(json.dumps(anchor_set))} char source envelope)")


if __name__ == "__main__":
    main()

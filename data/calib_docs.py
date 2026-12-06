#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write code documents for compression calibration (Fnords `data.calib: {kind: code}`).

Calibration should look like the work the compressed model will be scored on. This writes Rust
documents in the exact shape the eval runner shows a model, one JSON line per document:

    {"source": "synth", "id": "frame/<seed>", "text": "<task prompt>\n<reference answer>"}
    {"source": "task",  "id": "<task id>",   "text": "<task prompt with its starting files>"}

- `synth`: the seeded generator families (struct layouts, wire frames), drawn from the training seed
  namespace of synth_re.py; every seed in eval_holdout.tsv is skipped. Prompt plus correct answer.
- `task`: public eval tasks that the gate does not score. With `--exclude-suite smoke` (default) every
  smoke task is left out, and so is every task harvested from the same crate as a smoke task (later
  snapshots of a crate contain earlier fixes). `--exclude-suite full` leaves no tasks. Only the
  starting workspace goes in (what the prompt shows); solutions and hidden tests never do. Hidden-
  split tasks are not in this repository and cannot be used.

Calibration feeds DWQ and LoRA, so it is training data in the sense of README.md: a model calibrated
on `task` documents must not be scored on the tasks listed under `"tasks"` in the summary.

    python3 data/calib_docs.py --out runs/code_docs.jsonl [--exclude-suite smoke] [--synth-per-family 100]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evals"))
sys.path.insert(0, str(HERE))
from soma_evals import families, prompt  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_suite, load_task  # noqa: E402
from synth_re import train_seed  # noqa: E402

SMOKE_CHARS = 12000  # evals/soma_evals/__main__.py; the smoke tier is every task whose prompt fits


def _prompt_chars(t):
    return sum(len(m["content"]) for m in prompt.build_messages(t))


def _unit(t):
    """What a task shares state with: its source crate (harvested) or its family (generated)."""
    s = t.source or {}
    if s.get("crate"):
        return f"{s.get('repo', '')}:{s['crate']}"
    return f"family:{s.get('family', t.id)}"


def eligible_tasks(root: Path, exclude_suite: str):
    tasks = load_suite(root)
    if exclude_suite == "full":
        return [], [t.id for t in tasks]
    scored = [t for t in tasks if _prompt_chars(t) <= SMOKE_CHARS]
    ids = {t.id for t in scored}
    units = {_unit(t) for t in scored if (t.source or {}).get("crate")}
    keep = [t for t in tasks if t.id not in ids and _unit(t) not in units]
    return keep, sorted(ids | {t.id for t in tasks if _unit(t) in units})


def held_seeds(path: Path):
    held = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            p = line.split("\t")
            if p[0] == "seed":
                held.add((p[1], int(p[2])))
    return held


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-suite", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--synth-per-family", type=int, default=100)
    ap.add_argument("--tasks", default=str(HERE.parent / "evals" / "tasks" / "public"))
    ap.add_argument("--holdout", default=str(HERE / "eval_holdout.tsv"))
    a = ap.parse_args(argv)
    held = held_seeds(Path(a.holdout))
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for fam in sorted(families.FAMILIES):
            for i in range(a.synth_per_family):
                seed = train_seed(fam, i)
                if (fam, seed) in held:
                    continue
                spec = families.FAMILIES[fam](seed)
                task = load_task(write_task(Path(tmp), spec, overwrite=True))
                answer = "".join(f"```rust path={rel}\n{body}```\n" for rel, body in spec["solution"].items())
                user = prompt.build_messages(task)[1]["content"]
                docs.append({"source": "synth", "id": f"{fam}/{seed}", "text": f"{user}\n{answer}"})
    keep, excluded = eligible_tasks(Path(a.tasks), a.exclude_suite)
    for t in keep:
        docs.append({"source": "task", "id": t.id, "text": prompt.build_messages(t)[1]["content"]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    summary = {"out": a.out, "docs": len(docs), "synth": sum(d["source"] == "synth" for d in docs),
               "tasks": [t.id for t in keep], "excluded_tasks": len(excluded), "exclude_suite": a.exclude_suite}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

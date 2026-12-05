#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write synthetic reverse-engineering / protocol training examples from the eval generators.

The eval suite's seeded families (struct layouts, wire frames) can make endless fresh tasks with a
known-correct answer. This writes them as chat examples (`soma.data.example/v1`, see schema_v1.md).

Seeds are drawn from a "train" namespace and any seed listed in data/eval_holdout.tsv is skipped, so
these examples never repeat a public eval task. Hidden eval seeds come from a hub secret and cannot
be hit except by chance (64-bit space).

    python3 data/synth_re.py --count 500 --out data/out/synth_re.jsonl
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evals"))
from soma_evals import families, prompt  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_task  # noqa: E402


def train_seed(family, i):
    return int.from_bytes(hashlib.sha256(f"soma-train:{family}:{i}".encode()).digest()[:8], "big")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=100, help="examples per family")
    ap.add_argument("--family", action="append", choices=sorted(families.FAMILIES))
    ap.add_argument("--holdout", default=str(HERE / "eval_holdout.tsv"))
    a = ap.parse_args()
    held = set()
    if Path(a.holdout).is_file():
        for line in Path(a.holdout).read_text().splitlines():
            p = line.split("\t")
            if p[0] == "seed":
                held.add((p[1], int(p[2])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f, tempfile.TemporaryDirectory() as tmp:
        for fam in a.family or sorted(families.FAMILIES):
            for i in range(a.count):
                seed = train_seed(fam, i)
                if (fam, seed) in held:
                    continue
                spec = families.FAMILIES[fam](seed)
                task = load_task(write_task(Path(tmp), spec, overwrite=True))
                answer = "".join(f"```rust path={rel}\n{body}```\n" for rel, body in spec["solution"].items())
                msgs = prompt.build_messages(task) + [{"role": "assistant", "content": answer}]
                f.write(json.dumps({"schema": "soma.data.example/v1", "messages": msgs,
                                    "meta": {"origin": "generator", "family": fam, "seed": str(seed),
                                             "license": "CC0-1.0"}}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} examples -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

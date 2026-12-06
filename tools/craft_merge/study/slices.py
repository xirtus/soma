# SPDX-License-Identifier: Apache-2.0
"""Four eval-suite slices for the craft-merging study, built from the suite's seeded generators.

Each generator family splits into two variants that need different rules, so four crafts trained on
them both share skills and conflict on details, which is what a merge has to survive:

  struct-aligned  struct-layout tasks, C struct with alignment padding
  struct-packed   struct-layout tasks, packed struct (no padding)
  frame-ck8       frame tasks with a one-byte checksum (xor8, sum8)
  frame-ck16      frame tasks with a two-byte checksum (sum16, fletcher16)

Train rows use data/synth_re.py's "soma-train" seed namespace; study eval tasks use a separate
"soma-h2-eval" namespace. Seeds listed in data/eval_holdout.tsv are skipped in both, so nothing here
trains on a public eval task. The base suite (no-regression check) is the harvested public tasks
that fit the smoke size limit: none of them come from a generator.

A third namespace, "soma-h2-val", gives a small validation split (DIR/val/) used only to pick the
merge weight, so the reported numbers are not tuned on the tasks they are reported on.

  python slices.py --out DIR [--train 160] [--eval 24] [--val 8]
"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evals"))
from soma_evals import families, prompt  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_task  # noqa: E402

SLICES = {
    "struct-aligned": "struct-layout",
    "struct-packed": "struct-layout",
    "frame-ck8": "frame",
    "frame-ck16": "frame",
}


def variant(family, spec):
    p = spec["prompt"]
    if family == "struct-layout":
        return "struct-aligned" if "is NOT packed" in p else "struct-packed"
    if "one byte:" in p:
        return "frame-ck8"
    if "two bytes" in p and ("Fletcher-16" in p or "modulo 65536" in p):
        return "frame-ck16"
    raise ValueError("unknown frame checksum")


def seed(ns, family, i):
    return int.from_bytes(hashlib.sha256(f"{ns}:{family}:{i}".encode()).digest()[:8], "big")


def holdout():
    held = set()
    for line in (ROOT / "data" / "eval_holdout.tsv").read_text().splitlines():
        p = line.split("\t")
        if p[0] == "seed":
            held.add((p[1], int(p[2])))
    return held


def answer(spec):
    return "".join(f"```rust path={rel}\n{body}```\n" for rel, body in spec["solution"].items())


def build(ns, want, tmp):
    """Rows per slice: {slice: [ {messages, answer, seed} ]} with `want` rows each."""
    held, out = holdout(), {s: [] for s in SLICES}
    for fam in sorted(set(SLICES.values())):
        i = 0
        while any(len(out[s]) < want for s, f in SLICES.items() if f == fam):
            sd = seed(ns, fam, i)
            i += 1
            if (fam, sd) in held:
                continue
            spec = families.FAMILIES[fam](sd)
            s = variant(fam, spec)
            if len(out[s]) >= want:
                continue
            task = load_task(write_task(Path(tmp), spec, overwrite=True))
            out[s].append({"slice": s, "family": fam, "seed": str(sd),
                           "messages": prompt.build_messages(task), "answer": answer(spec)})
    return out


def base_suite():
    from soma_evals.__main__ import SMOKE_CHARS, _prompt_chars
    from soma_evals.task import load_suite
    rows = []
    for t in load_suite(ROOT / "evals" / "tasks" / "public", None):
        if t.id.startswith(("struct-layout-", "frame-")) or _prompt_chars(t) > SMOKE_CHARS:
            continue
        parts = [f"```rust path={rel}\n{(t.solution / rel).read_text().rstrip()}\n```"
                 for rel in t.editable if (t.solution / rel).is_file()]
        rows.append({"slice": "base", "id": t.id, "messages": prompt.build_messages(t), "answer": "\n\n".join(parts)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=160)
    ap.add_argument("--eval", type=int, default=24)
    ap.add_argument("--val", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for ns, n, tag in (("soma-train", a.train, "train"), ("soma-h2-eval", a.eval, "eval")):
            for s, rows in build(ns, n, tmp).items():
                with open(out / f"{tag}-{s}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
        (out / "val").mkdir(exist_ok=True)
        for s, rows in build("soma-h2-val", a.val, tmp).items():
            with open(out / "val" / f"eval-{s}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    tr = {json.loads(l)["seed"] for p in out.glob("train-*.jsonl") for l in open(p)}
    ev = {json.loads(l)["seed"] for p in out.glob("eval-*.jsonl") for l in open(p)}
    va = {json.loads(l)["seed"] for p in (out / "val").glob("eval-*.jsonl") for l in open(p)}
    assert not tr & ev and not va & (tr | ev), "train, eval and val seeds overlap"
    with open(out / "eval-base.jsonl", "w") as f:
        for r in base_suite():
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}: {len(tr)} train rows, {len(ev)} eval rows")


if __name__ == "__main__":
    main()

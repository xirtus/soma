# SPDX-License-Identifier: Apache-2.0
"""Real pass rate on the study's held-out generator tasks: greedy answer, then the eval suite's own
patch parser and cargo verifier (soma_evals.patch / soma_evals.verify), no sandbox.

  python passrate.py --base DIR --data DIR --out pass.json --adapter NAME=DIR [--slices a,b] [--n 24]

Slower than score.py (one CPU generation per task), so the study runs it on a few configs only.
"""
import argparse, json, sys, tempfile, time
from pathlib import Path

import torch

from tlib import Applied, load_base

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evals"))
from soma_evals import families, patch, verify  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_task  # noqa: E402


@torch.no_grad()
def answer(model, tok, messages, max_new):
    head = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    ids = tok(head, return_tensors="pt", add_special_tokens=False).input_ids
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="NAME=DIR, or base")
    ap.add_argument("--slices", default="struct-aligned,struct-packed,frame-ck8,frame-ck16")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=700)
    a = ap.parse_args()
    model, tok = load_base(a.base)
    out = json.loads(Path(a.out).read_text()) if Path(a.out).is_file() else {}
    with tempfile.TemporaryDirectory() as tmp:
        for spec_ in a.adapter:
            name, d = (spec_, None) if spec_ == "base" else spec_.split("=", 1)
            with Applied(model, d):
                for s in a.slices.split(","):
                    if s in out.get(name, {}):
                        continue
                    rows = [json.loads(l) for l in open(Path(a.data) / f"eval-{s}.jsonl")][: a.n]
                    res, t0 = [], time.time()
                    for r in rows:
                        task = load_task(write_task(Path(tmp), families.FAMILIES[r["family"]](int(r["seed"])), overwrite=True))
                        reply = answer(model, tok, r["messages"], a.max_new)
                        files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
                        try:
                            v = verify.verify(task, patch.parse_reply(reply, files))
                            res.append({"seed": r["seed"], "pass": v["pass"], "failure": v["failure"]})
                        except patch.PatchError as e:
                            res.append({"seed": r["seed"], "pass": False, "failure": e.kind})
                    out.setdefault(name, {})[s] = {"passed": sum(x["pass"] for x in res), "n": len(res), "tasks": res}
                    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
                    print(name, s, f"{out[name][s]['passed']}/{len(res)}", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced loss of the reference answers per slice, for the base and any number of adapters.

Same measure as evals/reports/solution_nll.py (mean negative log-likelihood per answer token, chat
prompt with thinking off), in PyTorch on CPU. Adapters are added into the weights exactly
(W + scale * B A), so a merged craft is scored as it would be served unfused.

  python score.py --base DIR --data DIR --out scores.json [--adapter NAME=DIR ...] [--slices a,b]
"""
import argparse, json, time
from pathlib import Path

import torch

from tlib import Applied, encode, load_base


@torch.no_grad()
def row_nll(model, ids, plen, chunk=1024):
    """Sum of answer-token NLL and the count, scoring targets ids[plen:].

    The output head (151k-wide for Qwen3) runs only on positions that predict answer tokens."""
    ids = torch.tensor(ids)[None]
    body, head = model.model, model.lm_head
    total, n, past, pos = 0.0, 0, None, 0
    L = ids.shape[1]
    while pos < L - 1:
        end = min(pos + chunk, L - 1)
        o = body(input_ids=ids[:, pos:end], past_key_values=past, use_cache=True)
        past = o.past_key_values
        first = max(plen - 1 - pos, 0)
        if first < end - pos:
            h = o.last_hidden_state[0, first:]
            lp = torch.log_softmax(head(h).float(), -1)
            tgt = ids[0, pos + 1 + first:end + 1]
            total += -lp.gather(-1, tgt[:, None]).sum().item()
            n += (end - pos) - first
        pos = end
    return total, n


def score_rows(model, tok, rows):
    T, N, per = 0.0, 0, []
    for r in rows:
        p, a = encode(tok, r)
        t, n = row_nll(model, p + a, len(p))
        T += t; N += n
        per.append(round(t / max(n, 1), 5))
    return {"nll": T / max(N, 1), "tokens": N, "rows": len(rows), "per_row": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True, help="directory with eval-<slice>.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="NAME=DIR; 'base' is always scored unless --no-base")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--slices", help="comma-separated slice names (default: every eval-*.jsonl)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    model, tok = load_base(a.base)
    data = Path(a.data)
    names = a.slices.split(",") if a.slices else sorted(p.stem[5:] for p in data.glob("eval-*.jsonl"))
    rows = {s: [json.loads(l) for l in open(data / f"eval-{s}.jsonl")] for s in names}
    out = json.loads(Path(a.out).read_text()) if Path(a.out).is_file() else {}
    todo = ([] if a.no_base else [("base", None)]) + [tuple(x.split("=", 1)) for x in a.adapter]
    for name, d in todo:
        t0 = time.time()
        with Applied(model, d):
            res = {s: score_rows(model, tok, rows[s]) for s in names}
        out.setdefault(name, {}).update(res)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(name, {s: round(v["nll"], 4) for s, v in res.items()}, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

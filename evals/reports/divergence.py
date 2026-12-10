# SPDX-License-Identifier: Apache-2.0
"""Does a changed model still write what the original writes?

    python evals/reports/divergence.py record  --endpoint URL --model NAME --out ref.json
    python evals/reports/divergence.py compare --endpoint URL --model NAME --ref ref.json --out div.json [--min-match 0.5]

For each held-out prompt both models answer greedily (temperature 0) for the first N tokens (default 32).
`record` saves the reference model's tokens; `compare` runs the changed model on the same prompts and
reports how far the two agree before they part ways:

    match        share of prompts where all N tokens are identical
    prefix       mean share of the N tokens that agree before the first difference
    first_token  share of prompts whose very first token agrees

Perplexity and KL average over every position of a text the model did not write. This looks at what the
model writes by itself, where one wrong early token changes everything after it. It needs no model that can
solve a task, so it gives a signal at sizes where pass rates are all zero. Two phases, so a 16 GB machine
serves one model at a time.

Read it with care: two runs of the *same* weights on different backends can part ways at a near-tie between
two tokens. Measure that floor first (record on one server, compare the same model on the other) and judge a
compressed model against the floor, not against 1.0.

Tokens come from the server's `logprobs` when it returns them; otherwise the text is split into words and
punctuation, which is coarser (the report says which). Stdlib only; any OpenAI-compatible server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = Path(__file__).with_name("divergence_prompts.jsonl")
SCHEMA = "soma.divergence/0.1"
_PIECE = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)


class EndpointError(Exception):
    pass


def load_prompts(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("messages"), list) or not row["messages"]:
            raise SystemExit(f"{path}: row {n} needs a messages list")
        rows.append({"id": str(row.get("id", f"p{n}")), "messages": row["messages"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"{path}: prompt ids must be unique")
    return rows


def prompts_hash(rows: list[dict]) -> str:
    raw = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def pieces(text: str) -> list[str]:
    return _PIECE.findall(text)


def greedy(endpoint: str, model: str, messages: list, n: int, *, extra: dict | None = None, api_key: str | None = None,
           timeout: float = 600) -> tuple[list[str], str]:
    """The first n greedy tokens of the reply, and how they were obtained ("logprobs" or "text")."""
    body = {"model": model, "messages": messages, "temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": n,
            "stream": False, "logprobs": True, **(extra or {})}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise EndpointError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        raise EndpointError(str(e)) from e
    try:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as e:
        raise EndpointError(f"unexpected response shape: {str(data)[:300]}") from e
    lp = choice.get("logprobs") or {}
    content = lp.get("content") if isinstance(lp, dict) else None
    if isinstance(content, list) and content and all(isinstance(t, dict) and isinstance(t.get("token"), str) for t in content):
        return [t["token"] for t in content][:n], "logprobs"
    return pieces(text)[:n], "text"


def run(args, rows: list[dict]) -> tuple[dict, str]:
    extra = json.loads(args.extra) if args.extra else None
    out, kinds = {}, set()
    for i, row in enumerate(rows):
        toks, kind = greedy(args.endpoint, args.model, row["messages"], args.tokens, extra=extra, api_key=args.api_key,
                            timeout=args.timeout)
        out[row["id"]] = toks
        kinds.add(kind)
        print(f"  {i + 1}/{len(rows)} {row['id']}: {len(toks)} tokens", file=sys.stderr, flush=True)
    if len(kinds) > 1:
        raise SystemExit("the server returned token logprobs for some replies and not for others")
    return out, kinds.pop() if kinds else "text"


def common_prefix(a: list[str], b: list[str]) -> int:
    k = 0
    while k < len(a) and k < len(b) and a[k] == b[k]:
        k += 1
    return k


def score(ref: dict, cand: dict, n: int) -> dict:
    """Agreement of two sets of greedy replies. A reply that ends early (the model stopped) counts in full when
    the other reply is the same and also ended there."""
    per, match, prefix, first = [], 0, 0.0, 0
    for pid, r in ref.items():
        c = cand[pid]
        k = common_prefix(r, c)
        same = r == c
        # Agreement is counted over n positions; an identical short reply agrees on all of them.
        share = 1.0 if same else min(k, n) / n
        per.append({"id": pid, "agree": k, "same": same, "ref_tokens": len(r), "tokens": len(c)})
        match += same
        prefix += share
        first += bool(r[:1] == c[:1])
    total = len(per)
    firsts = sorted(p["agree"] for p in per if not p["same"])
    return {"prompts": total, "match": round(match / total, 4), "prefix": round(prefix / total, 4),
            "first_token": round(first / total, 4),
            "median_first_difference": firsts[len(firsts) // 2] if firsts else None, "per_prompt": per}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
        p.add_argument("--model", default="default")
        p.add_argument("--api-key")
        p.add_argument("--timeout", type=float, default=600)
        p.add_argument("--extra", help='JSON merged into every request, e.g. \'{"crafts": [{"id": "blake3:..."}]}\'')
        p.add_argument("--label", default="", help="a name for this model in the output")
        p.add_argument("--out", required=True)
        if name == "record":
            p.add_argument("--prompts", type=Path, default=PROMPTS, help="JSONL of {id, messages}; must not be calibration or training data")
            p.add_argument("--tokens", type=int, default=32)
        else:
            p.add_argument("--ref", required=True, type=Path, help="the file `record` wrote for the reference model")
            p.add_argument("--min-match", type=float, help="exit 3 if match is below this")
            p.add_argument("--min-prefix", type=float, help="exit 3 if prefix is below this")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            if a.tokens < 1:
                raise SystemExit("--tokens must be 1 or more")
            rows = load_prompts(a.prompts)
            toks, kind = run(a, rows)
            doc = {"schema": SCHEMA, "kind": "reference", "label": a.label, "model": a.model, "tokens": a.tokens,
                   "tokenization": kind, "prompts_hash": prompts_hash(rows), "prompts": rows, "replies": toks,
                   "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
            print(f"recorded {len(rows)} prompts x {a.tokens} tokens ({kind}) -> {a.out}")
            return 0
        ref = json.loads(a.ref.read_text("utf-8"))
        if ref.get("schema") != SCHEMA or ref.get("kind") != "reference":
            raise SystemExit(f"{a.ref} is not a reference recorded by this tool")
        if prompts_hash(ref["prompts"]) != ref["prompts_hash"]:
            raise SystemExit(f"{a.ref}: the prompts do not match their recorded hash")
        a.tokens = int(ref["tokens"])
        toks, kind = run(a, ref["prompts"])
        if kind != ref["tokenization"]:
            # Compare like with like: fall back to text pieces on both sides.
            print(f"note: reference tokens are {ref['tokenization']}, this server gave {kind}; comparing as text pieces",
                  file=sys.stderr)
            join = lambda d: {k: pieces("".join(v))[:a.tokens] for k, v in d.items()}  # noqa: E731
            ref_toks, toks, kind = join(ref["replies"]), join(toks), "text"
        else:
            ref_toks = ref["replies"]
        res = score(ref_toks, toks, a.tokens)
        doc = {"schema": SCHEMA, "kind": "comparison", "label": a.label, "model": a.model,
               "reference": {"label": ref.get("label", ""), "model": ref["model"], "recorded_at": ref.get("recorded_at")},
               "tokens": a.tokens, "tokenization": kind, "prompts_hash": ref["prompts_hash"], **res,
               "compared_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
        print(f"match {res['match']:.3f}  prefix {res['prefix']:.3f}  first token {res['first_token']:.3f}  "
              f"({res['prompts']} prompts x {a.tokens} tokens, {kind})")
        failed = [f"{k} {res[k]:.3f} < {lim}" for k, lim in (("match", a.min_match), ("prefix", a.min_prefix))
                  if lim is not None and res[k] < lim]
        if failed:
            print("below threshold: " + "; ".join(failed))
            return 3
        return 0
    except EndpointError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced loss of the reference solutions, for models too small to pass the suite.

    python evals/reports/solution_nll.py --model DIR [--adapter DIR] [--smoke] --out nll.json

For every task: the same prompt the runner sends (chat template, thinking off), then the
reference fix written the way the runner asks for it (whole files in ```rust path=...```
blocks). Reports mean negative log-likelihood per answer token. Compare a compressed model
with its teacher on the same tasks: the ratio says how much worse it predicts a correct fix,
even when neither model writes one. Needs mlx and mlx-lm; not part of soma.eval_report.
"""
import argparse, json, math, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from soma_evals import prompt  # noqa: E402
from soma_evals.__main__ import SMOKE_CHARS, _prompt_chars  # noqa: E402
from soma_evals.task import load_suite  # noqa: E402

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402


def answer_text(task):
    parts = []
    for rel in task.editable:
        sol = task.solution / rel
        if sol.is_file():
            parts.append(f"```rust path={rel}\n{sol.read_text().rstrip()}\n```")
    return "\n\n".join(parts)


def nll(model, tok, messages, answer, chunk=512, think=False):
    if getattr(tok, "chat_template", None) is None:
        # No chat template (test models): plain role-prefixed text.
        head = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant: "
    else:
        try:
            head = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=think, tokenize=False)
        except TypeError:
            head = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    p = tok.encode(head, add_special_tokens=False)
    a = tok.encode(answer, add_special_tokens=False)
    seq = p + a
    cache = make_prompt_cache(model)
    total, n, pos = 0.0, 0, 0
    while pos < len(seq) - 1:
        end = min(pos + chunk, len(seq) - 1)
        logits = model(mx.array(seq[pos:end])[None], cache=cache)[0].astype(mx.float32)
        tgt = mx.array(seq[pos + 1:end + 1])
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tl = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        # Only score targets inside the answer.
        first = max(len(p) - 1 - pos, 0)
        if first < end - pos:
            s = -tl[first:].sum()
            mx.eval(s)
            total += s.item(); n += (end - pos) - first
        else:
            mx.eval(tl)
        pos = end
    return total, n, len(p)


def select_tasks(smoke=False, only=None):
    tasks = load_suite(HERE / "tasks" / "public", only)
    if smoke:
        tasks = [t for t in tasks if _prompt_chars(t) <= SMOKE_CHARS]
    return tasks


def score(model, tok, tasks, think=False, log=None):
    """Mean loss per answer token over `tasks`, and per-task rows."""
    rows, T, N = [], 0.0, 0
    for t in tasks:
        s = time.time()
        tot, n, plen = nll(model, tok, prompt.build_messages(t), answer_text(t), think=think)
        rows.append({"id": t.id, "answer_tokens": n, "prompt_tokens": plen, "nll": round(tot / max(n, 1), 5)})
        T += tot; N += n
        if log:
            log(f"{t.id}: {tot / max(n, 1):.4f} nats/token over {n} tokens ({time.time() - s:.0f}s)")
    return {"tasks": rows, "mean_nll": round(T / max(N, 1), 5), "ppl": round(math.exp(T / max(N, 1)), 4), "tokens": N}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", action="append")
    ap.add_argument("--name")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tasks = select_tasks(a.smoke, a.task)
    model, tok = load(a.model, adapter_path=a.adapter)
    res = score(model, tok, tasks, log=lambda m: print(m, file=sys.stderr))
    doc = {"name": a.name or a.model, "model": a.model, "adapter": a.adapter, "smoke": a.smoke, **res}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(f"mean {doc['mean_nll']} nats/token, ppl {doc['ppl']}, {doc['tokens']} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect experience for the first world-model experiment (design doc section 4a).

For every task the model answers `--k` times at `--temperature`. A real verifier grades each
answer. The frozen model is also the encoder: Zebra's /v1/embeddings gives

    before    last-token state after the prompt
    action    mean state over the answer alone
    patched   last-token state after prompt + answer
    outcome   last-token state after prompt + answer + what the verifier printed

Rows go to OUT/rows.jsonl as they are made (a rerun continues), vectors to OUT/vectors.npz.

    python3 egm/jepa/collect.py struct --url http://127.0.0.1:8080 --n 300 --out runs/struct
    python3 egm/jepa/collect.py evals  --url http://127.0.0.1:8080 --smoke --out runs/evals
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks as struct_tasks  # noqa: E402

MAX_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_ECHO_TIMEOUT = 120


def _validate_http_url(u, label="url"):
    if not isinstance(u, str):
        raise ValueError(f"{label} must be a valid http(s):// URL (got {u!r})")
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or any(c.isspace() for c in u):
        raise ValueError(f"{label} must be a valid http(s):// URL (got {u!r})")


def _read_json_capped(resp, url, max_bytes=MAX_RESPONSE_BYTES):
    raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"response from {url} exceeded {max_bytes} bytes")
    return json.loads(raw)


def post(url, body, timeout=1800, tries=3, max_bytes=MAX_RESPONSE_BYTES):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return _read_json_capped(r, url, max_bytes=max_bytes)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code not in (408, 429):
                raise
            if i == tries - 1:
                raise
            print(f"retry after: {e}", file=sys.stderr)
            time.sleep(3 * (i + 1))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if i == tries - 1:
                raise
            print(f"retry after: {e}", file=sys.stderr)
            time.sleep(3 * (i + 1))


def extract_token_logprobs(choice):
    """Extract aligned `(tokens_list, token_logprobs)` from an OpenAI-compatible choice.

    Supports both chat `logprobs.content` (`[{"token": ..., "logprob": ...}]`) and
    legacy completions `logprobs.tokens` / `logprobs.token_logprobs`.
    Returns `(None, None)` when per-token logprobs are absent or empty.
    """
    import math

    def _safe_float_lp(val):
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    lp_obj = choice.get("logprobs") if isinstance(choice, dict) else None
    if not isinstance(lp_obj, dict):
        return None, None

    content = lp_obj.get("content")
    if isinstance(content, list):
        toks, lps = [], []
        for entry in content:
            if not isinstance(entry, dict):
                continue
            f = _safe_float_lp(entry.get("logprob"))
            if f is None:
                continue
            tok = entry.get("token")
            toks.append("" if tok is None else str(tok))
            lps.append(f)
        if lps:
            return toks, lps

    raw_toks = lp_obj.get("tokens")
    raw_lps = lp_obj.get("token_logprobs")
    if isinstance(raw_toks, list) and isinstance(raw_lps, list) and len(raw_toks) == len(raw_lps):
        toks, lps = [], []
        for tok, lp in zip(raw_toks, raw_lps):
            f = _safe_float_lp(lp)
            if f is None:
                continue
            toks.append("" if tok is None else str(tok))
            lps.append(f)
        if lps:
            return toks, lps

    return None, None


def chat_with_tokens(url, model, messages, temperature, seed, max_tokens):
    """`(text, mean_logprob, n_tokens, tokens_list, token_logprobs)` from `/v1/chat/completions`."""
    r = post(url.rstrip("/") + "/v1/chat/completions", dict(model=model, messages=messages, temperature=temperature,
                                                            seed=seed, max_tokens=max_tokens, stream=False, logprobs=True))
    ch = r["choices"][0]
    toks, lps = extract_token_logprobs(ch)
    text = (ch.get("message") or {}).get("content") or ""
    mean_lp = float(np.mean(lps)) if lps else None
    ntok = len(lps) if lps else 0
    return text, mean_lp, ntok, toks, lps


def chat(url, model, messages, temperature, seed, max_tokens):
    """(text, mean token log-probability, tokens). The log-probabilities are the model's own, before sampling."""
    text, mean_lp, ntok, _, _ = chat_with_tokens(url, model, messages, temperature, seed, max_tokens)
    return text, mean_lp, ntok


_UNSUPPORTED_HTTP_STATUS = frozenset({400, 404, 405, 422, 501})
_UNSET = object()


def _extract_aligned_logprobs(resp, expected_tokens):
    choices = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    btoks, blps = extract_token_logprobs(choices[0])
    if blps is None or btoks is None:
        return None
    if expected_tokens is None:
        return blps
    want = [str(t) for t in expected_tokens]
    n = len(want)
    if len(blps) < n or btoks[-n:] != want:
        return None
    return blps[-n:]


def render_chat_prompt(url, model, messages, *, timeout=60):
    """Render `messages` via server `/apply-template` with generation prompt.

    Returns the exact formatted prompt string (including role delimiters and
    assistant generation prefix), or `None` when unsupported by the server.
    """
    _validate_http_url(url, "url")
    endpoint = url.rstrip("/") + "/apply-template"
    try:
        r = post(
            endpoint,
            dict(model=model, messages=messages, add_generation_prompt=True),
            timeout=timeout,
            tries=1,
        )
    except urllib.error.HTTPError as e:
        if e.code in _UNSUPPORTED_HTTP_STATUS:
            return None
        raise
    if isinstance(r, dict) and isinstance(r.get("prompt"), str):
        if r["prompt"] or not messages:
            return r["prompt"]
    return None


def score_base_token_logprobs(
    base_url,
    model,
    prompt_text=None,
    answer_text="",
    expected_tokens=None,
    *,
    messages=None,
    chat_template_url=None,
    chat_template_model=None,
    conditioning="auto",
    echo_timeout=DEFAULT_ECHO_TIMEOUT,
):
    """Score `answer_text` tokens under `base_url` with matching prompt conditioning.

    When `messages` is provided and `conditioning != "raw"`:
      - `messages` must not end with `role == "assistant"`.
      - `"auto"` with an explicit `prompt_text`: honors `prompt_text` directly via
        `/v1/completions` without re-rendering or calling `/v1/chat/completions`.
      - `"chat"` / `"auto"` (when `prompt_text is None`): sends
        `messages + [{"role": "assistant", "content": answer_text}]` to
        `/v1/chat/completions` with `echo=True`, `max_tokens=0`, `logprobs=True`,
        `continue_final_message=True`, `add_generation_prompt=False` so role delimiters
        and the assistant-generation prefix match craft scoring.
      - `"template"` (or `"auto"` fallback when chat echo is unsupported or returns
        HTTP 200 without usable aligned logprobs): uses an explicitly pre-rendered
        `prompt_text`, or calls `/apply-template` on `chat_template_url` (or `base_url`
        only when `chat_template_url` is not set) and scores `rendered_prompt + answer_text`
        via `/v1/completions`. Never silently falls back to a different server's template.
      - If chat conditioning cannot be preserved, raises `RuntimeError` instead of
        silently falling back to concatenated message contents.

    When `messages` is `None` (or `conditioning == "raw"`), scores `prompt_text +
    answer_text` directly via `/v1/completions`.
    """
    _validate_http_url(base_url, "base_url")
    if chat_template_url is not None:
        _validate_http_url(chat_template_url, "chat_template_url")
    if conditioning not in ("auto", "chat", "template", "raw"):
        raise ValueError(f"invalid conditioning mode: {conditioning!r}")
    if expected_tokens is not None and len(expected_tokens) == 0:
        return []

    base_root = base_url.rstrip("/")
    if messages is not None and conditioning != "raw":
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
            raise ValueError(
                "messages must not end with role 'assistant' for chat conditioning"
            )
        if conditioning == "chat" or (conditioning == "auto" and prompt_text is None):
            chat_body = dict(
                model=model,
                messages=[*messages, {"role": "assistant", "content": answer_text}],
                max_tokens=0,
                echo=True,
                logprobs=True,
                continue_final_message=True,
                add_generation_prompt=False,
                temperature=0.0,
                stream=False,
            )
            try:
                r = post(base_root + "/v1/chat/completions", chat_body, timeout=echo_timeout, tries=1)
            except urllib.error.HTTPError as e:
                if e.code not in _UNSUPPORTED_HTTP_STATUS:
                    raise
                if conditioning == "chat":
                    raise RuntimeError(
                        f"base /v1/chat/completions echo failed with HTTP {e.code}; "
                        "chat conditioning cannot be preserved"
                    ) from e
            else:
                usage = r.get("usage") if isinstance(r, dict) else None
                comp_toks = usage.get("completion_tokens") if isinstance(usage, dict) else None
                if isinstance(comp_toks, int) and not isinstance(comp_toks, bool) and comp_toks > 0:
                    if conditioning == "chat":
                        raise RuntimeError(
                            "base /v1/chat/completions ignored max_tokens=0/echo=True "
                            f"(generated {comp_toks} tokens)"
                        )
                else:
                    lps = _extract_aligned_logprobs(r, expected_tokens)
                    if lps is not None:
                        return lps
                    if conditioning == "chat":
                        return None

        rendered = prompt_text
        if rendered is None:
            if chat_template_url is not None:
                rendered = render_chat_prompt(
                    chat_template_url,
                    chat_template_model or model,
                    messages,
                    timeout=min(echo_timeout, 60),
                )
                if rendered is None:
                    raise RuntimeError(
                        "Cannot preserve chat conditioning: chat_template_url "
                        f"({chat_template_url}) /apply-template is unavailable; "
                        "refusing to mix an incompatible chat template from base_url."
                    )
            else:
                rendered = render_chat_prompt(
                    base_url,
                    model,
                    messages,
                    timeout=min(echo_timeout, 60),
                )
        if rendered is None:
            raise RuntimeError(
                "Cannot preserve chat conditioning for base logprob scoring: "
                "base /v1/chat/completions echo and /apply-template are unavailable "
                "(pass --base-conditioning raw only if unconditioned scoring is intended)."
            )
        prompt_text = rendered
    elif prompt_text is None:
        raise ValueError("prompt_text is required when messages is None or conditioning == 'raw'")

    r = post(
        base_root + "/v1/completions",
        dict(
            model=model,
            prompt=prompt_text + answer_text,
            max_tokens=0,
            echo=True,
            logprobs=1,
            temperature=0.0,
            stream=False,
        ),
        timeout=echo_timeout,
    )
    return _extract_aligned_logprobs(r, expected_tokens)


def embed(url, model, text, pooling):
    r = post(url + "/v1/embeddings", dict(model=model, input=text, pooling=pooling))
    return np.asarray(r["data"][0]["embedding"], dtype=np.float32)


def tail(s, n):
    return s if len(s) <= n else s[-n:]


def struct_episodes(a):
    one = a.form == "one"
    make_prompt, grade = (struct_tasks.one_prompt, struct_tasks.one_verify) if one else (struct_tasks.prompt, struct_tasks.verify)
    for t in struct_tasks.make_tasks(a.n, a.task_seed, ks=(1,) if one else (1, 2, 3)):
        yield dict(id=t["id"] if not one else t["id"].replace("struct-", "struct1-"), group=f"{t['bucket']} k={t['k']}",
                   messages=[{"role": "user", "content": make_prompt(t)}],
                   grade=lambda text, t=t: grade(text, t))


def evals_episodes(a):
    sys.path.insert(0, str(HERE.parent.parent / "evals"))
    from soma_evals import patch, prompt, verify
    from soma_evals.__main__ import SMOKE_CHARS, _prompt_chars
    from soma_evals.task import load_suite

    root = Path(a.suite_dir) if a.suite_dir else HERE.parent.parent / "evals" / "tasks" / "public"
    tasks = load_suite(root, a.task)
    if a.smoke:
        tasks = [t for t in tasks if _prompt_chars(t) <= SMOKE_CHARS]
    sb = verify.sandbox(a.sandbox)

    def grade(text, t):
        files = {rel: (t.workspace / rel).read_text() for rel in t.editable}
        try:
            new = patch.parse_reply(text, files)
        except patch.PatchError as e:
            return 0, f"FAIL: {e.kind}: {e}"[:600]
        v = verify.verify(t, new, sandbox_cmd=sb["cmd"])
        if v["pass"]:
            return 3, "PASS: it compiles and the hidden tests pass."
        level = 2 if v["failure"] in ("test_failed", "timeout") else 1
        return level, f"FAIL: {v['failure']}\n{tail(v['log'], 700)}"

    for t in tasks:
        yield dict(id=t.id, group=t.kind, messages=prompt.build_messages(t), grade=lambda text, t=t: grade(text, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["struct", "evals"])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--embed-url", help="server for /v1/embeddings when it is not --url")
    ap.add_argument("--base-url", help="optional base server for diff_vs_base_logprob scoring")
    ap.add_argument(
        "--base-conditioning",
        choices=["auto", "chat", "template", "raw"],
        default="auto",
        help="how to condition --base-url logprob scoring (default: auto preserves chat conditioning)",
    )
    ap.add_argument(
        "--base-timeout",
        type=float,
        default=DEFAULT_ECHO_TIMEOUT,
        help="timeout in seconds for --base-url echo/completions requests (default: %(default)s)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4, help="answers per task")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--prompt-chars", type=int, default=3000, help="tail of the prompt the encoder reads")
    ap.add_argument("--answer-chars", type=int, default=4000, help="tail of the answer the encoder reads")
    ap.add_argument("--n", type=int, default=200, help="struct: number of tasks")
    ap.add_argument("--task-seed", type=int, default=0, help="struct: generator seed")
    ap.add_argument("--form", default="one", choices=["one", "fill"], help="struct: one hidden type, or the whole list (see tasks.py)")
    ap.add_argument("--smoke", action="store_true", help="evals: only tasks whose prompt fits a small model")
    ap.add_argument("--suite-dir")
    ap.add_argument("--task", action="append", help="evals: only tasks whose id contains this")
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("--budget-min", type=float, default=0, help="start no new task after this many minutes (0 = no limit)")
    a = ap.parse_args()
    try:
        _validate_http_url(a.url, "--url")
        if a.embed_url:
            _validate_http_url(a.embed_url, "--embed-url")
        if a.base_url:
            _validate_http_url(a.base_url, "--base-url")
    except ValueError as e:
        ap.error(str(e))
    if a.base_timeout <= 0:
        ap.error("--base-timeout must be positive")

    max_tokens = a.max_tokens or (160 if a.source == "struct" else 4096)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eurl = a.embed_url or a.url
    models_url = a.url.rstrip("/") + "/v1/models"
    with urllib.request.urlopen(models_url, timeout=30) as resp:
        model = _read_json_capped(resp, models_url)["data"][0]["id"]
    base_model = None
    if a.base_url:
        base_models_url = a.base_url.rstrip("/") + "/v1/models"
        with urllib.request.urlopen(base_models_url, timeout=30) as resp:
            base_model = _read_json_capped(resp, base_models_url)["data"][0]["id"]
    rows_path = out / "rows.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()] if rows_path.exists() else []
    done = {(r["task"], r["cand"]) for r in rows}
    vec_path = out / "vectors.npz"
    vecs = dict(np.load(vec_path)) if vec_path.exists() and rows else {}
    vecs = {k: list(v) for k, v in vecs.items()} or dict(before=[], action=[], patched=[], outcome=[])
    assert len(vecs["action"]) in (0, len(rows)) or len(vecs["action"]) >= len(rows)
    vecs = {k: v[:len(rows)] for k, v in vecs.items()}
    t0 = time.time()
    episodes = struct_episodes(a) if a.source == "struct" else evals_episodes(a)
    for n, ep in enumerate(episodes):
        if all((ep["id"], c) in done for c in range(a.k)):
            continue
        if a.budget_min and time.time() - t0 > 60 * a.budget_min:
            print(f"time budget of {a.budget_min:g} min used up: stopping before {ep['id']}", flush=True)
            break
        full_prompt = "\n\n".join(m["content"] for m in ep["messages"])
        ptext = tail(full_prompt, a.prompt_chars)
        before = embed(eurl, model, ptext, "last")
        levels, seen, base_seen = [], {}, {}
        rendered_base_prompt = _UNSET
        for c in range(a.k):
            if (ep["id"], c) in done:
                continue
            text, lp, ntok, toks, tlps = chat_with_tokens(a.url, model, ep["messages"], a.temperature, 2 * (a.seed + 1000 * n + c) + 1, max_tokens)  # Zebra's sampler ors the seed with 1
            if text not in seen:  # the same answer again: same verdict, same states
                level, msg = ep["grade"](text)
                ans = tail(text, a.answer_chars) or "(empty)"
                patched = ptext + "\n\n# Answer\n" + ans
                seen[text] = (level, msg, embed(eurl, model, ans, "mean"), embed(eurl, model, patched, "last"),
                              embed(eurl, model, patched + "\n\n# Verifier\n" + tail(msg, 1000), "last"))
            base_lps = None
            if a.base_url and toks is not None:
                bkey = (text, tuple(toks))
                if bkey not in base_seen:
                    base_prompt = None
                    if a.base_conditioning == "raw":
                        base_prompt = full_prompt
                    elif a.base_conditioning == "template":
                        if rendered_base_prompt is _UNSET:
                            rendered_base_prompt = render_chat_prompt(
                                a.url, model, ep["messages"], timeout=min(a.base_timeout, 60)
                            )
                        if rendered_base_prompt is None:
                            raise RuntimeError(
                                "Cannot preserve chat conditioning in template mode: "
                                "/apply-template returned no prompt."
                            )
                        base_prompt = rendered_base_prompt
                    base_seen[bkey] = score_base_token_logprobs(
                        a.base_url,
                        base_model,
                        base_prompt,
                        text,
                        expected_tokens=toks,
                        messages=ep["messages"],
                        chat_template_url=a.url,
                        chat_template_model=model,
                        conditioning=a.base_conditioning,
                        echo_timeout=a.base_timeout,
                    )
                base_lps = base_seen[bkey]
            level, msg = seen[text][:2]
            vecs["before"].append(before)
            for name, v in zip(("action", "patched", "outcome"), seen[text][2:]):
                vecs[name].append(v)
            row = dict(source=a.source, task=ep["id"], group=ep["group"], cand=c, level=level, outcome=msg,
                       logprob=lp, tokens=ntok, tokens_list=toks, token_logprobs=tlps,
                       answer=text, model=model, temperature=a.temperature)
            if a.base_url:
                row["base_token_logprobs"] = base_lps
            rows.append(row)
            levels.append(level)
            with open(rows_path, "a") as f:
                f.write(json.dumps(rows[-1]) + "\n")
        np.savez(vec_path, **{k: np.stack(v) for k, v in vecs.items()})
        print(f"[{n + 1}] {ep['id']} levels={levels} {time.time() - t0:.0f}s", flush=True)
    lv = np.array([r["level"] for r in rows])
    print(f"{len(rows)} rows, {len({r['task'] for r in rows})} tasks; level counts {np.bincount(lv, minlength=4).tolist()}")


if __name__ == "__main__":
    main()

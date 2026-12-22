#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen, dev-only protocol for the Qwen3-1.7B Soma Clean Bench v1 dev dry run.

Narrative + reasons:
  docs/soma-journal/SOMA_CLEAN_BENCH_V1_QWEN3_1P7B_DEV_DRYRUN_PREREG_2026-12-22.md

This module is import-safe without torch: it contains only constants and the pure
request/response helpers used by the FastAPI shim and the post-run receipt checker.
It is NOT a capability protocol.  It exists to exercise the harness end to end.
"""
from __future__ import annotations

import sys
from typing import Any

# ---- frozen review + suite -------------------------------------------------
REVIEW_COMMIT = "585e3c5311dddb6c10d87c645cc1dc87749b5ab1"
SUITE_DIR = "evals/tasks/clean-v1-dev"
SUITE_ID = "soma-coding"       # default --suite-dir run (no --task/--smoke)
SUITE_VERSION = "0.1.0"
SUITE_HASH = "blake3:847d3bd684931897da19661be1c844e20cb2523d225537e86d1ff330cb2d47e3"
EXPECTED_TASKS = 32

# ---- frozen model + quantization (HF snapshot, no adapters) ----------------
MODEL_ID = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SERVED_MODEL_ID = f"{MODEL_ID}@{REVISION}+bitsandbytes-4bit-nf4"
QUANTIZATION = {
    "method": "bitsandbytes",
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
    "bnb_4bit_quant_storage": "uint8",
    "torch_dtype": "float16",
    "device_map": {"": 0},
    "attn_implementation": "sdpa",
}
ENABLE_THINKING = False

# ---- frozen sampling / runner ----------------------------------------------
TEMPERATURE = 0.0
SEED = 0
MAX_TOKENS = 2048
SAMPLES = 1
JOBS = 1
REQUEST_TIMEOUT_S = 1800
# The runner's retry is the unchanged _chat_retry: 3 attempts, same request.
RETRY_ATTEMPTS = 3

# ---- frozen sandbox ---------------------------------------------------------
SANDBOX_PRESET = "linux"
SANDBOX_KIND = "unshare-net+landlock"
SANDBOX_NETWORK = False
SANDBOX_WRITES = "workdir"

_MESSAGE_ROLES = {"system", "user", "assistant"}
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class RequestError(ValueError):
    """A request that this pre-registered shim refuses (HTTP 400)."""


def validate_chat_request(body: Any, enforce_protocol: bool = True) -> dict:
    """Validate the subset of /v1/chat/completions that soma_evals.client.chat sends.

    In strict mode (the pre-registered one) only temperature=0.0, seed=0 and
    max_tokens=2048 are accepted.  A refusal is an infrastructure error: the
    runner retries, gets no answer, exits non-zero and writes no report.
    """
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if body.get("model") not in (MODEL_ID, SERVED_MODEL_ID):
        raise RequestError(
            f"model must be {MODEL_ID!r} or the served id {SERVED_MODEL_ID!r}"
        )
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in _MESSAGE_ROLES:
            raise RequestError("each message needs role system|user|assistant")
        if not isinstance(m.get("content"), str):
            raise RequestError("each message needs string content")
    if body.get("stream"):
        raise RequestError("stream=true is not supported by this shim")
    try:
        n = int(body.get("n", 1))
    except (TypeError, ValueError) as exc:
        raise RequestError("n must be an integer") from exc
    if n != 1:
        raise RequestError("only n=1 is supported")
    try:
        temperature = float(body.get("temperature", TEMPERATURE))
        seed = int(body.get("seed", SEED))
        max_tokens = int(
            body.get("max_tokens", body.get("max_completion_tokens", MAX_TOKENS))
        )
    except (TypeError, ValueError) as exc:
        raise RequestError("temperature, seed and max_tokens must be numeric") from exc
    if temperature < 0:
        raise RequestError("temperature must be non-negative")
    if max_tokens <= 0:
        raise RequestError("max_tokens must be positive")
    if enforce_protocol and (
        temperature != TEMPERATURE or seed != SEED or max_tokens != MAX_TOKENS
    ):
        raise RequestError(
            "request is outside the pre-registered dev protocol: "
            f"temperature={TEMPERATURE}, seed={SEED}, max_tokens={MAX_TOKENS} "
            f"(got {temperature}, {seed}, {max_tokens})"
        )
    return {
        "model": body["model"],
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }


def clean_assistant_text(text: str) -> str:
    """Remove only a leading, complete <think>...</think> block.

    The pinned Qwen3 chat template already inserts an empty think block when
    enable_thinking=False, in the prompt (not in what is decoded).  This helper
    is defence in depth for a model that still emits one.  If the block is not
    closed the text is left untouched.  No code is edited here.
    """
    s = text.lstrip("\n")
    if s.startswith(_THINK_OPEN):
        end = s.find(_THINK_CLOSE)
        if end == -1:
            return s
        s = s[end + len(_THINK_CLOSE):].lstrip("\n")
    return s


def chat_response(
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
) -> dict:
    """OpenAI-compatible response body the soma_evals client reads."""
    return {
        "id": f"chatcmpl-{SEED:x}-{prompt_tokens:x}-{completion_tokens:x}",
        "object": "chat.completion",
        "created": 0,
        "model": SERVED_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def expected_suite_line() -> str:
    """The final line `soma-eval list --suite-dir ...` must print on 585e3c5."""
    return f"{EXPECTED_TASKS} tasks, suite hash {SUITE_HASH}"


def _self_test() -> None:
    good = {
        "model": MODEL_ID,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    req = validate_chat_request(good)
    assert req["max_tokens"] == MAX_TOKENS and req["temperature"] == 0.0
    for mutate in (
        {"temperature": 0.2},
        {"seed": 1},
        {"max_tokens": 4096},
        {"max_tokens": 1},
        {"stream": True},
        {"n": 2},
        {"model": "some-other-model"},
        {"messages": []},
        {"messages": [{"role": "user", "content": 7}]},
    ):
        bad = dict(good)
        bad.update(mutate)
        try:
            validate_chat_request(bad)
        except RequestError:
            pass
        else:
            raise AssertionError(f"strict protocol accepted {mutate!r}")
    assert clean_assistant_text("<think>x</think>\n```rust\nlet a = 1;\n```\n") == (
        "```rust\nlet a = 1;\n```\n"
    )
    code = "```rust path=src/lib.rs\n<think>literal</think>\n```"
    assert clean_assistant_text(code) == code
    assert clean_assistant_text("<think>unterminated") == "<think>unterminated"
    resp = chat_response("OK", 10, 1)
    assert resp["model"] == SERVED_MODEL_ID
    assert resp["choices"][0]["message"]["content"] == "OK"
    assert resp["usage"]["total_tokens"] == 11
    assert expected_suite_line().startswith("32 tasks, suite hash blake3:")
    print("qwen3_cleanbench_protocol self-test OK (no torch imported, no model loaded)")


if __name__ == "__main__":
    _self_test()
    sys.exit(0)

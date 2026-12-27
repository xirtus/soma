# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for per-token logprob extraction and collection in egm/jepa/collect.py."""
import json
import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jepa"))
import collect  # noqa: E402
import diff_logprob as dl  # noqa: E402


def test_extract_openai_content_logprobs():
    choice = {
        "message": {"content": "let x = 1;"},
        "logprobs": {
            "content": [
                {"token": "let", "logprob": -0.1},
                {"token": " x", "logprob": 0.0},
                {"token": " =", "logprob": None},
                {"token": " 1", "logprob": -0.5},
                {"token": ";", "logprob": -0.2},
            ]
        },
    }
    toks, lps = collect.extract_token_logprobs(choice)
    assert toks == ["let", " x", " 1", ";"]
    assert lps == [-0.1, 0.0, -0.5, -0.2]


def test_extract_legacy_tokens_and_token_logprobs():
    choice = {
        "text": "ab",
        "logprobs": {
            "tokens": ["<bos>", "a", "b"],
            "token_logprobs": [None, -0.3, -0.7],
        },
    }
    toks, lps = collect.extract_token_logprobs(choice)
    assert toks == ["a", "b"]
    assert lps == [-0.3, -0.7]


def test_extract_missing_or_empty_logprobs_returns_none():
    assert collect.extract_token_logprobs({}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": None}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": {}}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": {"content": []}}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": {"content": [{"token": "x", "logprob": None}]}}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": {"tokens": ["a"], "token_logprobs": [None]}}) == (None, None)
    assert collect.extract_token_logprobs({"logprobs": {"tokens": ["a", "b"], "token_logprobs": [-0.1]}}) == (None, None)


def test_chat_backward_compatible_scalar_and_tokens():
    resp = {
        "choices": [
            {
                "message": {"content": "return a;"},
                "logprobs": {
                    "content": [
                        {"token": "return", "logprob": -0.2},
                        {"token": " a", "logprob": -0.6},
                        {"token": ";", "logprob": -0.1},
                    ]
                },
            }
        ]
    }
    with mock.patch.object(collect, "post", return_value=resp):
        text, mean_lp, ntok = collect.chat("http://127.0.0.1:8080", "m", [], 0.8, 1, 32)
        assert text == "return a;"
        assert math.isclose(mean_lp, -0.3)
        assert ntok == 3

        text2, mean_lp2, ntok2, toks, lps = collect.chat_with_tokens("http://127.0.0.1:8080", "m", [], 0.8, 1, 32)
        assert text2 == text
        assert math.isclose(mean_lp2, mean_lp)
        assert ntok2 == 3
        assert toks == ["return", " a", ";"]
        assert lps == [-0.2, -0.6, -0.1]


def test_chat_missing_logprobs_does_not_crash():
    resp = {"choices": [{"message": {"content": "ok"}}]}
    with mock.patch.object(collect, "post", return_value=resp):
        text, mean_lp, ntok, toks, lps = collect.chat_with_tokens("http://127.0.0.1:8080", "m", [], 0.8, 1, 32)
    assert text == "ok"
    assert mean_lp is None
    assert ntok == 0
    assert toks is None
    assert lps is None


def test_score_base_token_logprobs_alignment_and_fallback():
    echo_resp = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["<bos>", "prompt", "fn", " ", "good"],
                    "token_logprobs": [None, -0.5, -0.1, -0.05, -0.8],
                }
            }
        ]
    }
    with mock.patch.object(collect, "post", return_value=echo_resp) as m_post:
        got = collect.score_base_token_logprobs(
            "http://127.0.0.1:8081/",
            "base-m",
            "prompt",
            "fn good",
            expected_tokens=["fn", " ", "good"],
        )
        assert got == [-0.1, -0.05, -0.8]
        assert m_post.call_args.args[0] == "http://127.0.0.1:8081/v1/completions"
        assert m_post.call_args.args[1]["echo"] is True
        assert m_post.call_args.args[1]["max_tokens"] == 0

    with mock.patch.object(collect, "post", return_value=echo_resp):
        assert collect.score_base_token_logprobs(
            "http://127.0.0.1:8081", "base-m", "prompt", "fn other", expected_tokens=["fn", " ", "other"]
        ) is None

    with mock.patch.object(collect, "post", return_value={"choices": [{}]}):
        assert collect.score_base_token_logprobs(
            "http://127.0.0.1:8081", "base-m", "prompt", "fn good", expected_tokens=["fn", " ", "good"]
        ) is None


def test_collected_rows_feed_directly_into_diff_logprob(tmp_path):
    class _FakeResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode()

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    cand_payloads = [
        {
            "choices": [
                {
                    "message": {"content": "let x = good;"},
                    "logprobs": {
                        "content": [
                            {"token": "let ", "logprob": -5.0},
                            {"token": "x = ", "logprob": -5.0},
                            {"token": "good", "logprob": -0.2},
                            {"token": ";", "logprob": -5.0},
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {"content": "let x = bad;"},
                    "logprobs": {
                        "content": [
                            {"token": "let ", "logprob": -0.01},
                            {"token": "x = ", "logprob": -0.01},
                            {"token": "bad", "logprob": -0.4},
                            {"token": ";", "logprob": -0.01},
                        ]
                    },
                }
            ]
        },
    ]
    base_map = {
        "good": (["<bos>", "p", "let ", "x = ", "good", ";"], [None, -0.1, -0.01, -0.01, -0.8, -0.01]),
        "bad": (["<bos>", "p", "let ", "x = ", "bad", ";"], [None, -0.1, -5.0, -5.0, -0.2, -5.0]),
    }

    chat_idx = 0

    def fake_post(url, body, timeout=1800, tries=3):
        nonlocal chat_idx
        if url.endswith("/v1/chat/completions"):
            out = cand_payloads[chat_idx]
            chat_idx += 1
            return out
        if url.endswith("/v1/embeddings"):
            return {"data": [{"embedding": np.ones(4, dtype=np.float32).tolist()}]}
        if url.endswith("/v1/completions"):
            key = "good" if "good" in body["prompt"] else "bad"
            toks, lps = base_map[key]
            return {"choices": [{"logprobs": {"tokens": toks, "token_logprobs": lps}}]}
        raise AssertionError(f"unexpected url: {url}")

    fake_ep = [
        dict(
            id="t0",
            group="test",
            messages=[{"role": "user", "content": "p"}],
            grade=lambda text: (3, "PASS") if "good" in text else (1, "FAIL"),
        )
    ]

    out_dir = tmp_path / "run"
    argv = [
        "collect.py",
        "struct",
        "--url",
        "http://craft:8080",
        "--base-url",
        "http://base:8081",
        "--k",
        "2",
        "--out",
        str(out_dir),
    ]
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(collect.urllib.request, "urlopen", side_effect=lambda *a, **kw: _FakeResp({"data": [{"id": "m"}]})),
        mock.patch.object(collect, "post", side_effect=fake_post),
        mock.patch.object(collect, "struct_episodes", return_value=iter(fake_ep)),
    ):
        collect.main()

    rows = [json.loads(line) for line in (out_dir / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["tokens"] == 4
    assert math.isclose(rows[0]["logprob"], np.mean([-5.0, -5.0, -0.2, -5.0]))
    assert rows[0]["tokens_list"] == ["let ", "x = ", "good", ";"]
    assert rows[0]["token_logprobs"] == [-5.0, -5.0, -0.2, -5.0]
    assert rows[0]["base_token_logprobs"] == [-0.01, -0.01, -0.8, -0.01]
    assert rows[1]["base_token_logprobs"] == [-5.0, -5.0, -0.2, -5.0]

    scores = dl.score_candidates_diff_logprob(
        [r["tokens_list"] for r in rows],
        [r["token_logprobs"] for r in rows],
        [r["base_token_logprobs"] for r in rows],
    )
    assert math.isclose(scores["diff_mean_logprob"][0], -0.2)
    assert math.isclose(scores["diff_mean_logprob"][1], -0.4)
    assert math.isclose(scores["diff_vs_base_logprob"][0], 0.6)
    assert math.isclose(scores["diff_vs_base_logprob"][1], -0.2)
    assert scores["diff_vs_base_logprob"][0] > scores["diff_vs_base_logprob"][1]
    assert scores["mean_logprob"][0] < scores["mean_logprob"][1]

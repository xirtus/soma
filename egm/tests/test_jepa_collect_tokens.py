# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for per-token logprob extraction and collection in egm/jepa/collect.py."""
import json
import math
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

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

        def read(self, n=-1):
            return self._data if n < 0 else self._data[:n]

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
        if url == "http://craft:8080/v1/chat/completions":
            out = cand_payloads[chat_idx]
            chat_idx += 1
            return out
        if url == "http://base:8081/v1/chat/completions":
            assert body["messages"] == [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "p"},
                {"role": "assistant", "content": body["messages"][-1]["content"]},
            ]
            assert body["echo"] is True
            assert body["max_tokens"] == 0
            assert body["logprobs"] is True
            assert body["continue_final_message"] is True
            assert body["add_generation_prompt"] is False
            key = "good" if "good" in body["messages"][-1]["content"] else "bad"
            toks, lps = base_map[key]
            return {"choices": [{"logprobs": {"tokens": toks, "token_logprobs": lps}}], "usage": {"completion_tokens": 0}}
        if url.endswith("/v1/embeddings"):
            return {"data": [{"embedding": np.ones(4, dtype=np.float32).tolist()}]}
        raise AssertionError(f"unexpected url: {url}")

    fake_ep = [
        dict(
            id="t0",
            group="test",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "p"}],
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


def _http_err(url, code):
    return urllib.error.HTTPError(url, code, f"HTTP {code}", hdrs=None, fp=None)


def test_score_base_preserves_chat_conditioning_identical_model():
    messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Return 2."},
    ]
    orig_msgs = [dict(m) for m in messages]
    ans = "fn f() -> u8 { 2 }"
    ans_toks = ["fn", " f()", " -> u8", " { 2 }"]
    ans_lps = [-0.1, -0.2, -0.05, -0.15]

    def render(msgs, add_gen=True):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return out + "<|im_start|>assistant\n" if add_gen else out

    seen = []

    def fake_post(url, body, timeout=1800, tries=3):
        seen.append((url, body))
        assert url == "http://same:8080/v1/chat/completions"
        if body.get("echo"):
            assert body["continue_final_message"] is True
            assert body["add_generation_prompt"] is False
            prefix = render(body["messages"][:-1], add_gen=True)
            assert prefix == render(messages, add_gen=True)
            return {
                "choices": [
                    {
                        "logprobs": {
                            "content": (
                                [{"token": "<p>", "logprob": -1.0}]
                                + [{"token": t, "logprob": lp} for t, lp in zip(ans_toks, ans_lps)]
                            )
                        }
                    }
                ],
                "usage": {"completion_tokens": 0},
            }
        return {
            "choices": [
                {
                    "message": {"content": ans},
                    "logprobs": {
                        "content": [{"token": t, "logprob": lp} for t, lp in zip(ans_toks, ans_lps)]
                    },
                }
            ]
        }

    with mock.patch.object(collect, "post", side_effect=fake_post):
        _, _, _, craft_toks, craft_lps = collect.chat_with_tokens(
            "http://same:8080", "m", messages, 0.0, 1, 32
        )
        base_lps = collect.score_base_token_logprobs(
            "http://same:8080", "m", answer_text=ans, expected_tokens=craft_toks, messages=messages
        )

    assert messages == orig_msgs
    assert base_lps == craft_lps
    assert [u for u, _ in seen] == [
        "http://same:8080/v1/chat/completions",
        "http://same:8080/v1/chat/completions",
    ]
    scores = dl.score_candidates_diff_logprob([craft_toks, craft_toks], [craft_lps, craft_lps], [base_lps, base_lps])
    assert scores["diff_vs_base_logprob"] == [0.0, 0.0]


def test_score_base_auto_falls_back_to_apply_template_not_raw_concat():
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    rendered = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    calls = []

    def fake_post(url, body, timeout=1800, tries=3):
        calls.append((url, body))
        if url == "http://base:8081/v1/chat/completions":
            raise _http_err(url, 404)
        if url == "http://craft:8080/apply-template":
            assert body["messages"] == messages
            assert body["add_generation_prompt"] is True
            return {"prompt": rendered}
        if url == "http://base:8081/v1/completions":
            assert body["prompt"] == rendered + "ok"
            assert body["prompt"] != "sys\n\nhiok"
            return {"choices": [{"logprobs": {"tokens": ["<bos>", "ok"], "token_logprobs": [None, -0.3]}}]}
        raise AssertionError(f"unexpected url: {url}")

    with mock.patch.object(collect, "post", side_effect=fake_post):
        lps = collect.score_base_token_logprobs(
            "http://base:8081",
            "base-m",
            answer_text="ok",
            expected_tokens=["ok"],
            messages=messages,
            chat_template_url="http://craft:8080",
            chat_template_model="craft-m",
        )
    assert lps == [-0.3]
    assert [u for u, _ in calls] == [
        "http://base:8081/v1/chat/completions",
        "http://craft:8080/apply-template",
        "http://base:8081/v1/completions",
    ]


def test_score_base_auto_falls_back_when_chat_echo_generates_tokens():
    messages = [{"role": "user", "content": "hi"}]
    rendered = "<|user|>hi<|assistant|>"

    def fake_post(url, body, timeout=1800, tries=3):
        if url.endswith("/v1/chat/completions"):
            return {
                "choices": [{"logprobs": {"content": [{"token": "ok", "logprob": -9.9}]}}],
                "usage": {"completion_tokens": 1},
            }
        if url.endswith("/apply-template"):
            return {"prompt": rendered}
        if url.endswith("/v1/completions"):
            assert body["prompt"] == rendered + "ok"
            return {"choices": [{"logprobs": {"tokens": ["p", "ok"], "token_logprobs": [-1.0, -0.2]}}]}
        raise AssertionError(f"unexpected url: {url}")

    with mock.patch.object(collect, "post", side_effect=fake_post):
        assert (
            collect.score_base_token_logprobs(
                "http://base:8081",
                "base-m",
                answer_text="ok",
                expected_tokens=["ok"],
                messages=messages,
                chat_template_url="http://craft:8080",
            )
            == [-0.2]
        )


def test_score_base_fails_explicitly_when_chat_conditioning_unavailable():
    messages = [{"role": "user", "content": "hi"}]

    def no_support(url, body, timeout=1800, tries=3):
        raise _http_err(url, 404)

    with mock.patch.object(collect, "post", side_effect=no_support):
        for mode in ("auto", "chat", "template"):
            with pytest.raises(RuntimeError, match="chat conditioning"):
                collect.score_base_token_logprobs(
                    "http://base:8081",
                    "base-m",
                    answer_text="ok",
                    expected_tokens=["ok"],
                    messages=messages,
                    chat_template_url="http://craft:8080",
                    conditioning=mode,
                )

    with mock.patch.object(
        collect,
        "post",
        return_value={"choices": [{"logprobs": {"content": [{"token": "ok", "logprob": -0.5}]}}], "usage": {"completion_tokens": 2}},
    ):
        with pytest.raises(RuntimeError, match="ignored max_tokens=0"):
            collect.score_base_token_logprobs(
                "http://base:8081",
                "base-m",
                answer_text="ok",
                expected_tokens=["ok"],
                messages=messages,
                conditioning="chat",
            )

    with mock.patch.object(
        collect,
        "post",
        return_value={"choices": [{"logprobs": {"tokens": ["p", "ok"], "token_logprobs": [-1.0, -0.4]}}]},
    ) as m_post:
        got = collect.score_base_token_logprobs(
            "http://base:8081",
            "base-m",
            prompt_text="hi",
            answer_text="ok",
            expected_tokens=["ok"],
            messages=messages,
            conditioning="raw",
        )
        assert got == [-0.4]
        assert m_post.call_args.args[0] == "http://base:8081/v1/completions"


def test_main_template_mode_caches_apply_template_per_episode(tmp_path):
    class _FakeResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode()

        def read(self, n=-1):
            return self._data if n < 0 else self._data[:n]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    rendered = "<|sys|>s<|usr|>u<|asst|>"
    tpl_calls = 0
    cand_texts = ["ans0", "ans1"]
    chat_i = 0

    def fake_post(url, body, timeout=1800, tries=3):
        nonlocal tpl_calls, chat_i
        if url.endswith("/v1/chat/completions"):
            t = cand_texts[chat_i]
            chat_i += 1
            return {"choices": [{"message": {"content": t}, "logprobs": {"content": [{"token": t, "logprob": -0.2}]}}]}
        if url.endswith("/apply-template"):
            tpl_calls += 1
            return {"prompt": rendered}
        if url.endswith("/v1/embeddings"):
            return {"data": [{"embedding": np.ones(4, dtype=np.float32).tolist()}]}
        if url.endswith("/v1/completions"):
            assert body["prompt"].startswith(rendered)
            tok = body["prompt"][len(rendered):]
            return {"choices": [{"logprobs": {"tokens": ["<p>", tok], "token_logprobs": [-1.0, -0.5]}}]}
        raise AssertionError(f"unexpected url: {url}")

    fake_ep = [
        dict(
            id="t0",
            group="test",
            messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            grade=lambda text: (3, "PASS"),
        )
    ]
    out_dir = tmp_path / "tpl_run"
    argv = [
        "collect.py",
        "struct",
        "--url",
        "http://craft:8080",
        "--base-url",
        "http://base:8081",
        "--base-conditioning",
        "template",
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

    assert tpl_calls == 1
    rows = [json.loads(line) for line in (out_dir / "rows.jsonl").read_text().splitlines()]
    assert [r["base_token_logprobs"] for r in rows] == [[-0.5], [-0.5]]


@pytest.mark.parametrize(
    "chat_resp",
    [
        {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 0}},
        {"choices": [], "usage": {"completion_tokens": 0}},
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [{"token": "wrong", "logprob": -9.9}],
                    }
                }
            ],
            "usage": {"completion_tokens": 0},
        },
    ],
    ids=["missing_logprobs", "empty_choices", "misaligned_tokens"],
)
def test_g4_auto_falls_through_on_http200_unusable_chat_echo(chat_resp):
    messages = [{"role": "user", "content": "hi"}]
    rendered = "<|user|>hi<|assistant|>"
    calls = []

    def fake_post(url, body, timeout=1800, tries=3):
        calls.append(url)
        if url.endswith("/v1/chat/completions"):
            return chat_resp
        if url.endswith("/apply-template"):
            return {"prompt": rendered}
        if url.endswith("/v1/completions"):
            assert body["prompt"] == rendered + "ok"
            return {"choices": [{"logprobs": {"tokens": ["<p>", "ok"], "token_logprobs": [-1.0, -0.25]}}]}
        raise AssertionError(f"unexpected url: {url}")

    with mock.patch.object(collect, "post", side_effect=fake_post):
        lps = collect.score_base_token_logprobs(
            "http://base:8081",
            "base-m",
            answer_text="ok",
            expected_tokens=["ok"],
            messages=messages,
            chat_template_url="http://craft:8080",
            conditioning="auto",
        )
    assert lps == [-0.25]
    assert calls == [
        "http://base:8081/v1/chat/completions",
        "http://craft:8080/apply-template",
        "http://base:8081/v1/completions",
    ]


def test_g9_post_caps_response_bytes_and_skips_4xx_retries():
    class _OversizedResp:
        def __init__(self, data):
            self._data = data

        def read(self, n=-1):
            return self._data if n < 0 else self._data[:n]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    big = b'"' + (b"a" * 64) + b'"'
    with mock.patch.object(collect.urllib.request, "urlopen", return_value=_OversizedResp(big)):
        with pytest.raises(ValueError, match="exceeded"):
            collect.post("http://127.0.0.1:8080/v1/completions", {}, max_bytes=32, tries=3)

    calls = 0

    def fail_400(req, timeout=None):
        nonlocal calls
        calls += 1
        raise _http_err(req.full_url, 400)

    with (
        mock.patch.object(collect.urllib.request, "urlopen", side_effect=fail_400),
        mock.patch.object(collect.time, "sleep") as m_sleep,
    ):
        with pytest.raises(urllib.error.HTTPError) as exc:
            collect.post("http://127.0.0.1:8080/v1/completions", {}, tries=3)
    assert exc.value.code == 400
    assert calls == 1
    m_sleep.assert_not_called()


def test_g9_bounded_echo_timeout_and_url_validation_and_guards():
    messages = [{"role": "user", "content": "hi"}]
    timeouts = []

    def fake_post(url, body, timeout=1800, tries=3):
        timeouts.append((url, timeout))
        if url.endswith("/v1/completions"):
            return {"choices": [{"logprobs": {"tokens": ["p", "ok"], "token_logprobs": [-1.0, -0.2]}}]}
        return {
            "choices": [{"logprobs": {"content": [{"token": "ok", "logprob": -0.2}]}}],
            "usage": {"completion_tokens": 0},
        }

    # Bounded default timeout (not 1800s) and explicit prompt_text honored in auto mode
    with mock.patch.object(collect, "post", side_effect=fake_post):
        lps = collect.score_base_token_logprobs(
            "http://base:8081",
            "base-m",
            prompt_text="<|pre|>",
            answer_text="ok",
            expected_tokens=["ok"],
            messages=messages,
            conditioning="auto",
        )
    assert lps == [-0.2]
    assert timeouts == [("http://base:8081/v1/completions", collect.DEFAULT_ECHO_TIMEOUT)]
    assert collect.DEFAULT_ECHO_TIMEOUT < 1800

    # Custom echo_timeout forwarded to /v1/chat/completions
    timeouts.clear()
    with mock.patch.object(collect, "post", side_effect=fake_post):
        lps = collect.score_base_token_logprobs(
            "http://base:8081",
            "base-m",
            answer_text="ok",
            expected_tokens=["ok"],
            messages=messages,
            conditioning="chat",
            echo_timeout=45,
        )
    assert lps == [-0.2]
    assert timeouts == [("http://base:8081/v1/chat/completions", 45)]

    # Library entrypoint URL validation
    for bad_url in ("file:///etc/passwd", "ftp://host/x", "http://bad host/x", "not-a-url"):
        with pytest.raises(ValueError, match="http"):
            collect.render_chat_prompt(bad_url, "m", messages)
        with pytest.raises(ValueError, match="http"):
            collect.score_base_token_logprobs(bad_url, "m", prompt_text="p", answer_text="a")
    with pytest.raises(ValueError, match="chat_template_url"):
        collect.score_base_token_logprobs(
            "http://base:8081", "m", answer_text="a", messages=messages, chat_template_url="file:///x"
        )

    # Reject trailing role: "assistant" in multi-turn chat conditioning
    bad_msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "partial"}]
    for mode in ("auto", "chat", "template"):
        with pytest.raises(ValueError, match="assistant"):
            collect.score_base_token_logprobs(
                "http://base:8081", "m", answer_text="a", messages=bad_msgs, conditioning=mode
            )


def test_g9_does_not_silently_mix_chat_templates_when_craft_template_fails():
    messages = [{"role": "user", "content": "hi"}]
    calls = []

    def fake_post(url, body, timeout=1800, tries=3):
        calls.append(url)
        if url == "http://base:8081/v1/chat/completions":
            raise _http_err(url, 404)
        if url == "http://craft:8080/apply-template":
            raise _http_err(url, 404)
        if url == "http://base:8081/apply-template":
            return {"prompt": "<INCOMPATIBLE_BASE_TEMPLATE>"}
        raise AssertionError(f"unexpected url: {url}")

    with mock.patch.object(collect, "post", side_effect=fake_post):
        with pytest.raises(RuntimeError, match="chat_template_url"):
            collect.score_base_token_logprobs(
                "http://base:8081",
                "base-m",
                answer_text="ok",
                expected_tokens=["ok"],
                messages=messages,
                chat_template_url="http://craft:8080",
                conditioning="auto",
            )
    assert "http://base:8081/apply-template" not in calls
    assert calls == [
        "http://base:8081/v1/chat/completions",
        "http://craft:8080/apply-template",
    ]

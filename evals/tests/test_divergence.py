# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("divergence", Path(__file__).parents[1] / "reports" / "divergence.py")
dv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dv)


def serve(reply, logprobs=True):
    """A chat server whose reply tokens are reply(prompt) -> list of tokens."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["temperature"] == 0.0 and body["logprobs"] is True
            toks = reply(body["messages"][-1]["content"])[:body["max_tokens"]]
            choice = {"message": {"role": "assistant", "content": "".join(toks)}}
            if logprobs:
                choice["logprobs"] = {"content": [{"token": t, "logprob": -0.1} for t in toks]}
            raw = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def teacher(prompt):
    return [f" w{i}" for i in range(40)] if "long" in prompt else [" ok", "."]


@pytest.fixture
def prompts(tmp_path):
    p = tmp_path / "p.jsonl"
    rows = [{"id": f"p{i}", "messages": [{"role": "user", "content": c}]} for i, c in enumerate(["long a", "long b", "short c", "long d"])]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_score_counts_agreement():
    ref = {"a": list("abcdefgh"), "b": list("abcdefgh"), "c": ["x", "y"], "d": list("abcdefgh")}
    cand = {"a": list("abcdefgh"), "b": list("abXdefgh"), "c": ["x", "y"], "d": list("Zbcdefgh")}
    s = dv.score(ref, cand, 8)
    assert s["match"] == 0.5 and s["first_token"] == 0.75
    assert s["prefix"] == round((1 + 2 / 8 + 1 + 0) / 4, 4)   # an identical short reply agrees in full
    assert s["median_first_difference"] == 2
    assert dv.pieces("fn main() {}") == ["fn", " ", "main", "(", ")", " ", "{", "}"]


def test_record_then_compare(tmp_path, prompts, capsys):
    srv, url = serve(teacher)
    ref = tmp_path / "ref.json"
    assert dv.main(["record", "--endpoint", url, "--prompts", str(prompts), "--tokens", "8", "--out", str(ref), "--label", "bf16"]) == 0
    doc = json.loads(ref.read_text())
    assert doc["tokenization"] == "logprobs" and doc["replies"]["p0"] == [f" w{i}" for i in range(8)] and doc["replies"]["p2"] == [" ok", "."]
    # the same model again: full agreement
    assert dv.main(["compare", "--endpoint", url, "--ref", str(ref), "--out", str(tmp_path / "same.json"), "--min-match", "1.0"]) == 0
    assert json.loads((tmp_path / "same.json").read_text())["match"] == 1.0
    srv.shutdown()

    def student(prompt):  # parts ways at token 4 on one prompt, at token 0 on another
        t = teacher(prompt)
        if prompt == "long b":
            t = t[:4] + [" other"] + t[5:]
        if prompt == "long d":
            t = [" nope"] + t[1:]
        return t

    srv2, url2 = serve(student)
    out = tmp_path / "div.json"
    assert dv.main(["compare", "--endpoint", url2, "--ref", str(ref), "--out", str(out), "--min-match", "0.75", "--label", "3bit"]) == 3
    assert "below threshold: match 0.500 < 0.75" in capsys.readouterr().out
    d = json.loads(out.read_text())
    assert (d["match"], d["first_token"], d["prefix"]) == (0.5, 0.75, round((1 + 4 / 8 + 1 + 0) / 4, 4))
    assert d["reference"]["label"] == "bf16" and d["label"] == "3bit" and d["tokens"] == 8
    srv2.shutdown()


def test_text_fallback_and_mixed_tokenization(tmp_path, prompts, capsys):
    srv, url = serve(teacher)
    ref = tmp_path / "ref.json"
    dv.main(["record", "--endpoint", url, "--prompts", str(prompts), "--tokens", "8", "--out", str(ref)])
    srv.shutdown()
    srv2, url2 = serve(teacher, logprobs=False)   # same replies, but only text comes back
    out = tmp_path / "div.json"
    assert dv.main(["compare", "--endpoint", url2, "--ref", str(ref), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["tokenization"] == "text" and d["match"] == 1.0
    srv2.shutdown()


def test_tampered_reference_and_dead_endpoint(tmp_path, prompts):
    srv, url = serve(teacher)
    ref = tmp_path / "ref.json"
    dv.main(["record", "--endpoint", url, "--prompts", str(prompts), "--out", str(ref)])
    srv.shutdown()
    srv.server_close()
    assert dv.main(["compare", "--endpoint", url, "--ref", str(ref), "--out", str(tmp_path / "x.json")]) == 1
    doc = json.loads(ref.read_text())
    doc["prompts"][0]["messages"][0]["content"] = "something else"
    ref.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="recorded hash"):
        dv.main(["compare", "--endpoint", url, "--ref", str(ref), "--out", str(tmp_path / "x.json")])


def test_builtin_prompts_load():
    rows = dv.load_prompts(dv.PROMPTS)
    assert len(rows) == 60 and dv.prompts_hash(rows).startswith("sha256:")

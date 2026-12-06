# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import tempfile
import threading
import unittest
import io
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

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


class DivergenceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.prompts = self.tmp / "p.jsonl"
        rows = [{"id": f"p{i}", "messages": [{"role": "user", "content": c}]} for i, c in enumerate(["long a", "long b", "short c", "long d"])]
        self.prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = dv.main(list(argv))
        return code, out.getvalue()

    def test_score_counts_agreement(self):
        ref = {"a": list("abcdefgh"), "b": list("abcdefgh"), "c": ["x", "y"], "d": list("abcdefgh")}
        cand = {"a": list("abcdefgh"), "b": list("abXdefgh"), "c": ["x", "y"], "d": list("Zbcdefgh")}
        s = dv.score(ref, cand, 8)
        self.assertEqual((s["match"], s["first_token"]), (0.5, 0.75))
        self.assertEqual(s["prefix"], round((1 + 2 / 8 + 1 + 0) / 4, 4))   # an identical short reply agrees in full
        self.assertEqual(s["median_first_difference"], 2)
        self.assertEqual(dv.pieces("fn main() {}"), ["fn", " ", "main", "(", ")", " ", "{", "}"])

    def test_record_then_compare(self):
        tmp = self.tmp
        srv, url = serve(teacher)
        ref = tmp / "ref.json"
        self.assertEqual(self.run_main("record", "--endpoint", url, "--prompts", str(self.prompts), "--tokens", "8", "--out", str(ref), "--label", "bf16")[0], 0)
        doc = json.loads(ref.read_text())
        self.assertEqual(doc["tokenization"], "logprobs")
        self.assertEqual(doc["replies"]["p0"], [f" w{i}" for i in range(8)])
        self.assertEqual(doc["replies"]["p2"], [" ok", "."])
        # the same model again: full agreement
        self.assertEqual(self.run_main("compare", "--endpoint", url, "--ref", str(ref), "--out", str(tmp / "same.json"), "--min-match", "1.0")[0], 0)
        self.assertEqual(json.loads((tmp / "same.json").read_text())["match"], 1.0)
        srv.shutdown()
        srv.server_close()

        def student(prompt):  # parts ways at token 4 on one prompt, at token 0 on another
            t = teacher(prompt)
            if prompt == "long b":
                t = t[:4] + [" other"] + t[5:]
            if prompt == "long d":
                t = [" nope"] + t[1:]
            return t

        srv2, url2 = serve(student)
        out = tmp / "div.json"
        code, text = self.run_main("compare", "--endpoint", url2, "--ref", str(ref), "--out", str(out), "--min-match", "0.75", "--label", "3bit")
        self.assertEqual(code, 3)
        self.assertIn("below threshold: match 0.500 < 0.75", text)
        d = json.loads(out.read_text())
        self.assertEqual((d["match"], d["first_token"], d["prefix"]), (0.5, 0.75, round((1 + 4 / 8 + 1 + 0) / 4, 4)))
        self.assertEqual((d["reference"]["label"], d["label"], d["tokens"]), ("bf16", "3bit", 8))
        srv2.shutdown()
        srv2.server_close()

    def test_text_fallback_when_only_one_side_has_tokens(self):
        srv, url = serve(teacher)
        ref = self.tmp / "ref.json"
        self.run_main("record", "--endpoint", url, "--prompts", str(self.prompts), "--tokens", "8", "--out", str(ref))
        srv.shutdown()
        srv.server_close()
        srv2, url2 = serve(teacher, logprobs=False)   # same replies, but only text comes back
        out = self.tmp / "div.json"
        self.assertEqual(self.run_main("compare", "--endpoint", url2, "--ref", str(ref), "--out", str(out))[0], 0)
        d = json.loads(out.read_text())
        self.assertEqual((d["tokenization"], d["match"]), ("text", 1.0))
        srv2.shutdown()
        srv2.server_close()

    def test_tampered_reference_and_dead_endpoint(self):
        srv, url = serve(teacher)
        ref = self.tmp / "ref.json"
        self.run_main("record", "--endpoint", url, "--prompts", str(self.prompts), "--out", str(ref))
        srv.shutdown()
        srv.server_close()
        self.assertEqual(self.run_main("compare", "--endpoint", url, "--ref", str(ref), "--out", str(self.tmp / "x.json"))[0], 1)
        doc = json.loads(ref.read_text())
        doc["prompts"][0]["messages"][0]["content"] = "something else"
        ref.write_text(json.dumps(doc))
        with self.assertRaisesRegex(SystemExit, "recorded hash"):
            self.run_main("compare", "--endpoint", url, "--ref", str(ref), "--out", str(self.tmp / "x.json"))

    def test_builtin_prompts_load(self):
        rows = dv.load_prompts(dv.PROMPTS)
        self.assertEqual(len(rows), 60)
        self.assertTrue(dv.prompts_hash(rows).startswith("sha256:"))


if __name__ == "__main__":
    unittest.main()

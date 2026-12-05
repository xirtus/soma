# SPDX-License-Identifier: Apache-2.0
"""Self-tests. Run from evals/:  python3 -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma_evals import families, patch, report, runner, rustlex, verify  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_suite, load_task, suite_digest  # noqa: E402


class PatchParsing(unittest.TestCase):
    F = {"src/lib.rs": "fn a() -> u8 {\n    1\n}\n\nfn b() -> u8 {\n    1\n}\n"}

    def test_whole_file_with_path(self):
        out = patch.parse_reply("Here:\n```rust path=src/lib.rs\nfn a() {}\n```\n", self.F)
        self.assertEqual(out, {"src/lib.rs": "fn a() {}\n"})

    def test_whole_file_single_editable_no_path(self):
        out = patch.parse_reply("<think>```rust\nwrong\n```</think>\n```rust\nfn a() {}\n```", self.F)
        self.assertEqual(out["src/lib.rs"], "fn a() {}\n")

    def test_search_replace(self):
        r = "src/lib.rs\n<<<<<<< SEARCH\nfn b() -> u8 {\n    1\n=======\nfn b() -> u8 {\n    2\n>>>>>>> REPLACE\n"
        out = patch.parse_reply(r, self.F)
        self.assertIn("fn b() -> u8 {\n    2\n", out["src/lib.rs"])
        self.assertIn("fn a() -> u8 {\n    1\n", out["src/lib.rs"])

    def test_search_replace_inside_fence(self):
        r = "```\nsrc/lib.rs\n<<<<<<< SEARCH\nfn b() -> u8 {\n    1\n=======\nfn b() -> u8 {\n    3\n>>>>>>> REPLACE\n```"
        self.assertIn("    3\n", patch.parse_reply(r, self.F)["src/lib.rs"])

    def test_ambiguous_search_fails(self):
        with self.assertRaises(patch.PatchError) as e:
            patch.parse_reply("src/lib.rs\n<<<<<<< SEARCH\n    1\n=======\n    2\n>>>>>>> REPLACE\n", self.F)
        self.assertEqual(e.exception.kind, "apply_failed")

    def test_bad_path(self):
        with self.assertRaises(patch.PatchError) as e:
            patch.parse_reply("```rust path=Cargo.toml\n[package]\n```", self.F)
        self.assertEqual(e.exception.kind, "bad_path")
        with self.assertRaises(patch.PatchError) as e:
            patch.parse_reply("```rust path=../../etc/passwd\nx\n```", self.F)
        self.assertEqual(e.exception.kind, "bad_path")

    def test_no_patch(self):
        for r in ("", "I cannot do that.", "```python\nprint(1)\n```"):
            with self.assertRaises(patch.PatchError) as e:
                patch.parse_reply(r, self.F)
            self.assertEqual(e.exception.kind, "no_patch")


class RustLex(unittest.TestCase):
    def test_split_tests(self):
        src = ('fn f() -> &\'static str { "} #[cfg(test)] mod x {" }\n// #[cfg(test)] mod y {\n'
               "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test] fn t() { let c = '}'; let r = r#\"}\"#; assert_eq!(f().len(), 22, \"{}\", c); let _ = r; }\n}\n"
               "fn g<'a>(x: &'a u8) -> &'a u8 { x }\n")
        code, tests = rustlex.split_tests(src)
        self.assertEqual(len(tests), 1)
        self.assertTrue(tests[0].startswith("#[cfg(test)]\nmod tests {") and tests[0].endswith("}"))
        self.assertIn("fn g<'a>", code)
        self.assertNotIn("use super::*", code)
        self.assertTrue(rustlex.rename_mod(tests[0], "hidden").startswith("#[cfg(test)]\nmod hidden {"))


class Generators(unittest.TestCase):
    def test_deterministic_and_distinct(self):
        for name, gen in families.FAMILIES.items():
            self.assertEqual(gen(7), gen(7), name)
            self.assertNotEqual(gen(7)["hidden"], gen(8)["hidden"], name)

    def test_hidden_seed_derivation(self):
        a = families.derive_seed(b"k1", "2027-01", "frame", 0)
        self.assertEqual(a, families.derive_seed(b"k1", "2027-01", "frame", 0))
        self.assertNotEqual(a, families.derive_seed(b"k2", "2027-01", "frame", 0))
        self.assertNotEqual(a, families.derive_seed(b"k1", "2027-02", "frame", 0))


class PublicSuite(unittest.TestCase):
    def test_loads_and_no_solution_leak(self):
        tasks = load_suite(ROOT / "tasks" / "public")
        self.assertGreaterEqual(len(tasks), 20)
        for t in tasks:
            self.assertTrue(verify.solution_files(t), t.id)
            self.assertFalse((t.workspace / "tests").exists(), f"{t.id}: tests/ must live in hidden/overlay")
            for rel in t.editable:
                self.assertNotEqual((t.workspace / rel).read_text(), (t.solution / rel).read_text(), t.id)
                self.assertFalse(rustlex.find_test_mods((t.workspace / rel).read_text()) and t.verify.get("append"),
                                 f"{t.id}: inline tests left in an editable file")


class _Mock(BaseHTTPRequestHandler):
    answers = {}  # task title marker -> reply

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        reply = next((v for k, v in self.answers.items() if k in user), "no idea")
        data = json.dumps({"model": "mock-1", "choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class EndToEnd(unittest.TestCase):
    """Generated tasks, a mock endpoint that answers some right and some wrong, real cargo."""

    def test_run_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "suite"
            specs = [families.FAMILIES["frame"](1), families.FAMILIES["frame"](2),
                     families.FAMILIES["struct-layout"](1), families.FAMILIES["struct-layout"](2)]
            tasks = [load_task(write_task(suite, s)) for s in specs]
            good, good2, wrong, silent = tasks
            sol = lambda t: (t.solution / "src/lib.rs").read_text()
            _Mock.answers = {
                # correct, as a whole file
                good.prompt_text()[:200]: f"Sure.\n```rust path=src/lib.rs\n{sol(good)}```\n",
                # correct, with a stray reasoning block and no path on the fence
                good2.prompt_text()[:200]: f"<think>```rust\nfn nope() {{}}\n```</think>\n```rust\n{sol(good2)}```\n",
                # compiles, wrong answer
                wrong.prompt_text()[:200]: "src/lib.rs\n<<<<<<< SEARCH\n    let _ = buf;\n    todo!()\n=======\n    let _ = buf;\n    None\n>>>>>>> REPLACE\n",
            }
            srv = HTTPServer(("127.0.0.1", 0), _Mock)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                opts = {"endpoint": f"http://127.0.0.1:{srv.server_port}/v1", "model": "mock", "temperature": 0.0,
                        "seed": 0, "max_tokens": 100, "samples": 1, "jobs": 4, "request_timeout": 30,
                        "sandbox": verify.sandbox("none")}
                meta = {"id": "soma-coding-selftest", "version": "0", "visibility": "public"}
                doc, results = runner.run_suite(tasks, opts, meta, progress=False)
            finally:
                srv.shutdown()
            by = {r["id"]: r for r in results}
            self.assertTrue(by[good.id]["pass"])
            self.assertTrue(by[good2.id]["pass"])
            self.assertEqual(by[wrong.id]["failure"], "test_failed")
            self.assertEqual(by[silent.id]["failure"], "no_patch")
            self.assertEqual(doc["metrics"]["pass_rate"], 0.5)
            self.assertEqual(doc["metrics"]["pass_rate/implement"], 1.0)
            self.assertEqual(doc["metrics"]["pass_rate/re"], 0.0)
            self.assertEqual(doc["suite"]["hash"], suite_digest(tasks))
            self.assertEqual(doc["schema"], "soma.eval_report/0.1")
            if not report.validate(doc):
                self.skipTest("soma_contract not installed: report not checked against the shared schema")

    def test_compiling_hidden_tests_away_is_a_failure(self):
        spec = {
            "id": "inline-guard", "kind": "bugfix", "title": "two", "prompt": "make two() return 2", "editable": ["src/lib.rs"],
            "verify": {"type": "cargo_test", "append": {"src/lib.rs": "append/t"}, "expect_tests": ["soma_hidden_tests::two_is_two"]},
            "workspace": {"Cargo.toml": '[package]\nname = "g"\nversion = "0.1.0"\nedition = "2021"\n\n[workspace]\n',
                          "src/lib.rs": "pub fn two() -> u8 {\n    1\n}\n"},
            "hidden": {"append/t": "#[cfg(test)]\nmod soma_hidden_tests {\n    #[test]\n    fn two_is_two() {\n        assert_eq!(super::two(), 2);\n    }\n}\n"},
            "solution": {"src/lib.rs": "pub fn two() -> u8 {\n    2\n}\n"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = load_task(write_task(Path(tmp), spec))
            self.assertTrue(verify.verify(t, verify.solution_files(t))["pass"])
            self.assertEqual(verify.verify(t, None)["failure"], "test_failed")
            # cargo test exits 0 here because no test is left to run; the verifier must still say no
            cheat = verify.verify(t, {"src/lib.rs": "#![cfg(not(test))]\npub fn two() -> u8 {\n    1\n}\n"})
            self.assertFalse(cheat["pass"])
            self.assertEqual(cheat["failure"], "test_failed")
            # an infinite loop is a timeout, not a hang
            t.verify["timeout_s"] = 8
            loop = verify.verify(t, {"src/lib.rs": "pub fn two() -> u8 {\n    loop {}\n}\n"})
            self.assertEqual(loop["failure"], "timeout")

    def test_dead_endpoint_is_not_a_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = load_task(write_task(Path(tmp), families.FAMILIES["frame"](3)))
            opts = {"endpoint": "http://127.0.0.1:9/v1", "model": "x", "temperature": 0.0, "seed": 0,
                    "max_tokens": 10, "samples": 1, "jobs": 1, "request_timeout": 2, "retry_wait": 0, "sandbox": verify.sandbox("none")}
            r = runner.run_task(t, opts)
            self.assertEqual(r["failure"], "endpoint_error")


if __name__ == "__main__":
    unittest.main()

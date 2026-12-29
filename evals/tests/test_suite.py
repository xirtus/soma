# SPDX-License-Identifier: Apache-2.0
"""Self-tests. Run from evals/:  python3 -m unittest discover -s tests -v"""
import contextlib
import io
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma_evals import __main__ as cli  # noqa: E402
from soma_evals import client, families, patch, promote, report, runner, rustlex, verify  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.hashing import hash_bytes, hash_json  # noqa: E402
from soma_evals.task import TaskError, dir_digest, load_suite, load_task, suite_digest  # noqa: E402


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

    def test_consecutive_search_replace_blocks(self):
        files = {"src/a.rs": "fn a() -> u8 {\n    1\n}\n\nfn b() -> u8 {\n    1\n}\n"}
        reply = ("src/a.rs\n"
                 "<<<<<<< SEARCH\nfn a() -> u8 {\n    1\n}\n=======\nfn a() -> u8 {\n    2\n}\n>>>>>>> REPLACE\n"
                 "<<<<<<< SEARCH\nfn b() -> u8 {\n    1\n}\n=======\nfn b() -> u8 {\n    3\n}\n>>>>>>> REPLACE\n")
        out = patch.parse_reply(reply, files)
        self.assertIn("    2", out["src/a.rs"])
        self.assertIn("    3", out["src/a.rs"])

    def test_non_editable_fence_not_applied_to_single_editable(self):
        files = {"src/lib.rs": "fn a() {}\n"}
        with self.assertRaises(patch.PatchError) as e:
            patch.parse_reply("Cargo.toml\n```toml\n[package]\nname = \"x\"\n```\n", files)
        self.assertEqual(e.exception.kind, "bad_path")

    def test_whitespace_fallback_preserves_unrelated_and_replacement(self):
        files = {"src/lib.rs": "keep trailing   \nfn a() -> u8 {\n    1   \n}\n"}
        reply = ("src/lib.rs\n<<<<<<< SEARCH\nfn a() -> u8 {\n    1\n}\n=======\n"
                 "fn a() -> u8 {\n    2   \n}\n>>>>>>> REPLACE\n")
        out = patch.parse_reply(reply, files)["src/lib.rs"]
        self.assertEqual(out, "keep trailing   \nfn a() -> u8 {\n    2   \n}\n")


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

    def test_c_raw_string_literals_and_external_test_mod(self):
        src = 'pub fn f() -> &\'static core::ffi::CStr { cr#"}"# }\n#[cfg(test)]\nmod tests { #[test] fn t() { let _ = "}"; } }\n'
        code, tests = rustlex.split_tests(src)
        self.assertEqual(len(tests), 1)
        self.assertIn('cr#"}"#', code)
        self.assertNotIn("mod tests", code)
        ext = "#[cfg(all(test, unix))]\nmod tests;\n"
        mods = rustlex.find_test_mods(ext)
        self.assertEqual([m[2] for m in mods], ["tests"])
        code2, tests2 = rustlex.split_tests(ext)
        self.assertEqual(tests2, [])
        self.assertIn("mod tests;", code2)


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

    def test_64_bit_seeds_produce_distinct_task_ids(self):
        for name, gen in families.FAMILIES.items():
            small, big = gen(7), gen((1 << 40) + 7)
            self.assertTrue(small["id"].endswith("00000007"))
            self.assertNotEqual(small["id"], big["id"], name)
            self.assertIn("0000010000000007", big["id"])


class Digests(unittest.TestCase):
    def test_dir_digest_ignores_dotfiles_caches_and_sorts_canonical_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "a" / "b.txt").write_text("b")
            (root / "a.txt").write_text("a")
            expected = hash_json([
                {"path": "a.txt", "hash": hash_bytes(b"a")},
                {"path": "a/b.txt", "hash": hash_bytes(b"b")},
            ])
            self.assertEqual(dir_digest(root), expected)
            (root / ".DS_Store").write_text("x")
            (root / "workspace" / "target").mkdir(parents=True)
            (root / "workspace" / "target" / "out").write_text("x")
            (root / "pkg" / "__pycache__").mkdir(parents=True)
            (root / "pkg" / "__pycache__" / "m.pyc").write_text("x")
            self.assertEqual(dir_digest(root), expected)
            (root / "link").symlink_to(root / "a.txt")
            with self.assertRaises(TaskError):
                dir_digest(root)


class TaskValidation(unittest.TestCase):
    def _spec(self):
        return {
            "id": "v", "kind": "bugfix", "title": "t", "prompt": "p", "editable": ["src/lib.rs"],
            "verify": {"type": "cargo_test", "append": {"src/lib.rs": "append/t"}}, "expect_tests": ["t"],
            "workspace": {"Cargo.toml": "[package]\nname = \"v\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
                          "src/lib.rs": "pub fn f() {}\n"},
            "hidden": {"append/t": "#[cfg(test)]\nmod t { #[test] fn t() {} }\n"},
            "solution": {"src/lib.rs": "pub fn f() { 1; }\n"},
        }

    def test_unsafe_append_source_and_image_are_rejected(self):
        spec = self._spec()
        spec["verify"]["append"] = {"src/lib.rs": "../secret"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TaskError):
                load_task(write_task(Path(tmp), spec))
        spec = self._spec()
        spec["verify"]["image"] = "../kernel.elf"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TaskError):
                load_task(write_task(Path(tmp), spec))

    def test_unsafe_task_id_and_tree_paths_are_rejected(self):
        spec = self._spec()
        spec["id"] = "../escape"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_task(Path(tmp), spec)
        spec = self._spec()
        spec["workspace"]["../escape.txt"] = "x"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_task(Path(tmp), spec)

    def test_symlink_in_task_tree_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = write_task(Path(tmp), self._spec())
            (d / "workspace" / "link").symlink_to("/etc/passwd")
            with self.assertRaises(TaskError):
                load_task(d)


class HiddenSplitCli(unittest.TestCase):
    def test_split_resolution_requires_explicit_or_rotation(self):
        self.assertEqual(cli._resolve_split(SimpleNamespace(split=None, rotation=None, suite_dir=None)), "public")
        self.assertEqual(cli._resolve_split(SimpleNamespace(split=None, rotation="2027-01", suite_dir="/x")), "hidden")
        with self.assertRaises(SystemExit):
            cli._resolve_split(SimpleNamespace(split=None, rotation=None, suite_dir="/x"))
        with self.assertRaises(SystemExit):
            cli._resolve_split(SimpleNamespace(split="public", rotation="2027-01", suite_dir="/x"))

    def test_suite_dir_listing_without_split_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = write_task(Path(tmp), families.FAMILIES["frame"](1)).parent
            with self.assertRaises(SystemExit):
                cli.main(["list", "--suite-dir", str(suite)])


class Verifiers(unittest.TestCase):
    def test_cargo_check_and_cargo_args(self):
        spec = {
            "id": "check", "kind": "compile_fix", "title": "t", "prompt": "p", "editable": ["src/lib.rs"],
            "verify": {"type": "cargo_check", "cargo_args": ["--quiet"]},
            "workspace": {"Cargo.toml": '[package]\nname = "chk"\nversion = "0.1.0"\nedition = "2021"\n\n[workspace]\n',
                          "src/lib.rs": "pub fn f() {}\n"},
            "solution": {"src/lib.rs": "pub fn f() { let _ = 1; }\n"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = load_task(write_task(Path(tmp), spec))
            self.assertTrue(verify.verify(t, verify.solution_files(t))["pass"])
            bad = verify.verify(t, {"src/lib.rs": "pub fn f( {\n"})
            self.assertEqual(bad["failure"], "compile_error")

    def test_cargo_test_cargo_args(self):
        spec = {
            "id": "args", "kind": "bugfix", "title": "t", "prompt": "p", "editable": ["src/lib.rs"],
            "verify": {"type": "cargo_test", "cargo_args": ["--lib"], "append": {"src/lib.rs": "append/t"},
                       "expect_tests": ["soma_hidden_tests::two_is_two"]},
            "workspace": {"Cargo.toml": '[package]\nname = "args"\nversion = "0.1.0"\nedition = "2021"\n\n[workspace]\n',
                          "src/lib.rs": "pub fn two() -> u8 {\n    1\n}\n"},
            "hidden": {"append/t": "#[cfg(test)]\nmod soma_hidden_tests { #[test] fn two_is_two() { assert_eq!(super::two(), 2); } }\n"},
            "solution": {"src/lib.rs": "pub fn two() -> u8 {\n    2\n}\n"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = load_task(write_task(Path(tmp), spec))
            self.assertTrue(verify.verify(t, verify.solution_files(t))["pass"])
            self.assertEqual(verify.verify(t, None)["failure"], "test_failed")

    def test_sandbox_start_failure_is_infra_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = load_task(write_task(Path(tmp), families.FAMILIES["frame"](1)))
            sb = Path(tmp) / "bad-sandbox"
            sb.write_text("#!/bin/sh\nexit 71\n")
            os.chmod(sb, 0o755)
            res = verify.verify(t, verify.solution_files(t), sandbox_cmd=str(sb))
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "infra_error")


class PublicSuite(unittest.TestCase):
    def test_loads_and_no_solution_leak(self):
        tasks = load_suite(ROOT / "tasks" / "public")
        self.assertGreaterEqual(len(tasks), 20)
        for t in tasks:
            self.assertTrue(verify.solution_files(t), t.id)
            self.assertFalse((t.workspace / "tests").exists(), f"{t.id}: tests/ must live in hidden/overlay")
            for rel in t.editable:
                self.assertNotEqual((t.workspace / rel).read_text(), (t.solution / rel).read_text(), t.id)
                src = (t.workspace / rel).read_text()
                inline_blocks = [m for m in rustlex.find_test_mods(src) if src[m[1] - 1:m[1]] == "}"]
                self.assertFalse(inline_blocks and t.verify.get("append"),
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
            # A trailing outer attribute must not disable the appended hidden test module.
            trailing = verify.verify(t, {"src/lib.rs": "pub fn two() -> u8 {\n    1\n}\n#[cfg(any())]\n"})
            self.assertFalse(trailing["pass"])
            self.assertIn(trailing["failure"], ("compile_error", "test_failed"))
            # Forging test output and exiting 0 cannot substitute for a real libtest summary.
            forge_src = (
                "pub fn two() -> u8 {\n"
                "    let msg = b\"test soma_hidden_tests::two_is_two ... ok\\n\";\n"
                "    unsafe { libc_write(1, msg.as_ptr(), msg.len()); }\n"
                "    std::process::exit(0);\n}\n"
                "extern \"C\" { fn write(fd: i32, buf: *const u8, count: usize) -> isize; }\n"
                "unsafe fn libc_write(fd: i32, buf: *const u8, count: usize) { write(fd, buf, count); }\n"
            )
            forged = verify.verify(t, {"src/lib.rs": forge_src})
            self.assertFalse(forged["pass"])
            self.assertEqual(forged["failure"], "test_failed")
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


class RunnerErrors(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.task = load_task(write_task(Path(self._tmp.name), families.FAMILIES["frame"](3)))
        self.opts = {"endpoint": "http://127.0.0.1:9/v1", "model": "m", "temperature": 0.0, "seed": 0,
                     "max_tokens": 10, "samples": 2, "jobs": 1, "request_timeout": 2,
                     "retry_wait": 0, "sandbox": verify.sandbox("none")}
        self.reply = {"model": "m", "content": "```rust\nfn x() {}\n```"}
        self.verdict = {"pass": False, "failure": "test_failed", "duration_s": 0.0, "tests_ok": [], "log": ""}

    def tearDown(self):
        self._tmp.cleanup()

    def test_later_sample_infra_error_is_not_masked(self):
        with mock.patch.object(runner, "_chat_retry", return_value=self.reply), \
             mock.patch.object(runner.verify, "verify", side_effect=[
                 dict(self.verdict), dict(self.verdict, failure="infra_error", log="boom")]):
            r = runner.run_task(self.task, self.opts)
        self.assertFalse(r["pass"])
        self.assertEqual(r["failure"], "infra_error")

    def test_later_sample_endpoint_error_is_not_masked(self):
        with mock.patch.object(runner, "_chat_retry", side_effect=[self.reply, client.EndpointError("dead")]), \
             mock.patch.object(runner.verify, "verify", return_value=dict(self.verdict)):
            r = runner.run_task(self.task, self.opts)
        self.assertFalse(r["pass"])
        self.assertEqual(r["failure"], "endpoint_error")


class ProcessLifecycle(unittest.TestCase):
    def test_setsid_grandchild_holding_stdout_cannot_hang_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "pid"
            code = (
                "import pathlib, subprocess, sys, time;"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True);"
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid));"
                "print('started', flush=True);"
                "time.sleep(30)"
            )
            t0 = time.monotonic()
            rc, out, _dt, timed = verify._run([sys.executable, "-c", code, str(pidfile)],
                                              str(ROOT), dict(os.environ), 0.4)
            elapsed = time.monotonic() - t0
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass
        self.assertTrue(timed)
        self.assertEqual(rc, -9)
        self.assertLess(elapsed, 3.0)


class ClientErrors(unittest.TestCase):
    def _server_reply(self, raw):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        sock.settimeout(5)
        port = sock.getsockname()[1]

        def serve():
            try:
                conn, _ = sock.accept()
                with conn:
                    conn.settimeout(2)
                    try:
                        conn.recv(65536)
                    except OSError:
                        pass
                    conn.sendall(raw)
            except OSError:
                pass
            finally:
                sock.close()

        threading.Thread(target=serve, daemon=True).start()
        return f"http://127.0.0.1:{port}/v1"

    def test_bad_status_line_is_endpoint_error(self):
        url = self._server_reply(b"NOT HTTP\r\n\r\n")
        with self.assertRaises(client.EndpointError):
            client.chat(url, "m", [{"role": "user", "content": "hi"}], timeout=5)

    def test_invalid_utf8_body_is_endpoint_error(self):
        raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n\xff\xfe"
        url = self._server_reply(raw)
        with self.assertRaises(client.EndpointError):
            client.chat(url, "m", [{"role": "user", "content": "hi"}], timeout=5)

    def test_truncated_body_is_endpoint_error(self):
        raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{"
        url = self._server_reply(raw)
        with self.assertRaises(client.EndpointError):
            client.chat(url, "m", [{"role": "user", "content": "hi"}], timeout=5)


class PromoteSandbox(unittest.TestCase):
    def test_promote_uses_sandbox_and_strips_non_editable_inline_tests(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            def git(*args, cwd=repo):
                subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)
            git("init", "-q")
            git("config", "user.email", "t@example.com")
            git("config", "user.name", "t")
            (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/c"]\nresolver = "2"\n')
            crate = repo / "crates" / "c"
            (crate / "src").mkdir(parents=True)
            (crate / "Cargo.toml").write_text('[package]\nname = "c"\nversion = "0.1.0"\nedition = "2021"\n')
            (crate / "src" / "lib.rs").write_text("pub fn f() -> u8 { 1 }\n")
            (crate / "src" / "other.rs").write_text("pub fn g() -> u8 { 2 }\n#[cfg(test)]\nmod tests { #[test] fn visible_leak() {} }\n")
            git("add", ".")
            git("commit", "-qm", "parent")
            parent = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            (crate / "src" / "lib.rs").write_text("pub fn f() -> u8 { 2 }\n#[cfg(test)]\nmod tests { #[test] fn fixed() { assert_eq!(super::f(), 2); } }\n")
            git("add", ".")
            git("commit", "-qm", "fix off by one (#1)")
            commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            spec = promote.build_spec(repo, {"commit": commit, "parent": parent, "crate": "crates/c",
                                             "subject": "fix off by one (#1)", "body": "",
                                             "editable": ["src/lib.rs"]}, "example/repo", "MIT")
            self.assertNotIn("#[cfg(test)]", spec["workspace"]["src/other.rs"])
            self.assertNotIn("#[cfg(test)]", spec["workspace"]["src/lib.rs"])
            self.assertIn("src/lib.rs", spec["verify"]["append"])

    def test_promote_one_runs_verifier_in_sandbox(self):
        calls = []
        def fake_verify(task, files=None, sandbox_cmd=None, **kw):
            calls.append((files is not None, sandbox_cmd))
            if files is None:
                return {"pass": False, "failure": "test_failed", "log": "", "tests_ok": []}
            return {"pass": True, "failure": None, "log": "", "tests_ok": ["t"]}
        spec = families.FAMILIES["frame"](1)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(promote, "build_spec", return_value=spec), \
                 mock.patch.object(promote.verify, "sandbox", return_value={"cmd": "SANDBOX {rw}"}), \
                 mock.patch.object(promote.verify, "verify", side_effect=fake_verify):
                d, _msg = promote.promote_one(Path(tmp), {"commit": "a" * 40, "parent": "b" * 40,
                                                          "crate": "c"}, Path(tmp) / "out", "r", "MIT")
        self.assertIsNotNone(d)
        self.assertEqual(calls, [(False, "SANDBOX {rw}"), (True, "SANDBOX {rw}")])


if __name__ == "__main__":
    unittest.main()

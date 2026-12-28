# SPDX-License-Identifier: Apache-2.0
"""Tests for soma_evals.static_gate (Zero-LLM Verifier-Prefix Critic)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma_evals import runner  # noqa: E402
from soma_evals.static_gate import (  # noqa: E402
    StaticGateResult,
    check_patch,
    check_reply,
    check_rust_source,
    lex_rust,
)
from soma_evals.task import load_suite  # noqa: E402
from soma_evals.verify import solution_files  # noqa: E402

TASKS_DIR = ROOT / "tasks" / "public"


# ---------------------------------------------------------------------------
# Rust lexer tricky valid syntax (must NOT false-reject)
# ---------------------------------------------------------------------------


class TestValidRustSyntax(unittest.TestCase):
    def test_lifetimes_and_labels(self):
        src = """
pub fn longest<'a, 'b>(x: &'a str, y: &'a str, _z: &'b str) -> &'a str {
    'outer: loop {
        if x.len() > y.len() {
            break 'outer x;
        }
        break 'outer y;
    }
}
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.checks_failed, ())
        self.assertIsInstance(res.elapsed_us, int)

    def test_raw_strings_with_braces_and_hashes(self):
        src = r'''
pub fn tricky() -> &'static str {
    let a = r#"}"#;
    let b = r##"{" unclosed " } "# not end"##;
    let c = br#"[{("#;
    let d = cr#"}"#;
    let e = r"(((";
    let _ = (a, b, c, d, e);
    "ok"
}
'''
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_raw_identifiers(self):
        src = """
pub fn r#match<'a>(r#type: &'a str) -> &'a str {
    r#type
}
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_nested_block_comments(self):
        src = """
/* level 1
   /* level 2 with unbalanced { ( [ and "string */
   still level 1 /* level 2 again */
   still level 1 } ) ]
*/
pub fn after_comment() -> u32 { 42 }
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_char_and_byte_literals_with_delimiters_and_escapes(self):
        src = r"""
pub fn delimiters() -> (char, char, char, char, char, u8, u8) {
    let a = '}';
    let b = '{';
    let c = '\'';
    let d = '\\';
    let e = '\u{7D}';
    let f = b'}';
    let g = b'\'';
    (a, b, c, d, e, f, g)
}
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_string_escapes_and_line_continuation(self):
        src = 'pub fn s() -> &\'static str { "escaped \\" } \\\\ \\\n   cont" }\n'
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_todo_inside_comment_or_string_ignored(self):
        base = "pub fn f() -> u32 { 1 }\n"
        cand = """
// todo!() should not trigger here
/* unimplemented!() inside block comment */
pub fn f() -> u32 {
    let _s = "todo!() and unimplemented!()";
    2
}
"""
        res = check_rust_source(cand, baseline=base)
        self.assertTrue(res.ok, res.reason)

    def test_cfg_gated_duplicate_fn_allowed(self):
        src = """
#[cfg(target_arch = "x86_64")]
pub fn arch() -> u32 { 1 }

#[cfg(not(target_arch = "x86_64"))]
pub fn arch() -> u32 { 2 }
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_same_method_name_in_distinct_impls_allowed(self):
        src = """
pub struct A;
pub struct B;
impl A { pub fn new() -> Self { Self } }
impl B { pub fn new() -> Self { Self } }
"""
        res = check_rust_source(src)
        self.assertTrue(res.ok, res.reason)

    def test_all_public_reference_solutions_zero_false_reject(self):
        tasks = load_suite(TASKS_DIR)
        self.assertGreaterEqual(len(tasks), 48)
        failures = []
        for task in tasks:
            base = {r: (task.workspace / r).read_text() for r in task.editable}
            sol = solution_files(task)
            res = check_patch(base, sol, editable=task.editable)
            if not res.ok:
                failures.append((task.id, res.checks_failed, res.reason))
        self.assertEqual(failures, [], f"False rejects on reference solutions: {failures}")


# ---------------------------------------------------------------------------
# Defect classes (must catch)
# ---------------------------------------------------------------------------


class TestDefectDetection(unittest.TestCase):
    def test_unclosed_and_mismatched_delimiters(self):
        self.assertIn("unclosed_delimiter", check_rust_source("pub fn f() { let x = 1;\n").checks_failed)
        self.assertIn("mismatched_delimiter", check_rust_source("pub fn f() { (] }\n").checks_failed)
        self.assertIn("mismatched_delimiter", check_rust_source("pub fn f() {} }\n").checks_failed)

    def test_unclosed_nested_block_comment_and_stray_close(self):
        r1 = check_rust_source("/* outer /* inner */\npub fn f() {}\n")
        self.assertFalse(r1.ok)
        self.assertIn("unclosed_comment", r1.checks_failed)

        r2 = check_rust_source("pub fn f() {} */\n")
        self.assertFalse(r2.ok)
        self.assertIn("unmatched_comment", r2.checks_failed)

    def test_unclosed_string_and_raw_string(self):
        r1 = check_rust_source('pub fn f() { let s = "oops;\n}\n')
        self.assertFalse(r1.ok)
        self.assertIn("unclosed_string", r1.checks_failed)

        r2 = check_rust_source('pub fn f() { let s = r#"oops"# "#;\n}\n')
        self.assertFalse(r2.ok)
        self.assertIn("unclosed_string", r2.checks_failed)

        r3 = check_rust_source('pub fn f() { let s = r##"oops"#;\n}\n')
        self.assertFalse(r3.ok)
        self.assertIn("unclosed_raw_string", r3.checks_failed)

        r4 = check_rust_source('pub fn f() { let s = r#"oops;\n}\n')
        self.assertFalse(r4.ok)
        self.assertIn("unclosed_raw_string", r4.checks_failed)

    def test_unclosed_char_and_byte_literal(self):
        r1 = check_rust_source("pub fn f() -> char { '\\' }\n")
        self.assertFalse(r1.ok)
        self.assertIn("unclosed_char", r1.checks_failed)

        r2 = check_rust_source("pub fn f() -> u8 { b' }\n")
        self.assertFalse(r2.ok)
        self.assertIn("unclosed_byte_literal", r2.checks_failed)

    def test_nul_control_bytes_and_invalid_utf8(self):
        r_nul = check_rust_source("pub fn f() {}\x00\n")
        self.assertFalse(r_nul.ok)
        self.assertIn("control_char", r_nul.checks_failed)

        r_ctrl = check_rust_source("pub fn f() {}\x07\n")
        self.assertFalse(r_ctrl.ok)
        self.assertIn("control_char", r_ctrl.checks_failed)

        r_utf8 = check_rust_source(b"pub fn f() {}\xff\xfe\n")
        self.assertFalse(r_utf8.ok)
        self.assertIn("invalid_utf8", r_utf8.checks_failed)

        r_surr = check_rust_source("pub fn f() {}\udc80\n")
        self.assertFalse(r_surr.ok)
        self.assertIn("invalid_utf8", r_surr.checks_failed)

    def test_added_todo_and_unimplemented(self):
        base = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { 2 }\n"
        # Keeping existing single todo!() in another fn is allowed
        same = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { 3 }\n"
        self.assertTrue(check_rust_source(same, baseline=base).ok)

        # Adding a second placeholder must be rejected
        added = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { unimplemented!() }\n"
        r = check_rust_source(added, baseline=base)
        self.assertFalse(r.ok)
        self.assertIn("added_placeholder", r.checks_failed)

    def test_missing_baseline_pub_symbol(self):
        base = (
            "pub struct Foo;\n"
            "pub enum Bar { A }\n"
            "pub trait Baz {}\n"
            "pub fn run() -> u32 { 1 }\n"
        )
        cand = "pub struct Foo;\npub enum Bar { A }\npub trait Baz {}\n"
        r = check_rust_source(cand, baseline=base)
        self.assertFalse(r.ok)
        self.assertIn("missing_pub_symbol", r.checks_failed)
        self.assertIn("fn run", r.details["missing_pub_symbols"])

        # Deleting a pub fn inside #[cfg(test)] must NOT trigger missing_pub_symbol
        base_t = base + "#[cfg(test)] mod tests { pub fn helper() {} }\n"
        cand_t = base + "#[cfg(test)] mod tests {}\n"
        self.assertTrue(check_rust_source(cand_t, baseline=base_t).ok)

    def test_duplicate_fn_in_same_block(self):
        src = "pub fn dup() -> u32 { 1 }\npub fn dup() -> u32 { 2 }\n"
        r = check_rust_source(src)
        self.assertFalse(r.ok)
        self.assertIn("duplicate_fn", r.checks_failed)

    def test_syntax_broken_return_and_truncation(self):
        r1 = check_rust_source("pub fn f() -> u32 { return = 1; }\n")
        self.assertFalse(r1.ok)
        self.assertIn("syntax_error", r1.checks_failed)

        r2 = check_rust_source("pub fn f() ->\n")
        self.assertFalse(r2.ok)
        self.assertTrue(
            "syntax_error" in r2.checks_failed or "truncated_syntax" in r2.checks_failed,
            r2.checks_failed,
        )

        r3 = check_rust_source("pub fn f() { let x = ; }\n")
        self.assertFalse(r3.ok)
        self.assertIn("syntax_error", r3.checks_failed)

        r4 = check_rust_source("pub fn f() {}\nlet")
        self.assertFalse(r4.ok)
        self.assertIn("truncated_syntax", r4.checks_failed)

    def test_check_patch_empty_noop_and_bad_path(self):
        base = {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"}
        self.assertIn("empty_patch", check_patch(base, {}).checks_failed)
        self.assertIn("noop_patch", check_patch(base, dict(base)).checks_failed)
        self.assertIn("bad_path", check_patch(base, {"Cargo.toml": "x"}).checks_failed)
        self.assertIn("bad_path", check_patch(base, {"../evil.rs": "pub fn x() {}"}).checks_failed)

    def test_check_reply_empty_no_patch_bad_path_and_valid(self):
        base = {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"}
        self.assertIn("empty_reply", check_reply("   \n", base).checks_failed)
        self.assertIn("no_patch", check_reply("Here is an explanation with no code.", base).checks_failed)
        self.assertIn(
            "bad_path",
            check_reply("```rust path=src/other.rs\npub fn g() {}\n```\n", base).checks_failed,
        )
        ok = check_reply("```rust path=src/lib.rs\npub fn f() -> u32 { 2 }\n```\n", base)
        self.assertIsInstance(ok, StaticGateResult)
        self.assertTrue(ok.ok)
        self.assertIs(ok.to_dict()["ok"], True)

    def test_lex_rust_strips_comments_and_strings(self):
        lex = lex_rust('let s = "/* } todo!()"; /* /* { */ */ pub fn x() {}')
        self.assertEqual(lex.errors, [])
        self.assertNotIn("todo!()", lex.stripped_code)
        self.assertIn("pub fn x() {}", lex.stripped_code)

    def test_scoped_pub_symbol_deletion_with_same_name_sibling(self):
        base = "pub struct A;\nimpl A { pub fn new() -> Self { Self } }\n"
        cand = (
            "pub struct A;\n"
            "pub struct B;\n"
            "impl B { pub fn new() -> Self { Self } }\n"
        )
        r = check_rust_source(cand, baseline=base)
        self.assertFalse(r.ok)
        self.assertIn("missing_pub_symbol", r.checks_failed)
        self.assertIn("impl:A::pub fn new", r.reason)

    def test_unicode_char_and_lifetime_same_letter(self):
        src = "pub fn f<'a>(_x: &'a str) -> (char, char) { ('a', '🦀') }\n"
        r = check_rust_source(src)
        self.assertTrue(r.ok, r.reason)

    def test_raw_identifier_return_assignment_allowed(self):
        valid = "pub fn f() -> i32 { let r#return = 1; r#return }\n"
        r = check_rust_source(valid)
        self.assertTrue(r.ok, r.reason)
        valid_reassign = "pub fn f() -> i32 { let mut r#return = 1; r#return = 2; r#return }\n"
        self.assertTrue(check_rust_source(valid_reassign).ok)
        # Actual `return =` syntax remains rejected.
        invalid = "pub fn f() -> i32 { return = 1; }\n"
        ri = check_rust_source(invalid)
        self.assertFalse(ri.ok)
        self.assertIn("invalid 'return =' syntax", ri.reason)


# ---------------------------------------------------------------------------
# Opt-in runner integration (disabled by default)
# ---------------------------------------------------------------------------


class TestRunnerStaticGate(unittest.TestCase):
    def _fake_task(self, tmp: Path):
        (tmp / "src").mkdir(parents=True, exist_ok=True)
        (tmp / "src" / "lib.rs").write_text("pub fn f() -> u32 { 1 }\n")
        return mock.Mock(
            id="fake-task",
            kind="bugfix",
            workspace=tmp,
            editable=["src/lib.rs"],
            digest=lambda: "blake3:0",
        )

    def _base_opts(self, **extra):
        opts = {
            "endpoint": "http://127.0.0.1:1/v1",
            "model": "mock",
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": 32,
            "samples": 1,
            "request_timeout": 5,
            "sandbox": {"cmd": []},
        }
        opts.update(extra)
        return opts

    def test_runner_static_gate_off_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._fake_task(Path(tmp))
            bad_reply = "```rust path=src/lib.rs\npub fn f() -> u32 {\n```\n"
            with (
                mock.patch.object(runner.prompt, "build_messages", return_value=[]),
                mock.patch.object(runner, "_chat_retry", return_value={"model": "m", "content": bad_reply}),
                mock.patch.object(runner.verify, "verify", return_value={"pass": False, "failure": "compile_error", "log": "boom", "duration_s": 0.1}) as vmock,
            ):
                res = runner.run_task(task, self._base_opts())
            vmock.assert_called_once()
            self.assertEqual(res["failure"], "compile_error")

    def test_runner_static_gate_opt_in_short_circuits_and_passes_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._fake_task(Path(tmp))
            bad_reply = "```rust path=src/lib.rs\npub fn f() -> u32 {\n```\n"
            good_reply = "```rust path=src/lib.rs\npub fn f() -> u32 { 2 }\n```\n"
            with (
                mock.patch.object(runner.prompt, "build_messages", return_value=[]),
                mock.patch.object(runner, "_chat_retry", return_value={"model": "m", "content": bad_reply}),
                mock.patch.object(runner.verify, "verify") as vmock,
            ):
                res_bad = runner.run_task(task, self._base_opts(static_gate=True))
            vmock.assert_not_called()
            self.assertFalse(res_bad["pass"])
            self.assertEqual(res_bad["failure"], "static_gate")

            with (
                mock.patch.object(runner.prompt, "build_messages", return_value=[]),
                mock.patch.object(runner, "_chat_retry", return_value={"model": "m", "content": good_reply}),
                mock.patch.object(runner.verify, "verify", return_value={"pass": True, "failure": None, "log": "ok", "duration_s": 0.2}) as vmock,
            ):
                res_good = runner.run_task(task, self._base_opts(static_gate=True))
            vmock.assert_called_once()
            self.assertTrue(res_good["pass"])


if __name__ == "__main__":
    unittest.main()

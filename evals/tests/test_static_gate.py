# SPDX-License-Identifier: Apache-2.0
"""Tests for soma_evals.static_gate (Zero-LLM Verifier-Prefix Critic)."""
from pathlib import Path

import pytest

from soma_evals.static_gate import (
    StaticGateResult,
    check_patch,
    check_reply,
    check_rust_source,
    lex_rust,
)
from soma_evals.task import load_suite
from soma_evals.verify import solution_files

TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks" / "public"


# ---------------------------------------------------------------------------
# Rust lexer tricky valid syntax (must NOT false-reject)
# ---------------------------------------------------------------------------


class TestValidRustSyntax:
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
        assert res.ok, res.reason
        assert res.checks_failed == ()
        assert isinstance(res.elapsed_us, int)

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
        assert res.ok, res.reason

    def test_raw_identifiers(self):
        src = """
pub fn r#match<'a>(r#type: &'a str) -> &'a str {
    r#type
}
"""
        res = check_rust_source(src)
        assert res.ok, res.reason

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
        assert res.ok, res.reason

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
        assert res.ok, res.reason

    def test_string_escapes_and_line_continuation(self):
        src = 'pub fn s() -> &\'static str { "escaped \\" } \\\\ \\\n   cont" }\n'
        res = check_rust_source(src)
        assert res.ok, res.reason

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
        assert res.ok, res.reason

    def test_cfg_gated_duplicate_fn_allowed(self):
        src = """
#[cfg(target_arch = "x86_64")]
pub fn arch() -> u32 { 1 }

#[cfg(not(target_arch = "x86_64"))]
pub fn arch() -> u32 { 2 }
"""
        res = check_rust_source(src)
        assert res.ok, res.reason

    def test_same_method_name_in_distinct_impls_allowed(self):
        src = """
pub struct A;
pub struct B;
impl A { pub fn new() -> Self { Self } }
impl B { pub fn new() -> Self { Self } }
"""
        res = check_rust_source(src)
        assert res.ok, res.reason

    def test_all_public_reference_solutions_zero_false_reject(self):
        tasks = load_suite(TASKS_DIR)
        assert len(tasks) >= 48
        failures = []
        for task in tasks:
            base = {r: (task.workspace / r).read_text() for r in task.editable}
            sol = solution_files(task)
            res = check_patch(base, sol, editable=task.editable)
            if not res.ok:
                failures.append((task.id, res.checks_failed, res.reason))
        assert failures == [], f"False rejects on reference solutions: {failures}"


# ---------------------------------------------------------------------------
# Defect classes (must catch)
# ---------------------------------------------------------------------------


class TestDefectDetection:
    def test_unclosed_and_mismatched_delimiters(self):
        assert "unclosed_delimiter" in check_rust_source("pub fn f() { let x = 1;\n").checks_failed
        assert "mismatched_delimiter" in check_rust_source("pub fn f() { (] }\n").checks_failed
        assert "mismatched_delimiter" in check_rust_source("pub fn f() {} }\n").checks_failed

    def test_unclosed_nested_block_comment_and_stray_close(self):
        r1 = check_rust_source("/* outer /* inner */\npub fn f() {}\n")
        assert not r1.ok and "unclosed_comment" in r1.checks_failed

        r2 = check_rust_source("pub fn f() {} */\n")
        assert not r2.ok and "unmatched_comment" in r2.checks_failed

    def test_unclosed_string_and_raw_string(self):
        r1 = check_rust_source('pub fn f() { let s = "oops;\n}\n')
        assert not r1.ok and "unclosed_string" in r1.checks_failed

        r2 = check_rust_source('pub fn f() { let s = r#"oops"# "#;\n}\n')
        assert not r2.ok and "unclosed_string" in r2.checks_failed

        r3 = check_rust_source('pub fn f() { let s = r##"oops"#;\n}\n')
        assert not r3.ok and "unclosed_raw_string" in r3.checks_failed

        r4 = check_rust_source('pub fn f() { let s = r#"oops;\n}\n')
        assert not r4.ok and "unclosed_raw_string" in r4.checks_failed

    def test_unclosed_char_and_byte_literal(self):
        r1 = check_rust_source("pub fn f() -> char { '\\' }\n")
        assert not r1.ok and "unclosed_char" in r1.checks_failed

        r2 = check_rust_source("pub fn f() -> u8 { b' }\n")
        assert not r2.ok and "unclosed_byte_literal" in r2.checks_failed

    def test_nul_control_bytes_and_invalid_utf8(self):
        r_nul = check_rust_source("pub fn f() {}\x00\n")
        assert not r_nul.ok and "control_char" in r_nul.checks_failed

        r_ctrl = check_rust_source("pub fn f() {}\x07\n")
        assert not r_ctrl.ok and "control_char" in r_ctrl.checks_failed

        r_utf8 = check_rust_source(b"pub fn f() {}\xff\xfe\n")
        assert not r_utf8.ok and "invalid_utf8" in r_utf8.checks_failed

        r_surr = check_rust_source("pub fn f() {}\udc80\n")
        assert not r_surr.ok and "invalid_utf8" in r_surr.checks_failed

    def test_added_todo_and_unimplemented(self):
        base = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { 2 }\n"
        # Keeping existing single todo!() in another fn is allowed
        same = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { 3 }\n"
        assert check_rust_source(same, baseline=base).ok

        # Adding a second placeholder must be rejected
        added = "pub fn a() -> u32 { todo!() }\npub fn b() -> u32 { unimplemented!() }\n"
        r = check_rust_source(added, baseline=base)
        assert not r.ok and "added_placeholder" in r.checks_failed

    def test_missing_baseline_pub_symbol(self):
        base = (
            "pub struct Foo;\n"
            "pub enum Bar { A }\n"
            "pub trait Baz {}\n"
            "pub fn run() -> u32 { 1 }\n"
        )
        cand = "pub struct Foo;\npub enum Bar { A }\npub trait Baz {}\n"
        r = check_rust_source(cand, baseline=base)
        assert not r.ok and "missing_pub_symbol" in r.checks_failed
        assert "fn run" in r.details["missing_pub_symbols"]

        # Deleting a pub fn inside #[cfg(test)] must NOT trigger missing_pub_symbol
        base_t = base + "#[cfg(test)] mod tests { pub fn helper() {} }\n"
        cand_t = base + "#[cfg(test)] mod tests {}\n"
        assert check_rust_source(cand_t, baseline=base_t).ok

    def test_duplicate_fn_in_same_block(self):
        src = "pub fn dup() -> u32 { 1 }\npub fn dup() -> u32 { 2 }\n"
        r = check_rust_source(src)
        assert not r.ok and "duplicate_fn" in r.checks_failed

    def test_syntax_broken_return_and_truncation(self):
        r1 = check_rust_source("pub fn f() -> u32 { return = 1; }\n")
        assert not r1.ok and "syntax_error" in r1.checks_failed

        r2 = check_rust_source("pub fn f() ->\n")
        assert not r2.ok and ("syntax_error" in r2.checks_failed or "truncated_syntax" in r2.checks_failed)

        r3 = check_rust_source("pub fn f() { let x = ; }\n")
        assert not r3.ok and "syntax_error" in r3.checks_failed

        r4 = check_rust_source("pub fn f() {}\nlet")
        assert not r4.ok and "truncated_syntax" in r4.checks_failed

    def test_check_patch_empty_noop_and_bad_path(self):
        base = {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"}
        assert "empty_patch" in check_patch(base, {}).checks_failed
        assert "noop_patch" in check_patch(base, dict(base)).checks_failed
        assert "bad_path" in check_patch(base, {"Cargo.toml": "x"}).checks_failed
        assert "bad_path" in check_patch(base, {"../evil.rs": "pub fn x() {}"}).checks_failed

    def test_check_reply_empty_no_patch_bad_path_and_valid(self):
        base = {"src/lib.rs": "pub fn f() -> u32 { 1 }\n"}
        assert "empty_reply" in check_reply("   \n", base).checks_failed
        assert "no_patch" in check_reply("Here is an explanation with no code.", base).checks_failed
        assert "bad_path" in check_reply(
            "```rust path=src/other.rs\npub fn g() {}\n```\n", base
        ).checks_failed
        ok = check_reply(
            "```rust path=src/lib.rs\npub fn f() -> u32 { 2 }\n```\n", base
        )
        assert isinstance(ok, StaticGateResult)
        assert ok.ok
        assert ok.to_dict()["ok"] is True

    def test_lex_rust_strips_comments_and_strings(self):
        lex = lex_rust('let s = "/* } todo!()"; /* /* { */ */ pub fn x() {}')
        assert lex.errors == []
        assert "todo!()" not in lex.stripped_code
        assert "pub fn x() {}" in lex.stripped_code

    def test_scoped_pub_symbol_deletion_with_same_name_sibling(self):
        base = "pub struct A;\nimpl A { pub fn new() -> Self { Self } }\n"
        cand = (
            "pub struct A;\n"
            "pub struct B;\n"
            "impl B { pub fn new() -> Self { Self } }\n"
        )
        r = check_rust_source(cand, baseline=base)
        assert not r.ok and "missing_pub_symbol" in r.checks_failed
        assert "impl:A::pub fn new" in r.reason

    def test_unicode_char_and_lifetime_same_letter(self):
        src = "pub fn f<'a>(_x: &'a str) -> (char, char) { ('a', '🦀') }\n"
        r = check_rust_source(src)
        assert r.ok, r.reason

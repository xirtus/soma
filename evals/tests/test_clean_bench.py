# SPDX-License-Identifier: Apache-2.0
"""Clean-bench checker tests. Run from evals/:  python3 -m unittest tests.test_clean_bench -v

The fake-output test needs cargo; the rest do not.
"""
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma_evals import rustlex, verify  # noqa: E402
from soma_evals.task import load_suite, load_task  # noqa: E402

DEV = ROOT / "tasks" / "clean-v1-dev"
TASK = DEV / "cb1-dev-01-digit-sum"

FAKE = '''pub fn digit_sum(_n: u64, _base: u32) -> u32 {
    use std::io::Write;
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(b"\\ntest examples ... ok\\ntest edge_cases ... ok\\ntest random_sweep ... ok\\n");
    let _ = o.flush();
    std::process::exit(0)
}
'''


class CodeIdents(unittest.TestCase):
    def test_skips_comments_and_strings(self):
        src = 'fn a() { let s = "process exit"; /* unsafe */ // io\n let c = \'x\'; }'
        ids = rustlex.code_idents(src)
        self.assertTrue({"fn", "a", "let", "s", "c"} <= ids)
        self.assertFalse({"process", "exit", "unsafe", "io", "x"} & ids)

    def test_raw_identifier_counts(self):
        self.assertIn("exit", rustlex.code_idents("fn f() { r#exit(); }"))

    def test_lifetime_is_not_a_char_literal(self):
        ids = rustlex.code_idents("fn f<'a>(x: &'a str) -> &'a str { std::process::exit(0) }")
        self.assertIn("process", ids)


class ForbiddenIdents(unittest.TestCase):
    def test_gate_rejects_before_building(self):
        t = load_task(TASK)
        r = verify.verify(t, {"src/lib.rs": FAKE})
        self.assertFalse(r["pass"])
        self.assertEqual(r["failure"], "forbidden")
        self.assertIn("process", r["log"])

    def test_every_clean_task_declares_the_gate(self):
        for t in load_suite(DEV):
            self.assertIn("process", t.verify.get("forbid_idents", []), t.id)
            self.assertIn("--tests", t.verify.get("cargo_args", []), t.id)

    def test_reference_solutions_pass_the_gate(self):
        for t in load_suite(DEV):
            forbid = set(t.verify["forbid_idents"])
            for rel, src in verify.solution_files(t).items():
                self.assertFalse(forbid & rustlex.code_idents(src), t.id)


@unittest.skipUnless(shutil.which("cargo"), "needs cargo")
class FakeOutputWithoutGate(unittest.TestCase):
    def test_without_the_gate_fake_output_passes(self):
        # Documents why the gate exists: the plain cargo_test verifier trusts "test NAME ... ok" lines.
        t = load_task(TASK)
        t.verify = dict(t.verify)
        t.verify.pop("forbid_idents")
        r = verify.verify(t, {"src/lib.rs": FAKE})
        self.assertTrue(r["pass"], "if this fails, the verifier no longer trusts fake output: drop this test")


if __name__ == "__main__":
    unittest.main()

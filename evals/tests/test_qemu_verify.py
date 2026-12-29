# SPDX-License-Identifier: Apache-2.0
"""Tests for the QEMU hardware verifier (verify.type = "qemu").

Run from evals/:  python3 -m unittest tests.test_qemu_verify -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma_evals import verify  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_task  # noqa: E402

MOCK_QEMU_BODY = """\
import sys
import time
from pathlib import Path

args = sys.argv[1:]
mode = "pass"
image = None
for i, a in enumerate(args):
    if a == "--mode" and i + 1 < len(args):
        mode = args[i + 1]
    elif a == "-kernel" and i + 1 < len(args):
        image = args[i + 1]

if image is not None:
    p = Path(image)
    if p.is_file():
        print(f"IMAGE_CONTENT:{p.read_text().strip()}", flush=True)
    else:
        print(f"IMAGE_MISSING:{image}", flush=True)

if mode == "pass":
    print("BOOTING SOMA KERNEL", flush=True)
    print("SERIAL_TEST_PASS", flush=True)
    sys.exit(0)
elif mode == "isa_exit":
    print("BOOTING SOMA KERNEL", flush=True)
    print("SERIAL_TEST_PASS", flush=True)
    sys.exit(33)
elif mode == "panic":
    print("BOOTING SOMA KERNEL", flush=True)
    print("SERIAL_TEST_PASS", flush=True)
    print("KERNEL PANIC: page fault at 0x0", flush=True)
    sys.exit(1)
elif mode == "stderr_diag":
    print("BOOTING SOMA KERNEL", flush=True)
    print("SERIAL_TEST_PASS", flush=True)
    print("qemu: KERNEL PANIC diagnostic on stderr", file=sys.stderr, flush=True)
    sys.exit(0)
elif mode == "missing":
    print("BOOTING SOMA KERNEL", flush=True)
    print("NOTHING INTERESTING HERE", flush=True)
    sys.exit(0)
elif mode == "hang_after_pass":
    print("BOOTING SOMA KERNEL", flush=True)
    print("SERIAL_TEST_PASS", flush=True)
    time.sleep(30)
elif mode == "hang_no_pass":
    print("BOOTING SOMA KERNEL", flush=True)
    time.sleep(30)
elif mode == "hang_after_panic":
    print("BOOTING SOMA KERNEL", flush=True)
    print("Triple fault detected", flush=True)
    time.sleep(30)
"""


class QemuVerifier(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.mock_qemu = self.tmp / "mock-qemu"
        self.mock_qemu.write_text(f"#!{sys.executable}\n{MOCK_QEMU_BODY}")
        os.chmod(self.mock_qemu, 0o755)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_task(self, task_id: str, verify_cfg: dict, workspace=None):
        spec = {
            "id": task_id,
            "kind": "implement",
            "title": f"qemu test {task_id}",
            "prompt": "Boot the kernel and print SERIAL_TEST_PASS.",
            "editable": ["kernel.txt"],
            "verify": verify_cfg,
            "workspace": workspace or {"kernel.txt": "hello-kernel\n"},
            "solution": {"kernel.txt": "fixed-kernel\n"},
        }
        return load_task(write_task(self.tmp / "suite", spec, overwrite=True))

    def test_passing_boot_with_build_and_placeholders(self):
        task = self._make_task(
            "qemu-pass",
            {
                "type": "qemu",
                "build_cmd": [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; Path('{image}').parent.mkdir(parents=True, exist_ok=True); "
                    "Path('{image}').write_text(Path('{work}/kernel.txt').read_text()); print('BUILD_OK')",
                ],
                "image": "target/kernel.elf",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "-no-reboot", "-kernel", "{image}", "--mode", "pass"],
                "expect_serial": ["BOOTING SOMA KERNEL", "SERIAL_TEST_PASS", "IMAGE_CONTENT:fixed-kernel"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task, {"kernel.txt": "fixed-kernel\n"})
        self.assertTrue(res["pass"], res["log"])
        self.assertIsNone(res["failure"])
        self.assertIn("BUILD_OK", res["log"])
        self.assertIn("SERIAL_TEST_PASS", res["log"])
        self.assertEqual(
            res["tests_ok"],
            ["BOOTING SOMA KERNEL", "SERIAL_TEST_PASS", "IMAGE_CONTENT:fixed-kernel"],
        )

    def test_kernel_panic_triggers_test_failed(self):
        task = self._make_task(
            "qemu-panic",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "--mode", "panic"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "test_failed")
        self.assertIn("KERNEL PANIC", res["log"])

    def test_missing_expect_serial_triggers_test_failed(self):
        task = self._make_task(
            "qemu-missing",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "--mode", "missing"],
                "expect_serial": ["BOOTING SOMA KERNEL", "SERIAL_TEST_PASS"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "test_failed")
        self.assertIn("SERIAL_TEST_PASS", res["log"])

    def test_build_command_failure_triggers_compile_error(self):
        task = self._make_task(
            "qemu-build-fail",
            {
                "type": "qemu",
                "build_cmd": f"{sys.executable} -c \"import sys; print('syntax err'); sys.exit(2)\"",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "pass"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "compile_error")
        self.assertIn("syntax err", res["log"])

    def test_timeout_without_expected_marker_is_timeout(self):
        task = self._make_task(
            "qemu-timeout-fail",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "hang_no_pass"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "timeout_s": 0.6,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "timeout")

    def test_timeout_after_expected_marker_passes(self):
        task = self._make_task(
            "qemu-timeout-pass",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "hang_after_pass"],
                "expect_serial": ["BOOTING SOMA KERNEL", "SERIAL_TEST_PASS"],
                "allow_timeout_after_expect": True,
                "require_exit_zero": False,
                "timeout_s": 0.6,
            },
        )
        res = verify.verify(task)
        self.assertTrue(res["pass"], res["log"])
        self.assertIsNone(res["failure"])
        self.assertIn("SERIAL_TEST_PASS", res["log"])

    def test_timeout_after_expected_marker_fails_when_require_exit_zero(self):
        task = self._make_task(
            "qemu-timeout-require-zero",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "hang_after_pass"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "allow_timeout_after_expect": True,
                "require_exit_zero": True,
                "timeout_s": 0.6,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "timeout")

    def test_timeout_after_forbid_serial_is_test_failed(self):
        task = self._make_task(
            "qemu-timeout-panic",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "hang_after_panic"],
                "expect_serial": ["BOOTING SOMA KERNEL"],
                "timeout_s": 0.6,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "test_failed")
        self.assertIn("Triple fault", res["log"])

    def test_isa_debug_exit_respects_require_exit_zero(self):
        task = self._make_task(
            "qemu-isa-exit",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["--mode", "isa_exit"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "require_exit_zero": False,
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertTrue(res["pass"], res["log"])

        task.verify["require_exit_zero"] = True
        res_strict = verify.verify(task)
        self.assertFalse(res_strict["pass"])
        self.assertEqual(res_strict["failure"], "test_failed")

    def test_qemu_stderr_is_not_guest_serial(self):
        task = self._make_task(
            "qemu-stderr-diag",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "--mode", "stderr_diag"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "forbid_serial": ["KERNEL PANIC"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertTrue(res["pass"], res["log"])
        self.assertIn("=== qemu stderr ===", res["log"])

    def test_build_exhausting_timeout_does_not_launch_qemu(self):
        marker = self.tmp / "qemu-ran.txt"
        qemu = self.tmp / "marker-qemu"
        qemu.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n")
        os.chmod(qemu, 0o755)
        task = self._make_task(
            "qemu-build-timeout",
            {
                "type": "qemu",
                "build_cmd": [sys.executable, "-c", "import time; time.sleep(2)"],
                "qemu_bin": str(qemu),
                "qemu_args": ["--mode", "pass"],
                "expect_serial": ["SERIAL_TEST_PASS"],
                "timeout_s": 0.3,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "timeout")
        self.assertFalse(marker.exists())

    def test_sandboxed_qemu_boot(self):
        sb = verify.sandbox("auto")
        if sb["network"] or sb["writes"] != "workdir":
            if os.environ.get("SOMA_EVAL_REQUIRE_SANDBOX") == "1":
                self.fail(f"no full sandbox on this host: {sb}")
            self.skipTest(f"no full sandbox on this host: {sb}")
        task = self._make_task(
            "qemu-sandboxed",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "--mode", "pass"],
                "expect_serial": ["BOOTING SOMA KERNEL", "SERIAL_TEST_PASS"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task, sandbox_cmd=sb["cmd"])
        self.assertTrue(res["pass"], res["log"])

    def test_missing_qemu_bin_returns_infra_error(self):
        task = self._make_task(
            "qemu-missing-bin",
            {
                "type": "qemu",
                "qemu_bin": "nonexistent-qemu-binary-xyz-9999",
                "expect_serial": ["SERIAL_TEST_PASS"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "infra_error")
        self.assertIn("nonexistent-qemu-binary-xyz-9999", res["log"])


if __name__ == "__main__":
    unittest.main()

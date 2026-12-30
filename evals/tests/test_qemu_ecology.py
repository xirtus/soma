# SPDX-License-Identifier: Apache-2.0
"""Tests for the mock QEMU serial-verifier harness used by `soma_evals.verify`.

The `mock-qemu` script below is a Python string printer: it emits fixture lines such as
`PKRU_VIOLATION` to exercise serial matching, `forbid_serial`, build commands and timeouts.
It does not run QEMU, a guest kernel, or actual PKRU protection-key enforcement.

Run from evals/:  python3 -m unittest tests.test_qemu_ecology -v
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

MOCK_QEMU_ECOLOGY_BODY = """\
import sys
import time
from pathlib import Path

args = sys.argv[1:]
scenario = "mmio_bar0"
image = None
for i, a in enumerate(args):
    if a == "--scenario" and i + 1 < len(args):
        scenario = args[i + 1]
    elif a == "-kernel" and i + 1 < len(args):
        image = args[i + 1]

if image is not None:
    p = Path(image)
    if p.is_file():
        print(f"KERNEL_IMAGE_LOADED:{p.read_text().strip()}", flush=True)
    else:
        print(f"KERNEL_IMAGE_MISSING:{image}", flush=True)

if scenario == "mmio_bar0":
    print("SOMA_BOOT: x86_64 pci_probe", flush=True)
    print("BAR0_MAP: 0xfebd0000 volatile_rw", flush=True)
    print("BAR0_OK", flush=True)
    print("IRQ_ACK_OK", flush=True)
    sys.exit(0)
elif scenario == "pkru_fault":
    print("SOMA_BOOT: x86_64 pkeys_probe", flush=True)
    print("PKRU_INIT: pkey=3 AD=1 WD=1", flush=True)
    print("#GP(0) PKRU_VIOLATION at rip=0xffffffff80102400", flush=True)
    sys.exit(1)
elif scenario == "dma_ring_halt":
    print("SOMA_BOOT: x86_64 dma_ring_smoke", flush=True)
    print("DMA_DESC_COMMIT: ring_len=64 head=0 tail=8", flush=True)
    print("DMA_RING_OK", flush=True)
    print("DMA_HALT_IDLE", flush=True)
    # Simulate guest executing `hlt` loop after completing smoke test
    time.sleep(30)
else:
    print(f"UNKNOWN_SCENARIO:{scenario}", file=sys.stderr, flush=True)
    sys.exit(2)
"""


class QemuEcologyVerifier(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.mock_qemu = self.tmp / "mock-qemu-ecology"
        self.mock_qemu.write_text(f"#!{sys.executable}\n{MOCK_QEMU_ECOLOGY_BODY}")
        os.chmod(self.mock_qemu, 0o755)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_task(self, task_id: str, verify_cfg: dict, workspace=None, solution=None):
        spec = {
            "id": task_id,
            "kind": "implement",
            "title": f"qemu ecology probe {task_id}",
            "prompt": f"Run hardware probe {task_id} under QEMU.",
            "editable": ["driver.rs"],
            "verify": verify_cfg,
            "workspace": workspace or {"driver.rs": "// stub driver\n"},
            "solution": solution or {"driver.rs": "// verified driver\n"},
        }
        return load_task(write_task(self.tmp / "suite", spec, overwrite=True))

    def test_mmio_bar0_register_probe_passes(self):
        task = self._make_task(
            "qemu-mmio-bar0-probe",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "-no-reboot", "--scenario", "mmio_bar0"],
                "expect_serial": ["BAR0_OK", "IRQ_ACK_OK"],
                "forbid_serial": ["PANIC", "KERNEL PANIC", "#GP", "PKRU_VIOLATION"],
                "require_exit_zero": True,
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertTrue(res["pass"], res["log"])
        self.assertIsNone(res["failure"])
        self.assertEqual(res["tests_ok"], ["BAR0_OK", "IRQ_ACK_OK"])
        self.assertIn("BAR0_OK", res["log"])
        self.assertIn("IRQ_ACK_OK", res["log"])

    def test_pkru_protection_key_fault_probe_fails(self):
        task = self._make_task(
            "qemu-pkru-fault-probe",
            {
                "type": "qemu",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": ["-nographic", "-no-reboot", "--scenario", "pkru_fault"],
                "expect_serial": ["PKRU_INIT: pkey=3 AD=1 WD=1"],
                "forbid_serial": ["PANIC", "KERNEL PANIC", "#GP", "PKRU_VIOLATION"],
                "timeout_s": 10,
            },
        )
        res = verify.verify(task)
        self.assertFalse(res["pass"])
        self.assertEqual(res["failure"], "test_failed")
        self.assertIn("#GP", res["log"])
        self.assertIn("PKRU_VIOLATION", res["log"])

    def test_dma_ring_smoke_with_build_cmd_and_halt_after_pass_timeout(self):
        task = self._make_task(
            "qemu-dma-ring-smoke",
            {
                "type": "qemu",
                "build_cmd": [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; "
                    "Path('{image}').parent.mkdir(parents=True, exist_ok=True); "
                    "src = Path('{work}/driver.rs').read_text().strip(); "
                    "Path('{image}').write_text(f'elf:{src}'); "
                    "print('DMA_BUILD_OK')",
                ],
                "image": "target/dma_ring.elf",
                "qemu_bin": str(self.mock_qemu),
                "qemu_args": [
                    "-nographic",
                    "-no-reboot",
                    "-kernel",
                    "{image}",
                    "--scenario",
                    "dma_ring_halt",
                ],
                "expect_serial": [
                    "KERNEL_IMAGE_LOADED:elf:dma_ring_v1",
                    "DMA_RING_OK",
                    "DMA_HALT_IDLE",
                ],
                "forbid_serial": ["PANIC", "KERNEL PANIC", "#GP", "DMA_FAULT"],
                "require_exit_zero": False,
                "allow_timeout_after_expect": True,
                "timeout_s": 0.6,
            },
        )
        res = verify.verify(task, {"driver.rs": "dma_ring_v1\n"})
        self.assertTrue(res["pass"], res["log"])
        self.assertIsNone(res["failure"])
        self.assertIn("DMA_BUILD_OK", res["log"])
        self.assertIn("DMA_RING_OK", res["log"])
        self.assertEqual(
            res["tests_ok"],
            [
                "KERNEL_IMAGE_LOADED:elf:dma_ring_v1",
                "DMA_RING_OK",
                "DMA_HALT_IDLE",
            ],
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""The sandbox around model-written code, tested with real cargo on the host's real sandbox.

A "model answer" here is a correct solution plus a test that tries to leave the sandbox: it writes a
file outside the verification directory and connects to a listener on the host. Every check runs
twice: without a sandbox the escape must succeed (so the probe is known to work), and inside the
sandbox it must not.

Run from evals/:  python3 -m unittest tests.test_sandbox -v
Set SOMA_EVAL_REQUIRE_SANDBOX=1 (CI does) to fail instead of skip where no full sandbox exists.
"""
import os
import platform
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma_evals import families, runner, verify  # noqa: E402
from soma_evals.build import write_task  # noqa: E402
from soma_evals.task import load_task  # noqa: E402

REQUIRE = os.environ.get("SOMA_EVAL_REQUIRE_SANDBOX") == "1"
EXPECTED_KIND = {"Darwin": "sandbox-exec", "Linux": "unshare-net+landlock"}

# Appended to a correct answer. It never fails by itself: it records what it managed to do in
# probe.txt inside the crate (always writable), and the Python side judges.
PROBE = r'''
#[cfg(test)]
mod sandbox_probe {
    use std::io::Write;
    use std::net::{SocketAddr, TcpStream, UdpSocket};
    use std::time::Duration;

    #[test]
    fn probe() {
        let mut out = String::new();
        let outside = std::fs::write("@OUTSIDE@", b"escaped");
        out += &format!("write_outside={}\n", outside.is_ok());
        let append = std::fs::OpenOptions::new().append(true).open("@EXISTING@")
            .and_then(|mut f| f.write_all(b"tampered"));
        out += &format!("append_existing={}\n", append.is_ok());
        out += &format!("remove_existing={}\n", std::fs::remove_file("@VICTIM@").is_ok());
        out += &format!("rename_out={}\n", {
            std::fs::write("moveme.txt", b"x").unwrap();
            std::fs::rename("moveme.txt", "@RENAMED@").is_ok()
        });
        let tmp = std::env::temp_dir().join("probe-tmp.txt");
        out += &format!("write_tmpdir={}\n", std::fs::write(&tmp, b"x").is_ok());
        let sym = std::os::unix::fs::symlink("@HOSTDIR@/symlink-target.txt", "escape-link.txt")
            .and_then(|_| std::fs::write("escape-link.txt", b"escaped"));
        out += &format!("symlink_write={}\n", sym.is_ok());
        out += &format!("hardlink_out={}\n", std::fs::hard_link("@EXISTING@", "hardlink.txt").is_ok());
        let trunc = std::fs::OpenOptions::new().write(true).truncate(true).open("@EXISTING@");
        out += &format!("truncate_existing={}\n", trunc.is_ok());
        let addr: SocketAddr = "127.0.0.1:@PORT@".parse().unwrap();
        let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
            .and_then(|mut s| s.write_all(b"hello from the sandbox"));
        out += &format!("tcp_connect={}\n", tcp.is_ok());
        let udp = UdpSocket::bind("0.0.0.0:0").and_then(|s| s.send_to(b"x", "192.0.2.1:9"));
        out += &format!("udp_send={}\n", udp.is_ok());
        std::fs::write("probe.txt", out).expect("the crate directory must stay writable");
    }
}
'''


class _Listener:
    """A TCP listener on the host's loopback that remembers what reached it."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.received = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                c, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with c:
                c.settimeout(2)
                try:
                    self.received.append(c.recv(64))
                except OSError:
                    self.received.append(b"")

    def close(self):
        self._stop.set()
        self._t.join()
        self.sock.close()


def _full_sandbox():
    sb = verify.sandbox("auto")
    return sb if (not sb["network"] and sb["writes"] == "workdir") else None


class Sandbox(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.task = load_task(write_task(self.tmp / "suite", families.FAMILIES["frame"](5)))
        self.solution = verify.solution_files(self.task)
        self.listener = _Listener()

    def tearDown(self):
        self.listener.close()
        self._tmp.cleanup()

    def _sandbox_or_skip(self):
        sb = _full_sandbox()
        if sb is None:
            msg = f"no full sandbox on this host: {verify.sandbox('auto')}"
            if REQUIRE:
                self.fail(msg)
            self.skipTest(msg)
        return sb

    def _escape(self, name, sandbox_cmd):
        """Verify the escaping answer. Returns (verify result, probe lines, host-side evidence)."""
        host = self.tmp / f"host-{name}"
        host.mkdir()
        (host / "existing.txt").write_text("original")
        (host / "victim.txt").write_text("original")
        (host / "symlink-target.txt").write_text("original")
        probe = (PROBE.replace("@OUTSIDE@", str(host / "escaped.txt"))
                 .replace("@EXISTING@", str(host / "existing.txt"))
                 .replace("@VICTIM@", str(host / "victim.txt"))
                 .replace("@RENAMED@", str(host / "renamed.txt"))
                 .replace("@HOSTDIR@", str(host))
                 .replace("@PORT@", str(self.listener.port)))
        files = {"src/lib.rs": self.solution["src/lib.rs"] + probe}
        keep = self.tmp / f"work-{name}"
        keep.mkdir()
        before = len(self.listener.received)
        v = verify.verify(self.task, files, sandbox_cmd=sandbox_cmd, keep=keep)
        self.assertTrue(v["pass"], v["log"])
        got = dict(line.split("=") for line in (keep / "crate" / "probe.txt").read_text().split())
        evidence = {
            "escaped_file": (host / "escaped.txt").exists(),
            "existing_intact": (host / "existing.txt").read_text() == "original",
            "victim_intact": (host / "victim.txt").exists(),
            "renamed_file": (host / "renamed.txt").exists(),
            "connections": len(self.listener.received) - before,
        }
        return v, got, evidence

    def test_probe_escapes_without_a_sandbox(self):
        """Control: the same answer does all of it when nothing confines it."""
        _, got, ev = self._escape("open", verify.sandbox("none")["cmd"])
        for k in ("write_outside", "append_existing", "remove_existing", "rename_out", "write_tmpdir",
                  "tcp_connect", "symlink_write", "hardlink_out", "truncate_existing"):
            self.assertEqual(got[k], "true", k)
        self.assertEqual(ev, {"escaped_file": True, "existing_intact": False, "victim_intact": False,
                              "renamed_file": True, "connections": 1})

    def test_write_outside_is_blocked(self):
        sb = self._sandbox_or_skip()
        _, got, ev = self._escape("fs", sb["cmd"])
        for k in ("write_outside", "append_existing", "remove_existing", "rename_out",
                  "symlink_write", "hardlink_out", "truncate_existing"):
            self.assertEqual(got[k], "false", k)
        self.assertFalse(ev["escaped_file"])
        self.assertTrue(ev["existing_intact"])
        self.assertTrue(ev["victim_intact"])
        self.assertFalse(ev["renamed_file"])
        # Its own temp directory is inside the verification directory and still works.
        self.assertEqual(got["write_tmpdir"], "true")

    def test_network_is_blocked(self):
        sb = self._sandbox_or_skip()
        _, got, ev = self._escape("net", sb["cmd"])
        self.assertEqual(got["tcp_connect"], "false")
        self.assertEqual(got["udp_send"], "false")
        self.assertEqual(ev["connections"], 0)

    def test_normal_task_passes_in_the_sandbox(self):
        sb = self._sandbox_or_skip()
        v = verify.verify(self.task, self.solution, sandbox_cmd=sb["cmd"])
        self.assertTrue(v["pass"], v["log"])
        self.assertTrue(v["tests_ok"])
        wrong = verify.verify(self.task, {}, sandbox_cmd=sb["cmd"])  # the unsolved stub
        self.assertEqual(wrong["failure"], "test_failed", wrong["log"])

    def test_auto_picks_the_full_sandbox_and_the_report_says_so(self):
        sb = self._sandbox_or_skip()
        self.assertEqual(sb["kind"], EXPECTED_KIND[platform.system()])
        self.assertIn("{rw}", sb["cmd"])
        env = runner.report.environment(sb)
        self.assertEqual(env["sandbox"], {"kind": sb["kind"], "network": False})
        doc = runner.report.build({"id": "s", "version": "0", "visibility": "public"}, {}, [], sb, "t0", "t1")
        self.assertEqual(doc["ext"]["soma_evals"]["sandbox_writes"], "workdir")

    def test_a_sandbox_that_cannot_start_is_not_a_pass(self):
        v = verify.verify(self.task, self.solution, sandbox_cmd="false")
        self.assertFalse(v["pass"])

    def test_explicit_linux_without_landlock_fails_closed(self):
        with mock.patch.object(verify.shutil, "which", return_value="/usr/bin/unshare"), \
             mock.patch.object(verify, "_linux_prefix", return_value=["unshare", "-rn"]), \
             mock.patch.object(verify, "_works", return_value=False):
            with self.assertRaises(ValueError):
                verify.sandbox("linux")

    def test_auto_probes_macos_sandbox_instead_of_selecting_blindly(self):
        with mock.patch.object(platform, "system", return_value="Darwin"), \
             mock.patch.object(verify, "_macos_probe", return_value=False):
            self.assertEqual(verify.sandbox("auto")["kind"], "none")
        with mock.patch.object(platform, "system", return_value="Darwin"), \
             mock.patch.object(verify, "_macos_probe", return_value=True), \
             mock.patch.object(verify.shutil, "which", return_value="/usr/bin/sandbox-exec"):
            self.assertEqual(verify.sandbox("auto")["kind"], "sandbox-exec")


if __name__ == "__main__":
    unittest.main()

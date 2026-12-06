# SPDX-License-Identifier: Apache-2.0
"""Deterministic verifiers. A task passes only if a compiler/test run says so."""
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_TEST_OK = re.compile(r"^test (\S+) \.\.\. ok$", re.M)
_KEEP_ENV = ("PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "TMPDIR", "LANG",
             "SSL_CERT_FILE", "USER")


def _env(target_dir):
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    env.update(CARGO_TARGET_DIR=str(target_dir), CARGO_TERM_COLOR="never", CARGO_INCREMENTAL="0",
               CARGO_NET_OFFLINE="true", RUST_BACKTRACE="0")
    return env


def _run(cmd, cwd, env, timeout, sandbox_cmd=None, rw=None):
    if sandbox_cmd:
        # `{rw}` in the sandbox command is the one directory the code under test may write to.
        cmd = [a.replace("{rw}", str(rw)) if rw else a for a in shlex.split(sandbox_cmd)] + cmd
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, text=True, errors="replace", start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out, time.monotonic() - t0, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = p.communicate()
        return -9, out, time.monotonic() - t0, True


def _works(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def sandbox(preset):
    """Resolve a sandbox preset to {kind, network, writes, cmd}.

    `network` is what the code under test can reach. `writes` is where it can write: "workdir"
    (only the verification directory) or "anywhere". `{rw}` in `cmd` stands for that directory.
    """
    here = Path(__file__).resolve().parent
    if preset == "auto":
        import platform
        sysname = platform.system()
        if sysname == "Darwin" and shutil.which("sandbox-exec"):
            preset = "macos"
        elif sysname == "Linux" and shutil.which("unshare") and _works(["unshare", "-rn", "true"]):
            preset = "linux"
        else:
            preset = "none"
    if preset == "macos":
        return {"kind": "sandbox-exec", "network": False, "writes": "workdir",
                "cmd": f"sandbox-exec -D RW={{rw}} -f {shlex.quote(str(here / 'confine.sb'))}"}
    if preset == "linux":
        helper = [sys.executable, str(here / "confine_linux.py")]
        if _works(helper + ["--probe"]):
            return {"kind": "unshare-net+landlock", "network": False, "writes": "workdir",
                    "cmd": "unshare -rn " + " ".join(shlex.quote(a) for a in helper) + " {rw} --"}
        # Kernel without Landlock: the network is still cut, writes are not confined.
        return {"kind": "unshare-net", "network": False, "writes": "anywhere", "cmd": "unshare -rn"}
    if preset == "none":
        return {"kind": "none", "network": True, "writes": "anywhere", "cmd": None}
    raise ValueError(f"unknown sandbox preset {preset}")


def build_tree(task, dest: Path, files=None, with_hidden=True):
    """workspace + model files (+ hidden overlay and appended test modules)."""
    shutil.copytree(task.workspace, dest, ignore=shutil.ignore_patterns("target"))
    for rel, content in (files or {}).items():
        if rel not in task.editable:
            raise ValueError(f"{rel} not editable")
        (dest / rel).write_text(content)
    if not with_hidden:
        return
    overlay = task.hidden / "overlay"
    if overlay.is_dir():
        shutil.copytree(overlay, dest, dirs_exist_ok=True)
    for rel, src in (task.verify.get("append") or {}).items():
        with open(dest / rel, "a") as f:
            f.write("\n" + (task.hidden / src).read_text())


def solution_files(task):
    out = {}
    for rel in task.editable:
        p = task.solution / rel
        if p.is_file():
            out[rel] = p.read_text()
    return out


def verify(task, files=None, sandbox_cmd=None, keep=None):
    """Returns dict(pass, failure, duration_s, tests_ok, log). `files` is the model's patch."""
    v = task.verify
    timeout = float(v.get("timeout_s", 180))
    res = {"pass": False, "failure": None, "duration_s": 0.0, "tests_ok": [], "log": ""}
    if v["type"] == "qemu":
        res.update(failure="unsupported_verifier", log="qemu verifier is specified but not implemented yet")
        return res
    # Resolved, because the macOS sandbox matches real paths and /var is a link to /private/var.
    tmp = (Path(keep) if keep else Path(tempfile.mkdtemp(prefix="soma-eval-"))).resolve()
    try:
        tree = tmp / "crate"
        build_tree(task, tree, files)
        env = _env(tmp / "target")
        # Compiler, linker and tests get a temp directory inside the only place they may write.
        (tmp / "tmp").mkdir(exist_ok=True)
        env["TMPDIR"] = str(tmp / "tmp")
        extra = list(v.get("cargo_args", []))
        if v["type"] == "cargo_check":
            steps = [("compile_error", ["cargo", "check", "--offline", "--all-targets"] + extra)]
        else:
            steps = [("compile_error", ["cargo", "test", "--offline", "--no-run"] + extra),
                     ("test_failed", ["cargo", "test", "--offline"] + extra + ["--", "--test-threads=1"])]
        log = ""
        for failure, cmd in steps:
            left = timeout - res["duration_s"]
            rc, out, dt, timed_out = _run(cmd, tree, env, max(left, 1), sandbox_cmd, rw=tmp)
            res["duration_s"] = round(res["duration_s"] + dt, 3)
            log = out
            if timed_out:
                res.update(failure="timeout", log=out[-4000:])
                return res
            if rc != 0:
                res.update(failure=failure, log=out[-4000:])
                return res
        res["tests_ok"] = sorted(set(_TEST_OK.findall(log)))
        missing = [t for t in v.get("expect_tests", []) if t not in res["tests_ok"]]
        if missing:
            # Tests that must have run did not (e.g. the patch cfg'd them away).
            res.update(failure="test_failed", log=f"expected tests did not run: {missing[:10]}\n" + log[-3000:])
            return res
        res.update({"pass": True, "log": log[-1500:]})
        return res
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

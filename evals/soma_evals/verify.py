# SPDX-License-Identifier: Apache-2.0
"""Deterministic verifiers. A task passes only if a compiler/test run says so."""
import json
import os
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .task import safe_rel

_TEST_RESULT_OK = re.compile(
    r"^test result: ok\. ([1-9]\d*) passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out", re.M
)
_KEEP_ENV = ("PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "TMPDIR", "LANG",
             "SSL_CERT_FILE", "USER")
_DEFAULT_QEMU_ARGS = ("-nographic", "-no-reboot")
_DEFAULT_FORBID_SERIAL = ("PANIC", "KERNEL PANIC", "Triple fault")
_SANDBOX_FAILURE_CODES = (71, 125)


def _env(target_dir):
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    env.update(CARGO_TARGET_DIR=str(target_dir), CARGO_TERM_COLOR="never", CARGO_INCREMENTAL="0",
               CARGO_NET_OFFLINE="true", RUST_BACKTRACE="0")
    return env


def _prepare(cmd, sandbox_cmd, rw, env, hidden=None):
    if not sandbox_cmd:
        return list(cmd)
    home = env.get("HOME") or "/nonexistent-soma-home"
    values = {
        "rw": str(rw) if rw else "/nonexistent-soma-rw",
        "hidden": str(hidden) if hidden else "/nonexistent-soma-hidden",
        "home": home,
        "cargo_home": env.get("CARGO_HOME") or str(Path(home) / ".cargo"),
        "rustup_home": env.get("RUSTUP_HOME") or str(Path(home) / ".rustup"),
    }
    wrapped = []
    for a in shlex.split(sandbox_cmd):
        for key, val in values.items():
            a = a.replace("{" + key + "}", val)
        wrapped.append(a)
    return wrapped + list(cmd)


def _exec(cmd, cwd, env, timeout, merge_stderr=True):
    """Run cmd with a bounded output drain. A timed-out process group is killed, and a
    setsid() grandchild holding stdout open cannot hang the caller forever."""
    t0 = time.monotonic()
    stderr_target = subprocess.STDOUT if merge_stderr else subprocess.PIPE
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=stderr_target,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    sel = selectors.DefaultSelector()
    streams = [p.stdout] + ([p.stderr] if p.stderr is not None else [])
    for s in streams:
        os.set_blocking(s.fileno(), False)
        sel.register(s, selectors.EVENT_READ, "out" if s is p.stdout else "err")
    chunks = {"out": [], "err": []}
    totals = {"out": 0, "err": 0}
    cap = 4 * 1024 * 1024
    open_count = len(streams)
    deadline = t0 + max(0.0, timeout)
    timed_out = False

    def pump(wait):
        nonlocal open_count
        events = sel.select(wait) if open_count else []
        for key, _ in events:
            stream = key.fileobj
            try:
                data = os.read(key.fd, 65536)
            except (BlockingIOError, InterruptedError):
                continue
            except (OSError, ValueError):
                data = b""
            if not data:
                try:
                    sel.unregister(stream)
                except Exception:
                    pass
                open_count -= 1
                continue
            kind = key.data
            if totals[kind] < cap:
                piece = data[:cap - totals[kind]]
                chunks[kind].append(piece)
                totals[kind] += len(piece)

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if p.poll() is None:
                timed_out = True
                break
            # The direct child exited, but a grandchild may still hold a pipe open.
            pump(0.05)
            if open_count == 0 or time.monotonic() > deadline + 0.5:
                break
            continue
        if open_count:
            pump(min(remaining, 0.05))
        else:
            if p.poll() is not None:
                break
            time.sleep(min(remaining, 0.01))
        if p.poll() is not None and open_count == 0:
            break

    rc = p.poll()
    if timed_out:
        for killer in (lambda: os.killpg(p.pid, signal.SIGKILL), lambda: p.kill()):
            try:
                killer()
            except (ProcessLookupError, PermissionError, OSError):
                pass
        kill_deadline = time.monotonic() + 0.5
        while open_count and time.monotonic() < kill_deadline:
            pump(0.05)
        rc = -9
    else:
        try:
            p.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        if p.returncode is not None:
            rc = p.returncode

    for s in streams:
        try:
            sel.unregister(s)
        except Exception:
            pass
        try:
            s.close()
        except Exception:
            pass
    sel.close()
    try:
        p.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    out = b"".join(chunks["out"]).decode("utf-8", "replace")
    err = b"".join(chunks["err"]).decode("utf-8", "replace")
    return (rc if rc is not None else -9), out, err, time.monotonic() - t0, timed_out


def _run(cmd, cwd, env, timeout, sandbox_cmd=None, rw=None, hidden=None):
    full = _prepare(cmd, sandbox_cmd, rw, env, hidden)
    rc, out, _err, dt, timed_out = _exec(full, cwd, env, timeout, merge_stderr=True)
    return rc, out, dt, timed_out


def _run_split(cmd, cwd, env, timeout, sandbox_cmd=None, rw=None, hidden=None):
    full = _prepare(cmd, sandbox_cmd, rw, env, hidden)
    return _exec(full, cwd, env, timeout, merge_stderr=False)


def _works(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _macos_probe(here: Path) -> bool:
    if not shutil.which("sandbox-exec"):
        return False
    cmd = ["sandbox-exec",
           "-D", "RW=/tmp", "-D", "HIDDEN=/nonexistent-soma-hidden",
           "-D", "HOME=/nonexistent-soma-home", "-D", "CARGO_HOME=/nonexistent-soma-cargo-home",
           "-D", "RUSTUP_HOME=/nonexistent-soma-rustup-home",
           "-f", str(here / "confine.sb"), "/usr/bin/true"]
    return _works(cmd)


def _linux_prefix():
    """Best available unshare namespace set, or None when unshare is unusable."""
    if not shutil.which("unshare"):
        return None
    for ns in (["unshare", "-rn", "-p", "-i", "-m", "--fork", "--mount-proc"],
               ["unshare", "-rn"]):
        if _works(ns + ["true"]):
            return ns
    return None


def sandbox(preset):
    """Resolve a sandbox preset to {kind, network, writes, cmd}.

    `network` is what the code under test can reach. `writes` is where it can write: "workdir"
    (only the verification directory) or "anywhere". `{rw}` in `cmd` stands for that directory.
    Explicit Linux confinement fails closed unless Landlock ABI >= 3 is available.
    """
    here = Path(__file__).resolve().parent
    if preset == "auto":
        import platform
        sysname = platform.system()
        if sysname == "Darwin" and _macos_probe(here):
            preset = "macos"
        elif sysname == "Linux":
            prefix = _linux_prefix()
            helper = [sys.executable, str(here / "confine_linux.py")]
            if prefix is None:
                preset = "none"
            elif _works(helper + ["--probe"]):
                preset = "linux"
            else:
                preset = "linux-net"
        else:
            preset = "none"
    if preset == "macos":
        if not shutil.which("sandbox-exec"):
            raise ValueError("--sandbox macos: sandbox-exec is not installed")
        return {"kind": "sandbox-exec", "network": False, "writes": "workdir",
                "cmd": (f"sandbox-exec -D RW={{rw}} -D HIDDEN={{hidden}} -D HOME={{home}} "
                        f"-D CARGO_HOME={{cargo_home}} -D RUSTUP_HOME={{rustup_home}} "
                        f"-f {shlex.quote(str(here / 'confine.sb'))}")}
    helper = [sys.executable, str(here / "confine_linux.py")]
    if preset == "linux":
        prefix = _linux_prefix()
        if prefix is None:
            raise ValueError("--sandbox linux: unshare is not available")
        if not _works(helper + ["--probe"]):
            raise ValueError("--sandbox linux requires Landlock ABI >= 3 (TRUNCATE)")
        cmd = " ".join(shlex.quote(a) for a in prefix) + " " + \
              " ".join(shlex.quote(a) for a in helper) + " {rw} --"
        return {"kind": "unshare-net+landlock", "network": False, "writes": "workdir", "cmd": cmd}
    if preset == "linux-net":
        prefix = _linux_prefix() or ["unshare", "-rn"]
        return {"kind": "unshare-net", "network": False, "writes": "anywhere",
                "cmd": " ".join(shlex.quote(a) for a in prefix)}
    if preset == "none":
        return {"kind": "none", "network": True, "writes": "anywhere", "cmd": None}
    raise ValueError(f"unknown sandbox preset {preset}")


def build_tree(task, dest: Path, files=None, with_hidden=True):
    """workspace + model files (+ hidden overlay and appended test modules)."""
    for p in task.workspace.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"symlink in task workspace: {p.relative_to(task.workspace).as_posix()}")
    shutil.copytree(task.workspace, dest, ignore=shutil.ignore_patterns("target"))
    for rel, content in (files or {}).items():
        if rel not in task.editable:
            raise ValueError(f"{rel} not editable")
        if not safe_rel(rel):
            raise ValueError(f"unsafe path {rel!r}")
        (dest / rel).write_text(content)
    if not with_hidden:
        return
    overlay = task.hidden / "overlay"
    if overlay.is_dir():
        for p in overlay.rglob("*"):
            if p.is_symlink():
                raise ValueError(f"symlink in hidden overlay: {p.relative_to(overlay).as_posix()}")
        shutil.copytree(overlay, dest, dirs_exist_ok=True)
    for rel, src in (task.verify.get("append") or {}).items():
        if rel not in task.editable:
            raise ValueError(f"verify.append target {rel} is not editable")
        if not safe_rel(rel) or not safe_rel(src):
            raise ValueError(f"unsafe verify.append path: {rel!r} -> {src!r}")
        hidden_file = task.hidden / src
        if not hidden_file.is_file():
            raise ValueError(f"verify.append source hidden/{src} does not exist")
        # A boundary item keeps a dangling outer attribute at the end of model code from
        # attaching itself to (and disabling) the appended hidden test module.
        body = (dest / rel).read_text().rstrip("\n") + \
            "\n\n#[allow(dead_code)]\nconst _SOMA_EVAL_HIDDEN_BOUNDARY: () = ();\n\n" + hidden_file.read_text()
        (dest / rel).write_text(body)


def solution_files(task):
    out = {}
    for rel in task.editable:
        p = task.solution / rel
        if p.is_file():
            out[rel] = p.read_text()
    return out


def _resolve_bin(name):
    if not name:
        return None
    p = Path(name)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p)
    return shutil.which(name)


def _expand_args(args, work: Path, image_path):
    work_s = str(work)
    image_s = str(image_path) if image_path is not None else ""
    return [str(a).replace("{work}", work_s).replace("{image}", image_s) for a in args]


def _combine_qemu_log(build_log, serial_out, qemu_err=""):
    parts = []
    if build_log:
        parts.append(f"=== build ===\n{build_log.rstrip()}")
    if serial_out:
        parts.append(f"=== serial ===\n{serial_out.rstrip()}")
    if qemu_err:
        parts.append(f"=== qemu stderr ===\n{qemu_err.rstrip()}")
    return "\n".join(parts)


def _sandbox_failed(rc):
    return rc in _SANDBOX_FAILURE_CODES


def _verify_qemu(v, tree: Path, env, timeout: float, sandbox_cmd, rw: Path, res: dict, hidden=None):
    image = v.get("image")
    image_path = (tree / image) if image else None
    build_log = ""
    build_cmd = v.get("build_cmd")
    if build_cmd:
        cmd = shlex.split(build_cmd) if isinstance(build_cmd, str) else list(build_cmd)
        cmd = _expand_args(cmd, tree, image_path)
        left = timeout - res["duration_s"]
        if left <= 0:
            res.update(failure="timeout", log="verification timeout exhausted before build_cmd")
            return res
        try:
            rc, out, err, dt, timed_out = _run_split(cmd, tree, env, left, sandbox_cmd, rw=rw, hidden=hidden)
        except OSError as e:
            res.update(failure="infra_error", log=f"build_cmd failed to start: {e}")
            return res
        res["duration_s"] = round(res["duration_s"] + dt, 3)
        build_log = out + err
        if _sandbox_failed(rc):
            res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n{build_log[-3500:]}")
            return res
        if timed_out:
            res.update(failure="timeout", log=f"=== build (timeout) ===\n{build_log[-4000:]}")
            return res
        if rc != 0:
            res.update(failure="compile_error", log=f"=== build (exit {rc}) ===\n{build_log[-4000:]}")
            return res

    qemu_bin = str(v.get("qemu_bin", "qemu-system-x86_64"))
    resolved_qemu = _resolve_bin(qemu_bin)
    if not resolved_qemu:
        msg = f"qemu binary not found or not executable: {qemu_bin}"
        combined = _combine_qemu_log(build_log, "")
        res.update(failure="infra_error", log=f"{msg}\n{combined[-3500:]}" if combined else msg)
        return res

    raw_args = v.get("qemu_args")
    qemu_args = list(_DEFAULT_QEMU_ARGS) if raw_args is None else list(raw_args)
    qemu_cmd = [resolved_qemu] + _expand_args(qemu_args, tree, image_path)
    left = timeout - res["duration_s"]
    if left <= 0:
        combined = _combine_qemu_log(build_log, "")
        res.update(failure="timeout", log=f"verification timeout exhausted before qemu\n{combined[-3500:]}")
        return res
    try:
        rc, serial_out, qemu_err, dt, timed_out = _run_split(qemu_cmd, tree, env, left, sandbox_cmd,
                                                             rw=rw, hidden=hidden)
    except OSError as e:
        res.update(failure="infra_error", log=f"qemu failed to start: {e}")
        return res
    res["duration_s"] = round(res["duration_s"] + dt, 3)

    combined_log = _combine_qemu_log(build_log, serial_out, qemu_err)
    if _sandbox_failed(rc):
        res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n{combined_log[-3500:]}")
        return res
    expect_serial = list(v.get("expect_serial", []))
    forbid_serial = list(_DEFAULT_FORBID_SERIAL) if "forbid_serial" not in v else list(v["forbid_serial"])
    require_exit_zero = bool(v.get("require_exit_zero", True))
    allow_timeout_after_expect = bool(v.get("allow_timeout_after_expect", False))

    forbid_hits = [s for s in forbid_serial if s in serial_out]
    matched_expect = [s for s in expect_serial if s in serial_out]
    missing_expect = [s for s in expect_serial if s not in serial_out]
    res["tests_ok"] = matched_expect

    if forbid_hits:
        res.update(failure="test_failed",
                   log=f"forbidden serial output matched: {forbid_hits[:10]}\n{combined_log[-3500:]}")
        return res
    if timed_out:
        if allow_timeout_after_expect and expect_serial and not missing_expect and not require_exit_zero:
            res.update({"pass": True, "log": combined_log[-4000:]})
            return res
        res.update(failure="timeout",
                   log=f"qemu timed out (missing expected: {missing_expect[:10]})\n{combined_log[-3500:]}")
        return res
    if require_exit_zero and rc != 0:
        res.update(failure="test_failed",
                   log=f"qemu exited with status {rc}\n{combined_log[-3500:]}")
        return res
    if missing_expect:
        res.update(failure="test_failed",
                   log=f"expected serial output missing: {missing_expect[:10]}\n{combined_log[-3500:]}")
        return res
    res.update({"pass": True, "log": combined_log[-4000:]})
    return res


def _cargo_test_executables(out: str):
    bins = []
    seen = set()
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        if exe and exe not in seen:
            seen.add(exe)
            bins.append(exe)
    return bins


def _list_tests(bin_path, cwd, env, timeout, sandbox_cmd, rw, hidden):
    rc, out, dt, timed_out = _run([bin_path, "--list"], cwd, env, timeout, sandbox_cmd, rw=rw, hidden=hidden)
    names = []
    for line in out.splitlines():
        if line.endswith(": test"):
            names.append(line[:-len(": test")].strip())
    return rc, out, names, dt, timed_out


def _verify_cargo_tests(v, tree, env, timeout, sandbox_cmd, rw, hidden, res):
    extra = list(v.get("cargo_args", []))
    compile_cmd = ["cargo", "test", "--offline", "--no-run", "--message-format=json"] + extra
    left = timeout - res["duration_s"]
    if left <= 0:
        res.update(failure="timeout", log="verification timeout exhausted before compilation")
        return res
    rc, out, dt, timed_out = _run(compile_cmd, tree, env, left, sandbox_cmd, rw=rw, hidden=hidden)
    res["duration_s"] = round(res["duration_s"] + dt, 3)
    if _sandbox_failed(rc):
        res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n" + out[-4000:])
        return res
    if timed_out:
        res.update(failure="timeout", log=out[-4000:])
        return res
    if rc != 0:
        res.update(failure="compile_error", log=out[-4000:])
        return res

    bins = _cargo_test_executables(out)
    if not bins:
        res.update(failure="test_failed", log="cargo built no test executables\n" + out[-3000:])
        return res

    listed = {}
    log_parts = []
    for bin_path in bins:
        left = timeout - res["duration_s"]
        if left <= 0:
            res.update(failure="timeout", log="verification timeout exhausted while listing tests")
            return res
        rc, lout, names, dt, timed_out = _list_tests(bin_path, tree, env, left, sandbox_cmd, rw, hidden)
        res["duration_s"] = round(res["duration_s"] + dt, 3)
        log_parts.append(lout)
        if _sandbox_failed(rc):
            res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n{lout[-3500:]}")
            return res
        if timed_out:
            res.update(failure="timeout", log=lout[-4000:])
            return res
        if rc != 0:
            res.update(failure="test_failed", log=f"test binary --list failed (exit {rc})\n{lout[-3500:]}")
            return res
        for name in names:
            listed.setdefault(name, []).append(bin_path)

    expected = list(v.get("expect_tests", []))
    missing = [t for t in expected if t not in listed]
    if missing:
        res.update(failure="test_failed",
                   log=f"expected tests did not run: {missing[:10]}\n" + "\n".join(log_parts)[-3000:])
        return res

    # Run every test binary once to catch failures in tests outside expect_tests.
    for bin_path in bins:
        left = timeout - res["duration_s"]
        if left <= 0:
            res.update(failure="timeout", log="verification timeout exhausted while running tests")
            return res
        rc, tout, dt, timed_out = _run([bin_path, "--test-threads=1"], tree, env, left,
                                       sandbox_cmd, rw=rw, hidden=hidden)
        res["duration_s"] = round(res["duration_s"] + dt, 3)
        log_parts.append(tout)
        if _sandbox_failed(rc):
            res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n{tout[-3500:]}")
            return res
        if timed_out:
            res.update(failure="timeout", log=tout[-4000:])
            return res
        if rc != 0:
            res.update(failure="test_failed", log=tout[-4000:])
            return res

    # Then execute every expected test by exact name. A process that only forges a
    # "test <name> ... ok" line and exits 0 has no libtest summary and does not pass.
    for name in expected:
        for bin_path in listed[name]:
            left = timeout - res["duration_s"]
            if left <= 0:
                res.update(failure="timeout", log="verification timeout exhausted while running expected tests")
                return res
            rc, tout, dt, timed_out = _run([bin_path, "--exact", name, "--test-threads=1"], tree, env, left,
                                           sandbox_cmd, rw=rw, hidden=hidden)
            res["duration_s"] = round(res["duration_s"] + dt, 3)
            if _sandbox_failed(rc):
                res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n{tout[-3500:]}")
                return res
            if timed_out:
                res.update(failure="timeout", log=f"expected test timed out: {name}\n{tout[-3500:]}")
                return res
            ok_line = f"test {name} ... ok"
            if rc != 0 or ok_line not in tout or not _TEST_RESULT_OK.search(tout):
                res.update(failure="test_failed",
                           log=f"expected test did not pass cleanly: {name} (exit {rc})\n{tout[-3500:]}")
                return res

    res["tests_ok"] = sorted(listed)
    res.update({"pass": True, "log": "\n".join(log_parts)[-1500:]})
    return res


def verify(task, files=None, sandbox_cmd=None, keep=None):
    """Returns dict(pass, failure, duration_s, tests_ok, log). `files` is the model's patch."""
    v = task.verify
    timeout = float(v.get("timeout_s", 180))
    res = {"pass": False, "failure": None, "duration_s": 0.0, "tests_ok": [], "log": ""}
    # Resolved, because the macOS sandbox matches real paths and /var is a link to /private/var.
    tmp = (Path(keep) if keep else Path(tempfile.mkdtemp(prefix="soma-eval-"))).resolve()
    try:
        tree = tmp / "crate"
        build_tree(task, tree, files)
        hidden = task.hidden.resolve()
        env = _env(tree / "target" if v["type"] == "qemu" else tmp / "target")
        # Compiler, linker and tests get a temp directory inside the only place they may write.
        (tmp / "tmp").mkdir(exist_ok=True)
        env["TMPDIR"] = str(tmp / "tmp")
        if v["type"] == "qemu":
            return _verify_qemu(v, tree, env, timeout, sandbox_cmd, tmp, res, hidden=hidden)
        extra = list(v.get("cargo_args", []))
        if v["type"] == "cargo_check":
            cmd = ["cargo", "check", "--offline", "--all-targets"] + extra
            left = timeout - res["duration_s"]
            if left <= 0:
                res.update(failure="timeout", log="verification timeout exhausted before compilation")
                return res
            rc, out, dt, timed_out = _run(cmd, tree, env, left, sandbox_cmd, rw=tmp, hidden=hidden)
            res["duration_s"] = round(res["duration_s"] + dt, 3)
            if _sandbox_failed(rc):
                res.update(failure="infra_error", log=f"sandbox failed to start (exit {rc})\n" + out[-3500:])
                return res
            if timed_out:
                res.update(failure="timeout", log=out[-4000:])
                return res
            if rc != 0:
                res.update(failure="compile_error", log=out[-4000:])
                return res
            res.update({"pass": True, "log": out[-1500:]})
            return res
        return _verify_cargo_tests(v, tree, env, timeout, sandbox_cmd, tmp, hidden, res)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

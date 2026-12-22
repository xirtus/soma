"""End-to-end tests for macq on Linux: python3 -m pytest tools/macq/tests -q"""
import json
import os
import subprocess
import sys
import time

import pytest

# This is an end-to-end suite for the Linux scheduler: it relies on /proc,
# Linux memory accounting and the fake-memory test hooks in macq.  Keep the
# tests running on Linux and skip the module on platforms where those
# facilities do not exist instead of reporting platform failures as code
# regressions.
pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="macq end-to-end suite requires Linux (/proc + Linux memory hooks)",
)

MACQ = os.path.join(os.path.dirname(__file__), "..", "macq")


def sh(*args, cwd=None):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def env(tmp_path):
    remote = tmp_path / "remote.git"
    sh("git", "init", "-q", "--bare", str(remote))
    seed = tmp_path / "seed"
    sh("git", "init", "-q", str(seed))
    (seed / "README").write_text("x\n")
    sh("git", "-C", str(seed), "add", ".")
    sh("git", "-C", str(seed), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    sh("git", "-C", str(seed), "push", "-q", str(remote), "HEAD:refs/heads/pr-branch")
    repo = tmp_path / "repo"
    sh("git", "clone", "-q", str(remote), str(repo))
    e = dict(os.environ, MACQ_HOME=str(tmp_path / "home"), MACQ_POLL="0.2", MACQ_IDLE_POLL="0.2",
             MACQ_FAKE_AVAIL_GIB="8")
    return {"tmp": tmp_path, "remote": remote, "repo": repo, "env": e}


def macq(env, *args, check=True, timeout=60):
    r = subprocess.run([sys.executable, MACQ] + list(args), env=env["env"], capture_output=True,
                       text=True, timeout=timeout)
    if check and r.returncode:
        raise AssertionError(r.stdout + r.stderr)
    return r


def job(env, name, body, **meta):
    meta.setdefault("repo", str(env["repo"]))
    meta.setdefault("branch", "pr-branch")
    head = "".join("# macq: %s=%s\n" % kv for kv in dict(name=name, **meta).items())
    path = env["tmp"] / (name + ".sh")
    path.write_text(head + body)
    return str(path)


def state(env, jid):
    return json.load(open(os.path.join(env["env"]["MACQ_HOME"], "state", jid + ".json")))


def remote_file(env, path):
    return sh("git", "--git-dir", str(env["remote"]), "show", "pr-branch:" + path)


def test_job_runs_and_pushes_results(env):
    jid = macq(env, "add", job(env, "bench", 'echo "tok/s 42" > "$MACQ_OUT/RESULTS.md"\n')).stdout.strip()
    macq(env, "run", "--once")
    st = state(env, jid)
    assert st["status"] == "done", st
    assert remote_file(env, "docs/macq/bench/RESULTS.md") == "tok/s 42"
    assert "Result: **ok**" in remote_file(env, "docs/macq/bench/MACQ_RUN.md")


def test_jobs_run_one_at_a_time_in_order(env):
    stamp = env["tmp"] / "stamps"
    body = 'echo "start $MACQ_NAME $(date +%%s.%%N)" >> %s; sleep 0.5; echo "end $MACQ_NAME" >> %s\n' % (stamp, stamp)
    for n in ("a", "b", "c"):
        macq(env, "add", job(env, n, body, results="docs/" + n))
        time.sleep(1.1)  # distinct timestamps
    macq(env, "run", "--once")
    lines = [l.split()[0] + l.split()[1] for l in stamp.read_text().splitlines()]
    assert lines == ["starta", "enda", "startb", "endb", "startc", "endc"]


def test_failed_job_still_reports(env):
    jid = macq(env, "add", job(env, "boom", "echo nope; exit 3\n")).stdout.strip()
    macq(env, "run", "--once")
    st = state(env, jid)
    assert st["status"] == "failed" and "exit 3" in st["reason"]
    assert "FAILED (exit 3)" in remote_file(env, "docs/macq/boom/MACQ_RUN.md")


def test_swap_storm_kills_job(env):
    swap = env["tmp"] / "swap"
    swap.write_text("0")
    env["env"]["MACQ_FAKE_SWAP_FILE"] = str(swap)
    body = "sleep 0.5; echo 6 > %s; sleep 30\n" % swap
    jid = macq(env, "add", job(env, "hog", body, swap_storm_gib="4")).stdout.strip()
    t = time.time()
    macq(env, "run", "--once")
    assert time.time() - t < 25
    st = state(env, jid)
    assert st["status"] == "failed" and "swap storm" in st["reason"], st


def test_waits_for_free_memory(env):
    env["env"]["MACQ_FAKE_AVAIL_GIB"] = "1"
    jid = macq(env, "add", job(env, "big", "echo hi\n")).stdout.strip()
    w = subprocess.Popen([sys.executable, MACQ, "run", "--once"], env=env["env"])
    time.sleep(2)
    assert state(env, jid)["status"] == "waiting"
    w.terminate()
    w.wait()


def test_resumes_after_reboot(env):
    jid = macq(env, "add", job(env, "cut", 'echo done > "$MACQ_OUT/r.txt"\n')).stdout.strip()
    st = state(env, jid)
    st.update(status="running", attempts=1)  # as if the Mac rebooted mid-run
    path = os.path.join(env["env"]["MACQ_HOME"], "state", jid + ".json")
    json.dump(st, open(path, "w"))
    macq(env, "run", "--once")
    st = state(env, jid)
    assert st["status"] == "done" and st["attempts"] == 2
    assert remote_file(env, "docs/macq/cut/r.txt") == "done"


def test_lock_serialises_with_queue(env):
    out = macq(env, "lock", "--", "sh", "-c", "echo locked-ok").stdout
    assert "locked-ok" in out


def test_push_survives_concurrent_commit(env):
    # another thread pushes to the PR branch while the job runs
    other = env["tmp"] / "other"
    sh("git", "clone", "-q", "-b", "pr-branch", str(env["remote"]), str(other))
    body = ('cd %s && echo y > code.rs && git add code.rs && git -c user.name=o -c user.email=o@o '
            'commit -qm other && git push -q origin pr-branch\necho r > "$MACQ_OUT/r.txt"\n') % other
    jid = macq(env, "add", job(env, "race", body)).stdout.strip()
    macq(env, "run", "--once")
    assert state(env, jid)["status"] == "done"
    assert remote_file(env, "code.rs") == "y"
    assert remote_file(env, "docs/macq/race/r.txt") == "r"


def test_cancel_while_waiting_never_runs(env):
    env["env"]["MACQ_FAKE_AVAIL_GIB"] = "1"
    marker = env["tmp"] / "ran"
    jid = macq(env, "add", job(env, "nope", "touch %s\n" % marker)).stdout.strip()
    w = subprocess.Popen([sys.executable, MACQ, "run", "--once"], env=env["env"])
    time.sleep(1.5)
    macq(env, "cancel", "nope")
    env["env"]["MACQ_FAKE_AVAIL_GIB"] = "8"
    w.wait(timeout=20)
    assert state(env, jid)["status"] == "cancelled"
    assert not marker.exists()


def test_retry_starts_with_empty_out(env):
    body = 'if [ -f %s ]; then echo second > "$MACQ_OUT/b.txt"; else touch %s; echo first > "$MACQ_OUT/a.txt"; fi\n' % (
        env["tmp"] / "flag", env["tmp"] / "flag")
    jid = macq(env, "add", job(env, "twice", body, branch="")).stdout.strip()
    macq(env, "run", "--once")
    macq(env, "retry", "twice")
    macq(env, "run", "--once")
    out = os.path.join(env["env"]["MACQ_HOME"], "out", jid)
    assert sorted(os.listdir(out)) == ["MACQ_RUN.md", "b.txt", "macq.log"]


def test_worker_stop_takes_job_down(env):
    pidfile = env["tmp"] / "jobpid"
    jid = macq(env, "add", job(env, "long", "echo $$ > %s; sleep 60\n" % pidfile)).stdout.strip()
    w = subprocess.Popen([sys.executable, MACQ, "run"], env=env["env"])
    for _ in range(50):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.2)
    w.terminate()
    w.wait(timeout=30)
    pid = int(pidfile.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    # a fresh worker requeues and reruns it rather than doubling up
    assert state(env, jid)["status"] == "running"


def test_big_job_steps_aside_for_smaller_ones(env):
    env["env"].update(MACQ_FAKE_AVAIL_GIB="4", MACQ_DEFER_AFTER_MIN="0.02", MACQ_DEFER_FOR_MIN="60")
    big = macq(env, "add", job(env, "big", "echo big\n", min_free_gib="8", branch="")).stdout.strip()
    time.sleep(1.1)
    small = macq(env, "add", job(env, "small", "echo small\n", min_free_gib="2", branch="")).stdout.strip()
    macq(env, "run", "--once")
    assert state(env, small)["status"] == "done"
    st = state(env, big)
    assert st["status"] == "pending" and "deferred" in st["reason"]


def test_lone_big_job_keeps_waiting(env):
    env["env"].update(MACQ_FAKE_AVAIL_GIB="4", MACQ_DEFER_AFTER_MIN="0.01")
    big = macq(env, "add", job(env, "big", "echo big\n", min_free_gib="8", branch="")).stdout.strip()
    w = subprocess.Popen([sys.executable, MACQ, "run", "--once"], env=env["env"])
    time.sleep(2.5)
    assert state(env, big)["status"] == "waiting"
    w.terminate()
    w.wait()


def test_scratch_is_deleted_after_push(env):
    scratch = env["tmp"] / "runs" / "big-stage"
    scratch.mkdir(parents=True)
    (scratch / "weights.bin").write_bytes(b"x" * 100000)
    path = job(env, "withscratch", 'echo ok > "$MACQ_OUT/R.md"\n')
    with open(path) as f:
        body = f.read()
    with open(path, "w") as f:
        f.write("# macq: scratch=%s\n" % scratch + body)
    jid = macq(env, "add", path).stdout.strip()
    macq(env, "run", "--once")
    st = state(env, jid)
    assert st["status"] == "done", st
    assert remote_file(env, "docs/macq/withscratch/R.md") == "ok"
    assert not scratch.exists()
    assert st["freed_bytes"] >= 100000
    # the pushed copy of the results is gone too
    assert not os.path.exists(os.path.join(env["env"]["MACQ_HOME"], "out", jid))


def test_clean_runs_while_paused_and_removes_worktree(env):
    junk = env["tmp"] / "fnords-run"
    (junk / "stages").mkdir(parents=True)
    (junk / "stages" / "a.safetensors").write_bytes(b"y" * 5000)
    wt = env["tmp"] / "linked-wt"
    sh("git", "-C", str(env["repo"]), "worktree", "add", "-q", "--detach", str(wt), "origin/pr-branch")
    normal = macq(env, "add", job(env, "heavy", "true\n")).stdout.strip()
    macq(env, "pause")
    e = dict(env["env"], HOME=str(env["tmp"]))  # worktree must sit under the home folder
    r = subprocess.run([sys.executable, MACQ, "clean", "--front", str(junk), str(wt)], env=e,
                       capture_output=True, text=True, check=True)
    cid = r.stdout.strip()
    subprocess.run([sys.executable, MACQ, "run", "--once"], env=e, capture_output=True,
                   text=True, timeout=60, check=True)
    assert state(env, cid)["status"] == "done"
    assert not junk.exists() and not wt.exists()
    assert str(wt) not in sh("git", "-C", str(env["repo"]), "worktree", "list")
    assert state(env, normal)["status"] == "pending"  # paused queue still holds normal jobs


def test_clean_refuses_unsafe_paths(env):
    for bad in (str(env["repo"]), "/tmp", "/etc/hosts", os.path.expanduser("~")):
        r = macq(env, "clean", bad, check=False)
        assert r.returncode != 0 and "refusing" in r.stderr, (bad, r.stderr)


def test_clean_keeps_dirty_worktree_without_force(env):
    wt = env["tmp"] / "dirty-wt"
    sh("git", "-C", str(env["repo"]), "worktree", "add", "-q", "--detach", str(wt), "origin/pr-branch")
    (wt / "uncommitted.txt").write_text("work\n")
    e = dict(env["env"], HOME=str(env["tmp"]))
    r = subprocess.run([sys.executable, MACQ, "clean", str(wt)], env=e, capture_output=True, text=True)
    assert r.returncode != 0 and "uncommitted" in r.stderr
    r = subprocess.run([sys.executable, MACQ, "clean", "--force", str(wt)], env=e,
                       capture_output=True, text=True, check=True)
    subprocess.run([sys.executable, MACQ, "run", "--once"], env=e, capture_output=True,
                   text=True, timeout=60, check=True)
    assert not wt.exists()

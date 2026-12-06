# SPDX-License-Identifier: GPL-3.0-or-later
"""The reward command for reward jobs on eval-format tasks: a compiler and hidden tests score each answer.

    python -m soma.reward --evals-dir EVALS --tasks-dir DIR [--sandbox auto] ROLLOUTS REWARDS

ROLLOUTS holds JSON lines {"id", "task", "completion"}; `task` is the name of a task directory under
--tasks-dir. REWARDS gets one {"id", "reward", "failure"} line per answer. Small models pass almost
nothing, so the reward is a ladder, not pass or fail:

    0.0   no patch in the answer
    0.1   a patch that names a wrong file or does not apply
    0.3   applies, does not compile (or timed out)
    0.6   compiles, tests fail; plus up to 0.3 for the share of expected tests that passed
    1.0   every hidden test passes

Identical answers to one task are verified once. This runs outside the trainer, so the model never sees
the hidden tests or the verifier's log, only the number.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .practice import load_evals

LADDER = {"no_patch": 0.0, "bad_path": 0.1, "apply_failed": 0.1, "compile_error": 0.3, "timeout": 0.3,
          "unsupported_verifier": 0.0}


def reward_of(ev, task, completion: str, sandbox_cmd) -> tuple[float, str | None]:
    files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
    try:
        patch = ev.patch.parse_reply(completion, files)
    except ev.patch.PatchError as e:
        return LADDER.get(e.kind, 0.0), e.kind
    v = ev.verify.verify(task, patch, sandbox_cmd=sandbox_cmd)
    if v["pass"]:
        return 1.0, None
    if v["failure"] != "test_failed":
        return LADDER.get(v["failure"], 0.0), v["failure"]
    expect = list(task.verify.get("expect_tests", []))
    ok = set(v["tests_ok"]) | set(ev.verify._TEST_OK.findall(v["log"]))
    share = len(ok & set(expect)) / len(expect) if expect else 0.0
    return round(0.6 + 0.3 * share, 4), "test_failed"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score answers to eval-format tasks with the compiler and hidden tests")
    ap.add_argument("--evals-dir", required=True)
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--sandbox", default="auto")
    ap.add_argument("rollouts")
    ap.add_argument("rewards")
    a = ap.parse_args(argv)
    ev = load_evals(a.evals_dir)
    sandbox = ev.verify.sandbox(a.sandbox)
    tasks, seen = {}, {}
    with open(a.rewards, "w", encoding="utf-8") as out:
        for line in Path(a.rollouts).read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            name = r["task"]
            if "/" in name or name.startswith("."):
                raise SystemExit(f"bad task name {name!r}")
            if name not in tasks:
                tasks[name] = ev.task.load_task(Path(a.tasks_dir) / name)
            key = (name, r["completion"])
            if key not in seen:
                seen[key] = reward_of(ev, tasks[name], r["completion"], sandbox["cmd"])
            reward, failure = seen[key]
            out.write(json.dumps({"id": r["id"], "reward": reward, "failure": failure}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

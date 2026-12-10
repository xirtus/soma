# SPDX-License-Identifier: GPL-3.0-or-later
"""The eval-suite reward command: the ladder from "no patch" to "all hidden tests pass", with real cargo.

Needs the eval suite (evals/ at the repo root, or SOMA_EVALS_DIR) and a Rust toolchain; skipped otherwise.
"""
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from soma.practice import load_evals, reference_reply
from soma.reward import main as reward_main

HERE = Path(__file__).resolve().parent
EVALS = Path(os.environ.get("SOMA_EVALS_DIR") or HERE.parents[2] / "evals")
pytestmark = pytest.mark.skipif(not (EVALS / "soma_evals").is_dir() or not shutil.which("cargo"),
                                reason="needs the eval suite (SOMA_EVALS_DIR) and cargo")


def test_reward_ladder(tmp_path):
    ev = load_evals(EVALS)
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    task = ev.task.load_task(ev.build.write_task(tasks, ev.families.FAMILIES["struct-layout"](7)))
    good = reference_reply(ev, task)
    size = int(re.search(r"pub const SIZE: usize = (\d+);", good).group(1))
    answers = {
        "pass": good,
        "again": good,                                                            # identical: verified once
        "tests": good.replace(f"SIZE: usize = {size};", f"SIZE: usize = {size + 8};"),
        "compile": good.replace("Some(Record {", "Some(Record { oops"),
        "path": good.replace("path=src/lib.rs", "path=src/other.rs"),
        "none": "I think the answer is 40 bytes.",
    }
    rin, rout = tmp_path / "rollouts.jsonl", tmp_path / "rewards.jsonl"
    rin.write_text("".join(json.dumps({"id": k, "task": task.id, "completion": v}) + "\n" for k, v in answers.items()))
    assert reward_main(["--evals-dir", str(EVALS), "--tasks-dir", str(tasks), str(rin), str(rout)]) == 0
    got = {r["id"]: r for r in map(json.loads, rout.read_text().splitlines())}
    assert got["pass"] == {"id": "pass", "reward": 1.0, "failure": None} and got["again"]["reward"] == 1.0
    assert 0.6 <= got["tests"]["reward"] < 0.9 and got["tests"]["failure"] == "test_failed"
    assert (got["compile"]["reward"], got["compile"]["failure"]) == (0.3, "compile_error")
    assert (got["path"]["reward"], got["path"]["failure"]) == (0.1, "bad_path")
    assert (got["none"]["reward"], got["none"]["failure"]) == (0.0, "no_patch")
    rin.write_text(json.dumps({"id": "x", "task": "../escape", "completion": ""}) + "\n")
    with pytest.raises(SystemExit, match="bad task name"):
        reward_main(["--evals-dir", str(EVALS), "--tasks-dir", str(tasks), str(rin), str(rout)])


def test_cli_reward_on_generated_tasks(tmp_path, capsys):
    """`soma tune reward --gen`: fresh generator tasks, never gate tasks, scored by soma.reward through the trainer."""
    import sys

    import tomli_w

    from soma import Bundle
    from soma.cli import main as cli
    from soma.sleep import Sleep
    from soma.tune import Tune

    from conftest import BASE

    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    py = sys.executable
    (b.root / "sleep.toml").write_text(tomli_w.dumps({
        "evals_dir": str(EVALS), "base_path": str(tmp_path / "base"),
        "serve": {"command": f"{py} -c pass"}, "train": {"command": f"{py} -c pass"},
        "gate": {"families": {"struct-layout": 4}}}))
    (b.root / "tune.toml").write_text(tomli_w.dumps({
        "base_path": str(tmp_path / "base"),
        "train": {"python": py, "reward_command": f"{{python}} {HERE / 'stubs/fake_grpo_trainer.py'} {{spec}}", "poll_s": 0.02}}))
    assert cli(["tune", "reward", "-C", str(b.root), "--gen", "struct-layout:6", "--label", "t1", "--name", "layout",
                "--set", "steps=2", "--set", "group_size=2", "--set", "prompts_per_step=2"]) == 0
    out = capsys.readouterr().out
    assert "5 tasks, 1 held out" in out and "layout.craft" in out
    tune = Tune(b)
    job = tune.jobs()[0]
    assert job["status"] == "succeeded" and job["reward_cmd"][1:3] == ["-m", "soma.reward"]
    # The stub writes no patch, so every answer scores 0 and no group has anything to learn from.
    assert job["best_val_reward"] == 0.0
    assert any("0/2 groups had something to learn from" in e["message"] for e in tune.events(job["id"]))
    gate = Sleep(b, say=lambda *_: None).holdout()["ids"]
    used = {json.loads(x)["id"] for f in ("train", "valid") for x in
            (tune.root / "jobs" / job["id"] / "data" / f"{f}.jsonl").read_text().splitlines()}
    assert len(used) == 6 and not used & gate

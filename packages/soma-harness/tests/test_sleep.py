# SPDX-License-Identifier: GPL-3.0-or-later
"""The nightly cycle end to end, with real cargo verification and a stand-in model and trainer.

Needs the eval suite (evals/ at the repo root, or SOMA_EVALS_DIR) and a Rust toolchain; skipped otherwise.
"""
import json
import os
import shutil
import socket
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

import soma_contract as sc
from soma import Bundle
from soma.cli import main as cli
from soma.sleep import (
    STANDARD_LORA_KEYS,
    Server,
    Sleep,
    SleepConfig,
    SleepError,
    lora_targets,
    write_default_config,
)

from conftest import BASE

HERE = Path(__file__).resolve().parent
EVALS = Path(os.environ.get("SOMA_EVALS_DIR") or HERE.parents[2] / "evals")
pytestmark = pytest.mark.skipif(not (EVALS / "soma_evals").is_dir() or not shutil.which("cargo"),
                                reason="needs the eval suite (SOMA_EVALS_DIR) and cargo")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def home(tmp_path):
    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    py = sys.executable
    cfg = {
        "evals_dir": str(EVALS), "base_path": str(tmp_path / "base"), "min_rows": 3,
        "serve": {"command": f"{py} {HERE / 'stubs/fake_server.py'} --model {{base}} --port {{port}}", "port": free_port(),
                  "ready_timeout_s": 30},
        "train": {"command": f"{py} {HERE / 'stubs/fake_trainer.py'} --model {{base}} --data {{data}} --adapter-path {{out}} "
                             "--iters {iters} -c {lora_config} {resume}", "min_iters": 5},
        "practice": {"per_failure": 3, "max_tasks": 12, "attempts": 1},
        "gate": {"families": {"struct-layout": 6}, "min_delta": 0.1, "jobs": 2},
    }
    (b.root / "sleep.toml").write_text(tomli_w.dumps(cfg))
    return b


def work(b, label, n=8):
    assert cli(["work", "-C", str(b.root), "--gen", f"struct-layout:{n}", "--label", label, "--serve"]) == 0


def test_a_night_that_learns_is_promoted_and_a_wasted_night_is_discarded(home, capsys):
    b = home
    # Pin sleep/gate.secret (3 padded + 3 packed struct-layout tasks) so the
    # held-out gate cannot randomly draw an all-packed suite and return discarded.
    sleep_dir = b.root / "sleep"
    sleep_dir.mkdir(exist_ok=True)
    secret_path = sleep_dir / "gate.secret"
    secret_path.write_text("01" * 32 + "\n")
    secret_path.chmod(0o600)
    work(b, "day1")
    sl = Sleep(b, say=lambda *_: None)
    turns = list(sl.soma().log.verified_turns())
    failed = [t for t, v in turns if not v["data"]["passed"]]
    assert failed and len(failed) < len(turns), "the stub base should fail padded structs and pass packed ones"

    rep = sl.run()
    assert rep["outcome"] == "promoted", rep
    assert rep["mined"]["failures"] == {"struct-layout": len(failed)}
    # Practice seeds differ per night, so only the total is fixed: the stub solves packed structs itself ("self")
    # and gets the reference for the rest.
    src = rep["dataset"]["sources"]
    assert src.get("reference", 0) >= 1 and src.get("reference", 0) + src.get("self", 0) == 12
    assert rep["dataset"]["replay_rows"] == 0
    g = rep["gate"]
    assert g["candidate"]["pass_rate"] == 1.0 and g["baseline"]["pass_rate"] < 1.0
    assert g["by_category"]["candidate"]["struct-layout"] == {"passed": 6, "total": 6}
    e = b.verify()
    assert e["epoch"] == 1 and e["crafts"][0]["name"] == "nightly" and e["crafts"][0]["version"] == "0.1.0"
    craft = tomllib.loads((b.root / e["crafts"][0]["path"] / "craft.toml").read_text())
    assert craft["schema"] == "soma.craft/0.2" and craft["adapter"]["target_modules"] == list(STANDARD_LORA_KEYS)
    receipts = list((b.root / e["crafts"][0]["path"] / "receipts").glob("self-*.json"))
    assert len(receipts) == 1 and json.loads(receipts[0].read_text())["gate"]["passed"]

    # Nothing the gate measures on may ever be a training row.
    hold = sl.holdout()
    pool = sl.pool()
    assert pool and not any(r.get("task") in hold["ids"] for r in pool)

    # Day 2: the promoted craft is served, so everything passes. The trainer sees only packed-struct wins plus
    # replay; make the night useless by dropping replay, and check the gate throws the candidate away.
    work(b, "day2", n=4)
    cfg = SleepConfig.load(b.root / "sleep.toml")
    cfg.replay["ratio"] = 0.0
    day2 = [t for t in sl.soma().log.read(kind="turn") if t["session"] > "work-" + sl.state()["last_ts"]]
    assert len(day2) == 4 and all(t["crafts"] == [e["crafts"][0]["hash"]] for t in day2)
    for t in day2:  # only keep what a model without the skill could also do
        if "NOT packed" in t["data"]["prompt"]:
            sl.soma().log.append("verdict", {"passed": False, "verifier": "test"}, ref=t["id"])
    sl2 = Sleep(b, cfg, say=lambda *_: None)
    sl2.cfg.practice["use_reference"] = False
    sl2.cfg.practice["attempts"] = 0
    sl2.cfg.min_rows = 1
    rep2 = sl2.run()
    if rep2["outcome"] == "skipped":
        pytest.skip("day 2 drew no packed structs")
    assert rep2["outcome"] == "discarded" and "does not beat the current epoch" in rep2["why"], rep2
    assert b.active()["epoch"] == 1 and b.epochs() == [0, 1]
    assert not list((b.root / "staging").glob("*.craft"))
    # A discarded night leaves live pool and cursor state untouched.
    assert len(sl.pool()) == len(pool)
    assert sl.state()["nights"] == 1

    # The flip is reversible like any other.
    assert cli(["rollback", "-C", str(b.root)]) == 0 and b.active()["epoch"] == 0


def test_a_quiet_day_is_skipped_and_stop_after_changes_nothing(home):
    sl = Sleep(home, say=lambda *_: None)
    rep = sl.run()
    assert rep["outcome"] == "skipped" and home.active()["epoch"] == 0
    work(home, "day1", n=6)
    rep = sl.run(stop_after="dataset")
    assert rep["outcome"] == "stopped" and rep["dataset"]["new_rows"] >= 3
    assert not sl.pool() and home.active()["epoch"] == 0
    with pytest.raises(SleepError):
        sl.run(stop_after="nonsense")


def test_gate_tasks_are_refused_as_work_and_as_training_rows(home):
    sl = Sleep(home, say=lambda *_: None)
    gate_dir, tasks = sl.gate_suite()
    assert len(tasks) == 6 and (home.root / "sleep" / "gate.secret").stat().st_mode & 0o077 == 0
    assert cli(["work", "-C", str(home.root), "--suite-dir", str(gate_dir), "--serve"]) == 0
    assert not list(sl.soma().log.read(kind="turn"))  # every task was held out, so nothing ran
    # A win on a gate task that got into the log some other way is not mined.
    t = tasks[0]
    from soma.practice import task_tag
    tid = sl.soma().log.append("turn", {"prompt": "p", "response": "r", "task": task_tag(t)})
    sl.soma().log.append("verdict", {"passed": True}, ref=tid)
    mined = sl.mine("", sl.holdout())
    assert mined["wins"] == [] and mined["skipped"]["held_out"] == 1


def test_lora_targets_fail_clearly():
    assert lora_targets({"keys": ["self_attn.q_proj", "mlp.switch_mlp.down_proj"]}) == ["self_attn.q_proj", "mlp.switch_mlp.down_proj"]
    with pytest.raises(SleepError, match="names no LoRA keys"):
        lora_targets({"rank": 8, "scale": 20.0})
    with pytest.raises(SleepError, match=r"\['lm_head', 'mlp.gate'\]"):
        lora_targets({"keys": ["self_attn.q_proj", "lm_head", "mlp.gate"]})


def test_default_config_passes_standard_keys(tmp_path):
    p = write_default_config(tmp_path, evals_dir="/e", base_path="/b")
    cfg = SleepConfig.load(p)
    assert cfg.train["lora_keys"] == list(STANDARD_LORA_KEYS) and "-c {lora_config}" in cfg.train["command"]
    assert "--steps-per-eval 1000" not in cfg.train["command"]


def test_build_dataset_never_duplicates_training_row_into_validation(home, tmp_path):
    sl = Sleep(home, say=lambda *_: None)
    row = {
        "id": "row1",
        "source": "win",
        "category": "struct-layout",
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
    }
    ds = sl.build_dataset(tmp_path, [row], "night1")
    assert ds["new_rows"] == 1
    assert ds["valid_rows"] == 0
    assert ds["train_rows"] == 1
    assert (tmp_path / "data" / "valid.jsonl").read_text() == ""
    assert "q" in (tmp_path / "data" / "train.jsonl").read_text()


def test_gate_cache_and_suite_invalidate_on_config_changes(home):
    sl = Sleep(home, say=lambda *_: None)
    key1 = sl._cache_config_key()
    sl.cfg.gate["max_tokens"] = 2048
    key2 = sl._cache_config_key()
    assert key1 != key2
    sl.cfg.gate["sandbox"] = "none"
    assert sl._cache_config_key() != key2

    _, tasks6 = sl.gate_suite()
    assert len(tasks6) == 6
    sl.cfg.gate["families"] = {"struct-layout": 3}
    _, tasks3 = sl.gate_suite()
    assert len(tasks3) == 3


def test_server_refuses_prebound_port(home):
    sl = Sleep(home, say=lambda *_: None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", int(sl.cfg.serve["port"])))
        sock.listen(1)
        with pytest.raises(SleepError, match="already in use"):
            with Server(sl.cfg):
                pass
    finally:
        sock.close()

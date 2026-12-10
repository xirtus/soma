# SPDX-License-Identifier: GPL-3.0-or-later
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import soma_contract as sc
from soma import Bundle
from soma.cli import main
from soma.tune import Tune, TuneConfig, TuneError, check_rows, resolve_settings, split_rows
from soma.tune_api import make_server

from conftest import BASE

FAKE = Path(__file__).parent / "stubs" / "fake_tune_trainer.py"


def rows(n, start=0):
    return "".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}) + "\n"
                   for i in range(start, start + n))


@pytest.fixture
def tune(tmp_path):
    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    cfg = TuneConfig(base_path=str(tmp_path / "base"), train={"python": sys.executable, "command": f"{{python}} {FAKE} {{spec}}", "poll_s": 0.02})
    return Tune(b, cfg)


def run(tune, monkeypatch, n=40, curve=None, hp=None, **kw):
    if curve is not None:
        monkeypatch.setenv("FAKE_VAL_CURVE", json.dumps(curve))
    f = tune.add_file(rows(n), filename="d.jsonl")
    job = tune.create_job(f["id"], hyperparameters=hp, **kw)
    return tune.run_job(job["id"])


# ---- settings and data

def test_auto_settings_follow_the_data():
    s, auto = resolve_settings({}, 36, ram=16)
    assert set(auto) == set(s) - {"steps", "steps_per_epoch"}
    assert (s["batch_size"], s["steps"], s["steps_per_epoch"], s["checkpoint_steps"]) == (1, 108, 36, 9)
    assert s["lora_alpha"] == 160.0 and s["early_stopping_patience"] is None
    s, auto = resolve_settings({"batch_size": 4, "n_epochs": "auto", "lora_variant": "rslora", "lora_rank": 16,
                                "early_stopping_patience": 2, "max_steps": 20}, 36, ram=64)
    assert (s["steps"], s["checkpoint_steps"], s["lora_alpha"], s["early_stopping_patience"]) == (20, 2, 80.0, 2)
    assert "batch_size" not in auto and "n_epochs" in auto
    assert resolve_settings({}, 36, ram=64)[0]["batch_size"] == 4


def test_bad_settings_are_all_named():
    with pytest.raises(TuneError) as e:
        resolve_settings({"learning_rate": -1, "lr_scheduler": "zigzag", "lora_rank": 0}, 10)
    assert all(k in str(e.value) for k in ("learning_rate", "lr_scheduler", "lora_rank"))
    with pytest.raises(TuneError, match="unknown settings: epochs"):
        resolve_settings({"epochs": 3}, 10)
    with pytest.raises(TuneError, match="top_k_gating is not supported"):
        resolve_settings({"top_k_gating": 4}, 10)
    resolve_settings({"top_k_gating": "auto"}, 10)
    with pytest.raises(TuneError, match="larger than the 3 training rows"):
        resolve_settings({"batch_size": 8}, 3)


def test_dataset_errors_carry_row_numbers():
    bad = rows(1) + "not json\n" + json.dumps({"messages": [{"role": "user", "content": "q"}]}) + "\n" + json.dumps({"text": "x"}) + "\n"
    with pytest.raises(TuneError) as e:
        check_rows(bad, name="d.jsonl")
    msg = str(e.value)
    assert "row 2: not JSON" in msg and "row 3: the last message must be the assistant" in msg and "row 4" in msg
    got, stats = check_rows(rows(3))
    assert stats["rows"] == 3 and len(got) == 3


def test_holdout_is_a_tenth_and_stable():
    data, _ = check_rows(rows(40))
    train, valid = split_rows(data, 0)
    assert (len(train), len(valid)) == (36, 4)
    assert split_rows(data, 0) == (train, valid) and split_rows(data, 1)[1] != valid
    assert not {json.dumps(r) for r in train} & {json.dumps(r) for r in valid}
    with pytest.raises(TuneError, match="at least 2 rows"):
        split_rows(data[:1], 0)


# ---- a job

def test_job_picks_the_best_checkpoint_and_packages_a_craft(tune, monkeypatch):
    # 36 training rows, batch 1, 1 epoch -> 36 steps, a checkpoint every 9. Loss falls, then rises (overfitting).
    job = run(tune, monkeypatch, curve=[1.0, 0.6, 0.9, 1.4], hp={"n_epochs": 1}, suffix="rust-help", domains=["rust"])
    assert job["status"] == "succeeded" and job["auto_holdout"] and (job["train_rows"], job["valid_rows"]) == (36, 4)
    ck = tune.checkpoints(job["id"])
    assert [(c["step"], c["val_loss"], c["val_step"], c["best"]) for c in ck] == [
        (9, 1.0, 8, False), (18, 0.6, 17, True), (27, 0.9, 26, False), (36, 1.4, 35, False)]
    assert job["baseline_val_loss"] == 3.0 and job["best_val_loss"] == 0.6 and not job["stopped_early"]
    craft = Path(job["craft"])
    doc = sc.verify_craft_dir(craft, base_hash=BASE["hash"])
    assert doc["schema"] == "soma.craft/0.2" and doc["name"] == "rust-help" and doc["router"]["domains"] == ["rust"]
    assert doc["adapter"]["rank"] == 8 and doc["adapter"]["alpha"] == 160.0 and doc["adapter"]["scaling"] == "standard"
    assert doc["provenance"]["method"] == "lora-sft" and doc["provenance"]["data_hash"].startswith("blake3:")
    assert doc["ext"]["soma_tune"] == {"job": job["id"], "step": 18, "val_loss": 0.6, "steps": 36}
    assert json.loads((craft / "adapters" / "adapters.safetensors").read_text()) == {"step": 18}
    assert job["fine_tuned_model"] == sc.content_hash(doc) and job["gated"] is False
    assert not (craft / "receipts").exists()
    assert tune.bundle.active()["epoch"] == 0  # a finished job changes nothing live
    # another checkpoint can be packaged on request
    tune.package(job["id"], 27)
    assert json.loads((craft / "adapters" / "adapters.safetensors").read_text()) == {"step": 27}
    assert tune.job(job["id"])["fine_tuned_model"] != job["fine_tuned_model"]


def test_early_stopping_stops_the_trainer(tune, monkeypatch):
    monkeypatch.setenv("FAKE_STEP_S", "0.02")
    job = run(tune, monkeypatch, n=200, curve=[1.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999],
              hp={"n_epochs": 1, "checkpoint_steps": 10, "early_stopping_patience": 2})
    assert job["status"] == "succeeded" and job["stopped_early"]
    ck = tune.checkpoints(job["id"])
    assert ck[-1]["step"] < 180 and [c["step"] for c in ck if c["best"]] == [20]
    assert any("Stopped early" in e["message"] for e in tune.events(job["id"]))


def test_rslora_and_keep_best(tune, monkeypatch):
    tune.cfg.keep_checkpoints = "best"
    job = run(tune, monkeypatch, curve=[1.0, 0.6, 0.9, 1.4], hp={"n_epochs": 1, "lora_variant": "rslora", "lora_rank": 16, "lora_alpha": 32})
    doc = sc.verify_craft_dir(Path(job["craft"]), base_hash=BASE["hash"])
    assert (doc["adapter"]["scaling"], doc["adapter"]["rank"], doc["adapter"]["alpha"]) == ("rslora", 16, 32.0)
    spec = json.loads((Path(job["craft"]).parent / "spec.json").read_text())
    assert spec["lora_scale"] == 8.0  # 32 / sqrt(16)
    assert [c["step"] for c in tune.checkpoints(job["id"])] == [18]
    assert sorted(p.name for p in (Path(job["craft"]).parent / "checkpoints").glob("0*")) == ["0000018_adapters.safetensors"]


def test_validation_file_and_final_checkpoint_off_the_grid(tune, monkeypatch):
    f, v = tune.add_file(rows(10)), tune.add_file(rows(3, start=100))
    job = tune.run_job(tune.create_job(f["id"], validation_file=v["id"], hyperparameters={"n_epochs": 1, "checkpoint_steps": 4})["id"])
    assert not job["auto_holdout"] and (job["train_rows"], job["valid_rows"]) == (10, 3)
    assert [(c["step"], c["val_step"]) for c in tune.checkpoints(job["id"])] == [(4, 3), (8, 7), (10, 9)]


def test_failures_are_reported_not_packaged(tune, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "1")
    job = run(tune, monkeypatch)
    assert job["status"] == "failed" and job["error"]["code"] == "trainer_failed" and "out of memory" in job["error"]["message"]
    assert job["craft"] is None
    monkeypatch.delenv("FAKE_FAIL")
    monkeypatch.setenv("FAKE_KEYS", json.dumps(["self_attn.q_proj", "lm_head"]))
    job = run(tune, monkeypatch)
    assert job["status"] == "failed" and "may only adapt" in job["error"]["message"]


def test_wrong_model_and_bad_name_are_refused(tune):
    f = tune.add_file(rows(10))
    with pytest.raises(TuneError, match="Crafts are pinned to one base"):
        tune.create_job(f["id"], model="some/other-model")
    tune.create_job(f["id"], model=BASE["model_id"])
    with pytest.raises(TuneError, match="suffix becomes the craft's name"):
        tune.create_job(f["id"], suffix="Bad Name!")
    with pytest.raises(TuneError, match="no such file"):
        tune.create_job("file-../../etc")


def test_cancel_queued_and_running(tune, monkeypatch):
    f = tune.add_file(rows(200))
    queued = tune.create_job(f["id"])
    assert tune.cancel(queued["id"])["status"] == "cancelled"
    assert tune.run_job(queued["id"])["status"] == "cancelled"
    monkeypatch.setenv("FAKE_STEP_S", "0.05")
    job = tune.create_job(f["id"])
    t = threading.Thread(target=tune.run_job, args=(job["id"],))
    t.start()
    while tune.job(job["id"])["status"] == "queued":
        time.sleep(0.01)
    tune.cancel(job["id"])
    t.join(timeout=30)
    assert tune.job(job["id"])["status"] == "cancelled"


def test_estimate_learns_from_earlier_jobs(tune, monkeypatch):
    f = tune.add_file(rows(40))
    est = tune.estimate(f["id"], hyperparameters={"n_epochs": 1})
    assert est["steps"] == 36 and est["checkpoints"] == 4 and est["seconds"] is None and "no earlier job" in est["basis"]
    assert est["hyperparameters"]["lr_scheduler"] == "cosine" and "lr_scheduler" in est["auto"]
    job = run(tune, monkeypatch, hp={"n_epochs": 1})
    est = tune.estimate(f["id"], hyperparameters={"n_epochs": 1})
    assert est["seconds"] is not None and est["peak_memory_gb"] == 1.5 and job["id"] in est["basis"]


# ---- HTTP

@pytest.fixture
def api(tune):
    srv = make_server(tune, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    def call(method, path, body=None, headers=None, raw=False):
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = r.read()
                return r.status, out if raw else json.loads(out)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield call
    srv.worker.stop()
    srv.shutdown()
    srv.server_close()


def multipart(fields):
    b = "soma-test-boundary"
    out = b""
    for name, (filename, data) in fields.items():
        disp = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
        out += f"--{b}\r\nContent-Disposition: {disp}\r\n\r\n".encode() + data + b"\r\n"
    return out + f"--{b}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={b}"}


def test_http_upload_job_poll_checkpoints(api, monkeypatch):
    monkeypatch.setenv("FAKE_VAL_CURVE", json.dumps([1.0, 0.6, 0.9, 1.4]))
    body, headers = multipart({"purpose": (None, b"fine-tune"), "file": ("train.jsonl", rows(40).encode())})
    st, f = api("POST", "/files", body, headers)
    assert st == 200 and f["filename"] == "train.jsonl" and f["rows"] == 40 and f["purpose"] == "fine-tune"
    assert api("GET", f"/files/{f['id']}/content", raw=True)[1] == rows(40).encode()
    st, est = api("POST", "/fine_tuning/jobs/estimate", {"training_file": f["id"]})
    assert st == 200 and est["steps"] == 108
    st, job = api("POST", "/fine_tuning/jobs", {"training_file": f["id"], "model": BASE["model_id"], "suffix": "http",
                                                "method": {"type": "supervised", "supervised": {"hyperparameters": {"n_epochs": 1}}}})
    assert st == 200 and job["status"] == "queued" and job["method"]["supervised"]["hyperparameters"]["n_epochs"] == 1
    deadline = time.time() + 30
    while api("GET", f"/fine_tuning/jobs/{job['id']}")[1]["status"] not in ("succeeded", "failed") and time.time() < deadline:
        time.sleep(0.05)
    st, done = api("GET", f"/fine_tuning/jobs/{job['id']}")
    assert done["status"] == "succeeded" and done["fine_tuned_model"].startswith("blake3:") and done["trained_tokens"] == 1800
    st, ck = api("GET", f"/fine_tuning/jobs/{job['id']}/checkpoints")
    assert [c["step_number"] for c in ck["data"]] == [36, 27, 18, 9]
    assert [c["metrics"]["valid_loss"] for c in ck["data"] if c["best"]] == [0.6]
    st, ev = api("GET", f"/fine_tuning/jobs/{job['id']}/events?limit=100")
    assert any("Best checkpoint: step 18" in e["message"] for e in ev["data"])
    assert len(api("GET", f"/fine_tuning/jobs/{job['id']}/metrics")[1]["data"]) > 36
    st, models = api("GET", "/models")
    assert [m["id"] for m in models["data"]] == [BASE["model_id"], done["fine_tuned_model"]]
    assert api("GET", "/fine_tuning/jobs")[1]["data"][0]["id"] == job["id"]
    assert api("DELETE", f"/files/{f['id']}")[1]["deleted"] and api("GET", f"/files/{f['id']}")[0] == 404


def test_http_errors(api):
    st, e = api("POST", "/files?filename=x.jsonl", b"not json\n")
    assert st == 400 and "row 1: not JSON" in e["error"]["message"]
    assert api("POST", "/fine_tuning/jobs", {"training_file": "file-nope"})[0] == 404
    assert api("POST", "/fine_tuning/jobs", {})[0] == 400
    assert api("GET", "/fine_tuning/jobs/ftjob-nope")[0] == 404
    assert api("GET", "/nothing")[0] == 404
    st, f = api("POST", "/files", rows(10).encode())
    st, e = api("POST", "/fine_tuning/jobs", {"training_file": f["id"], "hyperparameters": {"learning_rate": "fast"}})
    assert st == 400 and "learning_rate" in e["error"]["message"]
    st, e = api("POST", "/fine_tuning/jobs", {"training_file": f["id"], "method": {"type": "dpo"}})
    assert st == 400 and "supervised" in e["error"]["message"]


def test_http_api_key(tune):
    srv = make_server(tune, port=0, api_key="s3cret", start_worker=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/files"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=10)
        assert e.value.code == 401
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer s3cret"}), timeout=10) as r:
            assert r.status == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_recover_marks_interrupted_jobs(tune):
    job = tune.create_job(tune.add_file(rows(10))["id"])
    job["status"] = "running"
    tune._save(job)
    assert tune.recover() == [job["id"]] and tune.job(job["id"])["error"]["code"] == "interrupted"


# ---- CLI

def test_cli_init_run_list(tmp_path, capsys, monkeypatch):
    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    data = tmp_path / "d.jsonl"
    data.write_text(rows(20))
    assert main(["tune", "init", "-C", str(b.root), "--base-path", str(tmp_path / "base")]) == 0
    cfg = (b.root / "tune.toml").read_text().replace("{python} {trainer} {spec}", f"{{python}} {FAKE} {{spec}}")
    (b.root / "tune.toml").write_text(cfg)
    assert main(["tune", "estimate", str(data), "-C", str(b.root), "--set", "n_epochs=2"]) == 0
    assert json.loads(capsys.readouterr().out.split("\n", 1)[1])["steps"] == 36
    assert main(["tune", "run", str(data), "-C", str(b.root), "--name", "cli", "--set", "n_epochs=1", "--set", "lr_scheduler=linear"]) == 0
    out = capsys.readouterr().out
    assert "Best checkpoint" in out and "cli.craft" in out
    assert main(["tune", "list", "-C", str(b.root)]) == 0
    assert "succeeded" in capsys.readouterr().out
    assert main(["tune", "run", str(data), "-C", str(b.root), "--set", "bogus=1"]) == 1


# ---- reward jobs

GRPO = Path(__file__).parent / "stubs" / "fake_grpo_trainer.py"
TOY = Path(__file__).parent / "stubs" / "toy_reward.py"


def one_word_tasks(n, start=0):
    return [{"id": f"t{i}", "messages": [{"role": "user", "content": f"Answer with one lowercase word: {'abcdefghijklmnopqrstuvwxyz'[i % 26]}word"}]} for i in range(start, start + n)]


@pytest.fixture
def rtune(tune):
    tune.cfg.train["reward_command"] = f"{{python}} {GRPO} {{spec}}"
    return tune


def test_reward_job_reinforces_and_packages_the_best_checkpoint(rtune):
    cmd = [sys.executable, str(TOY), "{rollouts}", "{rewards}"]
    job = rtune.create_reward_job(one_word_tasks(20), cmd, hyperparameters={"steps": 12, "checkpoint_steps": 3, "group_size": 4}, suffix="brief")
    assert job["method"]["type"] == "reward" and (job["train_rows"], job["valid_rows"]) == (18, 2) and job["auto_holdout"]
    spec = rtune.trainer_spec(job)
    assert spec["reward_cmd"] == cmd and spec["group_size"] == 4 and spec["lora_scale"] == 20.0
    held = {json.loads(x)["id"] for x in Path(spec["val_tasks"]).read_text().splitlines()}
    trained = {json.loads(x)["id"] for x in Path(spec["tasks"]).read_text().splitlines()}
    assert not held & trained
    job = rtune.run_job(job["id"])
    assert job["status"] == "succeeded", job["error"]
    assert job["baseline_val_reward"] < 0.1 and job["best_val_reward"] == 1.0
    ck = rtune.checkpoints(job["id"])
    assert [c["step"] for c in ck] == [3, 6, 9, 12] and all(c["val_step"] == c["step"] for c in ck)
    best = next(c for c in ck if c["best"])
    assert best["val_loss"] == 0.0 and best["step"] == min(c["step"] for c in ck if c["val_loss"] == 0.0)  # earliest of the ties
    doc = sc.verify_craft_dir(Path(job["craft"]), base_hash=BASE["hash"])
    assert doc["name"] == "brief" and doc["provenance"]["method"] == "lora-grpo" and "reward command" in doc["provenance"]["data"]
    assert doc["ext"]["soma_tune"]["val_reward"] == 1.0
    msgs = [e["message"] for e in rtune.events(job["id"])]
    assert any("validation reward 1.0000, 2/2 solved" in m for m in msgs) and any("mean reward" in m for m in msgs)
    assert any("Best checkpoint" in m and "validation reward 1.0000 (before training:" in m for m in msgs)
    assert rtune.bundle.active()["epoch"] == 0


def test_reward_job_validation(rtune):
    cmd = [sys.executable, str(TOY), "{rollouts}", "{rewards}"]
    with pytest.raises(TuneError, match=r"must contain \{rollouts\} and \{rewards\}"):
        rtune.create_reward_job(one_word_tasks(4), [sys.executable, str(TOY)])
    with pytest.raises(TuneError, match="the last message must be the user's"):
        rtune.create_reward_job([{"id": "a", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}] * 2, cmd)
    with pytest.raises(TuneError, match="used twice"):
        rtune.create_reward_job(one_word_tasks(2) + one_word_tasks(1), cmd)
    with pytest.raises(TuneError, match="must not be training tasks"):
        rtune.create_reward_job(one_word_tasks(4), cmd, val_tasks=one_word_tasks(1))
    with pytest.raises(TuneError, match="group_size"):
        rtune.create_reward_job(one_word_tasks(4), cmd, hyperparameters={"group_size": 1})
    with pytest.raises(TuneError, match="unknown settings: n_epochs"):
        rtune.create_reward_job(one_word_tasks(4), cmd, hyperparameters={"n_epochs": 2})
    job = rtune.create_reward_job(one_word_tasks(4), cmd, val_tasks=one_word_tasks(2, start=10), hyperparameters={"steps": 2})
    assert (job["train_rows"], job["valid_rows"], job["settings"]["checkpoint_steps"]) == (4, 2, 2)


def test_a_failing_reward_command_fails_the_job(rtune):
    job = rtune.create_reward_job(one_word_tasks(4), [sys.executable, "-c", "import sys; sys.exit(5)", "{rollouts}", "{rewards}"],
                                  hyperparameters={"steps": 2})
    job = rtune.run_job(job["id"])
    assert job["status"] == "failed" and job["error"]["code"] == "trainer_failed" and job["craft"] is None


def test_cli_reward_with_a_task_file(tmp_path, capsys):
    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    assert main(["tune", "init", "-C", str(b.root), "--base-path", str(tmp_path / "base")]) == 0
    cfg = (b.root / "tune.toml").read_text() + f'reward_command = "{{python}} {GRPO} {{spec}}"\n'
    (b.root / "tune.toml").write_text(cfg)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(t) + "\n" for t in one_word_tasks(12)))
    capsys.readouterr()
    assert main(["tune", "reward", str(tasks), "-C", str(b.root), "--reward-cmd", f"{sys.executable} {TOY} {{rollouts}} {{rewards}}",
                 "--name", "brief", "--set", "steps=8", "--set", "checkpoint_steps=4"]) == 0
    out = capsys.readouterr().out
    assert "validation reward" in out and "brief.craft" in out
    assert main(["tune", "reward", str(tasks), "-C", str(b.root)]) == 1          # no reward command
    assert main(["tune", "reward", "-C", str(b.root)]) == 1                      # neither tasks nor --gen

# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma learn` end to end with a stand-in server and trainer: content in, gated craft out, rollback."""
import json
import socket
import sys
from pathlib import Path

import pytest

import soma_contract as sc
from soma import Bundle
from soma.cli import main
from soma.learn import Learn, LearnConfig, LearnError, answer_match, chunk_text, keywords, parse_qa, score_item

from conftest import BASE

STUBS = Path(__file__).parent / "stubs"
DOC = """Tarn Ridge Field Station was founded in 1987 by the glaciologist Ingrid Halvorsen. It stands above the Orrin Glacier.

The main building is called Lantern House. The laboratory is in a separate hut called the Marrow Shed.

The nearest village is Brisk Hollow. Supplies come up every Thursday on a tracked vehicle that the crew call Bramble.
Visitors must check in with the station manager, Tobias Renke.

The backup generator is a diesel unit named Old Gregor. Drinking water is pumped from Finch Creek.

The station radio call sign is Tarn-Seven. The emergency shelter on the glacier is called the Wren Box.

The oldest instrument is a brass barometer nicknamed Captain. The deepest core was recovered by a team led by Mateo Lindqvist.

The seismometer is known as Whisper. The station cat is called Pemmican.
Keys are returned to the Velden Institute office in Brisk Hollow, which is on Cooper Lane.
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("FAKE_LEARN", raising=False)
    b = Bundle.init(tmp_path / "t.soma", name="t", base=BASE)
    base = tmp_path / "base"
    base.mkdir()
    (b.root / "learn.toml").write_text(f'''
base_path = "{base}"
[serve]
command = "{sys.executable} {STUBS / 'fake_learn_server.py'} --model {{base}} --port {{port}}"
port = {free_port()}
[teacher]
chunk_chars = 260
[train]
command = "{sys.executable} {STUBS / 'fake_learn_trainer.py'} -c {{lora_config}} --model {{base}} --data {{data}} --adapter-path {{out}} --iters {{iters}} --batch-size {{batch_size}}"
[gate]
min_holdout = 6
''')
    doc = tmp_path / "tarn-ridge.md"
    doc.write_text(DOC)
    return b, doc


def test_text_helpers():
    assert answer_match("Ingrid Halvorsen", "It was founded by Ingrid Halvorsen in 1987.")
    assert answer_match("the Marrow Shed", "Marrow Shed")
    assert not answer_match("Lantern House", "The house with a lantern")
    assert not answer_match("12", "It is 120 metres")
    assert answer_match("2,340 metres", "<think>hm</think>2340 metres.")
    assert answer_match("H2O", "The symbol is H₂O.")
    assert score_item("7|seven", "There are seven days.") and not score_item("7|seven", "eight")
    assert parse_qa("1. Q: Who?\nA: Me.\n**Question 2:** What is it?\n**Answer 2:** \"A thing\"\nnoise") == [
        ("Who?", "Me"), ("What is it?", "A thing")]
    chunks = chunk_text(DOC, 260)
    assert len(chunks) >= 5 and all(len(c) <= 260 for c in chunks)
    assert "tarn" in keywords(DOC) or "station" in keywords(DOC)


def test_learn_promotes_and_rolls_back(setup):
    b, doc = setup
    events = []
    rep = Learn(b, say=lambda *a: None, event=lambda **e: events.append(e)).run([doc])
    assert rep["outcome"] == "promoted", rep
    t = rep["teacher"]
    assert t["verified"] == 32 and t["question points at the text"] >= 1 and t["answer is not a phrase of the text"] >= 1
    g = rep["gate"]
    assert g["baseline"]["learned"] == 0.0 and g["candidate"]["learned"] == 1.0
    assert g["baseline"]["general"] == g["candidate"]["general"] == 1.0
    assert g["candidate"]["n_unseen"] >= 2 and g["candidate"]["n_reworded"] >= 2
    assert events[-1]["phase"] == "done" and events[-1]["outcome"] == "promoted"

    run = Path(rep["dir"])
    held = [json.loads(line) for line in (run / "heldout.jsonl").read_text().splitlines()]
    trained = {r["messages"][0]["content"] for r in map(json.loads, (run / "data" / "train.jsonl").read_text().splitlines())}
    assert not {h["q"] for h in held} & trained                      # no test question is a training question
    unseen_answers = {h["a"] for h in held if h["kind"] == "unseen"}
    qa_answers = {r["messages"][1]["content"] for r in map(json.loads, (run / "data" / "train.jsonl").read_text().splitlines())
                  if not r["messages"][0]["content"].startswith("Recall")}
    assert not unseen_answers & qa_answers                           # an unseen fact is in no training question
    assert {h["a"] for h in held if h["kind"] == "reworded"} <= qa_answers   # a reworded one is, in other words
    assert rep["dataset"]["anchor_rows"] == 32

    e = b.active()
    assert e["epoch"] == 1 and [c["name"] for c in e["crafts"]] == ["learn-tarn-ridge"]
    ref = e["crafts"][0]
    doc_ = sc.verify_craft_dir(b.craft_dir(ref), expect_hash=ref["hash"], base_hash=BASE["hash"])
    assert doc_["schema"] == "soma.craft/0.2" and doc_["provenance"]["method"] == "soma-learn-sft"
    assert doc_["router"]["keywords"] and doc_["ext"]["soma_learn"]["held_out"] == len(held)
    receipts = list((b.craft_dir(ref) / "receipts").glob("*.json"))
    assert receipts and json.loads(receipts[0].read_text())["gate"]["passed"]
    b.verify()

    assert main(["rollback", "-C", str(b.root)]) == 0
    assert b.active()["epoch"] == 0 and not b.active().get("crafts")


def test_learn_twice_bumps_version(setup):
    b, doc = setup
    assert Learn(b, say=lambda *a: None).run([doc])["craft"]["version"] == "0.1.0"
    rep = Learn(b, say=lambda *a: None).run([doc])
    assert rep["craft"]["version"] == "0.2.0" and rep["outcome"] == "promoted"
    assert [(c["name"], c["version"]) for c in b.active()["crafts"]] == [("learn-tarn-ridge", "0.2.0")]


@pytest.mark.parametrize("mode,why", [("noop", "learned: gained"), ("forget", "general: dropped")])
def test_gate_refuses_a_bad_craft(setup, monkeypatch, mode, why):
    b, doc = setup
    monkeypatch.setenv("FAKE_LEARN", mode)
    rep = Learn(b, say=lambda *a: None).run([doc])
    assert rep["outcome"] == "discarded" and why in rep["why"]
    assert b.active()["epoch"] == 0 and not list((b.root / "staging").glob("*.craft"))


def test_cli_text_and_errors(setup, capsys):
    b, doc = setup
    assert main(["learn", "-C", str(b.root), "--text", DOC, "--name", "Station notes", "--json"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["outcome"] == "promoted" and b.active()["crafts"][0]["name"] == "learn-station-notes"
    assert main(["learn", "-C", str(b.root)]) == 1                   # nothing to learn from
    assert main(["learn", "-C", str(b.root), "--text", "Too short to hold facts."]) == 1
    with pytest.raises(LearnError):
        LearnConfig.load(b.root / "missing.toml")


def test_job_service_and_zebra_hand_over(setup):
    """Content sent over HTTP is learned, the promoted craft is handed to a (stand-in) Zebra, rollback works."""
    import threading
    import time
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler

    from soma.learn_api import LearnService, QuickServer, make_server

    b, _ = setup
    got = []

    class Zebra(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            out = b'{"loaded": true, "data": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    zebra = QuickServer(("127.0.0.1", 0), Zebra)
    threading.Thread(target=zebra.serve_forever, daemon=True).start()
    with open(b.root / "learn.toml", "a") as f:
        f.write(f'[zebra]\nurl = "http://127.0.0.1:{zebra.server_address[1]}/v1"\n')
    srv = make_server(LearnService(b), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/learn"

    def call(u, body=None):
        req = urllib.request.Request(u, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert call(url, {"text": ""})[0] == 400
    code, job = call(url, {"files": [{"name": "../../notes.md", "text": DOC}], "name": "notes"})
    assert code == 202 and job["status"] == "running"
    assert call(url, {"text": DOC})[0] == 409                        # one run at a time
    assert call(url + "/rollback", {})[0] == 409
    t = time.monotonic()
    while (st := call(f"{url}/{job['id']}")[1])["status"] == "running":
        assert time.monotonic() - t < 300
        time.sleep(0.1)
    assert st["status"] == "promoted" and st["events"][-1]["phase"] == "done", st
    craft = st["report"]["craft"]
    assert craft["name"] == "learn-notes" and st["report"]["zebra"] == {"ok": True, "loaded": True}
    assert got == [("/v1/crafts", {"id": craft["hash"], "dir": str(Path(craft["dir"]).resolve())})]
    assert Path(got[0][1]["dir"]).parent == (b.root / "crafts").resolve()   # inside what `zebra serve --crafts` was given
    assert call(url)[1]["epoch"] == 1
    assert call(url + "/rollback", {})[1] == {"epoch": 0, "crafts": []}
    assert call(f"{url}/nope")[0] == 404
    srv.shutdown()
    zebra.shutdown()

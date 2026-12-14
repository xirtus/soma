# SPDX-License-Identifier: GPL-3.0-or-later
"""The Python harness and the Rust soma-core agree: the same routing cases, and each side reads
the bundle and experience files the other writes. Rust checks its side in crates/soma-core/tests."""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import soma_contract as sc
from soma import Bundle
from soma.crafts import CraftRouter, MountedCraft
from soma.experience import ExperienceLog

REPO = Path(__file__).resolve().parents[3]
CASES = REPO / "crates" / "soma-core" / "tests" / "data" / "route_cases.json"
DEMO = REPO / "packages" / "soma-contract" / "examples" / "demo.soma"


def test_router_matches_shared_cases():
    data = json.loads(CASES.read_text("utf-8"))
    crafts = []
    for c in data["crafts"]:
        doc = {"kind": "lora", "files": [], "router": {"keywords": c["keywords"], "domains": c["domains"]}}
        if c["group"]:
            doc["router"]["exclusive_group"] = c["group"]
        crafts.append(MountedCraft(c["name"], "0.1.0", c["hash"], Path("."), c["mount"], doc))
    for case in data["cases"]:
        got = CraftRouter(crafts, max_on_demand=case["max_on_demand"]).select(case["prompt"], case["domains"])
        assert [c.name for c in got] == case["want"], case["prompt"]


def _cargo():
    """None lets the round-trip tests skip on a machine without Rust. CI sets SOMA_REQUIRE_CARGO=1,
    so there a missing cargo is a failure, never a quiet skip."""
    return shutil.which("cargo") or os.environ.get("SOMA_REQUIRE_CARGO")


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_rust_rollback_is_read_by_python(tmp_path):
    """soma-core rolls the example bundle back; the Python harness reads the result and rolls forward."""
    root = tmp_path / "demo.soma"
    shutil.copytree(DEMO, root)
    subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "rollback", str(root)],
        cwd=REPO, check=True, capture_output=True,
    )
    b = Bundle(root)
    assert b.active()["epoch"] == 0
    assert b.manifest()["previous_epoch"] == 1
    assert b.journal()[-1]["action"] == "rollback" and b.journal()[-1]["to"] == 0
    assert b.rollback()["epoch"] == 1
    out = subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "history", str(root)],
        cwd=REPO, check=True, capture_output=True, text=True,
    ).stdout
    assert "live 1" in out and "journal 2" in out


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_python_experience_is_read_by_rust(tmp_path):
    log = ExperienceLog(tmp_path / "x.soma" / "experience")
    t = log.append("turn", {"prompt": "no_std"}, session="s", epoch=1, crafts=["blake3:aa"])
    log.append("verdict", {"passed": True}, session="s", ref=t)
    out = subprocess.run(
        ["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", "verified", str(tmp_path / "x.soma")],
        cwd=REPO, check=True, capture_output=True, text=True,
    ).stdout
    assert out.split() == ["verified", "1", t]


# ------------------------------------------------------------------ the modules ported in wave 2
# Signatures, the receipt gate, verifier templates, handbooks and promotion: gen_parity_vectors.py
# writes what Python answers, crates/soma-core/tests/parity.rs holds Rust to it, and the test below
# holds Python to it, so the files cannot drift from either side.

def test_python_still_answers_as_the_vectors_say(tmp_path, monkeypatch):
    import gen_parity_vectors as gen

    monkeypatch.setattr(gen, "OUT", tmp_path)
    for name, make in gen.VECTORS.items():
        gen.write(name, make())
        assert (tmp_path / name).read_text("utf-8") == (CASES.parent / name).read_text("utf-8"), f"{name} is stale: run gen_parity_vectors.py"


def _cli(*args, **kw):
    return subprocess.run(["cargo", "run", "-q", "-p", "soma-core", "--features", "std", "--example", "soma-core-cli", "--", *map(str, args)],
                          cwd=REPO, check=True, capture_output=True, text=True, **kw).stdout


VERIFIER = """import json, sys
endpoint, out, base = sys.argv[1:4]
report = json.load(open(base))
report["target"].pop("crafts", None)
report["metrics"] = {"pass_rate": 0.75 if endpoint == "cand" else 0.5, "general_pass_rate": 0.81}
report.pop("tasks", None)
json.dump(report, open(out, "w"))
"""


def _trial(tmp_path):
    import gen_parity_vectors as gen

    root, craft, script = tmp_path / "demo.soma", tmp_path / "craft", tmp_path / "verifier.py"
    shutil.copytree(DEMO, root)
    gen.materialise(gen.craft_files("python-typing", "0.1.0"), craft)
    script.write_text(VERIFIER)
    template = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {{endpoint}} {{out}} {shlex.quote(str(DEMO.parent / 'eval_report.baseline.json'))}"
    return root, craft, template


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_rust_promotion_is_read_by_python(tmp_path):
    """soma-core stages a craft, runs the verifier command, and promotes; the harness verifies the result,
    and its own promotion of the same craft with the same verifier makes the same decision."""
    from soma import Soma
    from soma.verify import CommandVerifier

    root, craft, template = _trial(tmp_path / "rust")
    assert _cli("promote", root, craft, template, "base", "cand").split() == ["promoted", "2"]
    b = Bundle(root)
    new = b.verify()
    assert new["epoch"] == 2 and new["parent"] == 1 and [c["name"] for c in new["crafts"]] == ["python-typing", "rust-nostd"]
    assert b.journal()[-1]["action"] == "promote" and b.journal()[-1]["from"] == 1
    ref = next(c for c in new["crafts"] if c["name"] == "python-typing")
    (path,) = (root / ref["path"] / "receipts").glob("self-*.json")
    receipt = json.loads(path.read_text())
    sc.check_receipt_matches(receipt, subject_hash=ref["hash"], base_hash=new["spine"]["hash"])
    assert new["receipts"] == [{"hash": sc.content_hash(receipt), "suite": "soma-coding@0.1.0", "level": "self"}]
    assert path.name == f"self-{sc.content_hash(receipt)[7:19]}.json"

    proot, pcraft, _ = _trial(tmp_path / "python")
    res = Soma(Bundle(proot)).try_promote(pcraft, CommandVerifier(template), baseline_endpoint="base", candidate_endpoint="cand")
    assert res.promoted
    for part in ("subject", "base", "suite", "attestation", "results", "gate"):
        assert res.receipt[part] == receipt[part], part
    mine = {k: v for k, v in res.epoch.items() if k != "created_at"}
    theirs = {k: v for k, v in new.items() if k != "created_at"}
    assert mine["receipts"][0].pop("hash") and theirs["receipts"][0].pop("hash")  # differ by issued_at only
    assert mine == theirs
    assert sorted(p.relative_to(proot).as_posix() for p in (proot / "staging").rglob("*")) == sorted(p.relative_to(root).as_posix() for p in (root / "staging").rglob("*"))

    # The harness carries on from the epoch soma-core wrote, and soma-core from the harness's.
    assert b.rollback()["epoch"] == 1
    assert _cli("rollback", root).split() == ["live", "2"]
    assert "live 2 ok true" in _cli("history", proot)

    # A gate that fails: nothing changes, the staged copy is gone.
    root, craft, template = _trial(tmp_path / "rejected")
    out = _cli("promote", root, craft, template, "cand", "base")
    assert out.startswith("rejected pass_rate: gained -0.2500, needs +0.0100")
    assert Bundle(root).active()["epoch"] == 1 and not (root / "staging" / "python-typing@0.1.0.craft").exists()


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_signatures_cross(tmp_path):
    key = "11" * 32
    doc = json.loads((DEMO / "crafts" / "rust-nostd.craft" / "receipts" / "self.json").read_text())
    (tmp_path / "py.json").write_text(json.dumps(sc.sign(doc, key)))
    (tmp_path / "plain.json").write_text(json.dumps(doc))
    signer = sc.verify_signature(sc.sign(doc, key))
    assert _cli("signer", tmp_path / "py.json").strip() == signer
    signed = json.loads(_cli("sign", tmp_path / "plain.json", key))
    assert signed == sc.sign(doc, key) and sc.verify_signature(signed, [signer]) == signer

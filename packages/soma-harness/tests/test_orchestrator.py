# SPDX-License-Identifier: GPL-3.0-or-later
import json

import pytest

import soma_contract as sc
from soma import Soma
from soma.cli import main
from soma.models import Endpoint, ModelRouter
from soma.skills import Skill
from soma.verify import VerifierError

from conftest import FakeVerifier, make_craft


def soma_with(bundle, url, adapter=True):
    return Soma(bundle, ModelRouter([Endpoint("local", url, adapter_param="adapters" if adapter else "")]))


def test_gate_pass_promotes_and_serving_uses_the_craft(bundle, craft, llm):
    url, seen = llm
    s = soma_with(bundle, url)
    s.skills.add(Skill("panic-handler", "How to add a panic_handler in no_std crates", "Define #[panic_handler].", ["rust"]))
    (bundle.root / "identity" / "SOUL.md").write_text("You are Soma.")
    staged_seen = []

    def serve(staged):
        staged_seen.append(staged)
        return "cand"

    res = s.try_promote(craft, FakeVerifier({"base": 0.5, "cand": 0.6}), baseline_endpoint="base", candidate_endpoint=serve, min_delta=0.05)
    assert res.promoted and res.epoch["epoch"] == 1 and s.epoch["epoch"] == 1
    assert staged_seen[0].parent.name == "staging"
    assert res.epoch["scores"]["pass_rate"] == 0.6 and res.epoch["receipts"][0]["level"] == "self"
    bundle.verify()

    r = s.respond("my no_std build wants a panic_handler", session="s1")
    assert r.text.startswith("echo:") and r.epoch == 1 and r.skills == ["panic-handler"]
    assert seen[-1]["adapters"].endswith("crafts/rust-nostd@0.1.0.craft/adapters")
    assert seen[-1]["messages"][0]["role"] == "system" and "You are Soma." in seen[-1]["messages"][0]["content"]
    assert "Define #[panic_handler]." in seen[-1]["messages"][0]["content"]
    r2 = s.respond("what is 2+2?")
    assert r2.crafts == [] and "adapters" not in seen[-1]

    s.record_verdict(r.turn_id, True, verifier="cargo check")
    (turn, verdict), = s.log.verified_turns(passed=True)
    assert turn["crafts"] == [res.epoch["crafts"][0]["hash"]] and turn["epoch"] == 1

    s.rollback(reason="test")
    assert s.epoch["epoch"] == 0 and s.respond("no_std panic_handler").crafts == []


def test_gate_fail_leaves_everything_untouched(bundle, craft, llm):
    s = soma_with(bundle, llm[0])
    before = (bundle.root / "manifest.toml").read_bytes()
    res = s.try_promote(craft, FakeVerifier({"base": 0.5, "cand": 0.5}), baseline_endpoint="base", candidate_endpoint="cand")
    assert not res.promoted and "pass_rate" in res.reasons[0]
    assert (bundle.root / "manifest.toml").read_bytes() == before and bundle.epochs() == [0]
    assert not list((bundle.root / "staging").glob("*.craft")) and not list((bundle.root / "crafts").iterdir())
    res = s.try_promote(craft, FakeVerifier({"base": (0.5, 0.8), "cand": (0.9, 0.7)}), baseline_endpoint="base", candidate_endpoint="cand")
    assert not res.promoted and "general" in res.reasons[0]


def test_verifier_crash_is_not_a_decision(bundle, craft, llm):
    class Broken:
        def run(self, **kw):
            raise VerifierError("qemu missing")

    s = soma_with(bundle, llm[0])
    with pytest.raises(VerifierError):
        s.try_promote(craft, Broken(), baseline_endpoint="base", candidate_endpoint="cand")
    assert bundle.epochs() == [0] and not list((bundle.root / "staging").glob("*.craft"))


def test_another_process_flip_is_picked_up(bundle, craft, llm):
    a, b = soma_with(bundle, llm[0]), soma_with(bundle, llm[0])
    a.try_promote(craft, FakeVerifier({"base": 0.5, "cand": 0.7}), baseline_endpoint="base", candidate_endpoint="cand")
    assert b.epoch["epoch"] == 0
    assert b.respond("no_std").epoch == 1


def test_no_adapter_capable_endpoint_falls_back_to_base(bundle, craft, llm):
    s = soma_with(bundle, llm[0], adapter=False)
    s.try_promote(craft, FakeVerifier({"base": 0.5, "cand": 0.7}), baseline_endpoint="base", candidate_endpoint="cand")
    r = s.respond("no_std")
    assert r.crafts == [] and r.adapter is None
    assert next(s.log.read(kind="turn"))["data"]["routed"] == ["rust-nostd"]


def test_cli_round_trip(tmp_path, capsys):
    base = tmp_path / "model"
    base.mkdir()
    (base / "weights.safetensors").write_bytes(b"w")
    root = tmp_path / "x.soma"
    assert main(["init", str(root), "--name", "x", "--base-id", "test/base", "--base-path", str(base)]) == 0
    assert main(["status", "-C", str(root)]) == 0
    assert main(["verify", "-C", str(root)]) == 0
    assert main(["rollback", "-C", str(root)]) == 1
    out = capsys.readouterr()
    assert "epoch    0" in out.out and "nothing to roll back" in out.err


def test_cli_promote_with_saved_baseline(bundle, craft, tmp_path, capsys):
    import sys

    from conftest import report

    script = tmp_path / "suite.py"
    script.write_text(f"import json, sys\njson.dump({report(0.7)!r}, open(sys.argv[2], 'w'))\n")
    base = tmp_path / "baseline.json"
    b = report(0.5)
    b["target"]["base_hash"] = bundle.active()["spine"]["hash"]
    base.write_text(json.dumps(b))
    tmpl = f"{sys.executable} {script} {{endpoint}} {{out}}"
    assert main(["promote", str(craft), "-C", str(bundle.root), "--verifier", tmpl, "--candidate", "http://c/v1"]) == 2
    assert main(["promote", str(craft), "-C", str(bundle.root), "--verifier", tmpl, "--candidate", "http://c/v1",
                 "--baseline-report", str(base)]) == 0
    assert "promoted: now at epoch 1" in capsys.readouterr().out
    assert (bundle.root / "staging" / "reports" / "rust-nostd@0.1.0.baseline.json").is_file()


def test_record_verdict_unknown_turn_uses_index_without_full_scan(bundle, monkeypatch):
    s = Soma(bundle, ModelRouter([]))
    turn_id = s.log.append("turn", {"prompt": "p", "response": "r"}, epoch=0)
    assert s.log.get(turn_id)["data"]["prompt"] == "p"
    assert s.log.get("unknown-id") is None

    def _boom(*_args, **_kwargs):
        raise AssertionError("full experience scan should not run for indexed lookup")

    monkeypatch.setattr(s.log, "read", _boom)
    verdict_id = s.record_verdict("unknown-turn-id", False, verifier="cargo", detail="failed")
    assert verdict_id
    verdict_id2 = s.record_verdict(turn_id, True, verifier="cargo")
    assert verdict_id2


def test_serving_on_zebra_mounts_the_craft_by_hash(bundle, craft, llm):
    from conftest import LOADED_CRAFTS

    url, seen = llm
    s = Soma(bundle, ModelRouter([Endpoint("zebra", url, kind="zebra")]))
    res = s.try_promote(craft, FakeVerifier({"base": 0.5, "cand": 0.6}), baseline_endpoint="base", candidate_endpoint=lambda staged: "cand", min_delta=0.05)
    assert res.promoted
    craft_hash = res.epoch["crafts"][0]["hash"]
    # The server holds the craft under its hash, as `zebra serve --craft <hash>=<dir>` loads it.
    LOADED_CRAFTS.append(craft_hash)
    r = s.respond("my no_std build wants a panic_handler")
    assert r.crafts == [craft_hash] and seen[-1]["crafts"] == [{"id": craft_hash, "scale": 1.0}] and "adapters" not in seen[-1]
    r = s.respond("what is 2+2?")
    assert r.crafts == [] and "crafts" not in seen[-1]
    # A server that does not hold the craft is an error, not a reply from the bare base.
    LOADED_CRAFTS.clear()
    from soma.models import ModelError
    with pytest.raises(ModelError, match="not loaded"):
        s.respond("my no_std build wants a panic_handler")

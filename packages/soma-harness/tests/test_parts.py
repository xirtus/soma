# SPDX-License-Identifier: GPL-3.0-or-later
import json
import sys

import pytest

import soma_contract as sc
from soma import CommandVerifier, CraftRouter, ExperienceLog, Handbook, SkillStore, run_gate
from soma.crafts import load_crafts
from soma.handbook import handbook_ref
from soma.models import Endpoint, ModelError, ModelRouter, text_of
from soma.skills import Skill
from soma.verify import VerifierError

from conftest import BASE, FakeVerifier, make_craft, report
from test_bundle import add


def test_router_hard_routes_by_keyword_and_group(bundle, tmp_path):
    add(bundle, make_craft(tmp_path / "a", name="rust-nostd", keywords=("no_std", "panic_handler"), domains=("rust",)))
    add(bundle, make_craft(tmp_path / "b", name="py-async", keywords=("asyncio",), domains=("python",), payload=b"\x02" * 8))
    add(bundle, make_craft(tmp_path / "c", name="elf-lift", keywords=("ELF", "objdump"), domains=("re",), group="re", payload=b"\x03" * 8))
    r = CraftRouter(load_crafts(bundle))
    assert [c.name for c in r.select("why does my no_std crate need a panic_handler?")] == ["rust-nostd"]
    assert [c.name for c in r.select("asyncio gather hangs")] == ["py-async"]
    # same exclusive group: only the stronger match is mounted
    assert [c.name for c in r.select("port this asyncio code to no_std rust with a panic_handler")] == ["rust-nostd"]
    assert {c.name for c in r.select("objdump this ELF and explain the no_std startup")} == {"elf-lift", "rust-nostd"}
    assert r.select("what is the capital of France") == []
    assert [c.name for c in r.select("hello", domains=["python"])] == ["py-async"]
    assert r.select("no_std")[0].adapter_dir.name == "adapters"


def test_handbook_exact_lookup_and_hash_pin(bundle):
    d = bundle.root / "handbooks" / "sysv.handbook"
    d.mkdir()
    (d / "registers.json").write_text(json.dumps({"rdi": {"width": 64, "role": "arg0"}, "order": ["rdi", "rsi"]}))
    (d / "notes.md").write_text("# SysV\nThe red zone is 128 bytes.\n")
    ref = handbook_ref("sysv", "0.1.0", d, bundle.root)
    bundle.promote(bundle.propose(add_handbooks=[ref]), require_receipt=False)
    hb = Handbook("sysv", d, ref["hash"])
    assert hb.get("registers.rdi.width") == 64
    assert hb.get("registers.order.1") == "rsi"
    assert hb.get("registers.r99.width") is None
    assert hb.search("red zone") == [("notes:2", "The red zone is 128 bytes.")]
    (d / "registers.json").write_text("{}")
    with pytest.raises(Exception, match="does not match"):
        bundle.verify()


def test_experience_log_links_verdicts_to_turns(tmp_path):
    log = ExperienceLog(tmp_path / "exp")
    t1 = log.append("turn", {"prompt": "a", "response": "b"}, session="s", epoch=3, crafts=["blake3:" + "0" * 64])
    t2 = log.append("turn", {"prompt": "c", "response": "d"}, session="s", epoch=3)
    log.append("verdict", {"passed": True, "verifier": "cargo test"}, ref=t1)
    log.append("verdict", {"passed": False, "verifier": "cargo test"}, ref=t2)
    assert len(list(log.read(kind="turn"))) == 2
    good = list(log.verified_turns(passed=True))
    assert len(good) == 1 and good[0][0]["data"]["prompt"] == "a" and good[0][0]["epoch"] == 3
    with pytest.raises(ValueError):
        log.append("bogus", {})
    f = next((tmp_path / "exp").glob("*.jsonl"))
    with open(f, "a") as fh:
        fh.write('{"id": "torn", "ts"')  # crash mid-write
    assert len(list(log.read())) == 4


def test_skills_store(tmp_path):
    s = SkillStore(tmp_path / "skills")
    s.add(Skill("fix-linker-errors", "Diagnose undefined symbol errors in no_std Rust builds", "1. Read the map file.", ["rust", "linker"]))
    s.add(Skill("write-commit", "Write a commit message", "Imperative mood.", ["git"]))
    assert [x.name for x in s.search("rust linker says undefined symbol")] == ["fix-linker-errors"]
    assert s.search("weather") == []
    assert s.get("write-commit").body == "Imperative mood." and s.get("write-commit").tags == ["git"]
    with pytest.raises(FileExistsError):
        s.add(Skill("write-commit", "x", "y"))
    with pytest.raises(ValueError):
        s.add(Skill("../evil", "x", "y"))
    s.record_use("write-commit", passed=True)
    s.record_use("write-commit", passed=False)
    assert s.stats()["write-commit"] == {"uses": 2, "passed": 1, "failed": 1}


def test_model_router_roles_failover_and_adapter(llm):
    url, seen = llm
    dead = Endpoint("dead", "http://127.0.0.1:9/v1", roles=["chat"], timeout_s=1)
    live = Endpoint("live", url, model="m", roles=["chat", "code"], adapter_param="adapters")
    r = ModelRouter([dead, live])
    ep, resp = r.chat([{"role": "user", "content": "hi"}], temperature=0)
    assert ep.name == "live" and text_of(resp) == "echo: hi" and seen[-1]["temperature"] == 0 and "adapters" not in seen[-1]
    r.chat([{"role": "user", "content": "x"}], role="code", adapter_path="/a/b")
    assert seen[-1]["adapters"] == "/a/b" and seen[-1]["model"] == "m"
    with pytest.raises(ModelError, match="no endpoint"):
        r.chat([], role="vision")
    with pytest.raises(ModelError, match="all endpoints failed"):
        ModelRouter([dead]).chat([{"role": "user", "content": "x"}])


def test_backend_kinds_mount_crafts_their_own_way(llm):
    from conftest import LOADED_CRAFTS
    from soma.models import zebra_serve_args

    url, seen = llm
    h = sc.hash_bytes(b"craft")
    msg = [{"role": "user", "content": "x"}]

    # Zebra: by hash, never by path, and only a hash the server says it holds.
    zebra = ModelRouter([Endpoint("z", url, kind="zebra")])
    with pytest.raises(ModelError, match="not loaded"):
        zebra.chat(msg, adapter_path="/a/b", craft_hash=h)
    LOADED_CRAFTS.append(h)
    zebra.chat(msg, adapter_path="/a/b", craft_hash=h)
    assert seen[-1]["crafts"] == [{"id": h, "scale": 1.0}] and "adapters" not in seen[-1]
    zebra.chat(msg, adapter_path="/a/b", craft_hash=h, craft_scale=0.5)
    assert seen[-1]["crafts"] == [{"id": h, "scale": 0.5}]
    zebra.chat(msg)
    assert "crafts" not in seen[-1]
    with pytest.raises(ModelError, match="by hash"):
        zebra.chat(msg, adapter_path="/a/b")

    # mlx_lm: by path.
    ModelRouter([Endpoint("m", url, kind="mlx_lm")]).chat(msg, adapter_path="/a/b", craft_hash=h)
    assert seen[-1]["adapters"] == "/a/b" and "crafts" not in seen[-1]

    # openai: a craft is never sent, and never silently dropped either.
    n = len(seen)
    with pytest.raises(ModelError, match="can mount an adapter"):
        ModelRouter([Endpoint("o", url)]).chat(msg, adapter_path="/a/b", craft_hash=h)
    assert len(seen) == n

    # Zebra first, mlx_lm as the fallback when Zebra does not hold the craft.
    LOADED_CRAFTS.clear()
    ep, _ = ModelRouter([Endpoint("z", url, kind="zebra"), Endpoint("m", url, kind="mlx_lm")]).chat(msg, adapter_path="/a/b", craft_hash=h)
    assert ep.name == "m" and seen[-1]["adapters"] == "/a/b"

    with pytest.raises(ModelError, match="unknown kind"):
        Endpoint("bad", url, kind="llama")
    assert zebra_serve_args("/m/base.gguf", [(h, "/b/crafts/c.craft")], port=8081, extra=["--exact"]) == [
        "zebra", "serve", "/m/base.gguf", "--host", "127.0.0.1", "--port", "8081", "--craft", f"{h}=/b/crafts/c.craft", "--exact"]


def test_run_gate_builds_consistent_receipt():
    subject = {"kind": "craft", "name": "c", "version": "0.1.0", "hash": sc.hash_bytes(b"c")}
    v = FakeVerifier({"base": (0.5, 0.8), "cand": (0.6, 0.8), "worse": (0.6, 0.7)})
    r, b, c = run_gate(v, subject=subject, base=BASE, baseline_endpoint="base", candidate_endpoint="cand", min_delta=0.05)
    assert r["gate"]["passed"] and r["attestation"]["level"] == "self"
    assert c["target"]["crafts"] == [subject["hash"]] and r["results"]["candidate_report"] == sc.content_hash(c)
    sc.check_receipt_matches(r, subject_hash=subject["hash"], base_hash=BASE["hash"])
    r2, _, _ = run_gate(v, subject=subject, base=BASE, baseline_endpoint="base", candidate_endpoint="worse", min_delta=0.05, baseline_report=b)
    assert not r2["gate"]["passed"] and "general" in r2["gate"]["reasons"][0]
    assert v.calls == ["base", "cand", "worse"]  # cached baseline was reused


def test_command_verifier_contract(tmp_path):
    script = tmp_path / "suite.py"
    script.write_text(
        "import json, sys\n"
        "endpoint, out, seed = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "if endpoint == 'crash': sys.exit(2)\n"
        "if endpoint == 'silent': sys.exit(0)\n"
        f"r = {report(0.5)!r}\n"
        "if endpoint == 'bad': r['metrics'] = 'nope'\n"
        "json.dump(r, open(out, 'w'))\n"
    )
    v = CommandVerifier(f"{sys.executable} {script} {{endpoint}} {{out}} {{seed}}")
    assert v.run(endpoint="http://x/v1", model="m")["metrics"]["pass_rate"] == 0.5
    for ep, msg in (("crash", "exited 2"), ("silent", "no report"), ("bad", "invalid report")):
        with pytest.raises(VerifierError, match=msg):
            v.run(endpoint=ep, model="m")
    with pytest.raises(ValueError):
        CommandVerifier("run --no-placeholders")

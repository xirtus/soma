"""Distillery skeleton with a scripted teacher. No network, no MLX (except the last test)."""

import json
import sys

import pytest

from mlx_recover.distillery import craft, handbook as hb
from mlx_recover.distillery.teacher import PolicyError, TeacherSpec, load_teachers

SOURCE = """\
## HDA controller registers
GCAP   offset 0x00, 2 bytes   Global Capabilities
GCTL   offset 0x08, 4 bytes   Global Control
The CORB size register CORBSIZE lives at offset 0x4E.
"""


class Scripted:
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def ask(self, prompt, *, system="", temperature=0.0, seed=None):
        self.calls.append(prompt)
        r = self.replies[(len(self.calls) - 1) % len(self.replies)]
        return r if isinstance(r, str) else json.dumps(r)


def test_source_facts_need_a_real_quote_containing_the_value():
    teacher = Scripted(
        [
            [
                {"key": "hda.gctl.offset", "value": "0x08", "quote": "GCTL   offset 0x08, 4 bytes"},
                {"key": "hda.gctl.width_bytes", "value": 4, "quote": "GCTL offset 0x08, 4 bytes"},  # whitespace differs: fine
                {"key": "hda.gcap.offset", "value": "0x02", "quote": "GCAP   offset 0x00, 2 bytes"},  # value not in quote
                {"key": "hda.statests.offset", "value": "0x0E", "quote": "STATESTS offset 0x0E"},  # invented quote
                {"key": "!!!", "value": 1, "quote": "x"},
            ]
        ]
    )
    entries = hb.extract_from_source(teacher, "spec.md", SOURCE)
    levels = {e.key: e.level for e in entries}
    assert levels == {
        "hda.gctl.offset": "verified",
        "hda.gctl.width_bytes": "verified",
        "hda.gcap.offset": "unverified",
        "hda.statests.offset": "unverified",
    }


def test_teacher_proposed_facts_only_reach_consistent():
    stable = hb.propose_from_teacher(Scripted([{"value": "0x4E"}]), "hda.corbsize.offset", "Offset of CORBSIZE?")
    assert (stable.level, stable.value, stable.origin) == ("consistent", "0x4E", "teacher_proposed")
    flaky = hb.propose_from_teacher(
        Scripted([{"value": "0x4E"}, {"value": "0x4C"}, {"value": "0x40"}]), "hda.corbsize.offset", "?"
    )
    assert flaky.level == "unverified"
    unsure = hb.propose_from_teacher(Scripted([{"value": None}, "I think it might be\none of several things"]), "k", "?")
    assert unsure.level == "unverified" and unsure.value is None


def test_small_teacher_habits_are_tolerated():
    # Bare answers instead of JSON (what Llama-3.2-3B did with "%rdi").
    bare = hb.propose_from_teacher(Scripted(["%rdi", "`%rdi`", '{"value": "%rdi"}']), "abi.arg0", "?", samples=3)
    assert (bare.level, bare.value) == ("consistent", "%rdi")
    # A reply cut off mid-array still yields its complete objects, and prose keys are slugged.
    cut = '[{"key": "GCTL Offset", "value": "0x08", "quote": "GCTL   offset 0x08"}, {"key": "hda.gcap", "val'
    entries = hb.extract_from_source(Scripted([cut]), "spec.md", SOURCE)
    assert [(e.key, e.level) for e in entries] == [("gctl_offset", "verified")]


def test_quotes_survive_dropped_backticks_and_trailing_ellipsis():
    src = "Merging produces a new craft with `provenance.method = \"merge\"` and parents listed."
    e = hb.Entry("provenance.method", "merge", "source", 'new craft with provenance.method = "merge"...')
    assert hb.check_source_match(e, src)


def test_source_paths_with_dotdot_are_read(tmp_path, monkeypatch):
    from mlx_recover.distillery.cli import _source_files

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("x")
    (tmp_path / "docs" / ".hidden").mkdir()
    (tmp_path / "docs" / ".hidden" / "b.md").write_text("x")
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    assert [f.name for f in _source_files(["../docs/a.md"])] == ["a.md"]
    assert [f.name for f in _source_files(["../docs"])] == ["a.md"]
    with pytest.raises(SystemExit):
        list(_source_files(["../nope.md"]))


def test_command_check_promotes_a_proposed_fact():
    e = hb.propose_from_teacher(Scripted([{"value": 78}]), "hda.corbsize.offset", "?")
    probe = f"{sys.executable} -c \"import json,sys; sys.exit(json.load(open(sys.argv[1]))['value'] != 78)\" {{entry}}"
    assert hb.check_command(e, probe)
    e.value = 79
    assert not hb.check_command(e, probe)


def test_seal_keeps_only_what_earned_its_level(tmp_path):
    sc = pytest.importorskip("soma_contract")
    good = hb.Entry("hda.gctl.offset", "0x08", "source", "GCTL   offset 0x08", "spec.md")
    assert hb.check_source_match(good, SOURCE)
    good.level = "verified"
    guess = hb.propose_from_teacher(Scripted([{"value": "0x4E"}]), "hda.corbsize.offset", "?")
    junk = hb.Entry("hda.statests.offset", "0x0E", "source", "nope", "spec.md")
    out = tmp_path / "amd-hda.handbook"

    s = hb.seal(out, "amd-hda", "0.1.0", "Apache-2.0", [good, guess, junk], {"spec.md": sc.hash_bytes(SOURCE.encode())})
    assert (s["sealed"], s["rejected"]) == (1, 2)
    assert json.loads((out / "facts.json").read_text()) == {"hda": {"gctl": {"offset": "0x08"}}}
    assert json.loads((out / "evidence.json").read_text())["hda.gctl.offset"]["level"] == "verified"
    assert s["hash"] == sc.tree_hash(out)
    rejected = json.loads((tmp_path / "amd-hda.handbook.rejected.json").read_text())
    assert {r["key"] for r in rejected} == {"hda.corbsize.offset", "hda.statests.offset"}
    assert sorted(p.name for p in out.iterdir()) == ["evidence.json", "facts.json", "handbook.toml"]

    # Opting in lets self-consistent teacher knowledge through, labelled as such.
    s = hb.seal(out, "amd-hda", "0.1.0", "Apache-2.0", [good, guess, junk], min_level="consistent")
    assert s["levels"] == {"verified": 1, "consistent": 1}


def test_conflicts_and_failed_verify_seal_nothing(tmp_path):
    pytest.importorskip("soma_contract")
    a = hb.Entry("x.y", 1, "source", level="verified")
    b = hb.Entry("x.y", 2, "source", level="verified")
    sealed, rejected = hb.resolve([a, b])
    assert sealed == [] and len(rejected) == 2
    # A verified fact beats a merely consistent one that disagrees.
    c = hb.Entry("x.y", 2, "teacher_proposed", level="consistent")
    sealed, rejected = hb.resolve([hb.Entry("x.y", 1, "source", level="verified"), c], "consistent")
    assert [e.value for e in sealed] == [1] and rejected == [c]

    out = tmp_path / "h.handbook"
    with pytest.raises(ValueError, match="verify command failed"):
        hb.seal(out, "h", "0.1.0", "MIT", [hb.Entry("k", 1, "source", level="verified")], verify=f"{sys.executable} -c 'raise SystemExit(1)'")
    assert not out.exists()
    with pytest.raises(ValueError, match="nothing to seal"):
        hb.seal(out, "h", "0.1.0", "MIT", [hb.Entry("k", 1, "source")])


def test_empty_source_and_proposed_values_are_rejected(tmp_path):
    empty_reply = [{"key": "x.y", "value": "   ", "quote": "GCTL offset 0x08, 4 bytes"}]
    entries = hb.extract_from_source(Scripted([empty_reply]), "spec.md", SOURCE)
    assert entries == []
    e = hb.Entry("hda.gctl.offset", "   ", "source", "GCTL   offset 0x08, 4 bytes")
    assert not hb.check_source_match(e, SOURCE)
    proposal = hb.propose_from_teacher(Scripted([{"value": "  "}]), "k", "?")
    assert proposal.level == "unverified" and proposal.value is None

    # Failed verification preserves an existing handbook on disk.
    sc = pytest.importorskip("soma_contract")
    out = tmp_path / "existing.handbook"
    good = hb.Entry("hda.gctl.offset", "0x08", "source", "GCTL   offset 0x08", "spec.md")
    assert hb.check_source_match(good, SOURCE)
    good.level = "verified"
    s = hb.seal(out, "h", "0.1.0", "MIT", [good])
    before_hash = sc.tree_hash(out)
    assert s["hash"] == before_hash
    with pytest.raises(ValueError, match="verify command failed"):
        hb.seal(
            out, "h", "0.2.0", "MIT",
            [hb.Entry("hda.gctl.offset", "0x08", "source", level="verified")],
            verify=f"{sys.executable} -c 'raise SystemExit(1)'",
        )
    assert out.is_dir() and sc.tree_hash(out) == before_hash


def test_hf_teacher_tokenizer_uses_cached_snapshot(tmp_path, monkeypatch):
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(
        "mlx_recover.distillery.teacher.resolve_cached_tokenizer_path",
        lambda hf_repo, revision="": str(snap),
    )
    spec = TeacherSpec(name="cached", hf_repo="org/model", license="MIT")
    assert spec.tokenizer == str(snap)
    mode, _ = craft.choose_mode(spec.tokenizer, str(snap), True)
    assert mode == "on_policy"


def test_handbook_seal_emits_contract_readable_files(tmp_path):
    import tomllib

    pytest.importorskip("soma_contract")
    out = tmp_path / "h.handbook"
    s = hb.seal(out, "h", "0.1.0", "MIT", [hb.Entry("hda.gctl.offset", "0x08", "source", level="verified")])
    assert sorted(p.name for p in out.iterdir()) == ["evidence.json", "facts.json", "handbook.toml"]
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    meta = tomllib.loads((out / "handbook.toml").read_text(encoding="utf-8"))
    evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert facts["hda"]["gctl"]["offset"] == "0x08"
    assert meta["schema"] == "fnords.handbook/0.1"
    assert meta["entries"] == 1 and meta["levels"] == {"verified": 1}
    assert evidence["hda.gctl.offset"]["level"] == "verified"
    assert s["hash"].startswith("blake3:")


def test_teachers_must_be_open_weight_with_a_recorded_licence(tmp_path):
    f = tmp_path / "teachers.toml"
    f.write_text(
        '[teacher.deepseek]\nhf_repo = "deepseek-ai/DeepSeek-V4"\nlicense = "MIT"\nbase_url = "https://api.example.com/v1"\n'
        '[teacher.nemotron]\nhf_repo = "nvidia/some-nemotron"\nlicense = "nvidia-open-model-license"\n'
    )
    specs = load_teachers(f)
    specs["deepseek"].require_trainable()
    assert specs["deepseek"].record() == {
        "name": "deepseek", "hf_repo": "deepseek-ai/DeepSeek-V4", "revision": "", "license": "MIT", "served_by": "api.example.com",
    }
    with pytest.raises(PolicyError, match="not one of the plainly permissive"):
        specs["nemotron"].require_trainable()
    specs["nemotron"].outputs_trainable = "yes"
    specs["nemotron"].require_trainable()
    assert specs["nemotron"].scores_tokens and not specs["deepseek"].scores_tokens  # local can score, endpoint cannot

    with pytest.raises(PolicyError, match="open-weight"):
        TeacherSpec(name="closed", hf_repo="", license="proprietary", base_url="https://api.example.com/v1")
    with pytest.raises(PolicyError, match="licence"):
        TeacherSpec(name="x", hf_repo="org/model", license="")


def test_mode_selection(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, body in ((a, "{}"), (b, '{"x":1}')):
        d.mkdir()
        (d / "tokenizer.json").write_text(body)
    assert craft.choose_mode(str(a), str(a), True)[0] == "on_policy"
    assert craft.choose_mode(str(a), str(a), False)[0] == "off_policy_replay"
    assert craft.choose_mode(str(a), str(b), True)[0] == "off_policy_replay"
    assert craft.choose_mode("", str(b), True)[0] == "off_policy_replay"  # unknown is treated as different
    assert craft.choose_mode(None, None, False, has_teacher=False)[0] == "self_privileged"


def test_offpolicy_dataset_filters_and_mixes_replay(tmp_path):
    teacher = Scripted(["fn a() {}", "", "REFUSE", "fn b() {}", "fn c() {}"])
    replay = [{"messages": [{"role": "user", "content": f"old {i}"}, {"role": "assistant", "content": "ok"}]} for i in range(10)]
    s = craft.build_offpolicy_dataset(
        [f"p{i}" for i in range(5)], teacher, tmp_path / "d" / "train.jsonl", replay, replay_ratio=0.25,
        keep=lambda p, a: a != "REFUSE",
    )
    assert (s["teacher_rows"], s["dropped"], s["replay_rows"]) == (3, 2, 1)
    rows = [json.loads(l) for l in (tmp_path / "d" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all(r["messages"][-1]["role"] == "assistant" for r in rows)
    assert sum(r["messages"][0]["content"].startswith("old") for r in rows) == 1


def test_local_mlx_teacher_runs(tiny):
    from mlx_recover.distillery.teacher import connect

    spec = TeacherSpec(name="tiny", hf_repo="local/tiny", license="MIT", local_path=tiny["model"])
    t = connect(spec)
    t.max_tokens = 4
    assert isinstance(t.ask("w1 w2 w3", seed=0), str)
    assert spec.record()["served_by"] == "local-mlx"

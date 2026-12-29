"""Resume, failure and gate behaviour with fake stage implementations. No MLX needed."""

import json

import pytest

from mlx_recover import runner
from mlx_recover.recipe import Recipe
from mlx_recover.stages.validate_gate import check


def recipe(max_kl=1.0, bits=4):
    return Recipe.model_validate(
        {
            "name": "t",
            "base": "org/model",
            "data": {"path": "calib.jsonl"},
            "stages": [
                {"stage": "teacher_dump"},
                {"stage": "quantize_mixed", "default_bits": bits},
                {"stage": "validate_gate", "max_kl": max_kl},
                {"stage": "recover_dwq"},
            ],
        }
    )


def fakes(calls, kl=0.5):
    def stage(name):
        def impl(ctx, plan):
            calls.append(name)
            return {"ok": True}

        return impl

    def gate(ctx, plan):
        calls.append("validate_gate")
        fails = check(plan.stage, {"kl": kl}, None)
        if fails:
            raise runner.GateFailed("; ".join(fails))
        return {"passed": True}

    impls = {k: stage(k) for k in ("teacher_dump", "quantize_mixed", "recover_dwq")}
    impls["validate_gate"] = gate
    return impls


def test_resume_skips_done_and_reruns_changed(tmp_path):
    calls = []
    runner.run(recipe(), tmp_path, impls=fakes(calls), log=lambda s: None)
    assert calls == ["teacher_dump", "quantize_mixed", "validate_gate", "recover_dwq"]

    calls.clear()
    runner.run(recipe(), tmp_path, impls=fakes(calls), log=lambda s: None)
    assert calls == []

    runner.run(recipe(bits=3), tmp_path, impls=fakes(calls), log=lambda s: None)
    assert calls == ["quantize_mixed", "validate_gate", "recover_dwq"]  # teacher dump reused

    calls.clear()
    runner.run(recipe(bits=3), tmp_path, impls=fakes(calls), force=True, log=lambda s: None)
    assert len(calls) == 4


def test_gate_failure_stops_the_run_and_is_recorded(tmp_path):
    calls = []
    with pytest.raises(runner.GateFailed, match="max_kl"):
        runner.run(recipe(max_kl=0.1), tmp_path, impls=fakes(calls), log=lambda s: None)
    assert "recover_dwq" not in calls
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["stages"]["validate_gate"]["status"] == "gate_failed"
    assert "recover_dwq" not in state["stages"]

    # Fix the gate: only the gate and what follows run again.
    calls.clear()
    runner.run(recipe(max_kl=1.0), tmp_path, impls=fakes(calls), log=lambda s: None)
    assert calls == ["validate_gate", "recover_dwq"]


def test_until(tmp_path):
    calls = []
    runner.run(recipe(), tmp_path, impls=fakes(calls), until="quantize_mixed", log=lambda s: None)
    assert calls == ["teacher_dump", "quantize_mixed"]


def test_gate_check_thresholds():
    from mlx_recover.recipe import ValidateGate

    g = ValidateGate(stage="validate_gate", max_kl=0.1, min_top1_agreement=0.9, max_ppl_ratio=1.05, baseline="b")
    assert check(g, {"kl": 0.05, "top1_agreement": 0.95, "ppl": 10.0}, {"ppl": 10.0}) == []
    fails = check(g, {"kl": 0.2, "top1_agreement": 0.5, "ppl": 11.0}, {"ppl": 10.0})
    assert len(fails) == 3
    # A threshold on a metric that was not measured is a failure, never a silent pass.
    assert check(ValidateGate(stage="validate_gate", max_kl=0.1), {"ppl": 3.0}, None)
    assert check(ValidateGate(stage="validate_gate"), {"ppl": 3.0, "eval_cmd_exit": 1}, None)


def test_ppl_ratio_is_reported_whenever_a_baseline_is_given():
    from mlx_recover.recipe import ValidateGate

    m = {"ppl": 12.0}
    assert check(ValidateGate(stage="validate_gate", baseline="b"), m, {"ppl": 10.0}) == []
    assert m["ppl_ratio"] == 1.2


def test_suite_rule_matches_the_contract():
    from mlx_recover.recipe import ValidateGate
    from mlx_recover.stages.validate_gate import check_suite

    g = ValidateGate(stage="validate_gate", suite={"cmd": ["x"], "min_delta": 0.0, "max_regression": 0.05})
    base = {"suite/pass_rate": 0.5, "suite/pass_rate/compile": 0.9}
    assert check_suite(g, {"suite/pass_rate": 0.5, "suite/pass_rate/compile": 0.86}, base) == []
    assert check_suite(g, {"suite/pass_rate": 0.45, "suite/pass_rate/compile": 0.9}, base)  # primary fell
    assert check_suite(g, {"suite/pass_rate": 0.6, "suite/pass_rate/compile": 0.8}, base)  # other metric regressed
    assert check_suite(g, {"suite/pass_rate": 0.6}, base)  # metric missing from candidate
    assert check_suite(g, {"suite/pass_rate": 0.6}, None)  # no baseline and no floor: cannot decide
    assert check_suite(g, {}, base) == ["suite did not report 'pass_rate'"]


def test_calib_builds_balanced_local_text(tmp_path):
    from mlx_recover.calib import build

    big, small = tmp_path / "big", tmp_path / "small"
    (big / "src").mkdir(parents=True)
    (big / "target").mkdir()
    small.mkdir()
    for i in range(6):
        (big / "src" / f"m{i}.rs").write_text("".join(f"fn f{i}_{j}() -> u32 {{ {j} }}\n" for j in range(120)))
    (big / "target" / "gen.rs").write_text("fn generated() {}\n" * 200)
    (big / "Cargo.lock").write_text("x = 1\n" * 500)
    (big / "min.js").write_text("a" * 5000)
    (small / "notes.md").write_text("A line of notes about the driver.\n" * 100)
    s = build([str(big), str(small)], str(tmp_path / "c.jsonl"), max_rows=8, chunk_chars=400)
    rows = [json.loads(l)["text"] for l in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert s["rows"] == 8 and s["files"] == 7
    assert not any("generated" in r or r.startswith("x = 1") or r.startswith("aaaa") for r in rows)
    assert sum("notes about the driver" in r for r in rows) >= 1  # the small source is not crowded out
    assert len(set(rows)) == len(rows)


def test_suite_needs_cmd_or_evals_and_builds_the_runner_command(monkeypatch, tmp_path):
    import pytest
    from pydantic import ValidationError

    from mlx_recover.recipe import SuiteConfig
    from mlx_recover.stages.validate_gate import server_argv, suite_cmd

    with pytest.raises(ValidationError, match="exactly one"):
        SuiteConfig()
    with pytest.raises(ValidationError, match="exactly one"):
        SuiteConfig(cmd=["x"], evals="smoke")
    s = SuiteConfig(evals="smoke", max_tokens=1024)
    cmd = suite_cmd(s)
    assert cmd[1].endswith("evals/soma-eval") and cmd[2:4] == ["run", "--smoke"]
    assert cmd[cmd.index("--max-tokens") + 1] == "1024" and "{endpoint}" in cmd and "{out}" in cmd
    assert "--smoke" not in suite_cmd(SuiteConfig(evals="full"))

    monkeypatch.delenv("FNORDS_SERVER", raising=False)
    assert server_argv("mlx_lm", "m", "a", 9)[-4:] == ["--port", "9", "--adapter-path", "a"]
    monkeypatch.setenv("ZEBRA_BIN", "/opt/zebra")
    assert server_argv("zebra", "m.gguf", None, 9) == ["/opt/zebra", "serve", "m.gguf", "--port", "9"]
    assert server_argv("zebra", "m.gguf", "ad", 9, think=False) == [
        "/opt/zebra", "serve", "m.gguf", "--no-think", "--craft", "recovery=ad", "--mount", "recovery", "--port", "9"]
    m = server_argv("mlx_lm", "m", "a", 9, think=False)
    assert m[m.index("--chat-template-args") + 1] == '{"enable_thinking": false}' and m[-2:] == ["--adapter-path", "a"]
    assert server_argv(["srv", "{model}", "{port}"], "m", None, 9) == ["srv", "m", "9"]
    monkeypatch.setenv("FNORDS_SERVER", "env-srv {port}")
    assert server_argv("mlx_lm", "m", None, 9) == ["env-srv", "9"]

    monkeypatch.setenv("SOMA_EVALS", str(tmp_path))
    with pytest.raises(RuntimeError, match="SOMA_EVALS"):
        suite_cmd(s)


def test_suite_model_name_uses_default_model_for_mlx_lm_custom_cmd(monkeypatch):
    from mlx_recover.recipe import SuiteConfig
    from mlx_recover.stages.validate_gate import suite_model_name

    monkeypatch.delenv("FNORDS_SERVER", raising=False)
    custom = SuiteConfig(cmd=["eval", "{endpoint}", "{model}", "{out}", "{seed}"])
    evals = SuiteConfig(evals="smoke")
    assert suite_model_name(custom, "/models/x") == "default_model"
    assert suite_model_name(evals, "/models/x") == "default_model"
    assert suite_model_name(SuiteConfig(evals="smoke", server="zebra"), "/models/x") == "/models/x"
    assert suite_model_name(SuiteConfig(evals="smoke", server=["srv", "{model}"]), "/models/x") == "/models/x"
    monkeypatch.setenv("FNORDS_SERVER", "custom-srv {port}")
    assert suite_model_name(custom, "/models/x") == "/models/x"


def test_heldout_and_local_base_changes_invalidate_plan_digests(tmp_path):
    from mlx_recover import runner
    from mlx_recover.recipe import Recipe

    heldout = tmp_path / "held.jsonl"
    heldout.write_text('{"text": "alpha"}\n')
    base_dir = tmp_path / "base-model"
    base_dir.mkdir()
    weights = base_dir / "model.safetensors"
    weights.write_bytes(b"weights-v1")

    r = Recipe.model_validate(
        {
            "name": "t",
            "base": str(base_dir),
            "data": {"path": str(tmp_path / "calib.jsonl"), "heldout": str(heldout)},
            "stages": [{"stage": "teacher_dump"}],
        }
    )
    d0 = {p.id: p.digest for p in runner.plan(r)}

    heldout.write_text('{"text": "beta"}\n')
    d1 = {p.id: p.digest for p in runner.plan(r)}
    assert d1["teacher_dump"] != d0["teacher_dump"]

    heldout.write_text('{"text": "beta"}\n')
    weights.write_bytes(b"weights-v2-updated")
    d2 = {p.id: p.digest for p in runner.plan(r)}
    assert d2["teacher_dump"] != d1["teacher_dump"]


def test_plan_does_not_walk_calib_repos_and_keeps_fnords_rs_base_digest(tmp_path):
    from mlx_recover import runner
    from mlx_recover.recipe import Recipe, _digest

    repo_dir = tmp_path / "huge-repo"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("x = 1\n")
    r = Recipe.model_validate(
        {
            "name": "t",
            "base": "Qwen/Qwen3-0.6B",
            "data": {
                "path": str(tmp_path / "calib.jsonl"),
                "calib": {"kind": "repos", "repos": [str(repo_dir)]},
            },
            "stages": [{"stage": "teacher_dump"}],
        }
    )
    d_before = {p.id: p.digest for p in runner.plan(r)}
    (repo_dir / "b.py").write_text("y = 2\n")
    d_after = {p.id: p.digest for p in runner.plan(r)}
    # Changing files under calib.repos must not trigger recursive walking in plan().
    assert d_before == d_after
    # And the base digest matches the 3-element format used by fnords-rs `runner::plan()`.
    expected_base = _digest([r.base, r.seed, r.data.model_dump(mode="json")])
    dump_plan = runner.plan(r)[0]
    assert dump_plan.digest == _digest([dump_plan.stage.model_dump(mode="json"), [expected_base]])


def test_suite_signal_is_false_only_when_everything_scored_zero():
    from mlx_recover.stages.validate_gate import has_signal

    zero = {"suite/pass_rate": 0.0, "suite/pass_rate/bugfix": 0.0, "ppl": 10.0}
    assert not has_signal(zero, zero)
    assert not has_signal(zero, None)
    assert has_signal(zero, {"suite/pass_rate": 0.1})
    assert has_signal({"suite/pass_rate": 0.0, "suite/compile_rate": 0.4}, zero)


def test_small_model_gate():
    from mlx_recover.recipe import SuiteConfig, ValidateGate
    from mlx_recover.stages.validate_gate import build_rate, check_suite

    rep = {"suite": {"tasks": 21}, "ext": {"soma_evals": {"passed": 1, "total": 21,
           "failures": {"test_failed": 5, "compile_error": 15}}}}
    assert build_rate(rep) == {"suite/build_rate": 6 / 21}
    assert build_rate({"metrics": {}}) == {}
    with pytest.raises(ValueError, match="code_nll: true"):
        SuiteConfig(evals="smoke", max_code_nll_ratio=1.2)
    g = ValidateGate(stage="validate_gate", suite={"evals": "smoke", "code_nll": True, "max_code_nll_ratio": 1.2})
    base = {"suite/pass_rate": 0.0, "suite/build_rate": 6 / 21, "code_nll": 0.171}
    ok = {"suite/pass_rate": 0.0, "suite/build_rate": 6 / 21, "code_nll": 0.19}
    assert check_suite(g, ok, base) == []
    # The Fnords 0.6B smoke recipe as measured on the Mac: loss 1.34x and nothing builds.
    bad = {"suite/pass_rate": 0.0, "suite/build_rate": 0.0, "code_nll": 0.229}
    fails = check_suite(g, bad, base)
    assert any("build_rate dropped" in f for f in fails) and any("code_nll_ratio" in f for f in fails)
    assert check_suite(g, {"suite/pass_rate": 0.0, "suite/build_rate": 0.3}, base) == ["code_nll was not measured"]


def test_code_nll_only_gate():
    """`run: false`: no server, no tasks; the gate is the code_nll ratio alone."""
    from mlx_recover.recipe import SuiteConfig, ValidateGate
    from mlx_recover.stages.validate_gate import check_suite

    with pytest.raises(ValueError, match="code_nll: true"):
        SuiteConfig(evals="smoke", run=False)
    g = ValidateGate(stage="validate_gate", suite={"evals": "smoke", "run": False, "code_nll": True, "max_code_nll_ratio": 1.1})
    base = {"code_nll": 0.2}
    m = {"code_nll": 0.21}
    assert check_suite(g, m, base) == [] and m["code_nll_ratio"] == pytest.approx(1.05)
    assert check_suite(g, {"code_nll": 0.3}, base) == ["code_nll_ratio 1.5000 > max 1.1"]
    # Measured without a threshold: the ratio is still reported.
    g2 = ValidateGate(stage="validate_gate", suite={"evals": "smoke", "run": False, "code_nll": True})
    m2 = {"code_nll": 0.3}
    assert check_suite(g2, m2, base) == [] and m2["code_nll_ratio"] == pytest.approx(1.5)


def test_runner_builds_missing_calibration(tmp_path, monkeypatch):
    """`data.calib` writes `data.path` before the first stage, and only when it is missing."""
    from mlx_recover import runner
    from mlx_recover.recipe import Recipe

    docs = tmp_path / "docs.jsonl"
    docs.write_text("".join(json.dumps({"source": s, "id": str(i), "text": "".join(f"fn f{i}_{j}() {{}}\n" for j in range(300))}) + "\n"
                            for i, s in enumerate(["synth", "task", "synth", "task"])))
    out = tmp_path / "calib.jsonl"
    r = Recipe.model_validate({"name": "t", "base": "b", "data": {"path": str(out), "calib": {"kind": "code", "docs": str(docs), "max_rows": 12}},
                               "stages": [{"stage": "teacher_dump"}]})
    ctx = runner.run(r, workdir=tmp_path / "w", impls={"teacher_dump": lambda c, p: {}}, log=lambda s: None)
    assert ctx.state["calib"]["rows"] == 12 and out.exists()
    sha = ctx.state["calib"]["sha256"]
    out.write_text(out.read_text().splitlines()[0] + "\n")
    ctx = runner.run(r, workdir=tmp_path / "w", impls={"teacher_dump": lambda c, p: {}}, log=lambda s: None)
    assert ctx.state["calib"]["sha256"] != sha  # existing file reused, and its hash recorded


def test_changed_calibration_file_reruns_everything(tmp_path):
    """Same recipe, different calibration rows: nothing from the earlier run may count as done."""
    calib = tmp_path / "calib.jsonl"
    calib.write_text('{"text": "one"}\n')
    r = Recipe.model_validate({"name": "t", "base": "b", "data": {"path": str(calib)},
                               "stages": [{"stage": "teacher_dump"}, {"stage": "quantize_mixed"}]})
    calls = []
    impls = {k: (lambda ctx, p: calls.append(p.id) or {}) for k in ("teacher_dump", "quantize_mixed")}
    runner.run(r, tmp_path / "w", impls=impls, log=lambda m: None)
    runner.run(r, tmp_path / "w", impls=impls, log=lambda m: None)
    assert len(calls) == 2  # second run skipped both
    calib.write_text('{"text": "two"}\n')
    ctx = runner.run(r, tmp_path / "w", impls=impls, until="teacher_dump", log=lambda m: None)
    assert len(calls) == 3
    assert list(ctx.state["stages"]) == ["teacher_dump"]  # the stale quantize entry is gone

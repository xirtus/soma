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

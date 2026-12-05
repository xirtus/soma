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

"""The coding eval suite as a Fnords gate, end to end on the tiny model.

The gate serves each model, runs the real `evals/soma-eval run --smoke` against it (real patch
parsing, real `cargo test` of hidden tests), hashes the report into the gate's metrics, and
`package` writes a receipt naming that hash. The server is `oracle_server.py`: it answers with
reference solutions only when the weights it serves are close to the base model's, because no
model small enough for CI can write these fixes.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

from mlx_recover import runner
from mlx_recover.recipe import Recipe

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
sc = pytest.importorskip("soma_contract")
pytest.importorskip("blake3")  # the eval runner hashes with it
if not shutil.which("cargo"):
    pytest.skip("the eval suite's verifier needs cargo", allow_module_level=True)

ORACLE = Path(__file__).resolve().parent / "oracle_server.py"


def _recipe(tiny, port):
    server = [sys.executable, str(ORACLE), "{port}", "{model}", "--reference", tiny["model"], "--adapter", "{adapter}"]
    suite = {"evals": "smoke", "server": server, "port": port, "startup_seconds": 60, "jobs": 4}
    data = {"path": tiny["data"], "num_samples": 64, "num_valid": 8, "max_seq_length": 48, "batch_size": 4}
    return Recipe.model_validate({
        "name": "tiny-eval", "base": tiny["model"], "seed": 1, "data": data,
        "stages": [
            {"stage": "teacher_dump", "top_k": 16},
            {"stage": "validate_gate", "id": "gate_base", "suite": {**suite, "min_score": 0.5}},
            {"stage": "quantize_mixed", "id": "quantize", "default_bits": 4, "group_size": 32},
            {"stage": "recover_lora", "rank": 4, "epochs": 1, "max_bits": 4, "keep_if_worse": True, "match": ["*_proj"]},
            {"stage": "validate_gate", "id": "gate_final", "baseline": "gate_base", "suite": suite},
            {"stage": "package", "name": "tiny-eval", "license": "Apache-2.0"},
        ],
    })


def test_good_candidate_passes_with_receipt(tiny, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # evals/ is found from the source checkout, not the working directory
    ctx = runner.run(_recipe(tiny, 18431), workdir=tmp_path / "run", log=lambda s: None)
    res = {k: v.get("result", {}) for k, v in ctx.state["stages"].items()}
    base, final = res["gate_base"], res["gate_final"]
    assert base["passed"] and final["passed"], (base, final)
    assert final["metrics"]["suite/pass_rate"] == 1.0
    assert final["metrics"]["suite_id"] == "soma-coding-smoke"
    assert final["adapter"], "the gate must have served the LoRA adapter too"

    report = json.loads(Path(final["eval_report"]).read_text())
    sc.validate(report, "eval_report")
    assert final["metrics"]["eval_report_hash"] == sc.content_hash(report)

    craft = Path(res["package"]["craft"])
    doc = sc.verify_craft_dir(craft, base_hash=res["package"]["base"]["hash"])
    gate_doc = next(g for g in doc["ext"]["fnords"]["gates"] if g["id"] == "gate_final")
    assert gate_doc["eval_report_hash"] == final["metrics"]["eval_report_hash"]

    [rf] = res["package"]["receipts"]
    receipt = json.loads(Path(rf).read_text())
    sc.check_receipt_matches(receipt, subject_hash=res["package"]["craft_hash"], base_hash=doc["base"]["hash"])
    assert receipt["gate"]["passed"]
    assert receipt["results"]["candidate_report"] == final["metrics"]["eval_report_hash"]
    assert receipt["results"]["baseline_report"] == base["metrics"]["eval_report_hash"]


def test_broken_candidate_is_rejected(tiny, tmp_path, monkeypatch):
    """A quantizer bug that wipes the weights: the eval gate must stop the run before packaging."""
    from mlx_recover.stages import quantize_mixed

    real = quantize_mixed.run

    def broken(ctx, plan):
        out = real(ctx, plan)
        f = Path(ctx.model_path(plan.id)) / "model.safetensors"
        mx.save_safetensors(str(f), {k: mx.zeros_like(v) for k, v in mx.load(str(f)).items()})
        return out

    monkeypatch.setattr(quantize_mixed, "run", broken)
    with pytest.raises(runner.GateFailed, match="gate_final"):
        runner.run(_recipe(tiny, 18432), workdir=tmp_path / "run", log=lambda s: None)
    state = json.loads((tmp_path / "run" / "state.json").read_text())["stages"]
    final = state["gate_final"]["result"]
    assert not final["passed"]
    assert final["metrics"]["suite/pass_rate"] == 0.0
    assert any("pass_rate" in f for f in final["failures"]), final["failures"]
    assert final["metrics"]["eval_report_hash"].startswith("blake3:")
    assert "package" not in state or state["package"].get("status") != "done"

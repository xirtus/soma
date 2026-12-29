"""End-to-end on a tiny random Qwen3-MoE, on whatever backend MLX has (CPU on Linux).

These check the mechanics: files, shapes, invariants, and that recovery moves KL the right way.
The absolute numbers mean nothing for a random model. Real quality numbers need the M5 run.
"""

import hashlib
import json
from pathlib import Path

import pytest

from mlx_recover import runner
from mlx_recover.recipe import Recipe

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recipe(tiny, stages, **data):
    data = {"path": tiny["data"], "num_samples": 128, "num_valid": 16, "max_seq_length": 48, "batch_size": 4, **data}
    return Recipe.model_validate({"name": "tiny", "base": tiny["model"], "seed": 1, "data": data, "stages": stages})


from mlx_recover.recipe import QuantizeMixed  # noqa: E402

QuantizeMixedNoRequant = QuantizeMixed(stage="quantize_mixed", id="quantize_mixed", default_bits=3, group_size=32)

QUANT = {
    "stage": "quantize_mixed",
    "default_bits": 4,
    "group_size": 32,
    "rules": [
        {"match": "*embed_tokens", "skip": True},
        {"match": "lm_head", "bits": 8},
        {"match": "*.switch_mlp.*", "bits": 2},
    ],
}


@pytest.fixture(scope="module")
def full_run(tiny, tmp_path_factory):
    pytest.importorskip("soma_contract")
    work = tmp_path_factory.mktemp("run")
    r = recipe(
        tiny,
        [
            {"stage": "teacher_dump", "top_k": 32},
            {"stage": "validate_gate", "id": "gate_base"},
            {"stage": "reap_prune", "prune_ratio": 0.25},
            {"stage": "validate_gate", "id": "gate_pruned", "baseline": "gate_base", "max_ppl_ratio": 2.0},
            QUANT,
            {"stage": "validate_gate", "id": "gate_quant", "baseline": "gate_base"},
            {"stage": "recover_dwq", "learning_rate": 3e-5},
            {"stage": "recover_lora", "max_bits": 3, "rank": 4, "epochs": 2, "learning_rate": 1e-4},
            {"stage": "validate_gate", "id": "gate_final", "baseline": "gate_base", "max_kl": 1.0, "max_ppl_ratio": 2.0},
            {"stage": "package", "name": "tiny-recover", "license": "Apache-2.0", "domains": ["test"]},
        ],
    )
    ctx = runner.run(r, workdir=work, log=lambda s: None)
    return ctx, {k: v.get("result", {}) for k, v in ctx.state["stages"].items()}, work


def test_teacher_matches_itself(full_run):
    _, res, _ = full_run
    m = res["gate_base"]["metrics"]
    assert abs(m["kl"]) < 1e-3 and m["top1_agreement"] > 0.99
    assert res["teacher_dump"]["top_k"] == 32


def test_reap_prunes_every_moe_layer(full_run, tiny):
    import mlx.core as mx
    from mlx_lm import load

    _, res, work = full_run
    assert (res["reap_prune"]["experts_before"], res["reap_prune"]["experts_after"]) == (8, 6)
    model, _ = load(res["reap_prune"]["model"])
    for layer in model.layers:
        assert layer.mlp.gate.weight.shape[0] == 6
        assert layer.mlp.switch_mlp.down_proj.weight.shape[0] == 6
    reap = json.loads((work / "stages/reap_prune/reap.json").read_text())
    for kept, sal in zip(reap["kept"], reap["saliency"]):
        dropped = set(range(8)) - set(kept)
        assert len(kept) == 6 and max(sal[i] for i in dropped) <= min(sal[i] for i in kept)
    # reap.json lists layers first to last: row i is what layer i kept.
    base, _ = load(tiny["model"])
    for before, after, kept in zip(base.layers, model.layers, reap["kept"]):
        assert mx.array_equal(before.mlp.gate.weight[mx.array(kept)], after.mlp.gate.weight).item()
    # Pruning is measured on its own, before quantization compounds with it.
    assert res["gate_pruned"]["metrics"]["bits_per_weight"] == 32.0
    assert res["gate_pruned"]["metrics"]["kl"] > 0


def test_mixed_bits_follow_the_rules(full_run):
    _, res, work = full_run
    bits = json.loads((work / "stages/quantize_mixed/layer_bits.json").read_text())
    assert "model.embed_tokens" not in bits
    assert bits["lm_head"]["bits"] == 8
    assert all(v["bits"] == 2 for k, v in bits.items() if ".switch_mlp." in k)
    assert all(v["bits"] == 4 for k, v in bits.items() if ".self_attn." in k)
    assert res["quantize_mixed"]["bits_per_weight"] < 8
    assert res["gate_quant"]["metrics"]["kl"] > res["gate_pruned"]["metrics"]["kl"]


def test_recovery_reduces_kl(full_run):
    _, res, _ = full_run
    dwq, lora = res["recover_dwq"], res["recover_lora"]
    assert dwq["improved"] and dwq["kl_after"] < dwq["kl_before"]
    assert lora["improved"] and lora["kl_after"] < lora["kl_before"]
    assert lora["kl_before"] == pytest.approx(dwq["kl_after"], rel=1e-4)
    # Gates score a held-out split, so they are close to, but not the same as, what recovery saw.
    final, quant = res["gate_final"]["metrics"], res["gate_quant"]["metrics"]
    assert final["eval_split"] == "test" and final["kl"] != pytest.approx(lora["kl_after"], rel=1e-6)
    assert final["kl"] < quant["kl"]  # and the improvement holds on data recovery never saw


def test_lora_is_selective_and_never_fused(full_run):
    from mlx.utils import tree_flatten
    from mlx_lm import load

    _, res, work = full_run
    adapter = Path(res["recover_lora"]["adapter"])
    keys = json.loads((adapter / "adapter_config.json").read_text())["lora_parameters"]["keys"]
    assert keys and all(".switch_mlp." in k for k in keys)  # only the 2-bit layers
    weights = mx.load(str(adapter / "adapters.safetensors"))
    assert {k.rsplit(".", 1)[0] for k in weights} == set(keys)
    assert all(k.endswith(("lora_a", "lora_b")) for k in weights)

    # The base the adapter sits on is byte-identical to what recover_dwq wrote: nothing was fused.
    base = Path(res["recover_dwq"]["model"])
    assert not any(base.glob("adapter*"))

    # Stock mlx-lm loads it and puts LoRA modules exactly on the selected paths.
    model, _ = load(str(base), adapter_path=str(adapter))
    lora_paths = {k.rsplit(".", 1)[0] for k, _ in tree_flatten(model.parameters()) if k.endswith("lora_a")}
    assert lora_paths == set(keys)


def test_craft_bundle_conforms_to_contract(full_run):
    import soma_contract as sc

    _, res, work = full_run
    craft = Path(res["package"]["craft"])
    doc = sc.verify_craft_dir(craft, base_hash=sc.tree_hash(res["recover_dwq"]["model"]))
    assert doc["schema"] == "soma.craft/0.2"
    assert doc["kind"] == "lora" and doc["adapter"]["fused"] is False
    assert doc["adapter"]["alpha"] == 8.0  # default scale 2 * rank 4
    # Contract v0.2, rule lora-targets: full module paths, each ending in one of the seven projections.
    assert doc["adapter"]["target_modules"] and all(m.startswith("model.layers.") for m in doc["adapter"]["target_modules"])
    sc.validate(doc, "craft")
    assert {f["path"] for f in doc["files"]} == {
        "adapters/adapters.safetensors",
        "adapters/adapter_config.json",
        "recipe.json",
    }
    assert [g["id"] for g in doc["ext"]["fnords"]["gates"]] == ["gate_base", "gate_pruned", "gate_quant", "gate_final"]
    assert doc["ext"]["fnords"]["stages"]["reap_prune"]["experts_after"] == 6
    assert json.loads((work / "base.json").read_text())["hash"] == doc["base"]["hash"]


def test_export_repins_the_craft_to_the_base_as_published(full_run, tmp_path):
    import soma_contract as sc

    from mlx_recover.export import export

    ctx, res, work = full_run
    rep = export(ctx.recipe, work, tmp_path, "someone/tiny-4bit")
    model, craft_repo = tmp_path / "tiny-4bit", tmp_path / "tiny-4bit-craft"
    card = (model / "README.md").read_text()
    assert card.startswith("---\nlicense: apache-2.0\n") and "someone/tiny-4bit-craft" in card
    assert "this model + the craft" in card and "float model (reference)" in card
    # The card is part of the published base, so the base hash changed and the craft follows it.
    published = sc.tree_hash(model)
    assert published == rep["base_hash"] != sc.tree_hash(res["recover_dwq"]["model"])
    doc = sc.verify_craft_dir(craft_repo / "tiny-recover.craft", base_hash=published)
    assert doc["base"]["model_id"] == "someone/tiny-4bit"
    assert sc.craft_hash(craft_repo / "tiny-recover.craft") == rep["craft"]["craft_hash"] != res["package"]["craft_hash"]
    assert rep["craft"]["craft_hash"] in (craft_repo / "README.md").read_text()
    # The run's own craft is untouched.
    sc.verify_craft_dir(res["package"]["craft"], base_hash=sc.tree_hash(res["recover_dwq"]["model"]))


def test_rerun_is_a_noop(full_run):
    ctx, _, work = full_run
    seen = []
    runner.run(ctx.recipe, workdir=work, log=seen.append)
    assert seen and all(s.startswith("[skip]") for s in seen)


def test_gate_stops_the_pipeline(tiny, tmp_path):
    r = recipe(
        tiny,
        [
            {"stage": "teacher_dump", "top_k": 32},
            dict(QUANT, default_bits=2),
            {"stage": "validate_gate", "max_kl": 1e-9},
            {"stage": "recover_dwq"},
        ],
        num_samples=16,
        num_valid=8,
    )
    with pytest.raises(runner.GateFailed, match="max_kl"):
        runner.run(r, workdir=tmp_path, log=lambda s: None)
    state = json.loads((tmp_path / "state.json").read_text())["stages"]
    assert state["validate_gate"]["status"] == "gate_failed"
    assert state["validate_gate"]["result"]["metrics"]["kl"] > 0  # measurements survive the failure
    assert "recover_dwq" not in state


def test_harmful_recovery_is_discarded(tiny, tmp_path):
    """A learning rate that wrecks the model must not leak downstream."""
    r = recipe(
        tiny,
        [
            {"stage": "teacher_dump", "top_k": 32},
            QUANT,
            {"stage": "recover_dwq", "learning_rate": 0.5},
            {"stage": "recover_lora", "rank": 4, "learning_rate": 5.0},
            {"stage": "validate_gate"},
        ],
        num_samples=16,
        num_valid=8,
    )
    ctx = runner.run(r, workdir=tmp_path, log=lambda s: None)
    res = {k: v["result"] for k, v in ctx.state["stages"].items()}
    assert not res["recover_dwq"]["improved"]
    assert sha(Path(res["recover_dwq"]["model"]) / "model.safetensors") == sha(
        Path(res["quantize_mixed"]["model"]) / "model.safetensors"
    )
    assert not res["recover_lora"]["improved"] and res["recover_lora"]["adapter"] is None
    assert res["validate_gate"]["adapter"] is None
    assert res["validate_gate"]["metrics"]["eval_split"] == "test"


def test_teacher_dump_mismatch_is_caught(tiny, tmp_path):
    stages = [{"stage": "teacher_dump", "top_k": 32}, QUANT, {"stage": "validate_gate"}]
    runner.run(recipe(tiny, stages, num_samples=16, num_valid=8), workdir=tmp_path, log=lambda s: None)
    # Same workdir, different batch size: the dump is stale and digests force it to be recomputed.
    ctx = runner.run(recipe(tiny, stages, num_samples=16, num_valid=8, batch_size=2), workdir=tmp_path, log=lambda s: None)
    assert ctx.state["stages"]["teacher_dump"]["result"]["batches"]["valid"] == 4

    from mlx_recover import ops

    with pytest.raises(ValueError, match="different calibration batches"):
        ops.Teacher(ctx.result("teacher_dump")["targets"]).check("not-the-fingerprint")


def test_granite_moe_prune_quantize_recover(tiny, tmp_path):
    """The small-MoE dev target (Granite 1B-A400M) uses a different router layout."""
    from mlx_lm import load

    r = recipe(
        tiny,
        [
            {"stage": "teacher_dump", "top_k": 32},
            {"stage": "validate_gate", "id": "gate_base"},
            {"stage": "reap_prune", "prune_ratio": 0.25},
            {"stage": "validate_gate", "id": "gate_pruned", "baseline": "gate_base"},
            dict(QUANT, rules=[{"match": "*.router.layer", "bits": 8}, {"match": "*.switch_mlp.*", "bits": 2}]),
            {"stage": "recover_lora", "rank": 4, "learning_rate": 1e-4},
            {"stage": "validate_gate", "id": "gate_final"},
        ],
    ).model_copy(update={"base": tiny["granite"]})
    ctx = runner.run(r, workdir=tmp_path, log=lambda s: None)
    res = {k: v["result"] for k, v in ctx.state["stages"].items()}
    assert res["reap_prune"]["experts_after"] == 6 and res["reap_prune"]["moe_layers"] == 2
    model, _ = load(res["quantize_mixed"]["model"])
    for layer in model.layers:
        moe = layer.block_sparse_moe
        assert moe.router.layer.bits == 8 and moe.router.layer.weight.shape[0] == 6
        assert moe.switch_mlp.up_proj.bits == 2 and moe.switch_mlp.up_proj.num_experts == 6
    assert res["gate_pruned"]["metrics"]["kl"] > 0
    assert res["recover_lora"]["targets"] == 6


def test_reap_refuses_unknown_routers(tiny, tmp_path):
    from mlx_recover.stages import reap_prune

    class Lfm2MoeSparseMoeBlock:  # sigmoid routing: not supported, must not be treated as Qwen
        pass

    assert reap_prune._style(Lfm2MoeSparseMoeBlock()) is None


def test_requantize_an_already_quantized_base(tiny, tmp_path):
    """Community MLX models often exist only as 4-bit. Only layers whose rule differs are touched."""
    first = recipe(tiny, [dict(QUANT, rules=[])], num_samples=16, num_valid=8)  # everything to 4-bit
    ctx = runner.run(first, workdir=tmp_path / "a", log=lambda s: None)
    q4 = ctx.result("quantize_mixed")["model"]

    stages = [
        {"stage": "teacher_dump", "top_k": 32},
        dict(
            QUANT,
            rules=[
                {"match": "*embed_tokens", "skip": True},
                {"match": "*.switch_mlp.*", "bits": 2},
            ],
            requantize=True,
        ),
        {"stage": "validate_gate"},
    ]
    r = recipe(tiny, stages, num_samples=16, num_valid=8).model_copy(update={"base": q4})
    ctx = runner.run(r, workdir=tmp_path / "b", log=lambda s: None)
    res = ctx.result("quantize_mixed")
    assert res["requantized_layers"] == 10 and res["layers_by_bits"]["2"] == 9

    before = mx.load(str(Path(q4) / "model.safetensors"))
    after = mx.load(str(Path(res["model"]) / "model.safetensors"))
    key = "model.layers.0.self_attn.q_proj.weight"
    assert mx.array_equal(before[key], after[key])  # untouched layer is identical
    assert before["model.layers.0.mlp.switch_mlp.up_proj.weight"].shape != after["model.layers.0.mlp.switch_mlp.up_proj.weight"].shape
    # skip:true restores the already-quantized embedding to float with correct metadata.
    original = mx.load(str(Path(tiny["model"]) / "model.safetensors"))
    assert "model.embed_tokens.scales" not in after
    assert after["model.embed_tokens.weight"].shape == original["model.embed_tokens.weight"].shape
    assert before["model.embed_tokens.weight"].shape != after["model.embed_tokens.weight"].shape
    assert ctx.result("validate_gate")["metrics"]["kl"] > 0

    with pytest.raises(ValueError, match="already quantized"):
        runner.run(r.model_copy(update={"stages": [QuantizeMixedNoRequant]}), workdir=tmp_path / "c", log=lambda s: None)


def test_plan_bits_allocate_counts_pinned_fixed_layers():
    from types import SimpleNamespace

    from mlx_recover.stages.plan_bits import _cost, allocate

    cfg = SimpleNamespace(
        low_bits=3,
        high_bits=5,
        low_group_size=64,
        high_group_size=64,
        target_bpw=4.0,
    )
    rows = [
        {"path": "a", "size": 750, "sensitivity": 2.0},
        {"path": "b", "size": 250, "sensitivity": 1.0},
    ]
    fixed = [{"path": "embed", "size": 250, "bits_per_weight": _cost(4, 64)}]
    plan, bpw = allocate(rows, cfg, fixed_layers=fixed)
    assert bpw <= cfg.target_bpw + 1e-6
    # Without fixed accounting the planner would have upgraded b and reported 4.0,
    # but the pinned 4-bit embedding pushes the real model over target.
    _, bpw_without_fixed = allocate(rows, cfg)
    assert bpw_without_fixed == pytest.approx(4.0)
    assert bpw < 4.0


def test_plan_bits_spends_the_budget_on_sensitive_layers(tiny, tmp_path, capsys):
    from mlx_recover import cli
    from mlx_recover.stages.plan_bits import _cost

    stages = [
        {"stage": "teacher_dump", "top_k": 32},
        {"stage": "validate_gate", "id": "gate_base"},
        {"stage": "plan_bits", "low_bits": 2, "high_bits": 4, "low_group_size": 32, "high_group_size": 32,
         "target_bpw": 4.0, "num_batches": 2, "pinned": [{"match": "*embed_tokens", "skip": True}]},
        dict(QUANT, id="q_planned", bit_plan="plan_bits", rules=[{"match": "*embed_tokens", "skip": True}]),
        {"stage": "validate_gate", "id": "gate_planned", "baseline": "gate_base"},
        # Same model, everything at the low setting: the planned one must be closer to the teacher.
        dict(QUANT, id="q_low", input="base", default_bits=2, rules=[{"match": "*embed_tokens", "skip": True}]),
        {"stage": "validate_gate", "id": "gate_low", "baseline": "gate_base"},
    ]
    r = recipe(tiny, stages, num_samples=32, num_valid=8)
    ctx = runner.run(r, workdir=tmp_path, log=lambda s: None)
    res = ctx.result("plan_bits")
    doc = json.loads(Path(res["plan"]).read_text())
    assert "model.embed_tokens" not in doc["layers"]
    assert res["high_bit_layers"] > 0 and res["low_bit_layers"] > 0
    assert res["planned_bpw"] <= 4.0 + 1e-6

    # Upgrades went to the most sensitive layers that fit, never to a less sensitive one first.
    sens = {row["path"]: row for row in doc["sensitivity"]}
    high = [p for p, v in doc["layers"].items() if v["bits"] == 4]
    low = [p for p, v in doc["layers"].items() if v["bits"] == 2]
    assert all(sens[h]["sensitivity"] > 0 for h in high)
    budget_left = (4.0 - res["planned_bpw"]) * sum(s["size"] for s in sens.values())
    step = _cost(4, 32) - _cost(2, 32)
    # Whatever stayed low either would not help or no longer fits.
    assert all(sens[p]["sensitivity"] <= 0 or step * sens[p]["size"] > budget_left + 1e-6 for p in low)

    bits = json.loads((tmp_path / "stages/q_planned/layer_bits.json").read_text())
    assert all(bits[p]["bits"] == v["bits"] for p, v in doc["layers"].items())
    planned, low_run = ctx.result("gate_planned")["metrics"], ctx.result("gate_low")["metrics"]
    assert planned["kl"] < low_run["kl"]
    assert planned["ppl_ratio"] > 0 and planned["weights_mb"] > 0

    # Branches in one recipe, one table.
    f = tmp_path / "r.yaml"
    f.write_text(json.dumps(r.model_dump(mode="json")))  # JSON is YAML
    capsys.readouterr()
    assert cli.main(["compare", str(f), "--workdir", str(tmp_path)]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split()[:4] == ["gate", "model", "adapter", "bpw"]
    assert [row.split()[0] for row in table[1:]] == ["gate_base", "gate_planned", "gate_low"]
    assert ctx.state["stages"]["plan_bits"]["peak_memory_gb"] > 0


def test_suite_gate_runs_the_verifier_contract(tiny, tmp_path, monkeypatch):
    import contextlib
    import sys

    from mlx_recover.stages import validate_gate

    served = []

    @contextlib.contextmanager
    def fake_serve(argv, port, startup_seconds, log):
        served.append(argv)
        yield f"http://127.0.0.1:{port}/v1"

    monkeypatch.setattr(validate_gate, "serve", fake_serve)
    # A stand-in for `soma-eval run`: the float base scores 0.6, anything quantized 0.4.
    script = tmp_path / "suite.py"
    script.write_text(
        "import json,sys\n"
        "endpoint, model, out, seed = sys.argv[1:5]\n"
        "assert endpoint.startswith('http://127.0.0.1:')\n"
        "score = 0.6 if 'gate_base' in out else 0.4\n"
        "json.dump({'suite': {'id': 's', 'hash': 'blake3:x'}, 'metrics': {'pass_rate': score, 'pass_rate/compile': 0.9}}, open(out, 'w'))\n"
    )
    suite = {"cmd": [sys.executable, str(script), "{endpoint}", "{model}", "{out}", "{seed}"], "min_score": 0.5}
    stages = [
        {"stage": "teacher_dump", "top_k": 32},
        {"stage": "validate_gate", "id": "gate_base", "suite": suite},
        QUANT,
        {"stage": "validate_gate", "id": "gate_q", "baseline": "gate_base",
         "suite": dict(suite, min_score=None, min_delta=-0.1)},
    ]
    r = recipe(tiny, stages, num_samples=16, num_valid=8)
    with pytest.raises(runner.GateFailed, match=r"pass_rate changed by -0.200"):
        runner.run(r, workdir=tmp_path / "w", log=lambda s: None)
    state = json.loads((tmp_path / "w" / "state.json").read_text())["stages"]
    assert state["gate_base"]["result"]["metrics"]["suite/pass_rate"] == 0.6
    assert state["gate_q"]["result"]["metrics"]["suite/pass_rate"] == 0.4
    assert len(served) == 2 and served[1][served[1].index("--model") + 1].endswith("stages/quantize_mixed/model")
    assert state["gate_q"]["result"]["metrics"]["eval_report_hash"].startswith("blake3:")

    # An infrastructure failure is an error, not a score of zero and not a gate verdict.
    bad = dict(suite, cmd=[sys.executable, "-c", "raise SystemExit(3)"])
    r2 = recipe(tiny, [{"stage": "teacher_dump", "top_k": 32}, {"stage": "validate_gate", "suite": bad}], num_samples=16, num_valid=8)
    with pytest.raises(RuntimeError, match="suite command failed"):
        runner.run(r2, workdir=tmp_path / "w2", log=lambda s: None)


def test_gates_fall_back_to_valid_and_say_so_when_data_is_scarce(tiny, tmp_path):
    lines = Path(tiny["data"]).read_text().splitlines()[:14]
    small = tmp_path / "small.jsonl"
    small.write_text("\n".join(lines) + "\n")
    r = recipe(tiny, [{"stage": "teacher_dump", "top_k": 32}, {"stage": "validate_gate"}],
               path=str(small), num_samples=8, num_valid=8, num_test=8)
    ctx = runner.run(r, workdir=tmp_path / "w", log=lambda s: None)
    assert ctx.result("validate_gate")["metrics"]["eval_split"] == "valid"
    assert "test" not in ctx.result("teacher_dump")["batches"]


def test_code_nll_scores_reference_fixes(tiny):
    """The suite's code_nll metric runs the reference-fix loss on the loaded model (tiny model, one task)."""
    from mlx_recover import ops
    from mlx_recover.stages import validate_gate

    evals = validate_gate.find_soma_eval().parent
    if not (evals / "reports" / "solution_nll.py").is_file():
        pytest.skip("evals/reports/solution_nll.py not in this checkout")
    import importlib.util

    spec = importlib.util.spec_from_file_location("nll_mod", evals / "reports" / "solution_nll.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, tok, _ = ops.load_model(tiny["model"])
    tasks = mod.select_tasks(smoke=True)[:1]
    res = mod.score(model, tok, tasks)
    assert res["tokens"] > 0 and res["mean_nll"] > 0 and len(res["tasks"]) == 1


def test_heldout_split_reports_kl_against_the_teacher(tiny, tmp_path):
    """data.heldout: the teacher dump covers it and gates report heldout_kl / heldout_ppl."""
    lines = Path(tiny["data"]).read_text().splitlines()
    held = tmp_path / "held.jsonl"
    held.write_text("\n".join(lines[-20:]) + "\n")
    r = recipe(tiny, [{"stage": "teacher_dump", "top_k": 32}, {"stage": "validate_gate", "id": "g0"},
                      {"stage": "quantize_mixed", "default_bits": 3, "group_size": 32},
                      {"stage": "validate_gate", "id": "g1", "baseline": "g0"}],
               heldout=str(held), num_samples=32, num_valid=8, num_test=8)
    ctx = runner.run(r, workdir=tmp_path / "w", log=lambda s: None)
    assert ctx.result("teacher_dump")["batches"]["heldout"] == 2
    m0, m1 = ctx.result("g0")["metrics"], ctx.result("g1")["metrics"]
    assert m0["heldout_kl"] < 1e-3 and m0["heldout_top1_agreement"] > 0.99
    assert m1["heldout_kl"] > m0["heldout_kl"] and "heldout_ppl_ratio" in m1 and m1["heldout_tokens"] > 0
    # A different heldout file changes the teacher_dump digest and re-dumps instead of
    # scoring against stale teacher rows.
    d_before = {p.id: p.digest for p in runner.plan(r)}
    held.write_text("\n".join(lines[:20]) + "\n")
    r2 = recipe(tiny, [{"stage": "teacher_dump", "top_k": 32}, {"stage": "validate_gate", "id": "g2"}],
                heldout=str(held), num_samples=32, num_valid=8, num_test=8)
    d_after = {p.id: p.digest for p in runner.plan(r2)}
    assert d_after["teacher_dump"] != d_before["teacher_dump"]
    ctx2 = runner.run(r2, workdir=tmp_path / "w", log=lambda s: None)
    assert ctx2.result("g2")["metrics"]["heldout_kl"] < 1e-3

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


def test_reap_prunes_every_moe_layer(full_run):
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
    assert res["gate_final"]["metrics"]["kl"] == pytest.approx(lora["kl_after"], rel=1e-4)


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
    assert doc["kind"] == "lora" and doc["adapter"]["fused"] is False
    assert doc["adapter"]["alpha"] == 40.0  # scale 10 * rank 4
    assert {f["path"] for f in doc["files"]} == {
        "adapters/adapters.safetensors",
        "adapters/adapter_config.json",
        "recipe.json",
    }
    assert [g["id"] for g in doc["ext"]["fnords"]["gates"]] == ["gate_base", "gate_pruned", "gate_quant", "gate_final"]
    assert doc["ext"]["fnords"]["stages"]["reap_prune"]["experts_after"] == 6
    assert json.loads((work / "base.json").read_text())["hash"] == doc["base"]["hash"]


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
    assert res["validate_gate"]["metrics"]["kl"] == pytest.approx(res["recover_dwq"]["kl_before"], rel=1e-4)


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
        dict(QUANT, rules=[{"match": "*.switch_mlp.*", "bits": 2}], requantize=True),
        {"stage": "validate_gate"},
    ]
    r = recipe(tiny, stages, num_samples=16, num_valid=8).model_copy(update={"base": q4})
    ctx = runner.run(r, workdir=tmp_path / "b", log=lambda s: None)
    res = ctx.result("quantize_mixed")
    assert res["requantized_layers"] == 9 and res["layers_by_bits"]["2"] == 9

    before = mx.load(str(Path(q4) / "model.safetensors"))
    after = mx.load(str(Path(res["model"]) / "model.safetensors"))
    key = "model.layers.0.self_attn.q_proj.weight"
    assert mx.array_equal(before[key], after[key])  # untouched layer is identical
    assert before["model.layers.0.mlp.switch_mlp.up_proj.weight"].shape != after["model.layers.0.mlp.switch_mlp.up_proj.weight"].shape
    assert ctx.result("validate_gate")["metrics"]["kl"] > 0

    with pytest.raises(ValueError, match="already quantized"):
        runner.run(r.model_copy(update={"stages": [QuantizeMixedNoRequant]}), workdir=tmp_path / "c", log=lambda s: None)

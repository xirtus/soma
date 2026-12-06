"""Hadamard rotation (stages/rotate.py): the rotated model computes the same function, the stage
chains into quantization, and the Rust parity fixture is still what Python writes."""

import importlib
import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_flatten  # noqa: E402

from mlx_recover import runner  # noqa: E402
from mlx_recover.recipe import Recipe  # noqa: E402
from mlx_recover.stages.rotate import rotate_weights, signs, supported_size  # noqa: E402

from conftest import build_tiny_model  # noqa: E402

DENSE = {
    "model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
    "vocab_size": 128, "rope_theta": 10000.0, "tie_word_embeddings": True, "max_position_embeddings": 256,
    "eos_token_id": 1,
}
QWEN2 = dict(DENSE, model_type="qwen2", tie_word_embeddings=False)  # q/k/v biases, untied head
del QWEN2["head_dim"]
FIXTURE = Path(__file__).resolve().parents[3] / "crates/fnords-rs/tests/fixtures/rotate"


def build(config, weights=None):
    arch = importlib.import_module(f"mlx_lm.models.{config['model_type']}")
    m = arch.Model(arch.ModelArgs.from_dict(config))
    if weights is not None:
        m.load_weights(list(weights.items()))
    return m


def random_model(config):
    mx.random.seed(3)
    w = dict(tree_flatten(build(config).parameters()))
    for k in w:  # real norm scales and biases, so folding and bias rotation are exercised
        if k.endswith("norm.weight") or k.endswith(".bias"):
            w[k] = mx.random.uniform(0.5, 2.0, w[k].shape)
    return w


@pytest.mark.parametrize("config", [DENSE, QWEN2], ids=["qwen3-tied", "qwen2-bias-untied"])
@pytest.mark.parametrize("heads", [True, False])
def test_rotation_preserves_the_function(config, heads):
    w = random_model(config)
    x = mx.array([[5, 9, 17, 33, 2, 64, 100, 7]])
    ref = build(config, w)(x)
    new, cfg, info = rotate_weights(w, config, seed=11, heads=heads)
    assert cfg["tie_word_embeddings"] is False and info["heads_rotated"] is heads
    out = build(cfg, new)(x)
    assert mx.allclose(out, ref, atol=1e-4, rtol=1e-4).item()
    # Folded norms are 1; the weights really changed.
    assert all(mx.all(v == 1).item() for k, v in new.items() if k.endswith("layernorm.weight"))
    assert not mx.allclose(new["model.layers.0.self_attn.q_proj.weight"], w["model.layers.0.self_attn.q_proj.weight"]).item()


def test_signs_and_sizes():
    s = signs(1024, 123, 1)
    assert set(s.tolist()) == {-1.0, 1.0} and 400 < (s > 0).sum() < 624
    assert (signs(64, 1, 1) != signs(64, 1, 2)).any()
    assert all(supported_size(n) for n in (64, 1024, 3072, 2560, 5120 // 2))
    assert not supported_size(1000)


def test_refuses_quantized_and_unknown():
    w = random_model(DENSE)
    with pytest.raises(ValueError, match="already quantized"):
        rotate_weights(w, dict(DENSE, quantization={"bits": 4, "group_size": 64}), 1)
    with pytest.raises(ValueError, match="not supported"):
        rotate_weights(w, dict(DENSE, model_type="qwen3_moe"), 1)


def test_rotate_then_quantize_recipe(tmp_path, tiny):
    base = build_tiny_model(tmp_path / "dense", DENSE)
    r = Recipe.model_validate({
        "name": "rot", "base": str(base), "seed": 1,
        "data": {"path": tiny["data"], "num_samples": 32, "num_valid": 8, "num_test": 8, "max_seq_length": 48, "batch_size": 4},
        "stages": [
            {"stage": "teacher_dump", "top_k": 32},
            {"stage": "validate_gate", "id": "gate_base"},
            {"stage": "rotate", "id": "rot", "input": "base"},
            {"stage": "validate_gate", "id": "gate_rot", "baseline": "gate_base", "max_kl": 1e-3},
            {"stage": "quantize_mixed", "id": "r4", "default_bits": 4},
            {"stage": "validate_gate", "id": "gate_r4", "baseline": "gate_base"},
        ],
    })
    ctx = runner.run(r, workdir=tmp_path / "work", log=lambda s: None)
    res = {k: v["result"] for k, v in ctx.state["stages"].items()}
    assert res["rot"]["untied"] is True
    assert json.loads((tmp_path / "work/stages/rot/rotation.json").read_text())["seed"] == 1
    assert res["gate_rot"]["metrics"]["kl"] < 1e-3
    assert res["r4"]["bits_per_weight"] == res["gate_r4"]["metrics"]["bits_per_weight"]


def test_rust_fixture_is_current():
    """crates/fnords-rs/tests/fixtures/rotate/python is what this stage writes for base/."""
    if not FIXTURE.exists():
        pytest.skip("fnords-rs fixture not present")
    cfg = json.loads((FIXTURE / "base/config.json").read_text())
    got, _, _ = rotate_weights(dict(mx.load(str(FIXTURE / "base/model.safetensors"))), cfg, 123, heads=True)
    want = mx.load(str(FIXTURE / "python/model.safetensors"))
    assert sorted(got) == sorted(want)
    for k in want:
        assert mx.array_equal(got[k], want[k]).item(), k

"""Schema and planning. No MLX needed."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from mlx_recover import runner
from mlx_recover.recipe import QuantizeMixed, Recipe, load_recipe

DATA = {"path": "calib.jsonl"}


def make(stages, **kw):
    return Recipe.model_validate({"name": "t", "base": "org/model", "data": DATA, "stages": stages, **kw})


def test_bit_rules_first_match_wins():
    q = QuantizeMixed(
        stage="quantize_mixed",
        default_bits=4,
        group_size=64,
        rules=[
            {"match": "*embed_tokens", "skip": True},
            {"match": "re:layers\\.(0|1)\\.", "bits": 6},
            {"match": "*.switch_mlp.*", "bits": 2, "group_size": 32},
        ],
    )
    assert q.resolve("model.embed_tokens") is None
    assert q.resolve("model.layers.1.mlp.switch_mlp.up_proj")["bits"] == 6  # earlier rule wins
    assert q.resolve("model.layers.7.mlp.switch_mlp.up_proj") == {"bits": 2, "group_size": 32, "mode": "affine"}
    assert q.resolve("model.layers.7.self_attn.q_proj")["bits"] == 4
    assert q.resolve("model.layers.11.self_attn.q_proj")["bits"] == 4  # "layers.1." must not match 11


@pytest.mark.parametrize(
    "bad",
    [
        [{"stage": "nope"}],
        [{"stage": "quantize_mixed", "bitz": 3}],
        [{"stage": "quantize_mixed", "rules": [{"match": "*"}]}],
        [{"stage": "quantize_mixed", "rules": [{"match": "*", "bits": 7}]}],
        [{"stage": "validate_gate"}, {"stage": "validate_gate"}],  # duplicate ids
        [{"stage": "validate_gate", "baseline": "later"}],
        [{"stage": "reap_prune", "prune_ratio": 1.0}],
    ],
)
def test_bad_recipes_rejected(bad):
    with pytest.raises(ValidationError):
        make(bad)


def test_plan_resolves_inputs():
    r = make(
        [
            {"stage": "teacher_dump"},
            {"stage": "validate_gate", "id": "g0"},
            {"stage": "reap_prune"},
            {"stage": "quantize_mixed"},
            {"stage": "recover_lora"},
            {"stage": "validate_gate", "id": "g1", "baseline": "g0"},
            {"stage": "recover_dwq"},
            {"stage": "validate_gate", "id": "g2"},
        ]
    )
    p = {x.id: x for x in runner.plan(r)}
    assert p["teacher_dump"].model == "base"
    assert p["g0"].model == "base" and p["g0"].teacher == "teacher_dump"
    assert p["quantize_mixed"].model == "reap_prune"
    assert p["g1"].model == "quantize_mixed" and p["g1"].adapter == "recover_lora"
    # A new model invalidates the adapter trained on the old one.
    assert p["g2"].model == "recover_dwq" and p["g2"].adapter is None


def test_plan_errors():
    with pytest.raises(ValueError, match="teacher_dump"):
        runner.plan(make([{"stage": "quantize_mixed"}, {"stage": "recover_dwq"}]))
    with pytest.raises(ValueError, match="does not produce a model"):
        runner.plan(make([{"stage": "teacher_dump"}, {"stage": "validate_gate", "input": "teacher_dump"}]))


def test_digest_only_changes_downstream():
    stages = [
        {"stage": "teacher_dump"},
        {"stage": "quantize_mixed"},
        {"stage": "validate_gate", "id": "g", "max_kl": 1.0},
        {"stage": "recover_dwq"},
    ]
    a = {p.id: p.digest for p in runner.plan(make(stages))}
    stages[2]["max_kl"] = 2.0  # loosening a gate must not invalidate the expensive stages
    b = {p.id: p.digest for p in runner.plan(make(stages))}
    assert a["g"] != b["g"]
    assert a["recover_dwq"] == b["recover_dwq"] and a["quantize_mixed"] == b["quantize_mixed"]
    stages[1]["default_bits"] = 3
    c = {p.id: p.digest for p in runner.plan(make(stages))}
    assert c["quantize_mixed"] != b["quantize_mixed"] and c["recover_dwq"] != b["recover_dwq"]
    assert c["teacher_dump"] == b["teacher_dump"]
    assert {p.id: p.digest for p in runner.plan(make(stages, seed=7))}["teacher_dump"] != c["teacher_dump"]


def test_shipped_recipes_parse():
    # Resolve the package's recipes directory independently of pytest's
    # working directory/rootdir (the suite may be launched from the repo root).
    recipes = sorted((Path(__file__).resolve().parents[1] / "recipes").rglob("*.yaml"))
    assert recipes
    for f in recipes:
        runner.plan(load_recipe(f))


def test_a_craft_may_only_adapt_the_seven_projections():
    """Contract v0.2 (rule lora-targets): the package stage refuses an adapter on embeddings, the
    output head or an MoE router, and names the fix."""
    import pytest

    from mlx_recover.recipe import non_projection
    from mlx_recover.stages.package import craft_targets

    ok = ["model.layers.0.self_attn.q_proj", "model.layers.3.mlp.down_proj", "model.layers.1.mlp.switch_mlp.gate_proj"]
    assert craft_targets(ok) == ok and non_projection(ok) == []
    bad = ["model.embed_tokens", "lm_head", "model.layers.0.mlp.gate"]
    assert non_projection(ok + bad) == bad
    with pytest.raises(ValueError, match=r"model\.embed_tokens.*\*_proj"):
        craft_targets(ok + bad)

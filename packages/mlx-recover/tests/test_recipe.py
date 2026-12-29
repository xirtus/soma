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
        recipe = load_recipe(f)
        runner.plan(recipe)
        for stage in recipe.stages:
            if stage.stage == "package":
                assert stage.allow_failed_gates is False, f"{f.name} allows failed gates"
    package_dir = Path(__file__).resolve().parents[1]
    for name in ("qwen3-1.7b.yaml", "qwen3-4b.yaml"):
        recipe = load_recipe(package_dir / "recipes" / name)
        lora = next(s for s in recipe.stages if s.stage == "recover_lora")
        assert lora.scale == 2.0 and lora.learning_rate == 2.0e-5
    eval_gate_comment = (package_dir / "recipes" / "eval-gate-qwen3-0.6b.yaml").read_text()
    assert "21 tasks" in eval_gate_comment


@pytest.mark.parametrize(
    "bad_stage",
    [
        {"stage": "quantize_mixed", "default_bits": 7},
        {"stage": "quantize_mixed", "group_size": 0},
        {"stage": "recover_lora", "scale": 0.0},
        {"stage": "recover_lora", "learning_rate": -1.0},
        {"stage": "recover_lora", "rank": 0},
        {"stage": "plan_bits", "low_bits": 5, "high_bits": 3},
        {"stage": "plan_bits", "low_bits": 7, "high_bits": 8},
        {"stage": "plan_bits", "target_bpw": 0.0},
        {"stage": "recover_dwq", "temperature": 0.0},
    ],
)
def test_recipe_hyperparameter_validation(bad_stage):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make([bad_stage])


def test_export_helpers_use_real_recipe_and_covering_gate():
    from types import SimpleNamespace

    from mlx_recover.export import _covering_metrics, _measured_bpw, _recipe_repo_path

    package_dir = Path(__file__).resolve().parents[1]
    recipe_path = package_dir / "recipes" / "qwen3-1.7b.yaml"
    recipe = load_recipe(recipe_path)
    repo_rel, run_rel = _recipe_repo_path(recipe, recipe_path)
    assert repo_rel.endswith("packages/mlx-recover/recipes/qwen3-1.7b.yaml")
    assert run_rel == "recipes/qwen3-1.7b.yaml"
    discovered_rel, _ = _recipe_repo_path(recipe)
    assert discovered_rel.endswith("recipes/qwen3-1.7b.yaml")

    def plan(id_, kind, model="q", adapter=None):
        return SimpleNamespace(id=id_, stage=SimpleNamespace(stage=kind), model=model, adapter=adapter)

    plans = [
        plan("q", "quantize_mixed", model="base"),
        plan("lora", "recover_lora", model="q"),
        plan("gate_dwq", "validate_gate", model="q", adapter="lora"),
        plan("gate_final", "validate_gate", model="q", adapter="lora"),
        plan("package", "package", model="q", adapter="lora"),
    ]
    stages = {
        "q": {"result": {"bits_per_weight": 4.25}},
        "lora": {"result": {"adapter": "/tmp/adapter"}},
        "gate_dwq": {"result": {"passed": True, "adapter": "/tmp/adapter", "metrics": {"ppl_ratio": 1.11}}},
        "gate_final": {"result": {"passed": True, "adapter": "/tmp/adapter", "metrics": {"ppl_ratio": 1.03}}},
    }
    pkg = plans[-1]
    assert _measured_bpw(plans, stages) == pytest.approx(4.25)
    assert _covering_metrics(plans, stages, pkg)["ppl_ratio"] == pytest.approx(1.03)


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

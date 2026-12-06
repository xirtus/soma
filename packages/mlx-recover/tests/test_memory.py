"""The memory-saving paths must compute the same numbers as the plain ones.

Chunked, checkpointed logits (ops.chunked_distill_loss, ops.evaluate) against one full-vocab pass,
and the layerwise teacher dump against the whole-model dump.
"""

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from mlx_recover import ops, runner  # noqa: E402
from mlx_recover.recipe import Recipe  # noqa: E402

from test_e2e_tiny import recipe  # noqa: E402


def _batch(seed=0, b=3, t=21, v=128, k=16):
    mx.random.seed(seed)
    x = mx.random.randint(0, v, (b, t))
    y = mx.random.randint(0, v, (b, t))
    t_logits = mx.random.normal((b, t, k)).astype(mx.float16)
    ids = mx.argsort(mx.random.uniform(shape=(b, t, v)), axis=-1)[..., :k]
    lengths = mx.array([[0, t + 1], [0, t - 5], [0, 4]])
    return x, y, t_logits, ids, ops.token_mask(t, lengths)


@pytest.mark.parametrize("ce_weight", [0.0, 0.5])
def test_chunked_loss_and_grads_match(tiny, monkeypatch, ce_weight):
    model, _, _ = ops.load_model(tiny["model"])
    model.freeze()
    model.unfreeze(keys=["weight"])  # include the output head in the gradient
    x, y, t, ids, mask = _batch()

    def loss_fn(*args):
        return ops.chunked_distill_loss(model, *args, temperature=2.0, y=y, ce_weight=ce_weight)

    results = {}
    for chunk in ("0", "7"):  # 0 = one full-vocab pass; 7 = many chunks, one of them all padding
        monkeypatch.setenv("FNORDS_LOGIT_CHUNK", chunk)
        loss, grads = nn.value_and_grad(model, loss_fn)(x, t, ids, mask)
        mx.eval(loss, grads)
        results[chunk] = (loss.item(), dict(tree_flatten(grads)))
    (l0, g0), (l1, g1) = results["0"], results["7"]
    assert l1 == pytest.approx(l0, rel=1e-5)
    assert g0.keys() == g1.keys() and any(k.startswith("lm_head") for k in g0)
    for k in g0:
        assert mx.allclose(g0[k], g1[k], rtol=1e-4, atol=1e-6).item(), k


def test_chunked_evaluate_matches(tiny, monkeypatch, tmp_path):
    r = recipe(tiny, [{"stage": "teacher_dump", "top_k": 32}])
    ctx = runner.run(r, workdir=tmp_path, log=lambda *_: None)
    teacher = ops.Teacher(ctx.result("teacher_dump")["targets"])
    model, tok, _ = ops.load_model(tiny["model"])
    _, valid = ctx.data(tok)
    out = {}
    for chunk in ("0", "5"):
        monkeypatch.setenv("FNORDS_LOGIT_CHUNK", chunk)
        out[chunk] = ops.evaluate(model, valid, r.data, r.seed, teacher)
    assert out["5"]["tokens"] == out["0"]["tokens"]
    for key in ("ppl", "kl", "top1_agreement"):
        assert out["5"][key] == pytest.approx(out["0"][key], rel=1e-4, abs=1e-6), key


def test_layerwise_dump_matches_whole(tiny, monkeypatch, tmp_path):
    dumps = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("FNORDS_LAYERWISE", mode)
        monkeypatch.setenv("FNORDS_LOGIT_CHUNK", "13")
        r = recipe(tiny, [{"stage": "teacher_dump", "top_k": 16, "dtype": "float32"}])
        ctx = runner.run(r, workdir=tmp_path / mode, log=lambda *_: None)
        res = ctx.result("teacher_dump")
        assert res["mode"] == ("layerwise" if mode == "1" else "whole")
        dumps[mode] = Path(res["targets"])
        assert not (dumps[mode].parent / "scratch").exists()
    a, b = dumps["0"], dumps["1"]
    assert json.loads((a / "index.json").read_text())["batches"] == json.loads((b / "index.json").read_text())["batches"]
    files = sorted(p.relative_to(a) for p in a.rglob("*.safetensors"))
    assert files and files == sorted(p.relative_to(b) for p in b.rglob("*.safetensors"))
    for f in files:
        ta, tb = mx.load(str(a / f)), mx.load(str(b / f))
        # Same top-k set per token (order inside the top-k is not defined), same values.
        ia, ib = mx.sort(ta["indices"], axis=-1), mx.sort(tb["indices"], axis=-1)
        assert mx.array_equal(ia, ib).item(), f
        va, vb = mx.sort(ta["logits"], axis=-1), mx.sort(tb["logits"], axis=-1)
        assert mx.allclose(va, vb, rtol=1e-4, atol=1e-4).item(), f


def test_runner_records_memory(tiny, tmp_path):
    r = Recipe.model_validate(
        {
            "name": "tiny",
            "base": tiny["model"],
            "seed": 1,
            "data": {"path": tiny["data"], "num_samples": 16, "num_valid": 8, "max_seq_length": 48, "batch_size": 4},
            "stages": [{"stage": "teacher_dump", "top_k": 16}],
        }
    )
    ctx = runner.run(r, workdir=tmp_path, log=lambda *_: None)
    entry = ctx.state["stages"]["teacher_dump"]
    assert entry["peak_memory_gb"] >= 0 and entry["max_rss_gb"] > 0

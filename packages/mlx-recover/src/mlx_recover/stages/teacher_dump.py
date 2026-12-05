"""Dump the teacher's top-k logits to disk so the teacher never has to share memory with a student.

Layout matches `mlx_lm.dwq --target-dir` (train/ and valid/, one safetensors per batch).
"""

from __future__ import annotations

import json

import mlx.core as mx

from .. import ops
from ..data import fingerprint


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    model, tokenizer, _ = ops.load_model(ctx.model_path(plan.model))
    model.eval()
    train, valid = ctx.data(tokenizer)
    out = ctx.stage_dir(plan.id) / "targets"
    dtype = getattr(mx, cfg.dtype)
    k = None
    counts = {}
    test = ctx.test_data(tokenizer)
    for split, data in (("valid", valid), ("test", test), ("train", train)):
        if not data:
            continue
        (out / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for i, (batch, _) in ops.batches(data, data_cfg, seed):
            logits = mx.stop_gradient(model(batch[:, :-1]))
            k = min(cfg.top_k, logits.shape[-1])
            idx = mx.argpartition(logits, kth=-k, axis=-1)[..., -k:]
            top = mx.take_along_axis(logits, idx, axis=-1).astype(dtype)
            mx.eval(top, idx)
            mx.save_safetensors(str(out / split / f"{i:010d}.safetensors"), {"logits": top, "indices": idx})
            n += 1
            del logits, top, idx
        counts[split] = n
    meta = {
        "fingerprint": fingerprint(train, valid, data_cfg, seed),
        "top_k": k,
        "dtype": cfg.dtype,
        "batches": counts,
        "teacher": ctx.model_path(plan.model),
    }
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    return {"targets": str(out), **meta}

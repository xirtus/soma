"""Distilled Weight Quantization: tune quantization scales and biases against the teacher dump.

Thin wrapper over `mlx_lm.quant.dwq.dwq_quantize`. Only affine layers below 8 bits are tuned.
"""

from __future__ import annotations

import shutil

import mlx.optimizers as optim
from mlx_lm.quant.dwq import dwq_quantize

from .. import ops
from ..data import fingerprint


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    src = ctx.model_path(plan.model)
    model, tokenizer, config = ops.load_model(src)
    if "quantization" not in config:
        raise ValueError(f"recover_dwq: {plan.model!r} is not quantized; run quantize_mixed first")
    train, valid = ctx.data(tokenizer)
    teacher = ops.Teacher(ctx.result(plan.teacher)["targets"])
    teacher.check(fingerprint(train, valid, data_cfg, seed))

    before = ops.evaluate(model, valid, data_cfg, seed, teacher)
    dwq_quantize(
        model,
        lambda _batch, idx, split: teacher.get(split, idx),
        optim.Adam(learning_rate=cfg.learning_rate, bias_correction=True),
        train,
        valid,
        batch_size=data_cfg.batch_size,
        max_seq_length=data_cfg.max_seq_length,
        seed=seed,
        gradient_checkpoint=cfg.grad_checkpoint,
        temperature=cfg.temperature,
    )
    after = ops.evaluate(model, valid, data_cfg, seed, teacher)
    out = ctx.stage_dir(plan.id)
    improved = after["kl"] < before["kl"]
    if improved:
        ops.save(out / "model", src, model, tokenizer, config)
    else:  # never hand a worse model downstream: pass the input through unchanged
        ctx.log(f"[warn] {plan.id}: KL went {before['kl']:.4f} -> {after['kl']:.4f}; keeping the input model")
        shutil.rmtree(out / "model", ignore_errors=True)
        shutil.copytree(src, out / "model")
    return {
        "kl_before": before["kl"],
        "kl_after": after["kl"],
        "improved": improved,
        "model": str(out / "model"),
    }

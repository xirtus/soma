"""Distilled Weight Quantization: tune quantization scales and biases against the teacher dump.

Same training as `mlx_lm.quant.dwq.dwq_quantize` (single machine): the scales and biases of every
affine layer below 8 bits, plus the float parameters mlx-lm leaves unfrozen (norms), kept in float32
and cast to bfloat16 for each forward, Adam with bias correction, KL at `temperature` over the
teacher's top-k. What differs is memory: the output head runs a chunk of tokens at a time and is
checkpointed, and each transformer block is recomputed in the backward pass
(see `ops.chunked_distill_loss` and `ops.checkpoint_layers`).
"""

from __future__ import annotations

import shutil

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map

from .. import ops
from ..data import fingerprint


def _unfreeze(_, m):
    if hasattr(m, "bits") and hasattr(m, "group_size") and getattr(m, "mode", "affine") == "affine" and m.bits < 8:
        m.unfreeze(keys=["scales", "biases"], recurse=False)


def dwq(model, teacher, train, data_cfg, seed: int, cfg, log=print, dtype=mx.bfloat16) -> dict:
    model.train()
    model.apply_to_modules(_unfreeze)
    ops.checkpoint_layers(model, True if cfg.grad_checkpoint else None)
    params = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
    opt = optim.Adam(learning_rate=cfg.learning_rate, bias_correction=True)

    def loss_fn(params, x, t_logits, ids, mask):
        model.update(tree_map(lambda p: p.astype(dtype), params))
        return ops.chunked_distill_loss(model, x, t_logits, ids, mask, cfg.temperature)

    grad_fn = mx.value_and_grad(loss_fn)
    losses = []
    for i, (batch, lengths) in ops.batches(train, data_cfg, seed):
        x = batch[:, :-1]
        t_logits, ids = teacher.get("train", i)
        loss, grads = grad_fn(params, x, t_logits, ids, ops.token_mask(x.shape[1], lengths))
        params = opt.apply_gradients(grads, params)
        mx.eval(loss, params, opt.state)
        losses.append(loss.item())
        if (i + 1) % 20 == 0:
            log(f"dwq: it={i + 1} loss={sum(losses[-20:]) / 20:.4f} peak_memory_gb={mx.get_peak_memory() / 2**30:.2f}")
    model.update(tree_map(lambda p: p.astype(dtype), params))
    mx.eval(model.parameters())
    model.eval()
    return {"train_loss_first": losses[0] if losses else None, "train_loss_last": losses[-1] if losses else None}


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
    stats = dwq(model, teacher, train, data_cfg, seed, cfg, log=ctx.log)
    after = ops.evaluate(model, valid, data_cfg, seed, teacher)
    out = ctx.stage_dir(plan.id)
    improved = after["kl"] < before["kl"]
    if improved:
        ops.save(out / "model", src, model, tokenizer, config)
    else:  # never hand a worse model downstream: pass the input through unchanged
        ctx.log(f"[warn] {plan.id}: KL went {before['kl']:.4f} -> {after['kl']:.4f}; keeping the input model")
        shutil.rmtree(out / "model", ignore_errors=True)
        shutil.copytree(src, out / "model")
    del model
    ops.free()
    return {
        "kl_before": before["kl"],
        "kl_after": after["kl"],
        "improved": improved,
        "model": str(out / "model"),
        **stats,
    }

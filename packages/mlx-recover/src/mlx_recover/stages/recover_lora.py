"""Selective LoRA recovery: adapters only on the low-bit layers, trained against the teacher dump.

The adapter is never fused. Fusing would force a re-quantization of exactly the layers that have the
least precision to spare, so the base weights on disk stay byte-identical and the adapter ships
beside them in stock mlx-lm format (`mlx_lm.load(model, adapter_path=...)` loads it).
"""

from __future__ import annotations

import fnmatch
import json

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.tuner.utils import linear_to_lora_layers

from .. import ops
from ..data import fingerprint


def select_targets(qmap: dict[str, dict], max_bits: int, globs: list[str]) -> list[str]:
    return sorted(
        path
        for path, q in qmap.items()
        if q["bits"] <= max_bits and any(fnmatch.fnmatchcase(path, g) for g in globs)
    )


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    model, tokenizer, _ = ops.load_model(ctx.model_path(plan.model))
    train, valid = ctx.data(tokenizer)
    teacher = ops.Teacher(ctx.result(plan.teacher)["targets"])
    teacher.check(fingerprint(train, valid, data_cfg, seed))

    targets = select_targets(ops.quant_map(model), cfg.max_bits, cfg.match)
    if not targets:
        ctx.log(f"[warn] {plan.id}: no quantized layers at or below {cfg.max_bits} bits; nothing to train")
        return {"adapter": None, "targets": 0}

    before = ops.evaluate(model, valid, data_cfg, seed, teacher)

    # Full module paths as keys: mlx-lm applies them at the model level, which is what lets the
    # selection differ from block to block.
    lora = {"rank": cfg.rank, "scale": cfg.scale, "dropout": cfg.dropout, "keys": targets}
    model.freeze()
    linear_to_lora_layers(model, 0, lora)
    n_train = sum(v.size for v in ops.trainable(model).values())

    def loss_fn(x, y, t_logits, ids, mask):
        logits = model(x)
        loss = ops.distill_loss(logits, t_logits, ids, mask, cfg.temperature)
        if cfg.ce_weight:
            ce = (nn.losses.cross_entropy(logits.astype(mx.float32), y) * mask).sum() / mask.sum()
            loss = loss + cfg.ce_weight * ce
        return loss

    opt = optim.Adam(learning_rate=cfg.learning_rate)
    grad_fn = nn.value_and_grad(model, loss_fn)
    model.train()
    losses = []
    for _ in range(cfg.epochs):
        for i, (batch, lengths) in ops.batches(train, data_cfg, seed):
            x, y = batch[:, :-1], batch[:, 1:]
            t_logits, ids = teacher.get("train", i)
            loss, grads = grad_fn(x, y, t_logits, ids, ops.token_mask(x.shape[1], lengths))
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(loss.item())

    after = ops.evaluate(model, valid, data_cfg, seed, teacher)
    improved = after["kl"] < before["kl"]
    result = {
        "targets": len(targets),
        "trainable_params": int(n_train),
        "kl_before": before["kl"],
        "kl_after": after["kl"],
        "improved": improved,
        "adapter": None,
    }
    if not improved and not cfg.keep_if_worse:
        ctx.log(f"[warn] {plan.id}: KL went {before['kl']:.4f} -> {after['kl']:.4f}; adapter discarded")
        return result

    out = ctx.stage_dir(plan.id) / "adapter"
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), ops.trainable(model))
    (out / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lora}, indent=1)
    )
    result["adapter"] = str(out)
    return result

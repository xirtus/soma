"""Selective LoRA recovery: adapters only on the low-bit layers, trained against the teacher dump.

The adapter is never fused. Fusing would force a re-quantization of exactly the layers that have the
least precision to spare, so the base weights on disk stay byte-identical and the adapter ships
beside them in stock mlx-lm format (`mlx_lm.load(model, adapter_path=...)` loads it).
"""

from __future__ import annotations

import fnmatch
import json
import os
import time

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

    # Fail before training, not at the package stage hours later: a craft may only adapt the
    # seven projections (contract v0.2), and uniform low-bit models quantize the embedding too.
    from ..recipe import non_projection

    bad = non_projection(targets)
    if bad and any(p.stage.stage == "package" for p in ctx.plans):
        raise ValueError(
            f"{plan.id}: LoRA would go on {bad[:4]}, which a craft may not adapt (CONTRACT.md v0.2 F). "
            'Add `match: ["*_proj"]` to this stage, or drop the package stage'
        )

    before = ops.evaluate(model, valid, data_cfg, seed, teacher)

    # Full module paths as keys: mlx-lm applies them at the model level, which is what lets the
    # selection differ from block to block.
    lora = {"rank": cfg.rank, "scale": cfg.scale, "dropout": cfg.dropout, "keys": targets}
    model.freeze()
    linear_to_lora_layers(model, 0, lora)
    # FNORDS_LORA_INIT=<adapters.safetensors layout>: start from saved matrices instead of a fresh
    # init. The Rust stage honours the same variable, and both always write the start they used, so
    # the two can be compared step by step (crates/fnords-rs/scripts/lora_parity.sh).
    init_from = os.environ.get("FNORDS_LORA_INIT") or None
    if init_from:
        init = mx.load(init_from)
        have = ops.trainable(model)
        if set(init) != set(have):
            raise ValueError(f"{init_from}: keys differ from this stage's LoRA params: {sorted(set(init) ^ set(have))[:4]}")
        bad = [k for k in have if init[k].shape != have[k].shape]
        if bad:
            raise ValueError(f"{init_from}: {bad[0]} has shape {init[bad[0]].shape}, this model needs {have[bad[0]].shape}")
        model.load_weights([(k, v.astype(mx.float32)) for k, v in init.items()], strict=False)
        ctx.log(f"{plan.id}: LoRA start loaded from {init_from}")
    stage_dir = ctx.stage_dir(plan.id)
    mx.save_safetensors(str(stage_dir / "adapter_init.safetensors"), ops.trainable(model))
    n_train = sum(v.size for v in ops.trainable(model).values())

    def loss_fn(x, y, t_logits, ids, mask):
        # Output head chunked and checkpointed, blocks recomputed in backward: see ops.
        return ops.chunked_distill_loss(model, x, t_logits, ids, mask, cfg.temperature, y=y, ce_weight=cfg.ce_weight)

    ops.checkpoint_layers(model)

    opt = optim.Adam(learning_rate=cfg.learning_rate)
    grad_fn = nn.value_and_grad(model, loss_fn)
    model.train()
    losses, step_seconds, train_tokens = [], [], 0
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(cfg.epochs):
        for i, (batch, lengths) in ops.batches(train, data_cfg, seed):
            ts = time.perf_counter()
            x, y = batch[:, :-1], batch[:, 1:]
            t_logits, ids = teacher.get("train", i)
            mask = ops.token_mask(x.shape[1], lengths)
            loss, grads = grad_fn(x, y, t_logits, ids, mask)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(loss.item())
            train_tokens += int(mask.sum().item())
            step_seconds.append(time.perf_counter() - ts)
    train_seconds = time.perf_counter() - t0
    # Per-step numbers, in the same file and schema as the Rust stage writes.
    (stage_dir / "train_log.json").write_text(
        json.dumps(
            {
                "backend": "python-mlx",
                "init_from": init_from,
                "steps": len(losses),
                "losses": losses,
                "step_seconds": step_seconds,
                "train_tokens": train_tokens,
                "train_seconds": train_seconds,
                "tokens_per_sec": train_tokens / train_seconds if train_seconds else 0.0,
                "peak_memory_train_bytes": int(mx.get_peak_memory()),
            },
            indent=1,
        )
    )

    model.eval()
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

    out = stage_dir / "adapter"
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), ops.trainable(model))
    (out / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lora}, indent=1)
    )
    result["adapter"] = str(out)
    return result

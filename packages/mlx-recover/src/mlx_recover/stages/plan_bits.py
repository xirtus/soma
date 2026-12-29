"""Sensitivity-driven bit allocation.

Every plannable layer is set to its low-precision weights, and the gradient of the distillation
loss (against the teacher dump) is accumulated over a few batches. A layer's sensitivity is the
first-order estimate of how much the loss falls if that layer alone moves from low to high
precision, per million weights: sum(g * (W_low - W_high)) / (n / 1e6). Layers are then upgraded
to high precision in order of sensitivity until the size budget is spent.

Same estimator as `mlx_lm.dynamic_quant`, but it reads the teacher from disk, so only one copy
of the model is in memory. Writes `bit_plan.json` for `quantize_mixed: {bit_plan: <this stage>}`.
"""

from __future__ import annotations

import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from .. import ops
from ..data import fingerprint


def _qdq(w, bits, group_size):
    q, s, b = mx.quantize(w, bits=bits, group_size=group_size)
    return mx.dequantize(q, scales=s, biases=b, bits=bits, group_size=group_size).astype(w.dtype)


def _cost(bits: int, group_size: int) -> float:
    """Stored bits per weight: the codes plus a float16 scale and bias per group."""
    return bits + 32.0 / group_size


def allocate(
    layers: list[dict],
    cfg,
    fixed_layers: list[dict] | None = None,
) -> tuple[dict[str, dict], float]:
    """Greedy: everything low, then upgrade the most sensitive layers while the budget allows.

    `layers` rows are {path, size, sensitivity}. `fixed_layers` rows are
    {path, size, bits_per_weight} for pinned/quantized layers that are outside the
    upgrade choice but still consume the model's bit budget. Returns
    ({path: {bits, group_size}}, achieved bpw).
    """
    low, high = _cost(cfg.low_bits, cfg.low_group_size), _cost(cfg.high_bits, cfg.high_group_size)
    fixed = list(fixed_layers or [])
    total = sum(l["size"] for l in layers) + sum(f["size"] for f in fixed)
    if total <= 0:
        return {}, 0.0
    low_total = low * sum(l["size"] for l in layers)
    fixed_total = sum(float(f["bits_per_weight"]) * f["size"] for f in fixed)
    budget = cfg.target_bpw * total - low_total - fixed_total
    plan = {l["path"]: {"bits": cfg.low_bits, "group_size": cfg.low_group_size} for l in layers}
    extra_bits_per_weight = max(high - low, 1e-9)

    def upgrade_priority(row: dict) -> float:
        # Benefit per extra bit spent (handles layers with differing high-low costs).
        return float(row["sensitivity"]) / extra_bits_per_weight

    for l in sorted(layers, key=upgrade_priority, reverse=True):
        extra = (high - low) * l["size"]
        if l["sensitivity"] > 0 and extra <= budget + 1e-9:
            plan[l["path"]] = {"bits": cfg.high_bits, "group_size": cfg.high_group_size}
            budget -= extra
    spent = cfg.target_bpw * total - budget
    return plan, spent / total


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    src = ctx.model_path(plan.model)
    model, tokenizer, config = ops.load_model(src)
    if "quantization" in config:
        raise ValueError("plan_bits needs a float model (run it before quantize_mixed)")
    train, valid = ctx.data(tokenizer)
    teacher = ops.Teacher(ctx.result(plan.teacher)["targets"])
    teacher.check(fingerprint(train, valid, data_cfg, seed))

    def pinned_rule(path):
        for rule in cfg.pinned:
            if rule.matches(path):
                return rule
        return None

    def pinned(path):
        return pinned_rule(path) is not None

    quantizable = {
        k: m
        for k, m in model.named_modules()
        if hasattr(m, "to_quantized")
    }
    layers = {
        k: m
        for k, m in quantizable.items()
        if not pinned(k)
        and m.weight.shape[-1] % max(cfg.low_group_size, cfg.high_group_size) == 0
    }
    fixed_layers: list[dict] = []
    for path, m in quantizable.items():
        rule = pinned_rule(path)
        if rule is None or rule.skip:
            # `skip` leaves the layer in float: it is not part of the quantized bit budget.
            continue
        bits = int(rule.bits) if rule.bits is not None else cfg.low_bits
        group_size = int(rule.group_size or cfg.low_group_size)
        fixed_layers.append(
            {
                "path": path,
                "size": int(m.weight.size),
                "bits_per_weight": _cost(bits, group_size),
            }
        )
    model.freeze()
    for m in layers.values():
        m.weight = _qdq(m.weight, cfg.low_bits, cfg.low_group_size)
        m.unfreeze(keys=["weight"], recurse=False)

    def loss_fn(x, t_logits, ids, mask):
        return ops.chunked_distill_loss(model, x, t_logits, ids, mask)

    ops.checkpoint_layers(model)

    grad_fn = nn.value_and_grad(model, loss_fn)
    accum, n = None, 0
    for i, (batch, lengths) in ops.batches(train, data_cfg, seed):
        if i >= cfg.num_batches:
            break
        x = batch[:, :-1]
        t_logits, ids = teacher.get("train", i)
        _, grads = grad_fn(x, t_logits, ids, ops.token_mask(x.shape[1], lengths))
        accum = grads if accum is None else tree_map(lambda a, g: a + g, accum, grads)
        mx.eval(accum)
        del grads
        n += 1
    grads = {k[: -len(".weight")]: g for k, g in tree_flatten(accum) if k.endswith(".weight")}

    # A second, lazy copy of the float weights: only one layer of it is materialised at a time.
    original, _, _ = ops.load_model(src)
    orig = dict(original.named_modules())
    rows = []
    for path, m in layers.items():
        w_high = _qdq(orig[path].weight, cfg.high_bits, cfg.high_group_size)
        s = ((grads[path] / n) * (m.weight - w_high)).astype(mx.float32).sum() / (m.weight.size / 1e6)
        rows.append({"path": path, "size": int(m.weight.size), "sensitivity": float(s.item())})
        del w_high

    bits, bpw = allocate(rows, cfg, fixed_layers=fixed_layers)
    out = ctx.stage_dir(plan.id) / "bit_plan.json"
    out.write_text(
        json.dumps(
            {
                "layers": bits,
                "sensitivity": rows,
                "fixed_layers": fixed_layers,
                "planned_bpw": bpw,
            },
            indent=1,
        )
    )
    n_high = sum(v["bits"] == cfg.high_bits for v in bits.values())
    return {
        "plan": str(out),
        "layers": len(rows),
        "high_bit_layers": n_high,
        "low_bit_layers": len(rows) - n_high,
        "planned_bpw": round(bpw, 3),
        "batches": n,
    }

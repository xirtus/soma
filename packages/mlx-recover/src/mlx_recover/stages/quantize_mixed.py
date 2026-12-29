"""Mixed-precision quantization driven by per-layer bit rules."""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from mlx_lm.utils import quantize_model

from .. import ops


FLOAT_OF = ((nn.QuantizedLinear, nn.Linear), (nn.QuantizedEmbedding, nn.Embedding), (QuantizedSwitchLinear, SwitchLinear))


def dequantize_where_rules_differ(model, resolve) -> list[str]:
    """Turn quantized layers back into float where the recipe wants a different precision for them."""
    swaps = []
    for path, m in model.named_modules():
        cls = next((f for q, f in FLOAT_OF if isinstance(m, q)), None)
        want = resolve(path)
        if cls is None:
            continue
        if want is not None:
            if (want["bits"], want["group_size"]) == (m.bits, m.group_size) and m.mode == "affine":
                continue
        # `want is None` on requantize means a `skip: true` rule: restore the
        # already-quantized layer to float instead of silently leaving it quantized.
        weight = mx.dequantize(m.weight, m.scales, m.get("biases"), m.group_size, m.bits, m.mode)
        bias = "bias" in m
        if cls is nn.Embedding:
            # Dequantized weight shape is already (num_embeddings, dims).
            new = cls(*weight.shape)
        else:
            new = cls(*weight.shape[::-1], bias=bias)
        new.weight = weight.astype(m.scales.dtype)
        if bias:
            new.bias = m.bias
        swaps.append((path, new))
    if swaps:
        model.update_modules(tree_unflatten(swaps))
    return [p for p, _ in swaps]


def with_bit_plan(cfg, bits: dict[str, dict]):
    """A resolver where explicit rules win, then the measured plan, then the default."""

    def resolve(path):
        for rule in cfg.rules:
            if rule.matches(path):
                return cfg.resolve(path)
        if path in bits:
            return {"bits": bits[path]["bits"], "group_size": bits[path]["group_size"], "mode": "affine"}
        return cfg.resolve(path)

    return resolve


def run(ctx, plan) -> dict:
    cfg = plan.stage
    model, tokenizer, config = ops.load_model(ctx.model_path(plan.model))
    resolve = cfg.resolve
    if cfg.bit_plan:
        resolve = with_bit_plan(cfg, json.loads(Path(ctx.result(cfg.bit_plan)["plan"]).read_text())["layers"])
    requantized = []
    if "quantization" in config:
        if not cfg.requantize:
            raise ValueError(
                f"quantize_mixed: {plan.model!r} is already quantized. Use a float model, or set "
                "`requantize: true` to re-quantize the layers whose rules ask for a different precision."
            )
        requantized = dequantize_where_rules_differ(model, resolve)
        if not requantized:
            raise ValueError("quantize_mixed: requantize is set but no rule differs from the current precision")

    def predicate(path, module):
        params = resolve(path)
        if params is None or module.weight.shape[-1] % params["group_size"] != 0:
            return False
        return params

    model, config = quantize_model(
        model, config, cfg.group_size, cfg.default_bits, mode="affine", quant_predicate=predicate
    )
    # Explicitly mark layers restored to float via `skip: true` so mlx_lm.load()
    # does not rebuild them as quantized modules from the top-level default.
    skipped = [p for p in requantized if resolve(p) is None]
    if skipped and "quantization" in config:
        for path in skipped:
            config["quantization"][path] = False
        config["quantization_config"] = config["quantization"]
    qmap = ops.quant_map(model)
    bpw = ops.compute_bits_per_weight(model)
    out = ctx.stage_dir(plan.id)
    ops.save(out / "model", ctx.model_path(plan.model), model, tokenizer, config)
    (out / "layer_bits.json").write_text(json.dumps(qmap, indent=1))
    hist = Counter(v["bits"] for v in qmap.values())
    return {
        "bits_per_weight": round(bpw, 4),
        "layers_by_bits": {str(k): hist[k] for k in sorted(hist)},
        "requantized_layers": len(requantized),
        "model": str(out / "model"),
    }

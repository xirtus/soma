"""Mixed-precision quantization driven by per-layer bit rules."""

from __future__ import annotations

import json
from collections import Counter

from mlx_lm.utils import quantize_model

from .. import ops


def run(ctx, plan) -> dict:
    cfg = plan.stage
    model, tokenizer, config = ops.load_model(ctx.model_path(plan.model))

    def predicate(path, module):
        params = cfg.resolve(path)
        if params is None or module.weight.shape[-1] % params["group_size"] != 0:
            return False
        return params

    model, config = quantize_model(
        model, config, cfg.group_size, cfg.default_bits, mode="affine", quant_predicate=predicate
    )
    qmap = ops.quant_map(model)
    bpw = ops.compute_bits_per_weight(model)
    out = ctx.stage_dir(plan.id)
    ops.save(out / "model", ctx.model_path(plan.model), model, tokenizer, config)
    (out / "layer_bits.json").write_text(json.dumps(qmap, indent=1))
    hist = Counter(v["bits"] for v in qmap.values())
    return {
        "bits_per_weight": round(bpw, 4),
        "layers_by_bits": {str(k): hist[k] for k in sorted(hist)},
        "model": str(out / "model"),
    }

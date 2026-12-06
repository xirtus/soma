"""REAP expert pruning (Router-weighted Expert Activation Pruning, Lasby et al. 2025).

An expert's saliency is the mean, over the calibration tokens routed to it, of
``gate_value * ||expert_output||``. The lowest-saliency experts are removed from each MoE layer and
the router's rows for them are dropped, so the remaining experts keep their independent gates.

Supports the MoE blocks of mlx-lm's Qwen3-MoE (softmax router) and Granite-MoE (softmax over the
top-k logits). Other routers (for example LFM2's sigmoid gating) are refused, not guessed at. The
same number of experts is removed from every layer because the model config has a single expert
count. Works on float or already-quantized weights: every tensor is sliced along its expert axis.
"""

from __future__ import annotations

import json
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .. import ops


CONFIG_KEYS = ("num_experts", "num_local_experts")


STYLES = {"Qwen3MoeSparseMoeBlock": "qwen", "GraniteMoeMoE": "granite"}


def _style(m) -> str | None:
    return STYLES.get(type(m).__name__)


def is_moe_block(m) -> bool:
    return _style(m) is not None


def router_linear(block):
    return block.router.layer if _style(block) == "granite" else block.gate


def route(block, x):
    """(expert indices, gate values REAP weights by, weights the block mixes outputs with)."""
    if _style(block) == "granite":  # softmax over the top-k logits only
        inds, gates = block.router(x)
        return inds, gates, gates
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = block.top_k
    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
    scores = mx.take_along_axis(gates, inds, axis=-1)
    mix = scores / mx.sum(scores, axis=-1, keepdims=True) if getattr(block, "norm_topk_prob", False) else scores
    return inds, scores, mix


class _Recorder(nn.Module):
    """Stands in for a MoE block during calibration and accumulates REAP statistics."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        n = block.switch_mlp.gate_proj.num_experts
        self._sum = np.zeros(n, dtype=np.float64)
        self._count = np.zeros(n, dtype=np.int64)
        self._mask = None

    def __call__(self, x):
        b = self.block
        inds, scores, mix = route(b, x)
        k = inds.shape[-1]
        y = b.switch_mlp(x, inds)
        sal = scores * mx.linalg.norm(y.astype(mx.float32), axis=-1)
        mx.eval(sal, inds)
        inds_np, sal_np = np.array(inds).reshape(-1), np.array(sal).reshape(-1)
        if self._mask is not None:  # drop padding tokens
            live = np.repeat(np.array(self._mask).reshape(-1), k).astype(bool)
            inds_np, sal_np = inds_np[live], sal_np[live]
        np.add.at(self._sum, inds_np, sal_np)
        np.add.at(self._count, inds_np, 1)
        return (y * mix[..., None]).sum(axis=-2).astype(y.dtype)

    def saliency(self) -> np.ndarray:
        return self._sum / np.maximum(self._count, 1)


def moe_blocks(model) -> list[tuple[object, str, object]]:
    """(parent module, attribute name, block) for every MoE block, in layer order.

    `named_modules` walks the last layer first; reap.json lists layers first to last, which is
    what `fnords reap-apply` and the Rust stage expect.
    """
    found = []
    for path, parent in model.named_modules():
        for name, child in parent.children().items():
            if isinstance(child, nn.Module) and is_moe_block(child):
                key = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in f"{path}.{name}".split(".")]
                found.append((key, parent, name, child))
    found.sort(key=lambda f: f[0])
    return [f[1:] for f in found]


def measure(model, data, data_cfg, seed, max_batches=None) -> list[np.ndarray]:
    """Per-block saliency vectors, in the order `moe_blocks` returns them."""
    blocks = moe_blocks(model)
    recorders = []
    for parent, name, block in blocks:
        rec = _Recorder(block)
        setattr(parent, name, rec)
        recorders.append(rec)
    try:
        for i, (batch, lengths) in ops.batches(data, data_cfg, seed):
            if max_batches is not None and i >= max_batches:
                break
            x = batch[:, :-1]
            mask = mx.arange(x.shape[1]) < lengths[:, 1:]  # ignore padding tokens
            for rec in recorders:
                rec._mask = mask
            split = ops.split_head(model)  # the router statistics need the blocks, not the logits
            mx.eval(split[0](x) if split else model(x))
    finally:
        for (parent, name, block) in blocks:
            setattr(parent, name, block)
    return [rec.saliency() for rec in recorders]


def _slice_experts(module, keep: mx.array, n: int) -> None:
    params = [(k, v[keep] if v.shape[0] == n else v) for k, v in tree_flatten(module.parameters())]
    module.update(tree_unflatten(params))


def prune_block(block, keep: list[int]) -> None:
    n = block.switch_mlp.gate_proj.num_experts
    idx = mx.array(sorted(keep))
    _slice_experts(router_linear(block), idx, n)
    for name in ("gate_proj", "up_proj", "down_proj"):
        _slice_experts(block.switch_mlp[name], idx, n)
    for holder in (block, block.get("router")):
        if holder is not None and isinstance(getattr(holder, "num_experts", None), int):
            holder.num_experts = len(keep)


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    src = ctx.model_path(plan.model)
    t0 = time.perf_counter()
    model, tokenizer, config = ops.load_model(src)
    model.eval()
    blocks = moe_blocks(model)
    if not blocks:
        raise ValueError(f"reap_prune: no supported MoE blocks found (supported: {sorted(STYLES)})")
    key = next(k for k in CONFIG_KEYS if k in config)
    n = config[key]
    top_k = config["num_experts_per_tok"]
    n_keep = n - int(round(n * cfg.prune_ratio))
    if n_keep < top_k:
        raise ValueError(f"reap_prune: keeping {n_keep} experts but the router picks top-{top_k}")

    t1 = time.perf_counter()
    train, _ = ctx.data(tokenizer)
    t2 = time.perf_counter()
    saliency = measure(model, train, data_cfg, seed, cfg.num_batches)
    t3 = time.perf_counter()
    kept = []
    for (_, _, block), sal in zip(blocks, saliency):
        keep = sorted(np.argsort(-sal, kind="stable")[:n_keep].tolist())
        prune_block(block, keep)
        kept.append(keep)

    config = {**config, key: n_keep}
    out = ctx.stage_dir(plan.id)
    ops.save(out / "model", src, model, tokenizer, config)
    # Same wording as the Rust stage, so the two logs can be compared phase by phase.
    ctx.log(
        f"reap_prune: model load {t1 - t0:.1f}s, calibration data {t2 - t1:.1f}s, "
        f"forward passes {t3 - t2:.1f}s, pruned model written in {time.perf_counter() - t3:.1f}s"
    )
    (out / "reap.json").write_text(
        json.dumps({"kept": kept, "saliency": [s.tolist() for s in saliency]})
    )
    never_routed = int(sum((s == 0).sum() for s in saliency))
    return {
        "experts_before": n,
        "experts_after": n_keep,
        "moe_layers": len(blocks),
        "experts_never_routed": never_routed,
        "model": str(out / "model"),
    }

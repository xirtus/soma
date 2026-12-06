"""Dump the teacher's top-k logits to disk so the teacher never has to share memory with a student.

Layout matches `mlx_lm.dwq --target-dir` (train/ and valid/, one safetensors per batch).

Memory: logits are made and reduced to the top-k a chunk of tokens at a time (`ops.logit_chunks`).
For a teacher too big for memory, the layerwise mode keeps one transformer block resident at a time:
every batch's hidden state goes through block 0, is written to scratch, then block 1, and so on.
FNORDS_LAYERWISE=1 forces it, 0 turns it off, and `auto` (default) uses it when the teacher's
weights exceed FNORDS_LAYERWISE_GB (default 4). Both modes write the same files.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask

from .. import ops
from ..data import fingerprint, heldout_fingerprint


def _top_k(logits, k: int, dtype):
    idx = mx.argpartition(logits, kth=-k, axis=-1)[..., -k:]
    return mx.take_along_axis(logits, idx, axis=-1).astype(dtype), idx


def _write(path: Path, shape, k, chunks) -> None:
    """Concatenate per-chunk (top, idx) pairs and save as one (batch, seq, k) dump file."""
    top = mx.concatenate([c[0] for c in chunks]).reshape(*shape, k)
    idx = mx.concatenate([c[1] for c in chunks]).reshape(*shape, k)
    mx.eval(top, idx)
    mx.save_safetensors(str(path), {"logits": top, "indices": idx})


def _use_layerwise(path: str) -> bool:
    mode = os.environ.get("FNORDS_LAYERWISE", "auto").lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    local = Path(path)
    size = ops.dir_bytes(local) if local.is_dir() else 0
    return size > float(os.environ.get("FNORDS_LAYERWISE_GB", "4")) * 2**30


def _layerwise_parts(model):
    """(embed_fn, layers, norm, head_fn) for a plain decoder stack, or None if this model is not one."""
    split = ops.split_head(model)
    if split is None:
        return None
    inner, _, head = split
    if not all(hasattr(inner, a) for a in ("embed_tokens", "layers", "norm")):
        return None
    mult = getattr(inner, "embedding_multiplier", None)  # granite

    def embed(x):
        h = inner.embed_tokens(x)
        return h * mult if mult is not None else h

    return embed, inner.layers, inner.norm, head


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    path = ctx.model_path(plan.model)
    model, tokenizer, _ = ops.load_model(path)
    model.eval()
    train, valid = ctx.data(tokenizer)
    test = ctx.test_data(tokenizer)
    held = ctx.heldout_data(tokenizer)
    splits = [(name, data) for name, data in (("valid", valid), ("test", test), ("train", train), ("heldout", held)) if data]
    out = ctx.stage_dir(plan.id) / "targets"
    dtype = getattr(mx, cfg.dtype)
    k = min(cfg.top_k, model.args.vocab_size) if hasattr(model.args, "vocab_size") else cfg.top_k

    parts = _layerwise_parts(model) if _use_layerwise(path) else None
    if parts is None:
        counts = _dump_whole(model, splits, data_cfg, seed, k, dtype, out)
        mode = "whole"
    else:
        counts = _dump_layerwise(model, parts, splits, data_cfg, seed, k, dtype, out, ctx.stage_dir(plan.id) / "scratch")
        mode = "layerwise"
    del model
    ops.free()
    meta = {
        "fingerprint": fingerprint(train, valid, data_cfg, seed),
        "top_k": k,
        "dtype": cfg.dtype,
        "batches": counts,
        "teacher": path,
    }
    if held:
        meta["heldout_fingerprint"] = heldout_fingerprint(held)
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    return {"targets": str(out), "mode": mode, **meta}


def _dump_whole(model, splits, data_cfg, seed, k, dtype, out: Path) -> dict:
    counts = {}
    for split, data in splits:
        (out / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for i, (batch, _) in ops.batches(data, data_cfg, seed):
            x = batch[:, :-1]
            chunks = []
            for logits, _sl in ops.logit_chunks(model, x):
                top, idx = _top_k(mx.stop_gradient(logits), min(k, logits.shape[-1]), dtype)
                mx.eval(top, idx)
                chunks.append((top, idx))
                del logits
            _write(out / split / f"{i:010d}.safetensors", x.shape, chunks[0][0].shape[-1], chunks)
            n += 1
        counts[split] = n
    return counts


def _dump_layerwise(model, parts, splits, data_cfg, seed, k, dtype, out: Path, scratch: Path) -> dict:
    """One block resident at a time; hidden states for every batch go through scratch files."""
    embed, layers, norm, head = parts
    scratch.mkdir(parents=True, exist_ok=True)
    files = []  # (split, i, shape, scratch file)
    for split, data in splits:
        for i, (batch, _) in ops.batches(data, data_cfg, seed):
            x = batch[:, :-1]
            f = scratch / f"{split}-{i:010d}.safetensors"
            h = embed(x)
            mx.eval(h)
            mx.save_safetensors(str(f), {"h": h})
            files.append((split, i, x.shape, f))
    # Only the embedding is needed until the head; drop every block's weights once used.
    for li in range(len(layers)):
        layer = layers[li]
        for _, _, shape, f in files:
            h = mx.load(str(f))["h"]
            h = layer(h, create_attention_mask(h, None), None)
            mx.eval(h)
            mx.save_safetensors(str(f), {"h": h})
        layers[li] = None
        del layer
        ops.free()
    counts = {}
    for split, i, shape, f in files:
        (out / split).mkdir(parents=True, exist_ok=True)
        h = norm(mx.load(str(f))["h"])
        h = h.reshape(-1, h.shape[-1])
        n = ops.logit_chunk() or h.shape[0]
        chunks = []
        for a in range(0, h.shape[0], n):
            logits = head(h[a : a + n])
            top, idx = _top_k(logits, min(k, logits.shape[-1]), dtype)
            mx.eval(top, idx)
            chunks.append((top, idx))
            del logits
        _write(out / split / f"{i:010d}.safetensors", shape, chunks[0][0].shape[-1], chunks)
        counts[split] = counts.get(split, 0) + 1
    shutil.rmtree(scratch, ignore_errors=True)
    return counts

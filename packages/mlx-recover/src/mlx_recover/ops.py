"""MLX helpers shared by stages. Everything here needs `mlx` and `mlx-lm`."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.losses import kl_div_loss
from mlx_lm.tuner.trainer import grad_checkpoint, iterate_batches
from mlx_lm.utils import compute_bits_per_weight, hf_repo_to_path, load
from mlx_lm.utils import save as _save


def save(dst, src, model, tokenizer, config):
    """mlx_lm save, with a Hub repo id resolved to its cached snapshot first.

    Given a repo id, mlx_lm fetches the repo's README for the model card, which fails offline.
    """
    if not Path(src).exists():
        src = hf_repo_to_path(src)
    _save(dst, src, model, tokenizer, config)


def limit_cache() -> None:
    """Cap MLX's buffer cache. Left alone it keeps every freed buffer, which on a 16 GB machine
    turns a 1 GB model into a 12 GB footprint. Override with FNORDS_CACHE_GB."""
    mx.set_cache_limit(int(float(os.environ.get("FNORDS_CACHE_GB", "1")) * 2**30))


def dir_bytes(path: str | Path, pattern: str = "*.safetensors") -> int:
    return sum(f.stat().st_size for f in Path(path).glob(pattern))


def load_model(path: str, adapter_path: str | None = None):
    """(model, tokenizer, config), weights loaded lazily."""
    limit_cache()
    return load(path, adapter_path=adapter_path, lazy=True, return_config=True)


def batches(data, cfg, seed: int):
    """Deterministic batch order: batch ``i`` here is batch ``i`` in every stage of a run.

    This is the same iterator `mlx_lm.dwq` uses, so dumps are interchangeable with its --target-dir.
    """
    return enumerate(iterate_batches(data, cfg.batch_size, cfg.max_seq_length, seed=seed))


def num_batches(data, cfg) -> int:
    return len(data) // cfg.batch_size


def token_mask(n: int, lengths: mx.array) -> mx.array:
    """Mask of real (non-padding) prediction positions for inputs of width ``n``."""
    return mx.arange(1, 1 + n) < lengths[:, 1:]


def distill_sum(logits, targets, ids, mask, temperature: float = 1.0):
    """Sum over real tokens of KL(teacher || student), over the teacher's top-k token ids."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    logits = mx.take_along_axis(logits, ids, axis=-1)
    s = 1.0 / float(temperature)
    kl = kl_div_loss(s * logits.astype(mx.float32), s * targets.astype(mx.float32))
    return (kl * mask).sum()


def distill_loss(logits, targets, ids, mask, temperature: float = 1.0):
    """KL(teacher || student) over the teacher's top-k token ids, averaged over real tokens."""
    return distill_sum(logits, targets, ids, mask, temperature) / mask.sum()


# --- Memory: never hold the whole (batch, seq, vocab) logits tensor ---------------------------
#
# With a 150k vocabulary, 4 x 256 tokens of logits are 0.6 GB in float32, and every float32 copy
# (cross-entropy, log-softmax, its gradient) adds another. The helpers below run the transformer
# body once, then apply the output head to `logit_chunk()` tokens at a time. Under a gradient the
# head is checkpointed, so the backward pass recomputes one chunk's logits instead of keeping all.

# Architectures whose `Model.__call__` is exactly `head(self.model(x))` (see `split_head`).
SPLITTABLE = {
    "llama", "mistral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "granite", "granitemoe", "olmoe",
}


def logit_chunk() -> int:
    """Tokens per logits chunk (FNORDS_LOGIT_CHUNK, default 256; 0 turns chunking off)."""
    return int(os.environ.get("FNORDS_LOGIT_CHUNK", "256"))


def split_head(model):
    """(body, head_module, head_fn) with ``model(x) == head_fn(body(x))``, or None if unknown."""
    args, inner = getattr(model, "args", None), getattr(model, "model", None)
    if inner is None or getattr(args, "model_type", None) not in SPLITTABLE:
        return None
    if getattr(args, "tie_word_embeddings", False):
        module, fn = inner.embed_tokens, inner.embed_tokens.as_linear
    elif hasattr(model, "lm_head"):
        module, fn = model.lm_head, model.lm_head
    else:
        return None
    scale = getattr(model, "logits_scaling", None)
    if scale is not None:
        def scaled(h, _fn=fn, _s=scale):
            return _fn(h) / _s
        return inner, module, scaled
    return inner, module, fn


def logit_chunks(model, x):
    """Yield (logits, token_slice) over the flattened (batch * seq) tokens of `x`, chunk by chunk.

    No gradient flows through this (evaluation and teacher dumps). Falls back to one chunk holding
    every token for architectures `split_head` does not know.
    """
    split, n = split_head(model), logit_chunk()
    if split is None or n <= 0:
        logits = model(x)
        yield logits.reshape(-1, logits.shape[-1]), slice(None)
        return
    body, _, head = split
    h = body(x)
    h = h.reshape(-1, h.shape[-1])
    mx.eval(h)
    for s in range(0, h.shape[0], n):
        sl = slice(s, min(s + n, h.shape[0]))
        yield head(h[sl]), sl


def chunked_distill_loss(model, x, targets, ids, mask, temperature: float = 1.0, y=None, ce_weight: float = 0.0):
    """`distill_loss(model(x), ...)` (+ `ce_weight` * next-token cross-entropy), differentiable,
    with the output head applied and checkpointed per chunk of tokens."""
    split, n = split_head(model), logit_chunk()
    if split is None or n <= 0:
        logits = model(x)
        loss = distill_loss(logits, targets, ids, mask, temperature)
        if ce_weight:
            ce = (nn.losses.cross_entropy(logits.astype(mx.float32), y) * mask).sum() / mask.sum()
            loss = loss + ce_weight * ce
        return loss
    body, module, head = split

    def piece(h, t, i, m, yc):
        # Integer inputs are not differentiable; the checkpoint would try.
        t, i, m, yc = (mx.stop_gradient(a) for a in (t, i, m, yc))
        logits = head(h)
        out = distill_sum(logits, t, i, m, temperature)
        if ce_weight:
            out = out + ce_weight * (nn.losses.cross_entropy(logits.astype(mx.float32), yc) * m).sum()
        return out

    piece = nn.utils.checkpoint(module, piece)
    h = body(x)
    h = h.reshape(-1, h.shape[-1])
    t = targets.reshape(-1, targets.shape[-1])
    i = ids.reshape(-1, ids.shape[-1])
    m = mask.reshape(-1)
    yf = y.reshape(-1) if y is not None else mx.zeros(m.shape, dtype=mx.int32)
    total = mx.array(0.0)
    for a in range(0, h.shape[0], n):
        b = min(a + n, h.shape[0])
        total = total + piece(h[a:b], t[a:b], i[a:b], m[a:b], yf[a:b])
    return total / mask.sum()


def checkpoint_layers(model, enabled: bool | None = None) -> bool:
    """Recompute each transformer block in the backward pass instead of storing its activations.

    On by default (FNORDS_GRAD_CHECKPOINT=0 turns it off); results are unchanged, training is
    roughly a third slower. Uses mlx-lm's own helper, which patches the block class.
    """
    if enabled is None:
        enabled = os.environ.get("FNORDS_GRAD_CHECKPOINT", "1") != "0"
    layers = getattr(getattr(model, "model", None), "layers", None) or getattr(model, "layers", None)
    if not enabled or not layers:
        return False
    cls = type(layers[0])
    if not getattr(cls, "_fnords_checkpointed", False):  # the patch is per class: apply it once
        grad_checkpoint(layers[0])
        cls._fnords_checkpointed = True
    return True


def free() -> None:
    """Drop MLX's buffer cache (call after `del`-ing the last reference to a model)."""
    gc.collect()
    mx.clear_cache()




class Teacher:
    """Disk-backed top-k teacher logits written by the teacher_dump stage."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "index.json").read_text())

    def check(self, fingerprint: str) -> None:
        if self.meta["fingerprint"] != fingerprint:
            raise ValueError(
                f"teacher dump at {self.path} was computed on different calibration batches "
                "(data, batch_size, max_seq_length or seed changed); re-run teacher_dump"
            )

    def get(self, split: str, i: int):
        t = mx.load(str(self.path / split / f"{i:010d}.safetensors"))
        return t["logits"], t["indices"]


def quant_map(model: nn.Module) -> dict[str, dict]:
    """path -> {bits, group_size} for every quantized module."""
    return {
        k: {"bits": m.bits, "group_size": m.group_size}
        for k, m in model.named_modules()
        if hasattr(m, "bits") and hasattr(m, "group_size")
    }


def evaluate(model, data, cfg, seed: int, teacher: Teacher | None = None, split: str = "valid") -> dict:
    """Perplexity on `data`, plus KL and top-1 agreement against the teacher's dump of that split.

    Logits are made `logit_chunk()` tokens at a time, so the full (batch, seq, vocab) float32 tensor
    never exists.
    """
    model.eval()
    nll = ntok = kl = agree = 0.0
    for i, (batch, lengths) in batches(data, cfg, seed):
        x, y = batch[:, :-1], batch[:, 1:]
        mask = token_mask(x.shape[1], lengths)
        t_logits = ids = None
        if teacher is not None:
            t_logits, ids = teacher.get(split, i)
        for logits, sl in logit_chunks(model, x):
            m, yc = mask.reshape(-1)[sl], y.reshape(-1)[sl]
            vals = [(nn.losses.cross_entropy(logits.astype(mx.float32), yc) * m).sum(), m.sum()]
            if teacher is not None:
                tl = t_logits.reshape(-1, t_logits.shape[-1])[sl]
                ic = ids.reshape(-1, ids.shape[-1])[sl]
                vals.append(distill_sum(logits, tl, ic, m))
                t_top = mx.take_along_axis(ic, mx.argmax(tl, axis=-1, keepdims=True), axis=-1)
                vals.append(((mx.argmax(logits, axis=-1, keepdims=True) == t_top).squeeze(-1) * m).sum())
            mx.eval(*vals)
            del logits
            nll += vals[0].item()
            ntok += vals[1].item()
            if teacher is not None:
                kl += vals[2].item()
                agree += vals[3].item()
    out = {"ppl": float(mx.exp(mx.array(nll / ntok)).item()), "tokens": int(ntok)}
    if teacher is not None:
        out.update(kl=kl / ntok, top1_agreement=agree / ntok)
    out["bits_per_weight"] = round(compute_bits_per_weight(model), 4)
    return out


def trainable(model: nn.Module) -> dict:
    return dict(tree_flatten(model.trainable_parameters()))

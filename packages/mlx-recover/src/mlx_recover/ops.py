"""MLX helpers shared by stages. Everything here needs `mlx` and `mlx-lm`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.losses import kl_div_loss
from mlx_lm.tuner.trainer import iterate_batches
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


def distill_loss(logits, targets, ids, mask, temperature: float = 1.0):
    """KL(teacher || student) over the teacher's top-k token ids, averaged over real tokens."""
    logits = mx.take_along_axis(logits, ids, axis=-1)
    s = 1.0 / temperature
    kl = kl_div_loss(s * logits.astype(mx.float32), s * targets.astype(mx.float32))
    return (kl * mask).sum() / mask.sum()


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
    """Perplexity on `data`, plus KL and top-1 agreement against the teacher's dump of that split."""
    model.eval()
    nll = ntok = kl = agree = 0.0
    for i, (batch, lengths) in batches(data, cfg, seed):
        x, y = batch[:, :-1], batch[:, 1:]
        mask = token_mask(x.shape[1], lengths)
        logits = model(x)
        n = mask.sum()
        ce = (nn.losses.cross_entropy(logits.astype(mx.float32), y) * mask).sum()
        vals = [ce, n]
        if teacher is not None:
            t_logits, ids = teacher.get(split, i)
            vals.append(distill_loss(logits, t_logits, ids, mask) * n)
            t_top = mx.take_along_axis(ids, mx.argmax(t_logits, axis=-1, keepdims=True), axis=-1)
            vals.append(((mx.argmax(logits, axis=-1, keepdims=True) == t_top).squeeze(-1) * mask).sum())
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

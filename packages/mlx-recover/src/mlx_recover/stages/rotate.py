"""Hadamard rotation before quantization (QuaRot / SpinQuant style), folded into the weights.

Low-bit group quantization suffers from a few large weights per row. Multiplying the residual
stream by a random orthogonal matrix ``Q`` spreads them out ("incoherence") while leaving the
network's function unchanged, because every matrix that reads or writes the stream absorbs ``Q``:

* RMSNorm scales are first folded into the linear layers that read the norm's output (the norm
  keeps weight 1), since an RMSNorm without a scale commutes with any rotation.
* Readers of the stream (q/k/v, gate/up, the output head) become ``W Q``; writers (the embedding
  table, o_proj, down_proj) become ``Q^T W``. The output head gets the final norm's scale, so a
  model with tied embeddings is untied (embedding ``E Q``, head ``E diag(g) Q``).
* With ``heads: true`` each value head is also rotated by a ``head_dim`` Hadamard, absorbed by
  v_proj's rows and o_proj's columns (attention mixes positions, never head dimensions).

``Q = diag(s) H / sqrt(n)`` with ``H`` the Walsh-Hadamard matrix and ``s`` random signs from a
SplitMix64 stream, so Python and Rust build the same matrix from the same seed. Nothing runs at
inference time: the result is an ordinary model in the same architecture (online rotations of the
MLP's inner activations, as in QuaRot's activation quantization, are out of scope).
"""

from __future__ import annotations

import json
import math

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .. import ops

# Dense decoders whose blocks are exactly: input_layernorm -> attention, post_attention_layernorm
# -> MLP (gate/up/down), final norm, embedding and optional untied lm_head.
SUPPORTED = {"llama", "mistral", "qwen2", "qwen3"}

MASK64 = (1 << 64) - 1
STREAM_RESIDUAL, STREAM_HEADS = 1, 2


def signs(n: int, seed: int, stream: int) -> np.ndarray:
    """n random +-1 from SplitMix64 (same sequence as `fnords::rotate::signs` in Rust)."""
    state = (seed ^ (stream * 0xD1B54A32D192ED03)) & MASK64
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z ^= z >> 31
        out[i] = -1.0 if z >> 63 else 1.0
    return out


def supported_size(n: int) -> bool:
    """mlx.hadamard_transform sizes: m * 2^k with m in {1, 12, 20, 28}."""
    for m in (1, 12, 20, 28):
        if n % m == 0 and (n // m) & (n // m - 1) == 0:
            return True
    return False


def rot_in(w: mx.array, s: mx.array) -> mx.array:
    """``w @ Q`` along the last axis, Q = diag(s) H / sqrt(n)."""
    n = w.shape[-1]
    return mx.hadamard_transform(w * s, scale=1.0 / math.sqrt(n))


def rot_out(w: mx.array, s: mx.array) -> mx.array:
    """``Q^T @ w`` for a 2-D (out, in) weight: rotates the output (row) axis."""
    return rot_in(w.T, s).T


def rotate_weights(weights: dict, config: dict, seed: int, heads: bool = True) -> tuple[dict, dict, dict]:
    """Rotated copy of an mlx-lm weight dict (names as in `tree_flatten(model.parameters())`).

    Returns (weights, config, info). Math runs in float32; tensors keep their original dtype.
    """
    mt = config.get("model_type")
    if mt not in SUPPORTED:
        raise ValueError(f"rotate: model_type {mt!r} is not supported (supported: {sorted(SUPPORTED)})")
    if "quantization" in config:
        raise ValueError("rotate: the model is already quantized; rotate the float model, then quantize")
    hidden = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv = config.get("num_key_value_heads") or n_heads
    head_dim = config.get("head_dim") or hidden // n_heads
    if not supported_size(hidden):
        raise ValueError(f"rotate: hidden_size {hidden} has no Hadamard matrix in mlx")
    heads = heads and supported_size(head_dim)

    dtype = weights["model.embed_tokens.weight"].dtype
    f32 = {k: v.astype(mx.float32) for k, v in weights.items()}
    s1 = mx.array(signs(hidden, seed, STREAM_RESIDUAL))
    s2 = mx.array(signs(head_dim, seed, STREAM_HEADS))
    out = dict(f32)

    def fold(norm: str, readers: list[str]) -> None:
        g = f32[f"{norm}.weight"]
        for r in readers:
            out[f"{r}.weight"] = out[f"{r}.weight"] * g  # W diag(g)
        out[f"{norm}.weight"] = mx.ones_like(g)

    tied = config.get("tie_word_embeddings", False) or "lm_head.weight" not in weights
    emb = f32["model.embed_tokens.weight"]
    head = emb if tied else f32["lm_head.weight"]
    out["lm_head.weight"] = head
    fold("model.norm", ["lm_head"])

    for i in range(n_layers):
        p = f"model.layers.{i}"
        attn, mlp = f"{p}.self_attn", f"{p}.mlp"
        fold(f"{p}.input_layernorm", [f"{attn}.q_proj", f"{attn}.k_proj", f"{attn}.v_proj"])
        fold(f"{p}.post_attention_layernorm", [f"{mlp}.gate_proj", f"{mlp}.up_proj"])
        if heads:
            v = out[f"{attn}.v_proj.weight"]  # (n_kv * d, hidden): rotate each head's rows
            v = rot_in(v.reshape(n_kv, head_dim, hidden).transpose(0, 2, 1), s2).transpose(0, 2, 1)
            out[f"{attn}.v_proj.weight"] = v.reshape(n_kv * head_dim, hidden)
            if f"{attn}.v_proj.bias" in out:
                b = out[f"{attn}.v_proj.bias"].reshape(n_kv, head_dim)
                out[f"{attn}.v_proj.bias"] = rot_in(b, s2).reshape(-1)
            o = out[f"{attn}.o_proj.weight"]  # (hidden, n_heads * d): rotate each head's columns
            out[f"{attn}.o_proj.weight"] = rot_in(o.reshape(hidden, n_heads, head_dim), s2).reshape(hidden, -1)
        for r in (f"{attn}.q_proj", f"{attn}.k_proj", f"{attn}.v_proj", f"{mlp}.gate_proj", f"{mlp}.up_proj"):
            out[f"{r}.weight"] = rot_in(out[f"{r}.weight"], s1)
        for w in (f"{attn}.o_proj", f"{mlp}.down_proj"):
            out[f"{w}.weight"] = rot_out(out[f"{w}.weight"], s1)
            if f"{w}.bias" in out:
                out[f"{w}.bias"] = rot_in(out[f"{w}.bias"], s1)

    out["model.embed_tokens.weight"] = rot_in(emb, s1)  # rows are token vectors: E Q
    out["lm_head.weight"] = rot_in(out["lm_head.weight"], s1)

    out = {k: v.astype(weights[k].dtype if k in weights else dtype) for k, v in out.items()}
    config = dict(config, tie_word_embeddings=False)
    info = {"hidden_size": hidden, "head_dim": head_dim, "heads_rotated": heads, "untied": tied}
    return out, config, info


def run(ctx, plan) -> dict:
    from mlx_lm.utils import _get_classes

    cfg = plan.stage
    seed = ctx.recipe.seed if cfg.seed is None else cfg.seed
    model, tokenizer, config = ops.load_model(ctx.model_path(plan.model))
    weights = dict(tree_flatten(model.parameters()))
    del model
    new, config, info = rotate_weights(weights, config, seed, cfg.heads)
    del weights
    model_cls, args_cls = _get_classes(config)
    model = model_cls(args_cls.from_dict(config))
    model.load_weights(list(new.items()))
    mx.eval(model.parameters())
    out = ctx.stage_dir(plan.id)
    ops.save(out / "model", ctx.model_path(plan.model), model, tokenizer, config)
    (out / "rotation.json").write_text(json.dumps(dict(info, seed=seed, kind="hadamard"), indent=1))
    return dict(info, seed=seed, model=str(out / "model"))

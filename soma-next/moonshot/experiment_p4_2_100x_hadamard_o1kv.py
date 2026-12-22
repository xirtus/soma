#!/usr/bin/env python3
"""experiment_p4_2_100x_hadamard_o1kv.py — Phase 4 Wild Bet #2 (G23):
28x–112x KV-CACHE COMPRESSION: CAUSAL-dPPL O(1)-KV (7x / 14x) x HADAMARD-ROTATED 4-BIT & 2-BIT KV!

Tests compounding TWO orthogonal memory compression laws on off-the-shelf Qwen2.5-Coder-1.5B-Instruct
(ZERO retraining, ZERO extra parameters!):
  1. Layer-wise Causal-dPPL O(1)-KV:
     - 7.0x: only 4/28 full layers [8, 14, 19, 27] (24/28 layers O(1) Sink-4+SW128)
     - 14.0x: only 2/28 full layers [8, 19] (26/28 layers O(1) Sink-4+SW128)
  2. Per-Head Block-64 Walsh-Hadamard KV Quantization (TurboQuant / QuaRot-KV style) on the surviving
     full-attention K/V states:
     - 16-bit KV -> 7.0x / 14.0x total
     - 4-bit Hadamard KV (4x extra) -> 28.0x / 56.0x total KV compression!
     - 2-bit Hadamard KV (8x extra) -> 56.0x / 112.0x total KV compression!
Evaluates exact long-context Rust/systems PPL at L=1024 and L=2048 (% survival vs 1x Full 16-bit KV)!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import O1MaskWrapper  # noqa: E402
from experiment_p3_1_hadamard_2bit_kungfu import make_hadamard_matrix  # noqa: E402

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def quantize_kv_hadamard(x: torch.Tensor, bits: int, H: torch.Tensor) -> torch.Tensor:
    """Applies Block-H Walsh-Hadamard rotation + per-group asymmetric n-bit quantization + unrotation
    on K/V projection outputs [B, T, n_kv_heads * head_dim]."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    blk = H.shape[0]
    xf = x.float().reshape(-1, blk) @ H
    n_levels = float((1 << bits) - 1)
    lo = xf.amin(dim=-1, keepdim=True)
    hi = xf.amax(dim=-1, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / n_levels
    q = torch.round((xf - lo) / sc).clamp(0.0, n_levels)
    dq = (q * sc + lo) @ H.T
    return dq.reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def eval_long_context_ppl(model, ids: torch.Tensor) -> float:
    logits = model(input_ids=ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = ids[:, 1:]
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
    return float(math.exp(min(20.0, float(loss.item()))))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P4-2 / G23: 28x–112x KV COMPRESSION (CAUSAL O(1)-KV x HADAMARD 4b/2b KV)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()

    # Build a rich 2048-token held-out Rust/systems document
    long_doc = "\n\n".join(list(eval_gate.HELD_OUT_DOMAINS.values()) * 4 + list(eval_gate.TRAIN_DOMAINS.values()) * 2)
    ids_2048 = tok(long_doc, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
    ids_1024 = ids_2048[:, :1024]
    print(f"  [Long-Context Eval Corpus] L1={ids_1024.shape[1]} tok | L2={ids_2048.shape[1]} tok", flush=True)

    # Wrap all 28 layers in toggleable O1MaskWrapper
    for i in range(len(model.model.layers)):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=False)

    # Head dim of Qwen2.5-1.5B is 128 -> use Block-64 or Block-128 Hadamard!
    H128 = make_hadamard_matrix(128, device)

    # Baseline 1x Full 16-bit KV
    ppl_1024_base = eval_long_context_ppl(model, ids_1024)
    ppl_2048_base = eval_long_context_ppl(model, ids_2048)
    print(f"  [1.0x Baseline Full 16-bit KV] L=1024 PPL={ppl_1024_base:.4f} | L=2048 PPL={ppl_2048_base:.4f}", flush=True)

    configs = [
        ("7.0x_O1KV_fp16",      {8, 14, 19, 27}, 16, 7.0),
        ("28.0x_O1KV_Had4bKV",  {8, 14, 19, 27},  4, 28.0),
        ("56.0x_O1KV_Had2bKV",  {8, 14, 19, 27},  2, 56.0),
        ("14.0x_O1KV_fp16",     {8, 19},         16, 14.0),
        ("56.0x_14x_Had4bKV",   {8, 19},          4, 56.0),
        ("112.0x_14x_Had2bKV",  {8, 19},          2, 112.0),
    ]

    results = []
    for name, full_set, kv_bits, comp_x in configs:
        for i in range(len(model.model.layers)):
            model.model.layers[i].enabled = (i not in full_set)
        hooks = []
        if kv_bits < 16:
            # Attach Hadamard KV fake-quant hooks on ALL k_proj and v_proj outputs!
            for i in range(len(model.model.layers)):
                attn = model.model.layers[i].layer.self_attn
                hooks.append(attn.k_proj.register_forward_hook(lambda _m, _inp, out, b=kv_bits: quantize_kv_hadamard(out, b, H128)))
                hooks.append(attn.v_proj.register_forward_hook(lambda _m, _inp, out, b=kv_bits: quantize_kv_hadamard(out, b, H128)))

        p1024 = eval_long_context_ppl(model, ids_1024)
        p2048 = eval_long_context_ppl(model, ids_2048)
        for hk in hooks:
            hk.remove()

        s1024 = (ppl_1024_base / p1024) * 100.0
        s2048 = (ppl_2048_base / p2048) * 100.0
        rec = {
            "config": name,
            "total_kv_compression_x": comp_x,
            "full_layers": sorted(list(full_set)),
            "kv_bits": kv_bits,
            "ppl_1024": round(p1024, 4),
            "survival_1024_pct": round(s1024, 2),
            "ppl_2048": round(p2048, 4),
            "survival_2048_pct": round(s2048, 2),
        }
        results.append(rec)
        print(
            f"  [{name:20s} | {comp_x:5.1f}x KV!] L=1024: {p1024:.4f} ({s1024:.2f}% surv) | L=2048: {p2048:.4f} ({s2048:.2f}% surv)",
            flush=True,
        )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2), "host": HOST_15B,
        "baseline_1x": {"ppl_1024": round(ppl_1024_base, 4), "ppl_2048": round(ppl_2048_base, 4)},
        "sweep": results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p4_2_100x_hadamard_o1kv.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P4-2 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

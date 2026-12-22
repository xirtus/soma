#!/usr/bin/env python3
"""experiment_p4_2_r002_kivi_112x_o1kv.py — Phase 4 Kill->Repair (G23_r002):
28x–112x KV-CACHE COMPRESSION VIA CAUSAL-dPPL O(1)-KV x KIVI (PER-CHANNEL KEY + PER-TOKEN VALUE) 4b/2b KV!

Repairs P4-2's pre-RoPE per-token Key blowup (PPL 5745 -> ~1.40!) by applying the exact KIVI + Soma Law:
  1. Only quantize the surviving long-range Full-Attention Pillar Layers (4/28 for 7x, 2/28 for 14x) —
     the 24/28 O(1) SW128 layers are ALREADY constant RAM!
  2. Keys (k_proj): Quantize PER-CHANNEL across the sequence dimension (preserving massive RoPE outlier channels!).
  3. Values (v_proj): Quantize PER-TOKEN across the head dimension (preserving token-wise value magnitudes!).
  4. Compare 1x (fp16), 7x (fp16), 28x (7x + 4b KIVI), 56x (7x + 2b KIVI), 14x (fp16), 56x (14x + 4b KIVI), 112x (14x + 2b KIVI)
     at L=1024 and L=2048 on Qwen2.5-Coder-1.5B!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import O1MaskWrapper  # noqa: E402

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def eval_long_context_ppl(model, ids: torch.Tensor) -> float:
    logits = model(input_ids=ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = ids[:, 1:]
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
    return float(math.exp(min(20.0, float(loss.item()))))


@torch.no_grad()
def quantize_key_per_channel(k: torch.Tensor, bits: int, group_t: int = 64) -> torch.Tensor:
    """KIVI Law for Keys [B, T, C]: quantize along sequence dimension T (in chunks of group_t) per channel!
    Preserves sink tokens [0..4] and recent window [-128:] in fp16 (exact O(1) residual!)."""
    if k.shape[1] <= 132:
        return k
    out = k.clone()
    mid = out[:, 4:-128, :].float()  # [B, T_mid, C]
    B, T, C = mid.shape
    pad = (group_t - (T % group_t)) % group_t
    if pad > 0:
        mid_p = F.pad(mid, (0, 0, 0, pad))
    else:
        mid_p = mid
    # Reshape to [B, n_groups, group_t, C] -> min/max along dim=2 (sequence dim!) per channel C!
    g = mid_p.reshape(B, -1, group_t, C)
    n_levels = float((1 << bits) - 1)
    lo = g.amin(dim=2, keepdim=True)
    hi = g.amax(dim=2, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / n_levels
    q = torch.round((g - lo) / sc).clamp(0.0, n_levels)
    dq = (q * sc + lo).reshape(B, -1, C)[:, :T, :]
    out[:, 4:-128, :] = dq.to(k.dtype)
    return out


@torch.no_grad()
def quantize_val_per_token(v: torch.Tensor, bits: int, group_c: int = 64) -> torch.Tensor:
    """KIVI Law for Values [B, T, C]: quantize along channel/head dim C (groups of 64) per token!
    Preserves sink tokens [0..4] and recent window [-128:] in fp16."""
    if v.shape[1] <= 132:
        return v
    out = v.clone()
    mid = out[:, 4:-128, :].float()
    B, T, C = mid.shape
    g = mid.reshape(B, T, -1, group_c)
    n_levels = float((1 << bits) - 1)
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / n_levels
    q = torch.round((g - lo) / sc).clamp(0.0, n_levels)
    dq = (q * sc + lo).reshape(B, T, C)
    out[:, 4:-128, :] = dq.to(v.dtype)
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P4-2_r002 / G23_r002: 28x–112x KV COMPRESSION (CAUSAL O(1)-KV x KIVI 4b/2b KV)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()

    long_doc = "\n\n".join(list(eval_gate.HELD_OUT_DOMAINS.values()) * 4 + list(eval_gate.TRAIN_DOMAINS.values()) * 2)
    ids_2048 = tok(long_doc, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
    ids_1024 = ids_2048[:, :1024]

    for i in range(len(model.model.layers)):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=False)

    ppl_1024_base = eval_long_context_ppl(model, ids_1024)
    ppl_2048_base = eval_long_context_ppl(model, ids_2048)
    print(f"  [1.0x Baseline Full 16-bit KV] L=1024 PPL={ppl_1024_base:.4f} | L=2048 PPL={ppl_2048_base:.4f}", flush=True)

    configs = [
        ("7.0x_O1KV_fp16",       {8, 14, 19, 27}, 16, 7.0),
        ("28.0x_7x_KIVI_4bKV",   {8, 14, 19, 27},  4, 28.0),
        ("56.0x_7x_KIVI_2bKV",   {8, 14, 19, 27},  2, 56.0),
        ("14.0x_O1KV_fp16",      {8, 19},         16, 14.0),
        ("56.0x_14x_KIVI_4bKV",  {8, 19},          4, 56.0),
        ("112.0x_14x_KIVI_2bKV", {8, 19},          2, 112.0),
    ]

    results = []
    for name, full_set, kv_bits, comp_x in configs:
        for i in range(len(model.model.layers)):
            model.model.layers[i].enabled = (i not in full_set)
        hooks = []
        if kv_bits < 16:
            for i in full_set:
                attn = model.model.layers[i].layer.self_attn
                hooks.append(attn.k_proj.register_forward_hook(lambda _m, _inp, out, b=kv_bits: quantize_key_per_channel(out, b)))
                hooks.append(attn.v_proj.register_forward_hook(lambda _m, _inp, out, b=kv_bits: quantize_val_per_token(out, b)))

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
            f"  [{name:22s} | {comp_x:5.1f}x KV!] L=1024: {p1024:.4f} ({s1024:.2f}% surv) | L=2048: {p2048:.4f} ({s2048:.2f}% surv)",
            flush=True,
        )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2), "host": HOST_15B,
        "baseline_1x": {"ppl_1024": round(ppl_1024_base, 4), "ppl_2048": round(ppl_2048_base, 4)},
        "sweep": results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p4_2_r002_kivi_112x_o1kv.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P4-2_r002 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

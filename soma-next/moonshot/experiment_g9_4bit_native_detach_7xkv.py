#!/usr/bin/env python3
"""experiment_g9_4bit_native_detach_7xkv.py — G9 (M13_r007): 14B/7B -> Native 4-Bit 1.5B @ 7.0x O(1)-KV!

THE END-TO-END DAILY-DRIVER MACBOOK SPINE WILD BET:
- Giant Teacher: Qwen/Qwen2.5-Coder-14B-Instruct (on A100 40GB) or Qwen/Qwen2.5-Coder-7B-Instruct (on L4 24GB)
  harvesting verified solutions on 12 Train tasks with 1-turn traceback self-repair -> UNPLUGGED & DELETED!
- Compact Spine: Qwen/Qwen2.5-Coder-1.5B-Instruct with:
  1. 7.0x Causal-dPPL O(1)-KV ([8,14,19,27] full, 24/28 layers O(1) Sink-4+SW128)
  2. NATIVE 4-BIT SYMMETRIC GROUP-64 QUANTIZED WEIGHTS on ALL 196 Linear projections (0 FP16 master at inference!)
  3. Error-Feedback 4-Bit STE No-AdamW Null-Space Muon Fold on 6 layers (q/v/o_proj) so every verified
     Giant win is PERMANENTLY LOCKED into actual 4-bit quantized weights (0 organs, 0 adapters, 0 repack loss!)
- Evaluates Pre-Fold 4-Bit vs Post-Fold Repacked 4-Bit (0 organs, 0 adapters, 7.0x O(1)-KV!) on:
  - 12 Train tasks (Greedy)
  - 12 STRICTLY UNSEEN HELD-OUT tasks (Greedy + Bo4)
  - Held-Out Rust Core PPL drift!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import (  # noqa: E402
    HELDOUT_TASKS,
    TRAIN_TASKS,
    O1MaskWrapper,
    eval_ppl,
    eval_suite,
    newton_schulz_3,
)
from experiment_g4_3b_detach_and_repair import harvest_with_repair  # noqa: E402

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def quantize_4bit_g64_rtn(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Exact symmetric 4-bit group-64 fake-quantize/repack (exact discrete 4-bit levels [-7..+7] * scale)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(wf / scale).clamp(-7.0, 7.0)
    return (q * scale).reshape(orig_shape).to(orig_dtype)


def quantize_spine_4bit_inplace(model) -> int:
    """Quantizes all 196 transformer attention & MLP Linear projections to exact 4-bit g64 levels."""
    count = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name:
                if mod.weight.numel() % 64 == 0:
                    mod.weight.copy_(quantize_4bit_g64_rtn(mod.weight, 64))
                    count += 1
    return count


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_14B if vram_gb >= 35.0 else GIANT_7B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [G9 / M13_r007: {giant_id.split('/')[-1]} -> NATIVE 4-BIT 1.5B @ 7.0x O(1)-KV] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    # 1. Harvest verified Train wins from Giant Teacher (+ 1-turn repair), then UNPLUG & DELETE GIANT!
    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant {giant_id.split('/')[-1]} + 1-Turn Repair Harvest] {len(winners)}/12 verified Train wins!", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Bare 1.5B, apply 7.0x Causal-dPPL O(1)-KV + NATIVE 4-BIT QUANTIZATION across all 196 projections!
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n_q = quantize_spine_4bit_inplace(host)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Native 4-Bit Spine] Quantized {n_q} linear projections to exact 4-bit g64 + 7.0x Causal O(1)-KV!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold NATIVE 4-BIT 1.5B @ 7.0x O(1)-KV] Train Greedy={pre_tr['greedy']}/12 | "
        f"STRICTLY UNSEEN Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture rank-32 Core SVD Null-Space on 6 plastic layers (q/v/o_proj)
    fold_layers = [8, 12, 16, 20, 23, 25]
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(host.model.layers[l].layer.self_attn.q_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(host.model.layers[l].layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    task_by_id = {t["id"]: t for t in TRAIN_TASKS}
    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + sol + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    # 4. ERROR-FEEDBACK 4-BIT STE NO-ADAMW NULL-SPACE MUON!
    # Maintains an ephemeral FP32 shadow ONLY during sleep; after every step, repacks exact 4-bit g64 onto GPU!
    # At sleep end, shadow is DELETED -> 100% pure discrete 4-bit weights, 0 repack loss, 0 adapters!
    plastic, p_meta = [], {}
    shadow_fp32: Dict[int, torch.Tensor] = {}
    mom: Dict[int, torch.Tensor] = {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)
            shadow_fp32[id(p)] = p.detach().float().clone()
            mom[id(p)] = torch.zeros_like(p, dtype=torch.float32)

    host.train()
    lr = 3.5e-3
    used_steps, tot_loss = 0, 999.0
    for step in range(42):
        used_steps = step + 1
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / len(samples)
            loss.backward()
            tot_loss += float(loss.item())
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                # Update ephemeral FP32 shadow & immediately repack EXACT 4-bit g64 onto GPU weight (STE!)
                shadow_fp32[id(p)].add_(-lr * scale * sd)
                p.copy_(quantize_4bit_g64_rtn(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 7 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [G9 4-Bit STE Fold] step {step+1}/42 | 4-bit_loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    # DELETE ephemeral FP32 shadow -> 100% pure native 4-bit weights!
    del shadow_fp32, mom
    for p in plastic:
        p.requires_grad_(False)
    host.eval()

    post_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - pre_ppl) / pre_ppl * 100.0
    post_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    post_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [POST-FOLD NATIVE 4-BIT 1.5B @ 7.0x O(1)-KV (0 organs, 0 adapters, 0 repack delta!)]\n"
        f"    Train Greedy:           {pre_tr['greedy']}/12 -> {post_tr['greedy']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL Drift:    {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}%!)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "giant_teacher": giant_id, "host": HOST_15B,
        "quantized_projections": n_q, "weight_bits": "4-bit g64 native (0 FP16 master, 0 adapters)",
        "kv_compression": "7.0x Causal-dPPL O(1)-KV [8,14,19,27]",
        "giant_harvest_count": len(winners),
        "fold_steps": used_steps, "final_4bit_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g9_4bit_native_detach_7xkv.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== G9 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

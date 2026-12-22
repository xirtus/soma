#!/usr/bin/env python3
"""experiment_g11_sub2bit_ternary_4bit_detach.py — G11 (M13_r009):
ULTRA-TINY <0.45 GB (~2.25 bpp) TERNARY-MLP + NATIVE 4-BIT ATTENTION + 7.0x O(1)-KV GIANT DETACH!

THE ULTIMATE MACBOOK AIR / EDGE CODING ORGANISM WILD BET:
1. Harvest verified solutions from a temporary Giant Teacher (7B on L4 / 3B on T4) on 12 Train tasks
   with 1-turn traceback self-repair -> UNPLUG & DELETE teacher!
2. Quantize bare Qwen2.5-Coder-1.5B-Instruct into an ultra-compact Mixed Ternary+4Bit spine:
   - ALL 84 MLP projections (gate_proj, up_proj, down_proj) -> EXACT TERNARY ({-1, 0, +1} * scale, g64, ~1.75 bpp)!
   - ALL 112 Attention projections (q/k/v/o_proj) -> EXACT NATIVE 4-BIT ([-7..+7] * scale, g64, ~4.25 bpp)!
   - Effective transformer weight bitrate: ~2.1–2.3 bpp (<0.45 GB total weights!)
   - Mount 7.0x Causal-dPPL O(1)-KV ([8,14,19,27] full, 24/28 layers O(1) Sink-4+SW128).
3. Run 45 steps Error-Feedback 4-Bit STE No-AdamW Null-Space Muon on 8 plastic 4-bit Attention layers
   (q/v/o_proj) using ONLY verified Giant wins (plus a tiny Core Rust KL/CE anchor to heal ternary MLP damage!).
4. Delete ephemeral FP32 shadow -> 100% pure discrete Ternary+4Bit weights (0 organs, 0 adapters, 0 repack delta!).
   Evaluate Pre-Fold vs Post-Fold on 12 Train Greedy, 12 STRICTLY UNSEEN Held-Out (Greedy + Bo4), and Core Rust PPL!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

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
from experiment_g9_4bit_native_detach_7xkv import quantize_4bit_g64_rtn  # noqa: E402

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
GIANT_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def quantize_ternary_g64_absmean(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """BitNet/absmean-style symmetric ternary {-1, 0, +1} * scale per group-64 (~1.75 bpp with fp16 scale)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    # Optimal absmean scale per group
    scale = wf.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
    q = torch.round(wf / scale).clamp(-1.0, 1.0)
    # Re-fit optimal L2 scale on non-zero support
    denom = (q * q).sum(dim=1, keepdim=True).clamp(min=1.0)
    opt_scale = (wf * q).sum(dim=1, keepdim=True) / denom
    return (q * opt_scale).reshape(orig_shape).to(orig_dtype)


def quantize_mixed_ternary_mlp_4bit_attn(model) -> Dict[str, float]:
    """Quantizes all MLP linears to Ternary g64 and all Attention linears to 4-bit g64."""
    ternary_params = 0
    q4_params = 0
    n_ternary = 0
    n_q4 = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or "lm_head" in name:
                continue
            if mod.weight.numel() % 64 != 0:
                continue
            if any(k in name for k in ("gate_proj", "up_proj", "down_proj")):
                mod.weight.copy_(quantize_ternary_g64_absmean(mod.weight, 64))
                ternary_params += mod.weight.numel()
                n_ternary += 1
            else:
                mod.weight.copy_(quantize_4bit_g64_rtn(mod.weight, 64))
                q4_params += mod.weight.numel()
                n_q4 += 1
    tot = max(1, ternary_params + q4_params)
    # 1.585 + 16/64 = 1.835 bpp for ternary g64; 4.0 + 16/64 = 4.25 bpp for 4-bit g64
    avg_bpp = (ternary_params * 1.835 + q4_params * 4.25) / tot
    weights_gb = (tot * avg_bpp / 8.0) / (1024**3)
    return {
        "n_ternary_layers": n_ternary,
        "n_q4_layers": n_q4,
        "ternary_params_m": round(ternary_params / 1e6, 2),
        "q4_params_m": round(q4_params / 1e6, 2),
        "avg_transformer_bpp": round(avg_bpp, 3),
        "est_transformer_weights_gb": round(weights_gb, 3),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_7B if vram_gb >= 20.0 else GIANT_3B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [G11 / M13_r009: <0.45 GB TERNARY-MLP + 4-BIT ATTN 1.5B @ 7.0x O(1)-KV DETACH] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    # 1. Harvest verified Train wins from Giant Teacher (+ 1-turn repair), then DELETE teacher!
    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant {giant_id.split('/')[-1]} Harvest] {len(winners)}/12 verified Train wins (teacher DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load bare 1.5B -> Mixed Ternary-MLP + 4-Bit Attention + 7.0x Causal O(1)-KV!
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    q_stats = quantize_mixed_ternary_mlp_4bit_attn(host)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Ultra-Tiny Spine] {q_stats} + 7.0x Causal O(1)-KV!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold TERNARY+4BIT 1.5B ({q_stats['avg_transformer_bpp']} bpp, {q_stats['est_transformer_weights_gb']} GB)]\n"
        f"    Train Greedy={pre_tr['greedy']}/12 | Unseen Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture rank-32 Core SVD Null-Space on 8 plastic 4-bit Attention layers
    fold_layers = [6, 9, 12, 15, 18, 21, 24, 26]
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

    # Also include 4 Core Rust snippets for joint ternary-damage self-healing!
    core_heal_samples = []
    for code in list(eval_gate.TRAIN_DOMAINS.values())[:4]:
        ids = tok(code, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
        core_heal_samples.append((ids, ids.clone()))

    # 4. ERROR-FEEDBACK 4-BIT STE NO-ADAMW NULL-SPACE MUON (Joint Ternary Healing + Giant Detach!)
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
    lr = 4.0e-3
    used_steps, tot_loss = 0, 999.0
    for step in range(45):
        used_steps = step + 1
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / len(samples)
            loss.backward()
            tot_loss += float(loss.item())
        # Joint ternary healing gradient (unprojected on core Rust so attention heals ternary MLP damage!)
        heal_loss = 0.0
        for c_ids, c_lbl in core_heal_samples:
            h_loss = 0.25 * host(input_ids=c_ids, labels=c_lbl, use_cache=False).loss / len(core_heal_samples)
            h_loss.backward()
            heal_loss += float(h_loss.item())
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                # Soft null-space projection (retain 20% core gradient so attention can actively heal ternary MLP!)
                g_ns = g - 0.80 * ((g @ V) @ V.T)
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                shadow_fp32[id(p)].add_(-lr * scale * sd)
                p.copy_(quantize_4bit_g64_rtn(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 9 == 0 or step == 0 or tot_loss < 0.02:
            print(f"    [G11 Ternary+4Bit STE Fold] step {step+1}/45 | task_loss={tot_loss:.4f} | heal_loss={heal_loss:.4f}", flush=True)
        if tot_loss < 0.02:
            break

    del shadow_fp32, mom
    for p in plastic:
        p.requires_grad_(False)
    host.eval()

    post_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - pre_ppl) / pre_ppl * 100.0
    post_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    post_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [POST-FOLD <0.45 GB TERNARY+4BIT 1.5B @ 7.0x O(1)-KV (0 organs, 0 adapters, 0 repack delta!)]\n"
        f"    Train Greedy:           {pre_tr['greedy']}/12 -> {post_tr['greedy']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL:          {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}%!)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "giant_teacher": giant_id, "host": HOST_15B,
        "quant_stats": q_stats,
        "kv_compression": "7.0x Causal-dPPL O(1)-KV [8,14,19,27]",
        "giant_harvest_count": len(winners),
        "fold_steps": used_steps, "final_task_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g11_sub2bit_ternary_4bit_detach.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== G11 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

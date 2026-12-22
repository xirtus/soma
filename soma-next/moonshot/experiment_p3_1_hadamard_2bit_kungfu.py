#!/usr/bin/env python3
"""experiment_p3_1_hadamard_2bit_kungfu.py — Phase 3 Wild Bet #1 (G18):
HADAMARD-ROTATED 2-BIT (~0.45 GB) "KUNG-FU SPINE" + 7.0x O(1)-KV + OFFLINE GIANT-ORGAN DETACH!

Directly tests the Sub-2-Bit Rotation Law discovered in G11 (where naive RTN ternary exploded 1.5B to PPL 15,668):
1. Harvest verified wins from temporary Giant Teacher (7B on L4/A100, 3B on T4) -> DELETE teacher!
2. Load bare Qwen2.5-Coder-1.5B-Instruct and apply:
   - Exact Block-64 Walsh-Hadamard Transform (H = H^T = H^{-1}, 0 extra params!) on MLP weight rows
     before Asymmetric Clipped 2-Bit (4 discrete levels) / 2.5-Bit g64 quantization -> rotate back!
     (Mathematically equivalent to QuaRot/SpinQuant Hadamard smoothing of weight outliers!)
   - Asymmetric Clipped Q4_1 4-Bit g64 on all Attention projections (q/k/v/o_proj).
   - Mount 7.0x Causal-dPPL O(1)-KV ([8, 14, 19, 27] full, 24/28 O(1)).
   - Compare Naive Unrotated 2-Bit MLP Core PPL vs Hadamard-Rotated 2-Bit MLP Core PPL directly!
3. Run 45 steps Error-Feedback Asymmetric Q4_1 4-Bit STE No-AdamW Null-Space Muon on 8 plastic Attention layers
   (with joint 20% Core Rust self-healing) -> delete FP32 shadow -> 100% pure discrete Hadamard-2b+4b weights!
4. Evaluate Pre-Fold vs Post-Fold on 12 Train Greedy, 12 Strictly Unseen Held-Out (Greedy + Bo4), and Core Rust PPL!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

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
from experiment_p2a_asym4bit_14b_to_3b import quantize_asym_q4_g64  # noqa: E402

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
GIANT_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def make_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Exact orthonormal Walsh-Hadamard matrix H of size n x n (n power of 2): H @ H.T = I."""
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


@torch.no_grad()
def quantize_asym_nbits_g64(w: torch.Tensor, bits: int = 2, group_size: int = 64, hadamard: torch.Tensor | None = None) -> torch.Tensor:
    """Asymmetric clipped n-bit g64 quantization with optional Block-64 Walsh-Hadamard outlier smoothing!
    If hadamard H is provided: quantize (W @ H) in rotated space, then unrotate (Q @ H.T) so
    exact Hadamard-domain 2-bit/3-bit weights are evaluated with zero extra runtime parameters!"""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    if hadamard is not None:
        wf = wf @ hadamard
    n_levels = (1 << bits) - 1  # 3 for 2-bit, 7 for 3-bit, 15 for 4-bit
    w_min = wf.amin(dim=1, keepdim=True)
    w_max = wf.amax(dim=1, keepdim=True)
    best_dq, best_err = None, None
    for shrink in (1.0, 0.90, 0.80, 0.70):
        mid = 0.5 * (w_max + w_min)
        half = 0.5 * (w_max - w_min) * shrink
        lo = mid - half
        hi = mid + half
        scale = (hi - lo).clamp(min=1e-8) / float(n_levels)
        q = torch.round((wf - lo) / scale).clamp(0.0, float(n_levels))
        dq = q * scale + lo
        err = (wf - dq).pow(2).sum(dim=1, keepdim=True)
        if best_dq is None:
            best_dq, best_err = dq, err
        else:
            mask = err < best_err
            best_dq = torch.where(mask, dq, best_dq)
            best_err = torch.where(mask, err, best_err)
    if hadamard is not None:
        best_dq = best_dq @ hadamard.T
    return best_dq.reshape(orig_shape).to(orig_dtype)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_7B if vram_gb >= 20.0 else GIANT_3B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P3-1 / G18: HADAMARD-ROTATED 2-BIT/3-BIT KUNG-FU SPINE @ 7.0x O(1)-KV] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    # 1. Harvest verified wins from Giant Teacher, then DELETE teacher!
    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant {giant_id.split('/')[-1]} Harvest] {len(winners)}/12 verified wins (teacher DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    H64 = make_hadamard_matrix(64, device)

    # 2. Controlled Ablation: Measure Naive Unrotated 2-Bit MLP vs Hadamard-Rotated 2-Bit MLP vs Hadamard-Rotated 3-Bit MLP!
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Mount 7.0x Causal O(1)-KV FIRST so module names stay consistent!
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    # Save pristine MLP weights on CPU briefly (2.3 GB, fits easily on L4 53GB / T4 12.7GB!)
    orig_mlp = {name: mod.weight.detach().cpu().clone() for name, mod in host.named_modules() if isinstance(mod, nn.Linear) and any(k in name for k in ("gate_proj", "up_proj", "down_proj"))}

    # Quantize all Attention to Asym Q4_1 4-bit
    q4_params = 0
    for name, mod in host.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name and not any(k in name for k in ("gate_proj", "up_proj", "down_proj")):
            if mod.weight.numel() % 64 == 0:
                mod.weight.copy_(quantize_asym_q4_g64(mod.weight, 64))
                q4_params += mod.weight.numel()

    def apply_mlp_quant(bits: int, use_hadamard: bool):
        mlp_params = 0
        with torch.no_grad():
            for name, mod in host.named_modules():
                if isinstance(mod, nn.Linear) and name in orig_mlp:
                    w_gpu = orig_mlp[name].to(device)
                    mod.weight.copy_(quantize_asym_nbits_g64(w_gpu, bits=bits, group_size=64, hadamard=(H64 if use_hadamard else None)))
                    mlp_params += mod.weight.numel()
        return mlp_params

    # Ablation A: Naive Unrotated 2-bit MLP
    mlp_p = apply_mlp_quant(bits=2, use_hadamard=False)
    ppl_2b_naive = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    # Ablation B: Hadamard-Rotated 2-bit MLP
    apply_mlp_quant(bits=2, use_hadamard=True)
    ppl_2b_had = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    # Ablation C: Hadamard-Rotated 3-bit MLP (2.5-3.25 bpp, ~0.55 GB)
    apply_mlp_quant(bits=3, use_hadamard=True)
    ppl_3b_had = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    print(
        f"  [Hadamard Rotation Ablation @ 7.0x O(1)-KV]\n"
        f"    Naive 2-Bit MLP + 4b Attn:    Core PPL = {ppl_2b_naive:.4f}\n"
        f"    Hadamard 2-Bit MLP + 4b Attn: Core PPL = {ppl_2b_had:.4f} (improvement: {ppl_2b_naive - ppl_2b_had:+.4f}!)\n"
        f"    Hadamard 3-Bit MLP + 4b Attn: Core PPL = {ppl_3b_had:.4f}",
        flush=True,
    )

    # Choose the lowest coherent bitrate (< 3.5 PPL) for full Giant-Organ Detach!
    chosen_bits = 2 if ppl_2b_had < 3.5 else 3
    if chosen_bits == 2:
        apply_mlp_quant(bits=2, use_hadamard=True)
    del orig_mlp
    gc.collect()

    tot_p = mlp_p + q4_params
    avg_bpp = (mlp_p * (chosen_bits + 0.5) + q4_params * 4.5) / max(1, tot_p)
    wt_gb = (tot_p * avg_bpp / 8.0) / (1024**3)
    print(f"  [Selected Hadamard-{chosen_bits}b MLP + Q4_1 Attn Spine] {avg_bpp:.3f} bpp (~{wt_gb:.3f} GB) + 7.0x O(1)-KV!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold Hadamard-{chosen_bits}b+4b 1.5B] Train Greedy={pre_tr['greedy']}/12 | "
        f"Unseen Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture rank-32 Core SVD Null-Space on 8 plastic Attention layers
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

    # 4. ERROR-FEEDBACK ASYM Q4_1 4-BIT STE NO-ADAMW NULL-SPACE MUON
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
                shadow_fp32[id(p)].add_(-lr * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 7 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [P3-1 Hadamard-{chosen_bits}b+4b STE Fold] step {step+1}/42 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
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
        f"  [POST-FOLD HADAMARD-{chosen_bits}b+4b (~{wt_gb:.3f} GB) @ 7.0x O(1)-KV (0 organs, 0 adapters!)]\n"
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
        "ablation": {
            "naive_2bit_mlp_ppl": round(ppl_2b_naive, 4),
            "hadamard_2bit_mlp_ppl": round(ppl_2b_had, 4),
            "hadamard_3bit_mlp_ppl": round(ppl_3b_had, 4),
        },
        "chosen_mlp_bits": chosen_bits, "avg_bpp": round(avg_bpp, 3), "est_weights_gb": round(wt_gb, 3),
        "giant_harvest_count": len(winners), "fold_steps": used_steps, "final_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p3_1_hadamard_2bit_kungfu.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P3-1 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

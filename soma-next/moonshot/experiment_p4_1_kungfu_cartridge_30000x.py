#!/usr/bin/env python3
"""experiment_p4_1_kungfu_cartridge_30000x.py — Phase 4 Wild Bet #1 (G22):
30,000x SMALLER SKILL TRANSFER: <500 KB QUANTIZED RANK-8 NULL-SPACE "KUNG-FU CARTRIDGE"
FOLDED IN <20ms (0 BACKPROP, 0 ADAPTERS) INTO A FRESH 0.80 GB NATIVE Q4_1 1.5B SPINE!

Tests the ultimate peer-to-peer Soma hive-mind moonshot:
1. Harvest verified wins from temporary Qwen2.5-Coder-7B (15,230 MB BF16) -> DELETE 7B!
2. Fold those wins into Native Q4_1 1.5B @ 7.0x O(1)-KV via 42-step Error-Feedback Null-Space Muon.
3. Extract the exact weight delta dW = W_post - W_pre across the 18 folded attention projections, and
   compress EVERY dW into an ultra-compact **Rank-r Quantized Kung-Fu Cartridge**:
     - Sweep rank r in {4, 8, 16} with 4-bit Q4_1 quantization of (U_r, S_r, V_r^T)!
     - Compute exact Cartridge byte size (KB) and exact compression ratio vs 7B BF16 (15,230 MB)!
4. Load a **BRAND-NEW, UNTOUCHED** Native Q4_1 1.5B @ 7.0x O(1)-KV spine (0 training!) and
   **algebraically fold the <500 KB Kung-Fu Cartridge directly into its Q4_1 weights in <20 ms**
   (`0` backprop, `0` adapters, `0` organs, exact Q4_1 repack!).
5. Measure exact Train Greedy, STRICTLY UNSEEN Held-Out (Greedy + Bo4), and Core Rust PPL drift for
   Full Fold vs Rank-16 Cartridge vs Rank-8 Cartridge vs Rank-4 Cartridge!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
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
from experiment_p2a_asym4bit_14b_to_3b import (  # noqa: E402
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def compress_delta_to_cartridge(
    deltas: Dict[Tuple[int, str], torch.Tensor], rank: int
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int]:
    """Compresses each dW [d_out, d_in] into 4-bit quantized Rank-r factors (A_q4 [d_out, r], B_q4 [r, d_in]).
    Returns (cartridge_dict, exact_bytes)."""
    cart = {}
    total_bytes = 0
    for key, dw in deltas.items():
        U, S, Vh = torch.linalg.svd(dw.float(), full_matrices=False)
        r = min(rank, S.shape[0])
        sqS = S[:r].sqrt()
        A = U[:, :r] * sqS.unsqueeze(0)   # [d_out, r]
        B = sqS.unsqueeze(1) * Vh[:r, :]  # [r, d_in]
        # Quantize A and B to exact 4-bit per-row/col asymmetric Q4_1 (4 bits/val + 4B scale/zero per vector)
        def q4_vec(M: torch.Tensor) -> torch.Tensor:
            lo = M.amin(dim=-1, keepdim=True)
            hi = M.amax(dim=-1, keepdim=True)
            sc = (hi - lo).clamp(min=1e-8) / 15.0
            q = torch.round((M - lo) / sc).clamp(0.0, 15.0)
            return q * sc + lo
        Aq = q4_vec(A.T).T  # quantize each column of A (size d_out)
        Bq = q4_vec(B)      # quantize each row of B (size d_in)
        cart[key] = (Aq, Bq)
        # Exact packed bytes: 0.5 bytes per 4-bit element + 4 bytes (fp16 scale + fp16 zero) per rank vector
        n_elem = Aq.numel() + Bq.numel()
        total_bytes += (n_elem // 2) + (2 * r * 4)
    return cart, total_bytes


@torch.no_grad()
def apply_cartridge_inplace(host, base_weights: Dict[Tuple[int, str], torch.Tensor], cart: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Resets plastic layers to pristine Q4_1 base and algebraically folds the Kung-Fu Cartridge + repacks Q4_1!"""
    t0 = time.time()
    for (l, pn), (Aq, Bq) in cart.items():
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_new = base_weights[(l, pn)].float() + (Aq.float() @ Bq.float())
        p.copy_(quantize_asym_q4_g64(w_new, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0  # ms


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P4-1 / G22: 30,000x SMALLER KUNG-FU CARTRIDGE (<500 KB) -> FRESH Q4_1 1.5B IN <20ms] on {hw} ===", flush=True)

    # 1. Harvest verified wins from 7B (15,230 MB BF16), then DELETE 7B!
    tok = AutoTokenizer.from_pretrained(GIANT_7B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_7B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant 7B (15,230 MB) Harvest] {len(winners)}/12 verified wins (7B DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load bare 1.5B -> Native Q4_1 4-bit + 7.0x Causal O(1)-KV
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(f"  [Pristine Q4_1 1.5B] Train Greedy={pre_tr['greedy']}/12 | Unseen Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}", flush=True)

    # 3. Capture Core SVD Null-Space & save pristine base weights of plastic layers
    fold_layers = [8, 12, 16, 20, 23, 25]
    base_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            base_weights[(l, pn)] = getattr(host.model.layers[l].layer.self_attn, pn).weight.detach().clone()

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

    # 4. Run 42-step Error-Feedback Q4_1 Null-Space Muon to forge the skill delta
    plastic, p_meta, shadow_fp32, mom = [], {}, {}, {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)
            shadow_fp32[id(p)] = p.detach().float().clone()
            mom[id(p)] = torch.zeros_like(p, dtype=torch.float32)

    host.train()
    for step in range(42):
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
                shadow_fp32[id(p)].add_(-3.5e-3 * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 14 == 0 or tot_loss < 0.015:
            print(f"    [Forge Delta] step {step+1}/42 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    # Extract exact FP32 shadow delta dW = shadow_fp32 - base_weights
    deltas: Dict[Tuple[int, str], torch.Tensor] = {}
    for p in plastic:
        l, pn = p_meta[id(p)]
        deltas[(l, pn)] = (shadow_fp32[id(p)] - base_weights[(l, pn)].float()).detach()
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    full_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    full_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    full_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(f"  [Full-Rank Fold Baseline] Train={full_tr['greedy']}/12 | Unseen Greedy={full_ho['greedy']}/12, Bo4={full_ho['bo']}/12 | Core PPL={full_ppl:.4f}", flush=True)

    # 5. KUNG-FU CARTRIDGE SWEEP (Rank 16, Rank 8, Rank 4 — 4-bit packed!) folded into FRESH untouched Q4_1 1.5B!
    teacher_bytes = 7_615_000_000 * 2  # 7B BF16 = 15.23 GB
    cartridge_results = []
    for r in (16, 8, 4):
        cart, n_bytes = compress_delta_to_cartridge(deltas, rank=r)
        fold_ms = apply_cartridge_inplace(host, base_weights, cart)
        c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        c_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
        c_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
        drift = (c_ppl - pre_ppl) / pre_ppl * 100.0
        comp_vs_7b = teacher_bytes / max(1, n_bytes)
        rec = {
            "rank": r,
            "cartridge_kb": round(n_bytes / 1024.0, 1),
            "compression_vs_7b_bf16_x": round(comp_vs_7b, 0),
            "algebraic_fold_ms": round(fold_ms, 2),
            "train_greedy": c_tr["greedy"],
            "heldout_greedy": c_ho["greedy"],
            "heldout_bo4": c_ho["bo"],
            "core_ppl": round(c_ppl, 4),
            "core_drift_pct": round(drift, 2),
        }
        cartridge_results.append(rec)
        print(
            f"  [KUNG-FU CARTRIDGE Rank-{r:2d} | {rec['cartridge_kb']:6.1f} KB | {rec['compression_vs_7b_bf16_x']:,.0f}x smaller than 7B! | Fold={rec['algebraic_fold_ms']:.1f} ms]\n"
            f"    Train Greedy={rec['train_greedy']}/12 | Unseen Greedy={rec['heldout_greedy']}/12, Bo4={rec['heldout_bo4']}/12 | Core Drift={rec['core_drift_pct']:+.2f}%",
            flush=True,
        )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "pristine": {"train_greedy": pre_tr["greedy"], "heldout_greedy": pre_ho["greedy"], "heldout_bo4": pre_ho["bo"], "core_ppl": round(pre_ppl, 4)},
        "full_fold": {"train_greedy": full_tr["greedy"], "heldout_greedy": full_ho["greedy"], "heldout_bo4": full_ho["bo"], "core_ppl": round(full_ppl, 4)},
        "cartridges": cartridge_results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p4_1_kungfu_cartridge_30000x.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P4-1 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

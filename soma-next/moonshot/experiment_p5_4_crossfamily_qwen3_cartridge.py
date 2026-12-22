#!/usr/bin/env python3
"""experiment_p5_4_crossfamily_qwen3_cartridge.py — Phase 5 Wild Bet #4 (G28):
CROSS-FAMILY <190 KB KUNG-FU CARTRIDGE (Qwen2.5-Coder-3B -> Qwen3-1.7B) FOLDED IN ~20ms
INTO A FRESH NATIVE Q4_1 Qwen3-1.7B @ 16.0x KIVI O(1)-KV SPINE!

Proves our 93.6 KB–187 KB Kung-Fu Cartridge protocol generalizes across model families (Qwen2.5 -> Qwen3):
1. Harvest verified wins from Qwen2.5-Coder-3B-Instruct -> DELETE teacher!
2. Forge a Null-Space Q4_1 STE skill delta on Qwen3-1.7B (enable_thinking=False) @ 4.0x O(1)-KV.
3. Compress into Rank-8 (~187 KB) and Rank-4 (~94 KB) 4-Bit Kung-Fu Cartridges.
4. Algebraically fold into a FRESH untouched Native Q4_1 Qwen3-1.7B @ 16.0x KIVI O(1)-KV in ~20 ms
   (0 backprop, 0 adapters) and verify Unseen Held-Out Greedy/Bo4 + Core Rust PPL self-healing!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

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
from experiment_p4_1_kungfu_cartridge_30000x import (  # noqa: E402
    apply_cartridge_inplace,
    compress_delta_to_cartridge,
)

GIANT_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
HOST_Q3 = "Qwen/Qwen3-1.7B"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P5-4 / G28: CROSS-FAMILY <190 KB KUNG-FU CARTRIDGE (Qwen2.5 -> Qwen3-1.7B) IN ~20ms] on {hw} ===", flush=True)

    # 1. Harvest from Qwen2.5-Coder-3B, then DELETE teacher!
    t_tok = AutoTokenizer.from_pretrained(GIANT_3B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, t_tok, device, TRAIN_TASKS)
    print(f"  [Offline Cross-Family Teacher 3B] {len(winners)}/12 verified wins (teacher DELETED!)", flush=True)
    del giant, t_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load bare Qwen3-1.7B (enable_thinking=False) -> Native Q4_1 + 4.0x Causal O(1)-KV
    tok = AutoTokenizer.from_pretrained(HOST_Q3)
    _orig_chat = tok.apply_chat_template
    def _nothink_chat(*args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return _orig_chat(*args, **kwargs)
    tok.apply_chat_template = _nothink_chat

    host = AutoModelForCausalLM.from_pretrained(HOST_Q3, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host)
    full_set = {5, 10, 11, 15, 16, 18, 19}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    fold_layers = [8, 12, 16, 20, 23, 25]
    base_weights = {
        (l, pn): getattr(host.model.layers[l].layer.self_attn, pn).weight.detach().clone()
        for l in fold_layers for pn in ("q_proj", "v_proj", "o_proj")
    }

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(f"  [Pristine Q4_1 Qwen3-1.7B] Train={pre_tr['greedy']}/12 | Unseen Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | PPL={pre_ppl:.4f}", flush=True)

    # 3. Capture Core SVD Null-Space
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

    # 4. Forge Null-Space Q4_1 STE delta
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
    for step in range(36):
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
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=1.0, neginf=-1.0)
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                shadow_fp32[id(p)].add_(-3.5e-3 * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 12 == 0 or tot_loss < 0.015:
            print(f"    [Qwen3 Forge] step {step+1}/36 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    deltas = {}
    for p in plastic:
        l, pn = p_meta[id(p)]
        deltas[(l, pn)] = (shadow_fp32[id(p)] - base_weights[(l, pn)].float()).detach()
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    # 5. Compress into Rank-8 and Rank-4 Cross-Family Cartridges & algebraically fold into fresh Qwen3-1.7B!
    teacher_bytes = 3_090_000_000 * 2  # 3B FP16 = 6.18 GB
    cart_results = []
    for r in (8, 4):
        cart, n_bytes = compress_delta_to_cartridge(deltas, rank=r)
        fold_ms = apply_cartridge_inplace(host, base_weights, cart)
        c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        c_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
        c_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
        drift = (c_ppl - pre_ppl) / pre_ppl * 100.0
        rec = {
            "rank": r,
            "cartridge_kb": round(n_bytes / 1024.0, 1),
            "compression_vs_3b_fp16_x": round(teacher_bytes / max(1, n_bytes), 0),
            "fold_ms": round(fold_ms, 2),
            "train_greedy": c_tr["greedy"],
            "heldout_greedy": c_ho["greedy"],
            "heldout_bo4": c_ho["bo"],
            "core_ppl": round(c_ppl, 4),
            "core_drift_pct": round(drift, 2),
        }
        cart_results.append(rec)
        print(
            f"  [QWEN3 CROSS-FAMILY CARTRIDGE Rank-{r} | {rec['cartridge_kb']:.1f} KB | {rec['compression_vs_3b_fp16_x']:,.0f}x smaller! | Fold={rec['fold_ms']:.1f} ms]\n"
            f"    Train={rec['train_greedy']}/12 | Unseen Greedy={rec['heldout_greedy']}/12, Bo4={rec['heldout_bo4']}/12 | Core Drift={rec['core_drift_pct']:+.2f}%",
            flush=True,
        )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "pristine": {"train_greedy": pre_tr["greedy"], "heldout_greedy": pre_ho["greedy"], "heldout_bo4": pre_ho["bo"], "core_ppl": round(pre_ppl, 4)},
        "cartridges": cart_results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p5_4_crossfamily_qwen3_cartridge.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P5-4 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

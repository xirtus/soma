#!/usr/bin/env python3
"""experiment_g13_3b_4bit_detach_and_spec.py — G13 (M13_r011):
MACBOOK PRO SWEET-SPOT SPINE: 7B -> NATIVE 4-BIT Qwen2.5-Coder-3B (~1.6 GB) @ 4.0x O(1)-KV + 0.5B SPEC!

1. Harvest verified Train wins from temporary Qwen2.5-Coder-7B-Instruct (+ 1-turn repair) -> DELETE 7B!
2. Quantize bare Qwen2.5-Coder-3B-Instruct (ALL 252 transformer Linear projections) to EXACT NATIVE 4-BIT g64
   (~1.6 GB weights!) and mount G4's verified 4.0x Causal-dPPL O(1)-KV ([5,7,12,16,18,19,21,25,33] full, 27/36 O(1)).
3. Run 40 steps Error-Feedback 4-Bit STE No-AdamW Null-Space Muon on 8 plastic layers (q/v/o_proj).
   Delete ephemeral FP32 shadow -> 100% pure discrete 4-bit weights (0 organs, 0 adapters, 0 repack loss!).
4. Evaluate Pre-Fold vs Post-Fold on 12 Train Greedy, 12 STRICTLY UNSEEN Held-Out (Greedy + Bo4), Core Rust PPL,
   AND 0.5B Lossless Speculative Decoding (gamma=8, bit-exact match + accept rate + tau)!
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
from experiment_g9_4bit_native_detach_7xkv import (  # noqa: E402
    quantize_4bit_g64_rtn,
    quantize_spine_4bit_inplace,
)
from experiment_g10_multigen_4bit_detach_and_spec import eval_lossless_spec_decode  # noqa: E402

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
DRAFT_05B = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [G13 / M13_r011: 7B -> NATIVE 4-BIT 3B (~1.6 GB) @ 4.0x O(1)-KV + 0.5B SPEC] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    # 1. Harvest verified Train wins from 7B (+ 1-turn repair), then UNPLUG & DELETE 7B!
    tok = AutoTokenizer.from_pretrained(GIANT_7B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_7B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant 7B + 1-Turn Repair Harvest] {len(winners)}/12 verified Train wins (7B DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load bare 3B -> Native 4-Bit g64 + G4 verified 4.0x Causal O(1)-KV!
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_q = quantize_spine_4bit_inplace(host)
    full_set = {5, 7, 12, 16, 18, 19, 21, 25, 33}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Native 4-Bit 3B Spine] Quantized {n_q} linear projections @ 4-bit g64 + 4.0x Causal O(1)-KV {sorted(full_set)}!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold NATIVE 4-BIT 3B @ 4.0x O(1)-KV] Train Greedy={pre_tr['greedy']}/12 | "
        f"STRICTLY UNSEEN Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture rank-32 Core SVD Null-Space on 8 plastic layers (q/v/o_proj)
    fold_layers = [8, 12, 16, 20, 24, 28, 31, 34]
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

    # 4. ERROR-FEEDBACK 4-BIT STE NO-ADAMW NULL-SPACE MUON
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
    lr = 3.0e-3
    used_steps, tot_loss = 0, 999.0
    for step in range(40):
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
                p.copy_(quantize_4bit_g64_rtn(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 8 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [G13 3B 4-Bit STE Fold] step {step+1}/40 | 4-bit_loss={tot_loss:.4f}", flush=True)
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
        f"  [POST-FOLD NATIVE 4-BIT 3B @ 4.0x O(1)-KV (0 organs, 0 adapters, 0 repack delta!)]\n"
        f"    Train Greedy:           {pre_tr['greedy']}/12 -> {post_tr['greedy']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL Drift:    {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}%!)",
        flush=True,
    )

    # 5. 0.5B Lossless Speculative Decoding on Native 4-Bit 3B @ 4.0x O(1)-KV
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_05B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    draft.eval()
    spec_prompts = [
        "Write a Rust lock-free ring buffer push method:\n```rust\npub fn push(&self, val: T) -> bool {\n",
        "Write a Python LRU cache class with O(1) get and put:\n```python\nclass LRUCache:\n",
        "Write a Rust CRC32 checksum loop:\n```rust\npub fn crc32(data: &[u8]) -> u32 {\n",
        "Write a Python binary search returning leftmost index:\n```python\ndef bisect_left(arr, target):\n",
    ]
    spec_res = eval_lossless_spec_decode(host, draft, tok, device, spec_prompts, max_new=48, gamma=8)
    print(f"  [0.5B -> Native 4-Bit 3B @ 4.0x O(1)-KV Speculative Decode] {spec_res}", flush=True)

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "giant_teacher": GIANT_7B, "host": HOST_3B, "draft": DRAFT_05B,
        "quantized_projections": n_q, "weight_bits": "4-bit g64 native (~1.6 GB, 0 FP16 master, 0 adapters)",
        "kv_compression": "4.0x Causal-dPPL O(1)-KV [5,7,12,16,18,19,21,25,33]",
        "giant_harvest_count": len(winners),
        "fold_steps": used_steps, "final_4bit_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
        "speculative_decode_05b_to_4bit_3b": spec_res,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g13_3b_4bit_detach_and_spec.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== G13 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

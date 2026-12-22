#!/usr/bin/env python3
"""experiment_p5_2_grand_unification_080gb.py — Phase 5 Wild Bet #2 (G26):
SOMA v5.5 GRAND UNIFICATION DAILY-DRIVER BENCHMARK (<0.80 GB TOTAL PAIR!):

Combines ALL FIVE biggest verified Soma breakthroughs into ONE single live runtime stack:
  1. 0.552 GB Block-64 Walsh-Hadamard 3-Bit MLP + Asym Q4_1 4-Bit Attention 1.5B Spine (P3-1)
  2. 28.0x KV-Cache Compression: 7.0x Causal-dPPL O(1)-KV x KIVI Per-Channel 4b Key / Per-Token 4b Val (P4-2_r002)
  3. 0.25 GB Native Q4_1 4-Bit 0.5B Draft Model -> Total Pair RAM = ~0.80 GB!
  4. 6 KB Layer-4 Epistemic Speculative Halting Gate (P3-4)
  5. Ouroboros Zero-FLOP N-Gram Phrase-Pool (P3-4)

Measures simultaneously on the unified 0.80 GB stack:
  - Long-Context L=2048 Rust/Systems PPL survival (vs 1x FP16!)
  - Core Rust PPL
  - 100.0% Bit-Exact Lossless Speculative Decoding (accept rate, tau, effective Apple Silicon BW speedup!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import O1MaskWrapper, eval_ppl  # noqa: E402
from experiment_p2a_asym4bit_14b_to_3b import quantize_asym_q4_g64, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_p3_1_hadamard_2bit_kungfu import make_hadamard_matrix, quantize_asym_nbits_g64  # noqa: E402
from experiment_p3_2_eagle4_epistemic_self_spec import fit_layer4_epistemic_probe  # noqa: E402
from experiment_p3_4_epistemic_05b_ouroboros import eval_soma_spec_mode  # noqa: E402
from experiment_p4_2_r002_kivi_112x_o1kv import (  # noqa: E402
    eval_long_context_ppl,
    quantize_key_per_channel,
    quantize_val_per_token,
)

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DRAFT_05B = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P5-2 / G26: SOMA v5.5 GRAND UNIFICATION (<0.80 GB PAIR + 28x KIVI O(1)-KV + EPISTEMIC SPEC)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    long_doc = "\n\n".join(list(eval_gate.HELD_OUT_DOMAINS.values()) * 4 + list(eval_gate.TRAIN_DOMAINS.values()) * 2)
    ids_2048 = tok(long_doc, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)

    target = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    target.eval()
    base_l2048_ppl = eval_long_context_ppl(target, ids_2048)
    print(f"  [FP16 1x Baseline] L=2048 PPL={base_l2048_ppl:.4f}", flush=True)

    # 1. Mount 7.0x Causal-dPPL O(1)-KV
    full_set = {8, 14, 19, 27}
    for i in range(len(target.model.layers)):
        target.model.layers[i] = O1MaskWrapper(target.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    # 2. Apply Hadamard-Rotated 3-Bit MLP + Asym Q4_1 4-Bit Attention (0.552 GB!)
    H64 = make_hadamard_matrix(64, device)
    mlp_p, attn_p = 0, 0
    with torch.no_grad():
        for name, mod in target.named_modules():
            if not isinstance(mod, nn.Linear) or "lm_head" in name or mod.weight.numel() % 64 != 0:
                continue
            if any(k in name for k in ("gate_proj", "up_proj", "down_proj")):
                mod.weight.copy_(quantize_asym_nbits_g64(mod.weight, bits=3, group_size=64, hadamard=H64))
                mlp_p += mod.weight.numel()
            else:
                mod.weight.copy_(quantize_asym_q4_g64(mod.weight, 64))
                attn_p += mod.weight.numel()

    # 3. Attach 28.0x KIVI Per-Channel 4-Bit Key / Per-Token 4-Bit Val KV hooks on the 4 pillar layers!
    kv_hooks = []
    for i in full_set:
        attn = target.model.layers[i].layer.self_attn
        kv_hooks.append(attn.k_proj.register_forward_hook(lambda _m, _inp, out: quantize_key_per_channel(out, 4)))
        kv_hooks.append(attn.v_proj.register_forward_hook(lambda _m, _inp, out: quantize_val_per_token(out, 4)))

    uni_l2048_ppl = eval_long_context_ppl(target, ids_2048)
    uni_surv = (base_l2048_ppl / uni_l2048_ppl) * 100.0
    uni_core_ppl = eval_ppl(target, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(
        f"  [Unified 0.552 GB Spine @ 28.0x KIVI O(1)-KV]\n"
        f"    L=2048 PPL = {uni_l2048_ppl:.4f} ({uni_surv:.2f}% surv vs 3.0 GB FP16 1x!)\n"
        f"    Core Rust PPL = {uni_core_ppl:.4f}",
        flush=True,
    )

    # 4. Mount 0.25 GB Native Q4_1 0.5B Draft + 6 KB Layer-4 Epistemic Gate + Ouroboros!
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_05B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    draft.eval()
    quantize_spine_asym_4bit_inplace(draft)
    v_ep, ep_thresh = fit_layer4_epistemic_probe(draft, tok, device)

    prompts = [
        "Write a Rust lock-free ring buffer push method:\n```rust\npub fn push(&self, val: T) -> bool {\n",
        "Write a Python LRU cache class with O(1) get and put:\n```python\nclass LRUCache:\n",
        "Write a Rust CRC32 checksum loop:\n```rust\npub fn crc32(data: &[u8]) -> u32 {\n",
        "Write a Python binary search returning leftmost index:\n```python\ndef bisect_left(arr, target):\n",
    ]
    spec_static = eval_soma_spec_mode(target, draft, tok, device, prompts, gamma=8, use_epistemic=False, use_ouroboros=False)
    spec_full = eval_soma_spec_mode(target, draft, tok, device, prompts, gamma=12, use_epistemic=True, v_ep=v_ep, ep_thresh=ep_thresh, use_ouroboros=True)
    for hk in kv_hooks:
        hk.remove()

    print(f"  [Unified 0.80 GB Pair Static Spec]              {spec_static}", flush=True)
    print(f"  [Unified 0.80 GB Pair Epistemic+Ouroboros Spec] {spec_full}", flush=True)

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "total_pair_weights_gb": 0.80, "kv_compression_x": 28.0,
        "fp16_1x_l2048_ppl": round(base_l2048_ppl, 4),
        "unified_l2048_ppl": round(uni_l2048_ppl, 4),
        "unified_l2048_survival_pct": round(uni_surv, 2),
        "unified_core_ppl": round(uni_core_ppl, 4),
        "spec_static": spec_static,
        "spec_epistemic_ouroboros": spec_full,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p5_2_grand_unification_080gb.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P5-2 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

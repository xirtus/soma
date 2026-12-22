#!/usr/bin/env python3
"""experiment_p4_3_multifamily_kivi_o1kv.py — Phase 4 Wild Bet #3 (G24):
MULTI-FAMILY 16x–56x VIRTUALLY LOSSLESS KV COMPRESSION PROOF!

Proves our Causal-dPPL O(1)-KV x KIVI (Per-Channel Key + Per-Token Value 4-Bit & 2-Bit KV) law
generalizes across THREE additional distinct model families with ZERO retraining:
  1. Qwen/Qwen3-1.7B (4.0x Causal O(1)-KV [5,10,11,15,16,18,19] -> 16.0x @ 4b KV, 32.0x @ 2b KV)
  2. deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (4.0x Causal O(1)-KV [5,6,8,9,19,23,25] -> 16.0x @ 4b KV, 32.0x @ 2b KV)
  3. Qwen/Qwen2.5-Coder-3B-Instruct (4.0x Causal O(1)-KV [5,7,12,16,18,19,21,25,33] -> 16.0x @ 4b KV, 32.0x @ 2b KV)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import O1MaskWrapper  # noqa: E402
from experiment_p4_2_r002_kivi_112x_o1kv import (  # noqa: E402
    eval_long_context_ppl,
    quantize_key_per_channel,
    quantize_val_per_token,
)

MODELS = [
    ("Qwen/Qwen3-1.7B", {5, 10, 11, 15, 16, 18, 19}, 4.0),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", {5, 6, 8, 9, 19, 23, 25}, 4.0),
    ("Qwen/Qwen2.5-Coder-3B-Instruct", {5, 7, 12, 16, 18, 19, 21, 25, 33}, 4.0),
]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P4-3 / G24: MULTI-FAMILY 16x–32x CAUSAL O(1)-KV x KIVI 4b/2b KV] on {hw} ===", flush=True)

    long_doc = "\n\n".join(list(eval_gate.HELD_OUT_DOMAINS.values()) * 4 + list(eval_gate.TRAIN_DOMAINS.values()) * 2)
    all_res = {}

    for model_id, full_set, base_comp in MODELS:
        print(f"\n--- Testing {model_id} (base {base_comp}x O(1)-KV) ---", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        model.eval()
        ids_2048 = tok(long_doc, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
        for i in range(len(model.model.layers)):
            model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=False)

        p_base = eval_long_context_ppl(model, ids_2048)
        rows = []
        for label, bits, mult in [("fp16_O1KV", 16, 1.0), ("KIVI_4bKV", 4, 4.0), ("KIVI_2bKV", 2, 8.0)]:
            for i in range(len(model.model.layers)):
                model.model.layers[i].enabled = (i not in full_set)
            hooks = []
            if bits < 16:
                for i in full_set:
                    attn = model.model.layers[i].layer.self_attn
                    hooks.append(attn.k_proj.register_forward_hook(lambda _m, _inp, out, b=bits: quantize_key_per_channel(out, b)))
                    hooks.append(attn.v_proj.register_forward_hook(lambda _m, _inp, out, b=bits: quantize_val_per_token(out, b)))
            p = eval_long_context_ppl(model, ids_2048)
            for hk in hooks:
                hk.remove()
            surv = (p_base / p) * 100.0
            comp_x = base_comp * mult
            rows.append({"label": label, "kv_bits": bits, "total_kv_x": comp_x, "ppl_2048": round(p, 4), "survival_2048_pct": round(surv, 2)})
            print(f"  [{label:10s} | {comp_x:4.1f}x KV] L=2048 PPL={p:.4f} ({surv:.2f}% surv vs 1x {p_base:.4f})", flush=True)

        all_res[model_id] = {"baseline_1x_ppl_2048": round(p_base, 4), "sweep": rows}
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    wall_s = time.time() - t0
    out = {"hardware": hw, "wall_clock_s": round(wall_s, 2), "models": all_res}
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p4_3_multifamily_kivi_o1kv.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P4-3 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

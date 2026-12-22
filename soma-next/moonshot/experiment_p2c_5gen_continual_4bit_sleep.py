#!/usr/bin/env python3
"""experiment_p2c_5gen_continual_4bit_sleep.py — Phase 2 Bet C (G16):
THE UNBREAKABLE SPONGE: 5-GENERATION CONTINUAL SLEEP LOOP ON NATIVE 4-BIT 1.5B @ 7.0x O(1)-KV!

Scales G10's 2-gen zero-forgetting proof to 5 SEQUENTIAL GENERATIONS with ZERO REPLAY:
1. Harvest verified solutions from temporary Giant Teacher (3B on T4 / 7B on L4) across 5 disjoint
   sequential generations (Tasks 0..2, 2..4, 4..6, 6..9, 9..12) -> UNPLUG & DELETE teacher!
2. Quantize bare Qwen2.5-Coder-1.5B-Instruct (ALL 196 projections) to EXACT NATIVE 4-BIT g64 (~0.8 GB)
   and mount 7.0x Causal-dPPL O(1)-KV ([8, 14, 19, 27] full, 24/28 layers O(1) Sink-4+SW128).
3. For each Generation g in 1..5:
   - Capture COMPOUND Null-Space V_compound = SVD([Core_Rust; Gen_1..Gen_{g-1}], rank = min(64, 24 + 8*(g-1)))
   - Fold ONLY Generation g via Error-Feedback 4-Bit STE No-AdamW Null-Space Muon (28 steps, ZERO replay!)
   - Delete ephemeral FP32 shadow -> 100% pure discrete 4-bit weights!
   - Measure full retention vector across ALL 5 generations + Core Rust PPL drift!
4. After Gen 5, evaluate Strictly Unseen Held-Out (12 tasks, Greedy + Bo4) to prove 5 continual sleep
   cycles in fixed 0.8 GB 4-bit weights preserve zero forgetting & held-out generalization!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
)
from experiment_g4_3b_detach_and_repair import harvest_with_repair  # noqa: E402
from experiment_g9_4bit_native_detach_7xkv import quantize_spine_4bit_inplace  # noqa: E402
from experiment_g10_multigen_4bit_detach_and_spec import (  # noqa: E402
    build_samples,
    capture_nullspace,
    run_4bit_ste_fold,
)

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
GIANT_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_7B if vram_gb >= 20.0 else GIANT_3B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P2-C / G16: 5-GEN CONTINUAL NATIVE 4-BIT SLEEP LOOP (0 REPLAY) @ 7.0x O(1)-KV] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    # 1. Harvest verified wins across all 12 Train tasks from temporary teacher, then DELETE teacher!
    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    all_winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Teacher {giant_id.split('/')[-1]} Harvest] {len(all_winners)}/12 verified wins (teacher DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # Partition verified wins into 5 sequential non-empty generations (cycling remaining train tasks as eval buckets)
    win_ids = list(all_winners.keys())
    task_by_id = {t["id"]: t for t in TRAIN_TASKS}
    # Build 5 disjoint task slices (2-3 tasks each)
    slices = [TRAIN_TASKS[0:2], TRAIN_TASKS[2:4], TRAIN_TASKS[4:6], TRAIN_TASKS[6:9], TRAIN_TASKS[9:12]]
    gen_names = [f"Gen{i+1}" for i in range(5)]

    # 2. Load bare 1.5B -> Native 4-Bit g64 + 7.0x Causal O(1)-KV!
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_q = quantize_spine_4bit_inplace(host)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Native 4-Bit 1.5B Spine] {n_q} projections @ 4-bit g64 (~0.8 GB) + 7.0x Causal O(1)-KV!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    gen0_scores = [eval_suite(host, tok, device, sl, bo_n=1)["greedy"] for sl in slices]
    print(
        f"  [Gen-0 Bare 4-Bit] Slices={gen0_scores} (sum={sum(gen0_scores)}/12) | "
        f"HeldOut Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    fold_layers = [8, 12, 16, 20, 23, 25]
    core_texts = list(eval_gate.TRAIN_DOMAINS.values())
    protected_texts = list(core_texts)

    retention_matrix: List[Dict[str, Any]] = [
        {"stage": "Gen0", "slice_scores": gen0_scores, "train_sum": sum(gen0_scores), "core_ppl": round(pre_ppl, 4), "drift_pct": 0.0}
    ]

    # 3. 5 SEQUENTIAL CONTINUAL SLEEP GENERATIONS (ZERO REPLAY!)
    for gi, sl in enumerate(slices):
        g_winners = {t["id"]: all_winners[t["id"]] for t in sl if t["id"] in all_winners}
        if not g_winners:
            print(f"  [{gen_names[gi]}] 0 teacher winners in slice; skipping fold.", flush=True)
            continue
        samples, g_texts = build_samples(tok, sl, g_winners, device)
        rank = min(64, 24 + 8 * gi)
        V_qv, V_o = capture_nullspace(host, tok, device, fold_layers, protected_texts, rank=rank)
        steps, loss = run_4bit_ste_fold(host, samples, fold_layers, V_qv, V_o, steps=28, lr=3.5e-3, tag=f"{gen_names[gi]}-r{rank}")
        # Add this generation's activations to Compound Null-Space for all future generations (no replay!)
        protected_texts.extend(g_texts)

        cur_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        cur_scores = [eval_suite(host, tok, device, s, bo_n=1)["greedy"] for s in slices]
        drift = (cur_ppl - pre_ppl) / pre_ppl * 100.0
        print(
            f"  [Post {gen_names[gi]} (rank-{rank} Compound NS, 0 replay)] "
            f"Slices={cur_scores} (sum={sum(cur_scores)}/12) | Core PPL={cur_ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        retention_matrix.append(
            {
                "stage": gen_names[gi],
                "ns_rank": rank,
                "fold_steps": steps,
                "final_loss": round(loss, 4),
                "slice_scores": cur_scores,
                "train_sum": sum(cur_scores),
                "core_ppl": round(cur_ppl, 4),
                "drift_pct": round(drift, 2),
            }
        )

    post_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    final_ppl = retention_matrix[-1]["core_ppl"]
    final_drift = retention_matrix[-1]["drift_pct"]
    print(
        f"  [FINAL POST-5-GEN CONTINUAL 4-BIT 1.5B @ 7.0x O(1)-KV (0 replay, 0 adapters, 0 organs!)]\n"
        f"    Train Total:            {sum(gen0_scores)}/12 -> {retention_matrix[-1]['train_sum']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL Drift:    {pre_ppl:.4f} -> {final_ppl:.4f} ({final_drift:+.2f}%)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "giant_teacher": giant_id, "host": HOST_15B,
        "quantized_projections": n_q, "kv_compression": "7.0x Causal-dPPL O(1)-KV [8,14,19,27]",
        "teacher_harvest_count": len(all_winners),
        "retention_matrix": retention_matrix,
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": final_ppl, "core_drift_pct": final_drift,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p2c_5gen_continual_4bit_sleep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P2-C COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

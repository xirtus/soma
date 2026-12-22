#!/usr/bin/env python3
"""experiment_g10_multigen_4bit_detach_and_spec.py — G10 (M13_r008):
CONTINUAL MULTI-GENERATION NATIVE 4-BIT DETACH + 7.0x O(1)-KV + 0.5B LOSSLESS SPECULATIVE DECODING!

Tests the ultimate Soma v5 continual-learning & daily-driver hypothesis:
1. Harvest verified solutions from a temporary Giant Teacher (7B on L4 / 3B on T4) on:
   - Gen-1 (Tasks 0..6: Algorithms)
   - Gen-2 (Tasks 6..12: Data Structures / Parsers / DP)
   Then UNPLUG & DELETE the teacher completely!
2. Quantize bare Qwen2.5-Coder-1.5B-Instruct (ALL 196 Linear projections) to EXACT NATIVE 4-BIT g64 (~0.8 GB)
   and mount 7.0x Causal-dPPL O(1)-KV ([8, 14, 19, 27] full, 24/28 layers O(1) Sink-4+SW128).
3. GENERATION 1 DETACH: 35 steps Error-Feedback 4-Bit STE No-AdamW Null-Space Muon (Core Rust null-space)
   on Gen-1 only. Delete ephemeral FP32 shadow -> pure 4-bit weights! Measure Gen-1, Gen-2, Held-Out, Core PPL.
4. GENERATION 2 DETACH (CONTINUAL LEARNING): Capture COMPOUND Null-Space (Core Rust + Gen-1 activations, rank-48)
   and run 35 steps Error-Feedback 4-Bit STE No-AdamW Null-Space Muon on Gen-2 ONLY (NO replay of Gen-1!).
   Delete ephemeral FP32 shadow -> pure 4-bit weights!
   Measure Gen-1 retention (forgetting %), Gen-2 gain, Strictly Unseen Held-Out (12 tasks), Core PPL drift!
5. FULL SOMA v5 STACK CHECK: Attach Qwen2.5-Coder-0.5B-Instruct draft to the final Multi-Gen Native 4-Bit
   7.0x O(1)-KV 1.5B spine for Lossless Speculative Decoding (gamma=8). Verify 100% bit-exact match,
   acceptance rate alpha, and mean accepted tokens tau!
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
from experiment_g9_4bit_native_detach_7xkv import (  # noqa: E402
    quantize_4bit_g64_rtn,
    quantize_spine_4bit_inplace,
)

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
GIANT_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DRAFT_05B = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def build_samples(tok, tasks: List[Dict[str, Any]], winners: Dict[str, str], device: torch.device):
    task_by_id = {t["id"]: t for t in tasks}
    samples = []
    texts = []
    for tid, sol in winners.items():
        if tid not in task_by_id:
            continue
        t = task_by_id[tid]
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        full_txt = p_txt + sol + tok.eos_token
        f_ids = tok(full_txt, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))
        texts.append(full_txt)
    return samples, texts


def capture_nullspace(host, tok, device, fold_layers: List[int], texts: List[str], rank: int):
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(
            host.model.layers[l].layer.self_attn.q_proj.register_forward_hook(
                lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            )
        )
        hooks.append(
            host.model.layers[l].layer.self_attn.o_proj.register_forward_hook(
                lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            )
        )
    host.eval()
    with torch.no_grad():
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=384).input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv, V_o = {}, {}
    for l in fold_layers:
        X_qv = torch.cat(acts_qv[l], dim=0)
        X_o = torch.cat(acts_o[l], dim=0)
        r_qv = min(rank, X_qv.shape[0], X_qv.shape[1])
        r_o = min(rank, X_o.shape[0], X_o.shape[1])
        V_qv[l] = torch.linalg.svd(X_qv, full_matrices=False)[2][:r_qv].T.contiguous().to(device)
        V_o[l] = torch.linalg.svd(X_o, full_matrices=False)[2][:r_o].T.contiguous().to(device)
    return V_qv, V_o


def run_4bit_ste_fold(
    host,
    samples,
    fold_layers: List[int],
    V_qv: Dict[int, torch.Tensor],
    V_o: Dict[int, torch.Tensor],
    steps: int = 35,
    lr: float = 3.5e-3,
    tag: str = "Gen",
) -> Tuple[int, float]:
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
    used_steps, tot_loss = 0, 999.0
    for step in range(steps):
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
        if (step + 1) % 7 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [{tag} 4-Bit STE Fold] step {step+1}/{steps} | 4-bit_loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    del shadow_fp32, mom
    for p in plastic:
        p.requires_grad_(False)
    host.eval()
    return used_steps, tot_loss


@torch.no_grad()
def eval_lossless_spec_decode(target, draft, tok, device, prompts: List[str], max_new: int = 48, gamma: int = 8):
    """Strict greedy lossless speculative decoding (consistent use_cache=False verification)."""
    exact_matches = 0
    tot_drafted = 0
    tot_accepted = 0
    tot_steps = 0
    tot_tokens = 0
    t_base = 0.0
    t_spec = 0.0

    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)

        # Baseline target greedy (use_cache=False for bit-exact parity)
        t0 = time.time()
        ref = ids.clone()
        for _ in range(max_new):
            nxt = target(input_ids=ref, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
        t_base += time.time() - t0

        # Speculative decoding (draft proposes gamma tokens, target verifies in 1 forward pass)
        t0 = time.time()
        cur = ids.clone()
        gen = 0
        while gen < max_new:
            k = min(gamma, max_new - gen)
            d_seq = cur.clone()
            draft_toks = []
            for _ in range(k):
                dn = draft(input_ids=d_seq, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_toks.append(dn)
                d_seq = torch.cat([d_seq, dn], dim=1)
            draft_cat = torch.cat(draft_toks, dim=1)

            # Single target verify pass over cur + draft_toks
            verify_in = torch.cat([cur, draft_cat], dim=1)
            logits = target(input_ids=verify_in, use_cache=False).logits
            start_pos = cur.shape[1] - 1

            accepted = 0
            for j in range(k):
                t_tok = logits[:, start_pos + j, :].argmax(dim=-1, keepdim=True)
                if t_tok.item() == draft_cat[0, j].item():
                    accepted += 1
                    cur = torch.cat([cur, t_tok], dim=1)
                    gen += 1
                else:
                    cur = torch.cat([cur, t_tok], dim=1)
                    gen += 1
                    break
            else:
                if gen < max_new:
                    bonus = logits[:, start_pos + k, :].argmax(dim=-1, keepdim=True)
                    cur = torch.cat([cur, bonus], dim=1)
                    gen += 1

            tot_drafted += k
            tot_accepted += accepted
            tot_steps += 1
        t_spec += time.time() - t0
        tot_tokens += max_new
        if torch.equal(ref, cur):
            exact_matches += 1

    return {
        "exact_match": f"{exact_matches}/{len(prompts)}",
        "exact_match_pct": round(exact_matches / max(1, len(prompts)) * 100.0, 2),
        "accept_rate_pct": round(tot_accepted / max(1, tot_drafted) * 100.0, 2),
        "mean_tokens_per_step_tau": round(tot_tokens / max(1, tot_steps), 2),
        "wall_speedup_x": round(t_base / max(1e-6, t_spec), 2),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_7B if vram_gb >= 20.0 else GIANT_3B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [G10 / M13_r008: CONTINUAL MULTI-GEN NATIVE 4-BIT DETACH + 7.0x O(1)-KV + 0.5B SPEC] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    gen1_tasks = TRAIN_TASKS[:6]
    gen2_tasks = TRAIN_TASKS[6:]

    # 1. Harvest verified Gen-1 & Gen-2 wins from temporary Giant Teacher, then UNPLUG & DELETE!
    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    w_gen1 = harvest_with_repair(giant, tok, device, gen1_tasks)
    w_gen2 = harvest_with_repair(giant, tok, device, gen2_tasks)
    print(f"  [Offline Giant {giant_id.split('/')[-1]} Harvest] Gen1={len(w_gen1)}/6 | Gen2={len(w_gen2)}/6 (teacher now DELETED!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load bare 1.5B, quantize ALL 196 projections to native 4-bit g64 + mount 7.0x Causal O(1)-KV!
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_q = quantize_spine_4bit_inplace(host)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Native 4-Bit Spine] {n_q} linear projections @ exact 4-bit g64 + 7.0x Causal O(1)-KV!", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_g1 = eval_suite(host, tok, device, gen1_tasks, bo_n=1)
    pre_g2 = eval_suite(host, tok, device, gen2_tasks, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Gen-0 Bare 4-Bit] Gen1={pre_g1['greedy']}/6 | Gen2={pre_g2['greedy']}/6 | "
        f"HeldOut Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    fold_layers = [8, 12, 16, 20, 23, 25]
    core_texts = list(eval_gate.TRAIN_DOMAINS.values())

    # 3. GENERATION 1 DETACH (Core Null-Space rank-32, Gen-1 samples only)
    g1_samples, g1_texts = build_samples(tok, gen1_tasks, w_gen1, device)
    V_qv_1, V_o_1 = capture_nullspace(host, tok, device, fold_layers, core_texts, rank=32)
    g1_steps, g1_loss = run_4bit_ste_fold(host, g1_samples, fold_layers, V_qv_1, V_o_1, steps=35, lr=3.5e-3, tag="Gen1")

    g1_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    g1_eval_g1 = eval_suite(host, tok, device, gen1_tasks, bo_n=1)
    g1_eval_g2 = eval_suite(host, tok, device, gen2_tasks, bo_n=1)
    print(
        f"  [Post Gen-1 4-Bit] Gen1={g1_eval_g1['greedy']}/6 | Gen2={g1_eval_g2['greedy']}/6 | "
        f"Core PPL={g1_ppl:.4f} ({(g1_ppl-pre_ppl)/pre_ppl*100:+.2f}%)",
        flush=True,
    )

    # 4. GENERATION 2 DETACH (COMPOUND Null-Space: Core Rust + Gen-1 activations! NO Gen-1 replay!)
    g2_samples, _ = build_samples(tok, gen2_tasks, w_gen2, device)
    V_qv_2, V_o_2 = capture_nullspace(host, tok, device, fold_layers, core_texts + g1_texts, rank=48)
    g2_steps, g2_loss = run_4bit_ste_fold(host, g2_samples, fold_layers, V_qv_2, V_o_2, steps=35, lr=3.5e-3, tag="Gen2-CompoundNS")

    g2_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    g2_eval_g1 = eval_suite(host, tok, device, gen1_tasks, bo_n=1)
    g2_eval_g2 = eval_suite(host, tok, device, gen2_tasks, bo_n=1)
    g2_eval_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    drift_pct = (g2_ppl - pre_ppl) / pre_ppl * 100.0
    print(
        f"  [Post Gen-2 CONTINUAL 4-Bit (0 replay, 0 organs, 0 adapters!)]\n"
        f"    Gen-1 Retention:  {pre_g1['greedy']}/6 -> {g1_eval_g1['greedy']}/6 -> {g2_eval_g1['greedy']}/6\n"
        f"    Gen-2 Absorption: {pre_g2['greedy']}/6 -> {g1_eval_g2['greedy']}/6 -> {g2_eval_g2['greedy']}/6\n"
        f"    Held-Out Greedy:  {pre_ho['greedy']}/12 -> {g2_eval_ho['greedy']}/12 | Bo4: {pre_ho['bo']}/12 -> {g2_eval_ho['bo']}/12\n"
        f"    Core Rust PPL:    {pre_ppl:.4f} -> {g2_ppl:.4f} ({drift_pct:+.2f}%)",
        flush=True,
    )

    # 5. FULL SOMA v5 STACK: Attach 0.5B Draft for Lossless Speculative Decoding (gamma=8) on Multi-Gen 4-Bit 7.0x O(1)-KV!
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_05B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    draft.eval()
    spec_prompts = [
        "Write a Rust lock-free ring buffer push method:\n```rust\npub fn push(&self, val: T) -> bool {\n",
        "Write a Python LRU cache class with O(1) get and put:\n```python\nclass LRUCache:\n",
        "Write a Rust CRC32 checksum loop:\n```rust\npub fn crc32(data: &[u8]) -> u32 {\n",
        "Write a Python binary search returning leftmost index:\n```python\ndef bisect_left(arr, target):\n",
    ]
    spec_res = eval_lossless_spec_decode(host, draft, tok, device, spec_prompts, max_new=48, gamma=8)
    print(f"  [0.5B -> Multi-Gen 4-Bit 1.5B @ 7.0x O(1)-KV Speculative Decode] {spec_res}", flush=True)

    wall_s = time.time() - t0
    out = {
        "hardware": hw,
        "vram_gb": round(vram_gb, 1),
        "wall_clock_s": round(wall_s, 2),
        "giant_teacher": giant_id,
        "host": HOST_15B,
        "draft": DRAFT_05B,
        "quantized_projections": n_q,
        "kv_compression": "7.0x Causal-dPPL O(1)-KV [8,14,19,27]",
        "harvest_gen1": len(w_gen1),
        "harvest_gen2": len(w_gen2),
        "gen0": {"gen1": pre_g1["greedy"], "gen2": pre_g2["greedy"], "heldout_greedy": pre_ho["greedy"], "heldout_bo4": pre_ho["bo"], "core_ppl": round(pre_ppl, 4)},
        "gen1": {"steps": g1_steps, "loss": round(g1_loss, 4), "gen1": g1_eval_g1["greedy"], "gen2": g1_eval_g2["greedy"], "core_ppl": round(g1_ppl, 4)},
        "gen2": {
            "steps": g2_steps, "loss": round(g2_loss, 4),
            "gen1_retained": g2_eval_g1["greedy"],
            "gen2_absorbed": g2_eval_g2["greedy"],
            "heldout_greedy": g2_eval_ho["greedy"],
            "heldout_bo4": g2_eval_ho["bo"],
            "core_ppl": round(g2_ppl, 4),
            "core_drift_pct": round(drift_pct, 2),
        },
        "speculative_decode_05b_to_4bit_7xkv": spec_res,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g10_multigen_4bit_detach_and_spec.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== G10 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_p9_1_14b_to_3b_rustc_cartridge.py — Phase 9 Wild Bet #1 (G34, A100-80GB EXCLUSIVE!):
119,000x SMALLER SKILL TRANSFER: `Qwen2.5-Coder-14B-Instruct` (29.5 GB BF16) -> DELETED ->
248.5 KB REAL BINARY `.soma_cart` (`SOMA4BC1`) FOLDED IN ~25 MS INTO 1.55 GB NATIVE Q4_1 `3B`!

Uses our live NVIDIA A100-80GB High-RAM VM to run the 14B giant teacher that cannot fit on L4/T4:
1. Harvest real `rustc 1.75.0 --edition 2021 --test` verified solutions from `Qwen2.5-Coder-14B-Instruct`
   (+ 1-turn compiler stderr repair), then DELETE `14B`!
2. Forge 56-step Error-Feedback Null-Space Muon delta into `1.55 GB` Native `Q4_1` `Qwen2.5-Coder-3B`
   @ `4.0x` O(1)-KV (9/36 full pillars).
3. Export real binary `p9_1_14b_to_3b_rustc_r8.soma_cart` (`~248.5 KB`, `~119,000x` smaller than 14B!)
   and measure exact Train Greedy, Unseen Greedy/Bo4, and Core Rust PPL drift!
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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    RUST_HELDOUT_TASKS,
    RUST_TRAIN_TASKS,
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    ensure_rustc,
    eval_ppl,
    eval_rust_suite,
    harvest_rust_7b,
    newton_schulz_3,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
HOST_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P9-1 / G34 (A100-80GB): 14B -> 1.55 GB Q4_1 3B REAL `rustc --test` CARTRIDGE (~119,000x)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()

    # 1. Harvest verified Rust solutions from Qwen2.5-Coder-14B-Instruct (29.5 GB BF16), then DELETE 14B!
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_rust_7b(giant, tok, device, rustc_bin, RUST_TRAIN_TASKS)
    print(f"  [Offline Giant 14B (29.5 GB)] Verified {len(winners)}/{len(RUST_TRAIN_TASKS)} real `rustc --test` solutions (DELETING 14B!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Pristine 1.55 GB Native Q4_1 Qwen2.5-Coder-3B @ 4.0x O(1)-KV
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
    pre_ho = eval_rust_suite(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pristine Q4_1 3B] Train Greedy={pre_tr['greedy']}/6 | Unseen Greedy={pre_ho['greedy']}/6, Bo4={pre_ho['bo']}/6 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture Core SVD Null-Space & pristine base weights
    fold_layers = [8, 13, 18, 23, 28, 32]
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

    task_by_id = {t["id"]: t for t in RUST_TRAIN_TASKS}
    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        msgs = [
            {"role": "system", "content": "You are an expert Rust systems programmer. Output clean, compilable Rust code only, with no main() function."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + "```rust\n" + sol + "\n```" + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    # 4. 56-step Error-Feedback Q4_1 Null-Space Muon Forge (full convergence on 14B solutions!)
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
    for step in range(56):
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / max(1, len(samples))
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
            print(f"    [Forge 14B->3B Rust Delta] step {step+1}/56 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    deltas: Dict[Tuple[int, str], torch.Tensor] = {}
    for p in plastic:
        l, pn = p_meta[id(p)]
        deltas[(l, pn)] = (shadow_fp32[id(p)] - base_weights[(l, pn)].float()).detach()
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    # 5. Export REAL binary `.soma_cart` (Rank-8, ~248.5 KB, ~119,000x smaller than 14B!)
    cart_path = "/tmp/p9_1_14b_to_3b_rustc_r8.soma_cart"
    cart_deq, cart_bytes, cart_crc = build_and_serialize_soma_cart(deltas, rank=8, out_path=cart_path)
    fold_ms = apply_cartridge_inplace(host, base_weights, cart_deq)
    c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_tr = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
    c_ho = eval_rust_suite(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS, bo_n=4)
    drift = (c_ppl - pre_ppl) / pre_ppl * 100.0
    comp_x = (14_770_000_000 * 2) / max(1, cart_bytes)

    print(
        f"  [REAL 14B->3B `.soma_cart` Rank-8 | {cart_bytes/1024:.1f} KB | {comp_x:,.0f}x smaller than 14B! | CRC32=0x{cart_crc:08X} | Fold={fold_ms:.1f} ms]\n"
        f"    Train Greedy={c_tr['greedy']}/6 (was {pre_tr['greedy']}/6) | Unseen Greedy={c_ho['greedy']}/6 (was {pre_ho['greedy']}/6), Bo4={c_ho['bo']}/6 (was {pre_ho['bo']}/6) | Core Drift={drift:+.2f}%",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "teacher_14b_verified": len(winners),
        "pristine": {"train_greedy": pre_tr["greedy"], "heldout_greedy": pre_ho["greedy"], "heldout_bo4": pre_ho["bo"], "core_ppl": round(pre_ppl, 4)},
        "cartridge_r8": {
            "path": cart_path,
            "bytes": cart_bytes,
            "kb": round(cart_bytes / 1024.0, 2),
            "compression_vs_14b_bf16_x": round(comp_x, 0),
            "crc32_hex": f"0x{cart_crc:08X}",
            "algebraic_fold_ms": round(fold_ms, 2),
            "train_greedy": c_tr["greedy"],
            "heldout_greedy": c_ho["greedy"],
            "heldout_bo4": c_ho["bo"],
            "core_ppl": round(c_ppl, 4),
            "core_drift_pct": round(drift, 2),
        },
    }
    Path("/tmp/p9_1_14b_to_3b_rustc_cartridge.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p9_1_14b_to_3b_rustc_cartridge.json and {cart_path} in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

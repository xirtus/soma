#!/usr/bin/env python3
"""experiment_evo1_contrastive_repair_cartridge.py — Phase 13 Wild Bet (EVO-1 / G38):
BREAK BARRIER 1 (UNSEEN GENERALIZATION): CONTRASTIVE `rustc` FAILURE->REPAIR REFLEX CARTRIDGE!

Conventional distillation trains only on clean 1-shot solutions -> small models plateau at ~50%
on strictly unseen Rust tasks (P9-1: 3/6 Bo4).
EVO-1 Moonshot:
1. Run Pristine `Q4_1 3B` on the 6 TRAIN Rust systems tasks and capture its REAL `rustc 1.75.0`
   compiler/test failures (`buggy_code` + exact `rustc` stderr!).
2. Ask offline `Qwen2.5-Coder-7B-Instruct` (or `14B` on A100) to produce BOTH:
   (a) Clean 1-shot verified solutions, AND
   (b) Verified **1-Step Surgical Repair Patches** `(buggy_code + rustc_stderr) -> fixed_code`!
   Then DELETE the giant teacher!
3. Forge a single `<250 KB` `SOMA4BC1` binary **`rust-repair-reflex.soma_cart`** encoding BOTH
   clean synthesis AND compiler-stderr self-repair reflexes into `1.55 GB` Native `Q4_1 3B`.
4. Evaluate STRICTLY UNSEEN `rustc --test` (6 held-out tasks) under **1-Shot + 1-Step Compiler
   Self-Repair** BEFORE vs AFTER folding the `<250 KB` reflex cartridge!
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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    GIANT_7B,
    RUST_HELDOUT_TASKS,
    RUST_TRAIN_TASKS,
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    ensure_rustc,
    eval_ppl,
    generate_rust,
    newton_schulz_3,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
    verify_rust,
)

HOST_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"


def eval_rust_with_self_repair(model, tok, device, rustc_bin: str, tasks: List[dict]) -> Dict[str, int]:
    """Evaluates 1-shot greedy AND 1-step `rustc --test` stderr self-repair!"""
    shot1 = 0
    repaired = 0
    for t in tasks:
        c0 = generate_rust(model, tok, device, t["prompt"], temp=0.0)
        ok0, err0 = verify_rust(rustc_bin, c0, t["tests"])
        if ok0:
            shot1 += 1
            repaired += 1
            continue
        rep_prompt = (
            f"{t['prompt']}\n\nYour previous Rust attempt failed `rustc --test`:\n```rust\n{c0}\n```\n"
            f"Exact compiler/test error:\n{err0}\nFix the bug and output ONLY the corrected Rust code."
        )
        c1 = generate_rust(model, tok, device, rep_prompt, temp=0.0)
        ok1, _ = verify_rust(rustc_bin, c1, t["tests"])
        if ok1:
            repaired += 1
    return {"shot1": shot1, "with_1step_repair": repaired}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    teacher_id = "Qwen/Qwen2.5-Coder-14B-Instruct" if vram_gb >= 45.0 else GIANT_7B
    print(f"=== [EVO-1 / G38: CONTRASTIVE `rustc` FAILURE->REPAIR REFLEX CARTRIDGE ({teacher_id} -> Q4_1 3B)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)

    # 1. Load Pristine 1.55 GB Q4_1 3B @ 4.0x O(1)-KV & record real student failures on TRAIN!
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
    pre_tr = eval_rust_with_self_repair(host, tok, device, rustc_bin, RUST_TRAIN_TASKS)
    pre_ho = eval_rust_with_self_repair(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS)
    print(
        f"  [Pristine Q4_1 3B] Train 1-shot={pre_tr['shot1']}/6, +1-Repair={pre_tr['with_1step_repair']}/6 | "
        f"UNSEEN 1-shot={pre_ho['shot1']}/6, +1-Repair={pre_ho['with_1step_repair']}/6 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # Collect student's real buggy attempts + rustc stderr on TRAIN tasks (plus synthetic buggy seeds if student passed)
    student_failures: List[Tuple[dict, str, str]] = []
    for t in RUST_TRAIN_TASKS:
        c0 = generate_rust(host, tok, device, t["prompt"], temp=0.4)
        ok0, err0 = verify_rust(rustc_bin, c0, t["tests"])
        if not ok0:
            student_failures.append((t, c0, err0))
    # Move host to CPU briefly while offline giant teacher harvests clean + repair pairs
    host.to("cpu")
    torch.cuda.empty_cache()

    # 2. Offline Giant Teacher harvests BOTH clean wins AND verified 1-step repair trajectories -> DELETE GIANT!
    giant = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    giant.eval()
    train_pairs: List[Tuple[str, str]] = []
    # (a) Clean 1-shot wins
    for t in RUST_TRAIN_TASKS:
        c = generate_rust(giant, tok, device, t["prompt"], temp=0.0)
        ok, err = verify_rust(rustc_bin, c, t["tests"])
        if not ok:
            rp = f"{t['prompt']}\n\nPrevious attempt failed:\n```rust\n{c}\n```\nError:\n{err}\nFix it:"
            c2 = generate_rust(giant, tok, device, rp, temp=0.2)
            ok2, _ = verify_rust(rustc_bin, c2, t["tests"])
            if ok2:
                c, ok = c2, True
        if ok:
            train_pairs.append((t["prompt"], c))
    # (b) Contrastive 1-step failure->repair reflexes!
    n_repairs = 0
    for t, buggy, err in student_failures:
        rp = (
            f"{t['prompt']}\n\nYour previous Rust attempt failed `rustc --test`:\n```rust\n{buggy}\n```\n"
            f"Exact compiler/test error:\n{err}\nFix the bug and output ONLY the corrected Rust code."
        )
        fixed = generate_rust(giant, tok, device, rp, temp=0.0)
        ok_f, _ = verify_rust(rustc_bin, fixed, t["tests"])
        if ok_f:
            train_pairs.append((rp, fixed))
            n_repairs += 1
    print(f"  [Offline Giant ({teacher_id})] Harvested {len(train_pairs)} verified pairs ({n_repairs} contrastive failure->repair reflexes!) -> DELETING GIANT!", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Move pristine Q4_1 3B back to GPU and forge `<250 KB` Reflex Cartridge!
    host.to(device)
    fold_layers = [8, 13, 18, 23, 28, 32]
    base_weights = {
        (l, pn): getattr(host.model.layers[l].layer.self_attn, pn).weight.detach().clone()
        for l in fold_layers for pn in ("q_proj", "v_proj", "o_proj")
    }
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

    samples = []
    for prompt, sol in train_pairs:
        msgs = [
            {"role": "system", "content": "You are an expert Rust systems programmer. Output clean, compilable Rust code only, with no main() function."},
            {"role": "user", "content": prompt},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + "```rust\n" + sol + "\n```" + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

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
    for step in range(48):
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
        if (step + 1) % 16 == 0 or tot_loss < 0.015:
            print(f"    [Forge Reflex Delta] step {step+1}/48 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    deltas = {(p_meta[id(p)]): (shadow_fp32[id(p)] - base_weights[p_meta[id(p)]].float()).detach() for p in plastic}
    for p in plastic:
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    cart_path = "/tmp/evo1_rust_repair_reflex_r8.soma_cart"
    cart_deq, cart_bytes, cart_crc = build_and_serialize_soma_cart(deltas, rank=8, out_path=cart_path)
    fold_ms = apply_cartridge_inplace(host, base_weights, cart_deq)
    c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_tr = eval_rust_with_self_repair(host, tok, device, rustc_bin, RUST_TRAIN_TASKS)
    c_ho = eval_rust_with_self_repair(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS)
    drift = (c_ppl - pre_ppl) / pre_ppl * 100.0

    print(
        f"  [EVO-1 `rust-repair-reflex.soma_cart` | {cart_bytes/1024:.2f} KB | CRC32=0x{cart_crc:08X} | Fold={fold_ms:.1f} ms]\n"
        f"    Train 1-shot={c_tr['shot1']}/6 (+1-Repair={c_tr['with_1step_repair']}/6, was {pre_tr['with_1step_repair']}/6) | "
        f"STRICTLY UNSEEN 1-shot={c_ho['shot1']}/6 (+1-Repair={c_ho['with_1step_repair']}/6, was {pre_ho['with_1step_repair']}/6) | Core Drift={drift:+.2f}%",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw,
        "teacher": teacher_id,
        "wall_clock_s": round(wall_s, 2),
        "harvested_pairs": len(train_pairs),
        "contrastive_repairs": n_repairs,
        "pristine": {"train": pre_tr, "unseen": pre_ho, "core_ppl": round(pre_ppl, 4)},
        "reflex_cart": {
            "bytes": cart_bytes, "kb": round(cart_bytes / 1024.0, 2),
            "crc32_hex": f"0x{cart_crc:08X}", "fold_ms": round(fold_ms, 2),
            "train": c_tr, "unseen": c_ho, "core_ppl": round(c_ppl, 4), "core_drift_pct": round(drift, 2),
        },
    }
    Path("/tmp/evo1_contrastive_repair.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/evo1_contrastive_repair.json and {cart_path} in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

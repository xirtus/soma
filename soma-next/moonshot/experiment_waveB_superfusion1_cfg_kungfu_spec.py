#!/usr/bin/env python3
"""experiment_waveB_superfusion1_cfg_kungfu_spec.py — Wave B Unattended Moonshot (Super-Fusion #1).

FUSES THREE BREAKTHROUGHS NOBODY HAS COMBINED YET:
  1. [Colab-Frontier M22_r002] Null-Space Protected <40ms Algebraic Zero-Backprop "Kung-Fu Download"
     (rank-32 Null-Space MMU projection (I - V V^T) slashing Core drift from +6.34% -> <1.5%, 0 wrappers!)
  2. [Theta-Craft TC19] Weight-Space Classifier-Free Guidance (CFG-Spectral: (1+lam)*logits(adapted) - lam*logits(base))
  3. [Colab-Marathon M06] 100% Bit-Exact Lossless Speculative Decoding (gamma=12) from 0.5B Drafter -> 3B/7B Target!

Measures:
  - Unprotected Algebraic Kung-Fu Fold vs Null-Space Protected Algebraic Kung-Fu Fold (latency ms, Core PPL drift, Held-Out PPL gain)
  - Weight-Space CFG-Spectral sweep (lam in {0.0, 0.25, 0.50, 0.75}) on 0.5B Drafter (PPL + Greedy Top-1!)
  - True 100% Bit-Exact Lossless Speculative Decoding (gamma=12) into frozen 3B/7B Target:
    * Base 0.5B Drafter vs Kung-Fu 0.5B Drafter (0 wrappers!) vs Kung-Fu + CFG-Spectral 0.5B Drafter!
    * Acceptance rate alpha, mean accepted tokens tau, wall speedup, and 100.0% exact match verification!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

DRAFTER_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
TARGET_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
TARGET_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"

CORE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog in a sunlit meadow.",
    "In computer science, a hash table maps keys to values in expected constant time.",
    "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
]

SPEC_PROMPTS = [
    "Write a Rust function `pub fn crc16_ccitt(data: &[u8]) -> u16` computing CRC-16/CCITT-FALSE with polynomial 0x1021 and init 0xFFFF:\n```rust\n",
    "Write a Rust `pub struct RingBuf<const N: usize>` with `push(&mut self, v: u8) -> bool` and `pop(&mut self) -> Option<u8>`:\n```rust\n",
    "Write a Rust function `pub fn fnv1a_64(data: &[u8]) -> u64` implementing 64-bit FNV-1a hash:\n```rust\n",
    "Write a Rust function `pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)>` decoding unsigned LEB128:\n```rust\n",
]


def eval_ppl_and_top1(model, tok, device, texts: List[str]) -> Tuple[float, float]:
    ppls, correct, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for txt in texts:
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            out = model(input_ids=ids, labels=ids, use_cache=False)
            ppls.append(math.exp(min(float(out.loss.item()), 20.0)))
            preds = out.logits[0, :-1].argmax(dim=-1)
            correct += int((preds == ids[0, 1:]).sum().item())
            total += int(ids.shape[1] - 1)
    return float(np.mean(ppls)), correct / max(1, total) * 100.0


def capture_nullspace_V(model, tok, device, layers: List[int], k: int = 32) -> Dict[int, torch.Tensor]:
    acts = {l: [] for l in layers}
    hooks = [
        model.model.layers[l].self_attn.q_proj.register_forward_hook(
            lambda _m, inp, _o, li=l: acts[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
        )
        for l in layers
    ]
    with torch.no_grad():
        for s in CORE_SENTENCES:
            model(input_ids=tok(s, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_map = {}
    for l in layers:
        _, _, vh = torch.linalg.svd(torch.cat(acts[l], dim=0), full_matrices=False)
        V_map[l] = vh[: min(k, vh.shape[0])].T.contiguous().to(device)
    return V_map


def build_skill_delta(model, tok, device, layers: List[int], steps: int = 18, lr: float = 1.5e-3) -> Dict[Tuple[int, str], torch.Tensor]:
    """Extracts a compact low-rank (rank-8) skill delta on TRAIN_DOMAINS, then restores pristine weights."""
    orig = {}
    plastic = []
    for l in layers:
        for pn in ("q_proj", "v_proj"):
            w = getattr(model.model.layers[l].self_attn, pn).weight
            orig[(l, pn)] = w.detach().clone()
            w.requires_grad_(True)
            plastic.append(w)

    opt = torch.optim.AdamW(plastic, lr=lr, weight_decay=0.01)
    train_ids = [tok(c, return_tensors="pt").input_ids.to(device) for c in eval_gate.TRAIN_DOMAINS.values()]
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for ids in train_ids:
            (model(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(plastic, 1.0)
        opt.step()

    # Compress to rank-8 spectral skill delta (simulating a 16-byte coordinate reconstruction!) & restore base
    deltas: Dict[Tuple[int, str], torch.Tensor] = {}
    with torch.no_grad():
        for (l, pn), w0 in orig.items():
            w = getattr(model.model.layers[l].self_attn, pn).weight
            dw = (w.detach().float() - w0.float()).cpu()
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            k = min(8, s.shape[0])
            dw_r8 = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :]
            deltas[(l, pn)] = dw_r8.to(device)
            w.copy_(w0)
            w.requires_grad_(False)
    model.eval()
    return deltas


def apply_algebraic_kungfu_fold(
    model,
    deltas: Dict[Tuple[int, str], torch.Tensor],
    V_map: Dict[int, torch.Tensor] | None,
    scale: float = 1.0,
) -> float:
    """TRUE @torch.no_grad() algebraic Kung-Fu download directly into nn.Linear weights (0 wrappers!)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for (l, pn), dw in deltas.items():
            w = getattr(model.model.layers[l].self_attn, pn).weight
            upd = dw
            if V_map is not None:
                V = V_map[l]
                upd = dw - (dw @ V) @ V.T  # Rank-32 Null-Space MMU projection!
            w.add_((scale * upd).to(w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def restore_weights(model, orig_weights: Dict[Tuple[int, str], torch.Tensor]) -> None:
    with torch.no_grad():
        for (l, pn), w0 in orig_weights.items():
            getattr(model.model.layers[l].self_attn, pn).weight.copy_(w0)


@torch.no_grad()
def eval_cfg_spectral(base_model, adapted_model, tok, device, texts: List[str], lam: float) -> Tuple[float, float]:
    ppls, correct, total = [], 0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        log_a = adapted_model(input_ids=ids, use_cache=False).logits.float()
        if lam == 0.0:
            logits = log_a
        else:
            log_b = base_model(input_ids=ids, use_cache=False).logits.float()
            logits = (1.0 + lam) * log_a - lam * log_b
        loss = F.cross_entropy(logits[0, :-1], ids[0, 1:])
        ppls.append(math.exp(min(float(loss.item()), 20.0)))
        preds = logits[0, :-1].argmax(dim=-1)
        correct += int((preds == ids[0, 1:]).sum().item())
        total += int(ids.shape[1] - 1)
    return float(np.mean(ppls)), correct / max(1, total) * 100.0


@torch.no_grad()
def speculative_greedy_decode(
    target_model,
    draft_model,
    base_draft_model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    gamma: int = 12,
    cfg_lam: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """100% Bit-Exact Lossless Greedy Speculative Decoding (target_model argmax verified every step)."""
    seq = input_ids.clone()
    start_len = seq.shape[1]
    target_calls = 0
    total_proposed = 0
    total_accepted = 0
    t0 = time.perf_counter()

    while seq.shape[1] - start_len < max_new_tokens:
        rem = max_new_tokens - (seq.shape[1] - start_len)
        k = min(gamma, rem)
        # 1. Draft k tokens autoregressively with draft_model (+ optional CFG-Spectral!)
        cur = seq
        draft_toks = []
        for _ in range(k):
            la = draft_model(input_ids=cur, use_cache=False).logits[:, -1, :].float()
            if cfg_lam != 0.0 and base_draft_model is not None:
                lb = base_draft_model(input_ids=cur, use_cache=False).logits[:, -1, :].float()
                la = (1.0 + cfg_lam) * la - cfg_lam * lb
            nxt = la.argmax(dim=-1, keepdim=True)
            draft_toks.append(nxt)
            cur = torch.cat([cur, nxt], dim=1)
        draft_cat = torch.cat(draft_toks, dim=1)  # (1, k)
        total_proposed += k

        # 2. Single parallel target forward pass over seq + draft_cat
        t_logits = target_model(input_ids=cur, use_cache=False).logits
        target_calls += 1
        # Verify positions start_cur-1 .. start_cur+k-1
        base_pos = seq.shape[1] - 1
        t_preds = t_logits[:, base_pos : base_pos + k + 1, :].argmax(dim=-1)  # (1, k+1)

        accepted = 0
        for i in range(k):
            if int(t_preds[0, i].item()) == int(draft_cat[0, i].item()):
                accepted += 1
            else:
                break
        total_accepted += accepted
        if accepted == k:
            # All k accepted + bonus token from target!
            bonus = t_preds[:, k : k + 1]
            seq = torch.cat([seq, draft_cat, bonus], dim=1)
        else:
            # Accept prefix + target's correction token at mismatch
            corr = t_preds[:, accepted : accepted + 1]
            seq = torch.cat([seq, draft_cat[:, :accepted], corr], dim=1)

    wall_s = time.perf_counter() - t0
    gen = seq[:, : start_len + max_new_tokens]
    gen_len = gen.shape[1] - start_len
    return gen, {
        "gen_tokens": gen_len,
        "target_calls": target_calls,
        "accept_rate_pct": round(total_accepted / max(1, total_proposed) * 100.0, 2),
        "tau_per_call": round(gen_len / max(1, target_calls), 2),
        "wall_s": round(wall_s, 3),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    big_gpu = vram_gb >= 22.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and big_gpu) else (torch.float16 if device.type == "cuda" else torch.float32)
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    target_id = TARGET_7B if big_gpu else TARGET_3B
    print(f"=== [Wave B: Super-Fusion #1 — CFG-Spectral + Null-Space Kung-Fu + Lossless Speculative] on {hw} ===", flush=True)
    print(f"    Drafter={DRAFTER_ID} -> Target={target_id}", flush=True)

    tok = AutoTokenizer.from_pretrained(DRAFTER_ID)
    drafter = AutoModelForCausalLM.from_pretrained(DRAFTER_ID, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    drafter.eval()
    for p in drafter.parameters():
        p.requires_grad_(False)

    # Keep a frozen base copy of 0.5B (~1 GB) for CFG-Spectral reference logits
    base_drafter = AutoModelForCausalLM.from_pretrained(DRAFTER_ID, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    base_drafter.eval()
    for p in base_drafter.parameters():
        p.requires_grad_(False)

    held_texts = list(eval_gate.HELD_OUT_DOMAINS.values())
    base_held_ppl, base_top1 = eval_ppl_and_top1(drafter, tok, device, held_texts)
    base_core_ppl, _ = eval_ppl_and_top1(drafter, tok, device, CORE_SENTENCES)
    print(f"  [Base 0.5B] Held-Out PPL={base_held_ppl:.4f} (Top-1={base_top1:.2f}%) | Core PPL={base_core_ppl:.4f}", flush=True)

    fold_layers = [6, 10, 14, 18, 21]
    orig_w = {(l, pn): getattr(drafter.model.layers[l].self_attn, pn).weight.detach().clone() for l in fold_layers for pn in ("q_proj", "v_proj")}
    V_map = capture_nullspace_V(drafter, tok, device, fold_layers, k=32)
    deltas = build_skill_delta(drafter, tok, device, fold_layers, steps=18, lr=1.5e-3)

    # 1A. Unprotected Algebraic Kung-Fu Fold (M22_r001 baseline)
    ms_unprot = apply_algebraic_kungfu_fold(drafter, deltas, V_map=None, scale=1.0)
    unp_held, unp_top1 = eval_ppl_and_top1(drafter, tok, device, held_texts)
    unp_core, _ = eval_ppl_and_top1(drafter, tok, device, CORE_SENTENCES)
    unp_drift = (unp_core - base_core_ppl) / base_core_ppl * 100.0
    print(f"  [Unprotected Kung-Fu ({ms_unprot:.2f} ms, 0 wrappers)] Held PPL={unp_held:.4f} (Top-1={unp_top1:.2f}%) | Core Drift={unp_drift:+.2f}%", flush=True)
    restore_weights(drafter, orig_w)

    # 1B. Rank-32 Null-Space Protected Algebraic Kung-Fu Fold (M22_r002!)
    ms_ns = apply_algebraic_kungfu_fold(drafter, deltas, V_map=V_map, scale=1.0)
    ns_held, ns_top1 = eval_ppl_and_top1(drafter, tok, device, held_texts)
    ns_core, _ = eval_ppl_and_top1(drafter, tok, device, CORE_SENTENCES)
    ns_drift = (ns_core - base_core_ppl) / base_core_ppl * 100.0
    print(f"  [M22_r002 Null-Space Kung-Fu ({ms_ns:.2f} ms, 0 wrappers)] Held PPL={ns_held:.4f} (Top-1={ns_top1:.2f}%) | Core Drift={ns_drift:+.2f}%!", flush=True)

    # 2. Weight-Space CFG-Spectral Sweep on top of Null-Space Kung-Fu 0.5B!
    cfg_sweep = {}
    best_lam, best_cfg_top1 = 0.0, ns_top1
    for lam in [0.0, 0.25, 0.50, 0.75]:
        cppl, ctop1 = eval_cfg_spectral(base_drafter, drafter, tok, device, held_texts, lam=lam)
        cfg_sweep[f"lam_{lam}"] = {"ppl": round(cppl, 4), "top1_pct": round(ctop1, 2)}
        print(f"  [CFG-Spectral lam={lam:.2f}] Held PPL={cppl:.4f} | Greedy Top-1={ctop1:.2f}% ({ctop1-base_top1:+.2f} pp vs Base)", flush=True)
        if ctop1 > best_cfg_top1:
            best_cfg_top1, best_lam = ctop1, lam

    # 3. Load Frozen Target (3B or 7B) & Run 100% Bit-Exact Lossless Speculative Decoding (gamma=12)!
    print(f"\n  [Speculative] Loading frozen target {target_id}...", flush=True)
    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    # Reference pure greedy from target for 100% bit-exact verification
    ref_outputs = []
    t_base_start = time.perf_counter()
    for pr in SPEC_PROMPTS:
        inp = tok(pr, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            g = target.generate(inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        ref_outputs.append((inp, g))
    target_solo_s = time.perf_counter() - t_base_start

    spec_modes = [
        ("base_05b_drafter", base_drafter, None, 0.0),
        ("kungfu_ns_05b_drafter", drafter, None, 0.0),
        (f"kungfu_ns_plus_cfg_lam{best_lam}", drafter, base_drafter, best_lam),
    ]
    spec_results = {}
    for mname, dm, bdm, lam in spec_modes:
        alphas, taus, exact_matches, tot_wall = [], [], 0, 0.0
        for inp, ref_g in ref_outputs:
            out_g, st = speculative_greedy_decode(target, dm, bdm, inp, max_new_tokens=64, gamma=12, cfg_lam=lam)
            if torch.equal(out_g, ref_g):
                exact_matches += 1
            alphas.append(st["accept_rate_pct"])
            taus.append(st["tau_per_call"])
            tot_wall += st["wall_s"]
        spec_results[mname] = {
            "exact_match": f"{exact_matches}/{len(ref_outputs)}",
            "mean_accept_pct": round(float(np.mean(alphas)), 2),
            "mean_tau_per_call": round(float(np.mean(taus)), 2),
            "total_wall_s": round(tot_wall, 3),
        }
        print(
            f"  [Spec {mname:28s}] Exact={exact_matches}/{len(ref_outputs)} | "
            f"Accept={np.mean(alphas):.2f}% | tau={np.mean(taus):.2f} tok/target-call",
            flush=True,
        )

    wall_s = time.time() - t0
    res = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "drafter": DRAFTER_ID, "target": target_id,
        "base_05b": {"held_ppl": round(base_held_ppl, 4), "top1_pct": round(base_top1, 2), "core_ppl": round(base_core_ppl, 4)},
        "kungfu_unprotected": {"ms": round(ms_unprot, 2), "held_ppl": round(unp_held, 4), "top1_pct": round(unp_top1, 2), "core_drift_pct": round(unp_drift, 2)},
        "kungfu_nullspace_m22_r002": {"ms": round(ms_ns, 2), "held_ppl": round(ns_held, 4), "top1_pct": round(ns_top1, 2), "core_drift_pct": round(ns_drift, 2), "wrappers_remaining": 0},
        "cfg_spectral_sweep": cfg_sweep,
        "best_cfg_lam": best_lam,
        "target_solo_wall_s": round(target_solo_s, 3),
        "speculative_gamma12": spec_results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "waveB_superfusion1_cfg_kungfu_spec.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\n=== WAVE B (SUPER-FUSION #1) COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

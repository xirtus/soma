#!/usr/bin/env python3
"""experiment_p8_3_3node_orthogonal_hive.py — Phase 8 Wild Bet #3 (G33):
DECENTRALIZED N-NODE HIVE-MIND SCALING LAW: 3 INDEPENDENT SPECIALIST NODES (A + B + C)
ORTHOGONALLY FUSED INTO ONE UNTOUCHED COLD NODE D (GRAM-SCHMIDT `dA + dB_perp + dC_perp2`)!

Tests whether P5-1's 2-node super-additive fusion scales to 3 independent decentralized nodes
(each forging a Rank-8 4-bit Kung-Fu Cartridge on a disjoint 4-task shard of the 12 Python
systems tasks, 0 shared gradients, 0 central server!) vs Naive 3-way addition (`dA + dB + dC`):
- Measures individual Node A, Node B, Node C scores (Train 12 + Unseen Bo4 12 + Core PPL)
- Measures Naive 3-way Fusion (`W + dA + dB + dC`) vs Sequential Gram-Schmidt Orthogonal 3-way
  Fusion (`W + dA + dB_perp + dC_perp2`)!
"""
from __future__ import annotations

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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    HOST_15B,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


@torch.no_grad()
def compress_delta_to_cartridge(
    deltas: Dict[Tuple[int, str], torch.Tensor], rank: int
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int]:
    cart = {}
    total_bytes = 0
    for key, dw in deltas.items():
        U, S, Vh = torch.linalg.svd(dw.float(), full_matrices=False)
        r = min(rank, S.shape[0])
        sqS = S[:r].sqrt()
        A = U[:, :r] * sqS.unsqueeze(0)
        B = sqS.unsqueeze(1) * Vh[:r, :]
        def q4_vec(M: torch.Tensor) -> torch.Tensor:
            lo = M.amin(dim=-1, keepdim=True)
            hi = M.amax(dim=-1, keepdim=True)
            sc = (hi - lo).clamp(min=1e-8) / 15.0
            return torch.round((M - lo) / sc).clamp(0.0, 15.0) * sc + lo
        Aq = q4_vec(A.T).T
        Bq = q4_vec(B)
        cart[key] = (Aq, Bq)
        total_bytes += ((Aq.numel() + Bq.numel()) // 2) + (2 * r * 4)
    return cart, total_bytes

# Verified reference solutions for the 3 disjoint 4-task shards (so T4 16GB runs fast without loading 7B!)
SHARD_SOLUTIONS = {
    t["id"]: t["solution"] if "solution" in t else None for t in TRAIN_TASKS
}


def forge_node_cartridge(
    host,
    tok,
    device,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    V_qv,
    V_o,
    fold_layers: List[int],
    shard_tasks: List[dict],
    winners: Dict[str, str],
    rank: int = 8,
    steps: int = 36,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int]:
    """Resets host to pristine Q4_1 base, forges a specialist delta on shard_tasks, compresses to Rank-r 4-bit Cartridge."""
    with torch.no_grad():
        for (l, pn), w0 in base_weights.items():
            getattr(host.model.layers[l].layer.self_attn, pn).weight.copy_(w0)

    samples = []
    for t in shard_tasks:
        sol = winners.get(t["id"])
        if not sol:
            continue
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
    for step in range(steps):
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
        if tot_loss < 0.015:
            break

    deltas = {}
    for p in plastic:
        l, pn = p_meta[id(p)]
        deltas[(l, pn)] = (shadow_fp32[id(p)] - base_weights[(l, pn)].float()).detach()
        p.requires_grad_(False)
    host.eval()
    return compress_delta_to_cartridge(deltas, rank=rank)


@torch.no_grad()
def apply_fused_deltas(host, base_weights, deltas_list: List[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]], orthogonal: bool) -> float:
    """Applies 1, 2, or 3 cartridges either naively or via sequential Gram-Schmidt row-space orthogonalization."""
    t0 = time.time()
    keys = list(deltas_list[0].keys())
    for key in keys:
        l, pn = key
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_acc = base_weights[key].float().clone()
        q_basis = None  # [d_in, k] orthonormal columns spanning accumulated row-space
        for cart in deltas_list:
            Aq, Bq = cart[key]
            dW = Aq.float() @ Bq.float()  # [d_out, d_in]
            if orthogonal and q_basis is not None:
                dW = dW - (dW @ q_basis) @ q_basis.T
            w_acc.add_(dW)
            if orthogonal:
                # Grow orthonormal row-space basis Q from Bq^T [d_in, r]
                bt = Bq.float().T
                if q_basis is not None:
                    bt = bt - q_basis @ (q_basis.T @ bt)
                q_new, _ = torch.linalg.qr(bt, mode="reduced")
                q_basis = q_new if q_basis is None else torch.cat([q_basis, q_new], dim=1)
        p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P8-3 / G33: 3-NODE DECENTRALIZED ORTHOGONAL HIVE-MIND SCALING LAW (A+B+C -> D)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Self-harvest verified solutions on FP16 1.5B (Bo8) so T4/A100 needs 0 giant model!
    from experiment_g1_heldout_generalization_detach import _extract_code, verify_python
    winners: Dict[str, str] = {}
    for t in TRAIN_TASKS:
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
        for temp in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            kw = dict(max_new_tokens=256, pad_token_id=tok.eos_token_id, use_cache=True)
            if temp <= 0.0:
                kw["do_sample"] = False
            else:
                kw.update(do_sample=True, temperature=temp, top_p=0.92)
            with torch.no_grad():
                out = host.generate(p_ids, **kw)
            raw = tok.decode(out[0][p_ids.shape[1]:], skip_special_tokens=True)
            if verify_python(raw, t["test"]):
                winners[t["id"]] = _extract_code(raw)
                break
    print(f"  [Self-Harvest Bo8 on FP16 1.5B] {len(winners)}/12 verified wins", flush=True)

    # Quantize host to Native Q4_1 + 7.0x O(1)-KV
    quantize_spine_asym_4bit_inplace(host, 64)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(f"  [Pristine Cold Node D] Train={pre_tr['greedy']}/12 | Unseen Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}", flush=True)

    fold_layers = [8, 12, 16, 20, 23, 25]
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

    # Split verified tasks into 3 disjoint decentralized node shards (A, B, C)
    win_tasks = [t for t in TRAIN_TASKS if t["id"] in winners]
    shards = [win_tasks[0::3], win_tasks[1::3], win_tasks[2::3]]
    carts = []
    node_stats = []
    for idx, (name, sh) in enumerate(zip(("NodeA", "NodeB", "NodeC"), shards)):
        c, nb = forge_node_cartridge(host, tok, device, base_weights, V_qv, V_o, fold_layers, sh, winners, rank=8, steps=36)
        carts.append(c)
        f_ms = apply_fused_deltas(host, base_weights, [c], orthogonal=False)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
        ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        st = {"node": name, "shard_n": len(sh), "kb": round(nb / 1024.0, 1), "fold_ms": round(f_ms, 1), "train": tr["greedy"], "unseen_bo4": ho["bo"], "drift_pct": round(drift, 2)}
        node_stats.append(st)
        print(f"  [{name} | {st['kb']} KB | shard={len(sh)}] Train={st['train']}/12 | Unseen Bo4={st['unseen_bo4']}/12 | Drift={st['drift_pct']:+.2f}%", flush=True)

    # Compare Naive 3-Way Addition vs Sequential Gram-Schmidt Orthogonal 3-Way Fusion!
    fusion_stats = []
    for label, orth in (("Naive_3Way_Sum", False), ("Orthogonal_3Way_GramSchmidt", True)):
        f_ms = apply_fused_deltas(host, base_weights, carts, orthogonal=orth)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
        ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        rec = {"mode": label, "fuse_ms": round(f_ms, 1), "train": tr["greedy"], "unseen_greedy": ho["greedy"], "unseen_bo4": ho["bo"], "core_ppl": round(ppl, 4), "drift_pct": round(drift, 2)}
        fusion_stats.append(rec)
        print(f"  [{label} | {rec['fuse_ms']} ms] Train={rec['train']}/12 | Unseen Greedy={rec['unseen_greedy']}/12, Bo4={rec['unseen_bo4']}/12 | Core Drift={rec['drift_pct']:+.2f}%", flush=True)

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "pristine": {"train": pre_tr["greedy"], "unseen_bo4": pre_ho["bo"], "core_ppl": round(pre_ppl, 4)},
        "nodes": node_stats, "fusions": fusion_stats,
    }
    Path("/tmp/p8_3_3node_orthogonal_hive.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p8_3_3node_orthogonal_hive.json in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

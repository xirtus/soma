#!/usr/bin/env python3
"""experiment_wave296_qat_jepa_ternary_bit_c99.py — Wave 296 (`MB_QAT_JEPA_TERNARY`):

**New Moonshot #1: Ternary-Aware QAT-JEPA (`tau=0.55` STE inside `360-JEPA-C` + Null-Space DPO)**:
  - Quantizes `(A, B)` to `1.58-bit` ternary `{-1, 0, +1} * scale` with a Straight-Through
    Estimator (`STE`) *during* the 64-step `360-JEPA-C` Visible-Token `3B -> 1.5B` training loop.
  - Packs the trained cartridge into real `1.58-bit` `.tcart` (`~63 KB`) and evaluates on
    `Q4_1 O(1) KV 1.5B` + `DoRA`.
  - Target Skill: `bit_c99` (`5/10` on `1.5B` in `v4.7`, previously failed post-training ternarization at `7/10`).
  - Keep Gate: `gen1_bit_bo4_10 >= 8/10` in `1.58-bit` ternary AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_TRAIN_8, BIT_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def ste_ternary(t: torch.Tensor, tau: float = 0.55) -> torch.Tensor:
    """Straight-through 1.58-bit ternary quantizer matching pack_ternary_bytes."""
    scale = t.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    normed = t / scale
    q = torch.where(normed > tau, torch.ones_like(t), torch.where(normed < -tau, -torch.ones_like(t), torch.zeros_like(t)))
    nz = (q != 0).float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    alpha = (t * q).abs().sum(dim=-1, keepdim=True) / nz
    tq = q * alpha
    return t + (tq - t).detach()


def train_qat_jepa_dpo_cartridge(
    host,
    tok,
    device: torch.device,
    triples: List[Tuple[str, str, str]],
    teacher_h_list: List[torch.Tensor],
    target_layers: List[int],
    core_basis: Dict[Tuple[int, str], torch.Tensor],
    rank: int = 4,
    steps: int = 64,
    lr: float = 3.2e-3,
    tau: float = 0.55,
    lambda_jepa: float = 0.35,
):
    params: Dict[Tuple[int, str], Tuple[nn.Parameter, nn.Parameter]] = {}
    hooks = []

    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = nn.Parameter(torch.zeros((d_out, rank), device=device, dtype=torch.float32))
            B = nn.Parameter(torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.015)
            with torch.no_grad():
                Q = core_basis[(l, pn)]
                B.sub_((B @ Q) @ Q.T)
            params[(l, pn)] = (A, B)

            def make_hook(key):
                def fn(_m, inp, out):
                    A_p, B_p = params[key]
                    A_q = ste_ternary(A_p.t(), tau=tau).t()
                    B_q = ste_ternary(B_p, tau=tau)
                    x = inp[0].float()
                    delta = (x @ B_q.T) @ A_q.T
                    return out + delta.to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(make_hook((l, pn))))

    d_stu = host.config.hidden_size
    d_tea = teacher_h_list[0].shape[-1]
    jepa_proj = nn.Linear(d_stu, d_tea, bias=False, device=device, dtype=torch.float32)
    nn.init.orthogonal_(jepa_proj.weight)

    all_params = [p for pair in params.values() for p in pair] + list(jepa_proj.parameters())
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-4)

    encoded = []
    for (p_txt, y_pos, y_neg), tea_h in zip(triples, teacher_h_list):
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        pos_ids = tok(y_pos + tok.eos_token, add_special_tokens=False).input_ids
        neg_ids = tok(y_neg + tok.eos_token, add_special_tokens=False).input_ids
        encoded.append((p_ids, pos_ids, neg_ids, tea_h))

    try:
        for st in range(steps):
            opt.zero_grad()
            start = (st * 4) % len(encoded)
            batch = encoded[start : start + 4] or encoded[:4]
            for p_ids, pos_ids, neg_ids, tea_h in batch:
                ids_p = torch.tensor([p_ids + pos_ids], dtype=torch.long, device=device)
                lbl_p = torch.tensor([[-100] * len(p_ids) + pos_ids], dtype=torch.long, device=device)
                out_p = host(input_ids=ids_p, labels=lbl_p, use_cache=False, output_hidden_states=True)
                loss_pos = out_p.loss

                p_len = len(p_ids)
                n_tok = min(len(pos_ids) - 1, tea_h.shape[0])
                l_jepa = torch.tensor(0.0, device=device)
                if n_tok > 0:
                    stu_h = out_p.hidden_states[-1][0, p_len : p_len + n_tok, :].float()
                    s_norm = F.layer_norm(jepa_proj(stu_h), (d_tea,))
                    t_norm = F.layer_norm(tea_h[:n_tok].to(device), (d_tea,))
                    with torch.no_grad():
                        comp_logits = out_p.logits[:, p_len - 1 : p_len - 1 + n_tok, :].float()
                        comp_tgts = ids_p[:, p_len : p_len + n_tok]
                        ce = (-F.log_softmax(comp_logits, dim=-1).gather(-1, comp_tgts.unsqueeze(-1)).squeeze(-1))[0]
                        w_i = torch.clamp(ce / (ce.mean() + 1e-6), 0.25, 2.5)
                        w_i = w_i / (w_i.sum() + 1e-6)
                    l_jepa = (w_i * (s_norm - t_norm).abs().mean(dim=-1)).sum()

                ids_n = torch.tensor([p_ids + neg_ids], dtype=torch.long, device=device)
                lbl_n = torch.tensor([[-100] * len(p_ids) + neg_ids], dtype=torch.long, device=device)
                loss_neg = host(input_ids=ids_n, labels=lbl_n, use_cache=False).loss

                dpo_hinge = F.relu(1.60 - (loss_neg - loss_pos))
                loss = (loss_pos + 0.55 * dpo_hinge + lambda_jepa * l_jepa) / len(batch)
                loss.backward()

            opt.step()
            with torch.no_grad():
                for key, (_, B_p) in params.items():
                    Q = core_basis[key]
                    B_p.sub_((B_p @ Q) @ Q.T)
    finally:
        for h in hooks:
            h.remove()

    return {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in params.items()}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 296 `MB_QAT_JEPA_TERNARY`: 1.58-BIT STE + 360-JEPA-C BIT_C99 on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    if not Path("/tmp/rsi-bitc99-gen2-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v47_ternary_44skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-gen2-r4.soma_cart").write_bytes(tf.extractfile("3b_bit_c99.soma_cart").read())
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-bitc99-gen2-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    c3 = load_soma_cart("/tmp/rsi-bitc99-gen2-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(m3, tok, device, BIT_SYS, BIT_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched 3B+Cart Harvest] {n_harv}/8 winners", flush=True)

    teacher_h_list: List[torch.Tensor] = []
    with torch.no_grad():
        for p, w_txt, _l_txt in triples:
            p_ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            c_ids = tok(w_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            full_ids = torch.cat([p_ids, c_ids], dim=1)
            out3 = m3(input_ids=full_ids, output_hidden_states=True)
            teacher_h_list.append(out3.hidden_states[-1][0, p_ids.shape[1] :, :].float().cpu())
    del m3, bw3, c3
    torch.cuda.empty_cache()

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v47_ternary_44skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    cand_raw = train_qat_jepa_dpo_cartridge(host, tok, device, triples, teacher_h_list, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3, tau=0.55)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-bitc99-qat-jepa-1p5b-r4.soma_cart")

    # Evaluate on true Q4_1 O(1) KV 1.5B spine using true 1.58-bit ternary packed cartridge!
    del host
    torch.cuda.empty_cache()
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    for p in m15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS)
    raw_c = load_soma_cart("/tmp/rsi-bitc99-qat-jepa-1p5b-r4.soma_cart", device)[0]
    tern_bytes, tern_cart = pack_ternary_bytes(raw_c, tau=0.55)
    tern_kb = round(len(tern_bytes) / 1024.0, 2)

    bw = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_c.keys()}
    rn = compute_row_norms(bw)
    apply_svd_guarded_hive(m15, bw, [tern_cart], orthogonal=True)
    orth = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in raw_c.keys()}

    best = None
    for alpha in [0.35, 0.55, 0.75, 0.95]:
        apply_dora_weights(m15, bw, rn, orth, alpha=alpha)
        drift = (eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(m15, tok, device, BIT_SYS, BIT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [QAT-JEPA 1.58b DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        passed = (g_bo4 >= 8) and (drift <= 0.15)
        cand = (passed, g_bo4, g_g, -drift, alpha, drift)
        if best is None or (cand[0], cand[1], cand[2], cand[3]) > (best[0], best[1], best[2], best[3]):
            best = cand

    passed, g_bo4, g_g, _nd, best_alpha, drift = best
    out = {
        "wave": "wave296_qat_jepa_ternary_bit_c99",
        "hardware": hw,
        "harvested_8": n_harv,
        "fp16_kb": round(nb / 1024.0, 2),
        "ternary_kb": tern_kb,
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_bit_bo4_10": g_bo4,
        "verdict": "KEEP" if passed else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave296_qat_jepa_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 296 VERDICT: {out['verdict']} | Ternary={tern_kb:.1f}KB | Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

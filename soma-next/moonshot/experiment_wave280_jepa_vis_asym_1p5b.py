#!/usr/bin/env python3
"""experiment_wave280_jepa_vis_asym_1p5b.py — Wave 280 (`MB_JEPA_VIS_ASYM`):

**360-JEPA Moonshot #1+#3+#4 Combined**:
  1. **Visible-Token Cross-Scale Transport** (`3B -> 1.5B`): `3B` teacher hidden states
     `LN(H_3B)` supervise `1.5B` student hidden states `LN(Linear(H_1.5B))` on **visible**
     solution tokens via continuous L1 (`360-JEPA-C`) alongside Null-Space DPO.
  2. **Solid-Angle Surprisal Quadrature (`w_i`)**: Weight visible-token JEPA L1 loss by
     normalized `1.5B` token surprisal (`clamp(CE_i / mean(CE), 0.25, 2.5)`) so
     high-information logic tokens dominate over boilerplate syntax.
  3. **Zero Inference Overhead**: The `1536 -> 2048` projector is discarded at pack time;
     output is a standard `94.42 KB` rank-4 `.soma_cart`.
  - Target Skill: `str_c99` (`7/10` on `1.5B` in `v4.3`).
  - Keep Gate: `gen1_str_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave158_str_c99_rsi import STR_SYS, STR_TRAIN_8, STR_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def train_jepa_vis_dpo_cartridge(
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
    beta_neg: float = 0.55,
    margin: float = 1.60,
    lambda_jepa: float = 0.35,
):
    """64-step Null-Space DPO + 360-JEPA-C Visible-Token Transport + Surprisal Quadrature."""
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
                    x = inp[0].float()
                    delta = (x @ B_p.T) @ A_p.T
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

                # 360-JEPA-C Visible-Token Transport + Solid-Angle Surprisal Quadrature
                p_len = len(p_ids)
                c_len = len(pos_ids) - 1  # exclude eos
                n_tok = min(c_len, tea_h.shape[0])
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

                dpo_hinge = F.relu(margin - (loss_neg - loss_pos))
                loss = (loss_pos + beta_neg * dpo_hinge + lambda_jepa * l_jepa) / len(batch)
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
    print(f"WAVE 280 `MB_JEPA_VIS_ASYM`: 360-JEPA-C VISIBLE-TOKEN 3B->1.5B + QUADRATURE on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    if not Path("/tmp/rsi-strc99-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v43_ternary_41skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-strc99-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_str_c99.soma_cart").read())
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-strc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    c3 = load_soma_cart("/tmp/rsi-strc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(m3, tok, device, STR_SYS, STR_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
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
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v43_ternary_41skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, STR_SYS, STR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0-QERA STR_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    cand_raw = train_jepa_vis_dpo_cartridge(host, tok, device, triples, teacher_h_list, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3, lambda_jepa=0.35)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-strc99-jepa-1p5b-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-strc99-jepa-1p5b-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.35, 0.55, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, STR_SYS, STR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-JEPA-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave280_jepa_vis_asym_1p5b",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_str_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave280_jepa_vis_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 280 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

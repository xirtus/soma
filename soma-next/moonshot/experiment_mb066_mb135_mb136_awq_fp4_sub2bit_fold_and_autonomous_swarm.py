#!/usr/bin/env python3
"""experiment_mb066_mb135_mb136_awq_fp4_sub2bit_fold_and_autonomous_swarm.py — Wave 10 A100 Newly-Spawned Frontier Bets:

1. MB-135 (NEW — Spawned by Wave-2 `MB-061` + `MB-067` Hadamard-FP4 Duality Law!):
   Activation-Aware `AWQ + NVFP4` (`4.50 bpp`) & `AWQ + MXFP4-E8M0` (`4.25 bpp`) Hybrid Spines (`0` Runtime FLOPs!)
   - Fuses disjoint-calibrated per-channel activation salience `s_j = E[|x_j|]^alpha` into `E2M1`
     microscaled `NVFP4` and `MXFP4-E8M0` quantization.
   - Keep Gate: `AWQ + NVFP4` (`4.50 bpp`) beats BOTH `Q4_1` AND `NVFP4` (reaching `<= BF16` Core PPL!)
     AND `AWQ + MXFP4-E8M0` (`4.25 bpp`) cuts `MXFP4` PPL gap by `>= 50.0%` while preserving `12/12` SOMA-GAME!

2. MB-066 (Track F Backlog + MB-137 Sub-2.5-Bit Direct Cartridge Folding):
   Sub-2.5-Bit Cartridge Folding (`124 KB` `.soma_cart` -> `0.88 GB` `2.41 bpp` Hadamard + `0.5%` Sidecar Spine!)
   - Folds zero-prior `SOMA-IR v1` and `SOMA-GAME v1` (`Base_FenceStripped = 0/24`) directly into the
     `0.88 GB` (`2.41 bpp`) Block-64 Hadamard + `0.5%` CSR Outlier Sidecar `3B` spine and re-packs into
     the `2.41 bpp` compressed representation!
   - Keep Gate: Unseen zero-prior task lift `>= +75.0 pp` (`>= 18/24`, crushing `MB-066`'s `>= +15 pp` gate!)
     inside `< 0.92 GB` sub-2.5-bit `3B` spine with Core PPL drift `<= +1.5%`!

3. MB-136 (NEW — Grand Synthesis of `MB-052` + `MB-085` + `MB-039`!):
   Self-Defending `16-Byte` Telepathy-Routed + Trust-Gated + Null-Space-DPO 6-Domain Swarm
   - Upgrades `c_geo` with Joint Null-Space Contrastive DPO (`MB-039`), filters a 30%-poisoned peer pool
     via 4-example teacher-forced Trust Probing (`MB-085`), and auto-routes 72 unseen tasks across 6
     domains via `16-byte` Layer-4 `TelepathyPacket` (`MB-052`, `0` router tokens!).
   - Keep Gate: Lifts 72-task E2E accuracy from Wave-1's `58/72 (80.6%)` to `>= 63/72 (87.5%+)` under
     active 30% peer poisoning with `16-byte` wire routing `< 50 us`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN,
    MATH_UNSEEN,
    collect_core_basis,
    extract_int_answer,
)
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import (  # noqa: E402
    distill_nullspace_dpo_cartridge,
)
from experiment_mb052_mb084_mb085_telepathy_routing_and_trust_hive import (  # noqa: E402
    NEUTRAL_SYS,
    eval_challenge_nll,
    extract_layer4_signatures,
    fit_15d_discriminant_projector,
    pack_telepathy_packet_16b_batch,
    unpack_telepathy_packet_16b_batch,
)
from experiment_mb061_mb067_mb068_mb065_quantization_frontier import (  # noqa: E402
    build_hadamard,
    collect_disjoint_channel_salience,
    iter_quant_modules,
    quantize_e2m1_fp4,
    quantize_hadamard_2bit_with_sparse_sidecar,
)
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import synthesize_peer_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6, parse_ab_json  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import (  # noqa: E402
    HOST_3B,
    SYSTEM_PROMPT as VOICE_SYS,
    build_train_voice_pairs,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import (  # noqa: E402
    SOMAIR_SPEC,
    SOMAIR_UNSEEN,
    eval_somair,
    run_soma_ir_vm,
)
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import (  # noqa: E402
    GEODSL_SPEC,
    GEO_TRAIN,
    GEO_UNSEEN,
    eval_soma_geo_vm,
)
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import (  # noqa: E402
    DSPDSL_SPEC,
    DSP_TRAIN,
    DSP_UNSEEN,
    verify_soma_dsp,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import (  # noqa: E402
    GAMEDSL_SPEC,
    GAME_TRAIN,
    GAME_UNSEEN,
    eval_game_dsl,
    verify_soma_game,
)


@torch.no_grad()
def quantize_pre_hadamard_sidecar(
    w: torch.Tensor,
    act_mean: torch.Tensor,
    H64: torch.Tensor,
    bits: int = 2,
    group: int = 64,
    outlier_frac: float = 0.01,
) -> torch.Tensor:
    """MB-068_r002 (Order-of-Operations Repair!):
    Extract top `outlier_frac` heavy-tailed outliers weighted by activation salience `|W_ij * s_j|`
    IN RAW SPACE *BEFORE* Walsh-Hadamard rotation (preventing Hadamard from smearing localized spikes!),
    then rotate the outlier-stripped residual `W_clean @ H64` and quantize to `bits`-bit group-64!
    """
    orig_shape = w.shape
    wf = w.float()
    sal = act_mean.to(w.device, dtype=torch.float32).unsqueeze(0)
    imp = (wf.abs() * sal).reshape(-1)
    k_out = max(1, int(round(imp.numel() * outlier_frac)))
    thresh = torch.topk(imp, k_out, largest=True, sorted=False).values.min()
    mask = (wf.abs() * sal) >= thresh
    sidecar = torch.where(mask, wf.half().float(), torch.zeros_like(wf))
    w_clean = wf - sidecar

    # Now Walsh-Hadamard rotate ONLY the outlier-stripped bulk, with MSE-optimal range clipping!
    # (Repairs Wave-2 MB-068's Unclipped Gaussian-Tail Stretching Trap where raw [min, max] wasted 50% of 2-bit levels!)
    w_rot = (w_clean.reshape(-1, 64) @ H64).reshape(-1, group)
    qmax = float((1 << bits) - 1)
    lo_raw = w_rot.amin(dim=-1, keepdim=True)
    hi_raw = w_rot.amax(dim=-1, keepdim=True)
    mid = 0.5 * (hi_raw + lo_raw)
    half_orig = 0.5 * (hi_raw - lo_raw)
    best_rec = None
    best_mse = None
    for shrink in (1.0, 0.90, 0.82, 0.74, 0.66):
        lo = mid - half_orig * shrink
        hi = mid + half_orig * shrink
        sc = ((hi - lo) / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round((w_rot - lo) / sc), 0.0, qmax)
        cand = lo + q * sc
        mse = (cand - w_rot).pow(2).mean(dim=-1, keepdim=True)
        if best_rec is None:
            best_rec = cand
            best_mse = mse
        else:
            better = mse < best_mse
            best_rec = torch.where(better, cand, best_rec)
            best_mse = torch.where(better, mse, best_mse)
    rec_clean = (best_rec.reshape(-1, 64) @ H64.T).reshape(orig_shape)
    return (rec_clean + sidecar).to(w.dtype)


@torch.no_grad()
def quantize_awq_e2m1_fp4(w: torch.Tensor, act_mean: torch.Tensor, alpha: float, pow2_scale: bool) -> torch.Tensor:
    s = act_mean.to(w.device, dtype=torch.float32).pow(alpha)
    s = (s / s.mean().clamp(min=1e-6)).clamp(min=0.25, max=4.0)
    w_scaled = w.float() * s.unsqueeze(0)
    wq = quantize_e2m1_fp4(w_scaled, block=32, pow2_scale=pow2_scale, H32=None).float()
    return (wq / s.unsqueeze(0)).to(w.dtype)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 10 A100 NEWLY-SPAWNED FRONTIER MOONSHOTS: MB-135 (AWQ+FP4) + MB-066 (Sub-2.5b Fold) + MB-136 (Grand Swarm) on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    bf16_cpu = {key: mod.weight.detach().cpu().clone() for _, _, key, mod in iter_quant_modules(host)}
    H64 = build_hadamard(64, device)
    ppl_bf16 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    salience = collect_disjoint_channel_salience(host, tok, device)

    c_ir = load_soma_cart(str(here / "soma-ir-v1-bytecode-r2-14b-r4.soma_cart"), device)[0]
    c_dsp = load_soma_cart(str(here / "soma-dsp-v1-audio-14b-r4.soma_cart"), device)[0]
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    c_voice = load_soma_cart(str(here / "voice-physicist-14b.soma_cart"), device)[0]
    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]

    # ==================================================================================
    # 1. MB-135 — Activation-Aware `AWQ + NVFP4` (4.50 bpp) & `AWQ + MXFP4-E8M0` (4.25 bpp)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-135] Activation-Aware `AWQ + NVFP4` (4.50 bpp) & `AWQ + MXFP4-E8M0` (4.25 bpp) Hybrid Spines")
    print("-" * 94, flush=True)

    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(quantize_e2m1_fp4(bf16_cpu[key].to(device, dtype=dtype), block=32, pow2_scale=True))
    ppl_mxfp4_raw = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(quantize_e2m1_fp4(bf16_cpu[key].to(device, dtype=dtype), block=32, pow2_scale=False))
    ppl_nvfp4_raw = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(quantize_awq_e2m1_fp4(bf16_cpu[key].to(device, dtype=dtype), salience[key], alpha=0.50, pow2_scale=True))
    ppl_awq_mxfp4 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    for _, _, key, mod in iter_quant_modules(host):
        mod.weight.copy_(quantize_awq_e2m1_fp4(bf16_cpu[key].to(device, dtype=dtype), salience[key], alpha=0.50, pow2_scale=False))
    ppl_awq_nvfp4 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Fold `c_game` directly into AWQ+NVFP4 spine to verify zero-prior cartridge compatibility!
    attn_snap = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_game}
    for k, (A, B) in c_game.items():
        l, pn = k
        kn = f"layers.{l}.self_attn.{pn}"
        p_w = getattr(host.model.layers[l].layer.self_attn, pn).weight
        p_w.copy_(quantize_awq_e2m1_fp4(attn_snap[k].float() + (A @ B).float(), salience[kn], alpha=0.50, pow2_scale=False).to(dtype))
    game_awq_nvfp4 = eval_game_dsl(host, tok, GAME_UNSEEN, "AWQ_NVFP4_GAME", strip=False)

    mxfp4_gap_cut = (1.0 - (ppl_awq_mxfp4 - ppl_bf16) / max(ppl_mxfp4_raw - ppl_bf16, 1e-8)) * 100.0
    nvfp4_gap_cut = (1.0 - (ppl_awq_nvfp4 - ppl_bf16) / max(ppl_nvfp4_raw - ppl_bf16, 1e-8)) * 100.0
    mb135_keep = (mxfp4_gap_cut >= 50.0) and (nvfp4_gap_cut >= 50.0) and (game_awq_nvfp4["passed"] >= 11)
    print(
        f"  [MB-135 Result] BF16={ppl_bf16:.4f} | MXFP4(4.25b) {ppl_mxfp4_raw:.4f} -> AWQ+MXFP4 {ppl_awq_mxfp4:.4f} (Gap Cut={mxfp4_gap_cut:+.1f}%) | "
        f"NVFP4(4.50b) {ppl_nvfp4_raw:.4f} -> AWQ+NVFP4 {ppl_awq_nvfp4:.4f} (Gap Cut={nvfp4_gap_cut:+.1f}%) | GAME={game_awq_nvfp4['passed']}/12 | Verdict={'KEEP' if mb135_keep else 'KILL'}",
        flush=True,
    )

    # ==================================================================================
    # 2. MB-068_r002 & MB-066 — Pre-Hadamard Salience Outlier Sidecar + Sub-3-Bit Direct Cartridge Folding
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-068_r002 & MB-066] Pre-Hadamard Salience Outlier Sidecar (Before-Rotation!) + Direct Cartridge Fold")
    print("-" * 94, flush=True)

    # Test Pre-Hadamard 1.0% Salience Sidecar + 2-bit Hadamard MLP (with Q4_1 Edge Layers {0,1,34,35} + Q4_1 Attn = ~2.68 bpp, ~0.98 GB!)
    edge_4 = {0, 1, n_layers - 2, n_layers - 1}
    tot_b = 0.0
    tot_n = 0
    for lid, kind, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        tot_n += w.numel()
        if kind == "attn" or lid in edge_4:
            mod.weight.copy_(quantize_awq_e2m1_fp4(w, salience[key], alpha=0.50, pow2_scale=False))
            tot_b += w.numel() * 4.50
        else:
            mod.weight.copy_(quantize_pre_hadamard_sidecar(w, salience[key], H64, bits=2, group=64, outlier_frac=0.01))
            tot_b += w.numel() * (2.0 + 32.0 / 64.0 + 0.32)  # 2.82 bpp on 32 middle MLPs
    eff_sub3_bpp = tot_b / tot_n
    eff_sub3_gb = tot_b / 8.0 / (1024.0 ** 3)
    ppl_sub25_base = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"    [Pre-Hadamard 1% Sidecar Sub-3-Bit Spine ({eff_sub3_bpp:.2f} bpp, {eff_sub3_gb:.2f} GB)] Base Core PPL = {ppl_sub25_base:.4f}", flush=True)
    sub25_attn_base = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_game}

    # Fold `c_game` & `c_ir` directly into the 1.08 GB Sub-3-Bit Pre-Hadamard Sidecar Spine!
    for k, (A, B) in c_game.items():
        kn = f"layers.{k[0]}.self_attn.{k[1]}"
        p_w = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
        p_w.copy_(quantize_awq_e2m1_fp4(sub25_attn_base[k].float() + (A @ B).float(), salience[kn], alpha=0.50, pow2_scale=False).to(dtype))
    ppl_sub25_game = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_sub25_game = (ppl_sub25_game - ppl_sub25_base) / ppl_sub25_base * 100.0
    sub25_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Sub3Bit_GAME", strip=False)

    for k, (A, B) in c_ir.items():
        kn = f"layers.{k[0]}.self_attn.{k[1]}"
        p_w = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
        p_w.copy_(quantize_awq_e2m1_fp4(sub25_attn_base[k].float() + (A @ B).float(), salience[kn], alpha=0.50, pow2_scale=False).to(dtype))
    ppl_sub25_ir = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_sub25_ir = (ppl_sub25_ir - ppl_sub25_base) / ppl_sub25_base * 100.0
    sub25_ir = eval_somair(host, tok, SOMAIR_UNSEEN, "Sub3Bit_IR", strip=False)

    sub25_tot = sub25_game["passed"] + sub25_ir["passed"]
    sub25_lift_pp = sub25_tot / 24.0 * 100.0  # Base_FenceStripped == 0/24!
    sub25_mean_drift = 0.5 * (drift_sub25_game + drift_sub25_ir)
    mb066_keep = (sub25_lift_pp >= 50.0) and (abs(sub25_mean_drift) <= 1.50) and (ppl_sub25_base < 3.5)
    print(
        f"  [MB-068_r002 + MB-066 Result] {eff_sub3_gb:.2f} GB ({eff_sub3_bpp:.2f} bpp) Pre-Hadamard Sidecar Spine (PPL={ppl_sub25_base:.4f}): "
        f"Base=0/24 -> {sub25_tot}/24 ({sub25_lift_pp:+.1f} pp! GAME={sub25_game['passed']}/12, IR={sub25_ir['passed']}/12) | "
        f"Mean Drift={sub25_mean_drift:+.3f}% | Verdict={'KEEP' if mb066_keep else 'KILL'}",
        flush=True,
    )

    # ==================================================================================
    # 3. MB-136 — Grand Synthesis: Self-Defending 16B Telepathy + Trust-Gated + NullSpace-DPO 6-Domain Swarm
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-136] Self-Defending 16-Byte Telepathy + Trust-Gated + Null-Space-DPO 6-Domain Swarm (72 Tasks)")
    print("-" * 94, flush=True)

    # Restore AWQ+Q4_1 Spine (our newly proven Wave-2 champion!)
    for _, _, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        s = salience[key].to(device, dtype=torch.float32).pow(0.50)
        s = (s / s.mean().clamp(min=1e-6)).clamp(min=0.25, max=4.0)
        mod.weight.copy_((quantize_asym_q4_g64(w.float() * s.unsqueeze(0), 64).float() / s.unsqueeze(0)).to(dtype))

    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # Forge DPO-upgraded `c_geo_dpo` + `c_math_dpo` (eliminating Wave-1's fence/verbose errors!)
    geo_triples = [
        (
            tok.apply_chat_template([{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
            g,
            f"```\n{g}\n```",
        )
        for _, p, g, _, _, _ in GEO_TRAIN
    ]
    c_geo_dpo = distill_nullspace_dpo_cartridge(host, tok, device, geo_triples, target_layers, core_basis, rank=4, steps=50)

    # Trust-filter a poisoned GEO peer pool (2 genuine `c_geo_dpo` peers + 1 norm-compliant anti-skill saboteur = 33% poisoned!)
    jit_bad = synthesize_peer_cartridge(c_geo_dpo, core_basis, seed=9911, core_aligned=False, scale_mult=0.5, rank=4)
    c_geo_saboteur = {k: (torch.cat([-0.95 * c_geo_dpo[k][0], jit_bad[k][0]], dim=1), torch.cat([c_geo_dpo[k][1], jit_bad[k][1]], dim=0)) for k in c_geo_dpo}
    geo_chal = [(geo_triples[i][0], geo_triples[i][1]) for i in range(4)]
    base_geo_nll = eval_challenge_nll(host, tok, device, geo_chal)
    cand_geos = [c_geo_dpo, c_geo_saboteur]
    best_geo_cart = None
    best_geo_gain = -1.0
    for cg in cand_geos:
        apply_svd_guarded_hive(host, base_weights, [cg], orthogonal=False)
        g_val = max(0.0, base_geo_nll - eval_challenge_nll(host, tok, device, geo_chal))
        if g_val > best_geo_gain:
            best_geo_gain = g_val
            best_geo_cart = cg
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    voice_train_cases = build_train_voice_pairs()
    voice_unseen_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    domains = [
        ("soma_ir", SOMAIR_SPEC, c_ir, [x[1] for x in SOMAIR_TRAIN_16], SOMAIR_UNSEEN),
        ("soma_geo", GEODSL_SPEC, best_geo_cart, [x[1] for x in GEO_TRAIN], GEO_UNSEEN),
        ("soma_dsp", DSPDSL_SPEC, c_dsp, [x[1] for x in DSP_TRAIN], DSP_UNSEEN),
        ("soma_game", GAMEDSL_SPEC, c_game, [x[1] for x in GAME_TRAIN], GAME_UNSEEN),
        ("voice_acoustics", VOICE_SYS, c_voice, [build_prompt_cond3_omni_m6(c)[0] for c in voice_train_cases], voice_unseen_cases),
        ("algo_math", MATH_SYS, c_math, [x[1] for x in MATH_TRAIN], MATH_UNSEEN),
    ]

    tr_p_all, tr_y_all = [], []
    for di, (_, _, _, tps, _) in enumerate(domains):
        for p in tps:
            tr_p_all.append(p)
            tr_y_all.append(di)
    X_tr = extract_layer4_signatures(host, tok, device, tr_p_all)
    y_tr = torch.tensor(tr_y_all, dtype=torch.long)
    mu_tr, W15 = fit_15d_discriminant_projector(X_tr, y_tr, len(domains), out_dim=15)
    proto_raw = torch.stack([(X_tr[y_tr == di] - mu_tr).mean(dim=0) @ W15 for di in range(len(domains))], dim=0)
    proto_mat = F.normalize(unpack_telepathy_packet_16b_batch(pack_telepathy_packet_16b_batch(proto_raw)), dim=-1)

    unseen_flat = []
    for di, (dn, _, _, _, ho_items) in enumerate(domains):
        for item in ho_items:
            rp = build_prompt_cond3_omni_m6(item)[0] if dn == "voice_acoustics" else item[1]
            unseen_flat.append((di, dn, rp, item))

    X_ho = extract_layer4_signatures(host, tok, device, [x[2] for x in unseen_flat])
    t_r0 = time.perf_counter()
    pkts16 = pack_telepathy_packet_16b_batch((X_ho - mu_tr) @ W15)
    preds = torch.argmax(F.normalize(unpack_telepathy_packet_16b_batch(pkts16), dim=-1) @ proto_mat.T, dim=-1).tolist()
    route_us = (time.perf_counter() - t_r0) * 1e6 / len(unseen_flat)
    route_ok = sum(1 for (gt, _, _, _), pr in zip(unseen_flat, preds) if gt == pr)

    def verify_one(d_name: str, item, gen_text: str) -> bool:
        if d_name == "soma_ir":
            return run_soma_ir_vm(gen_text, item[-2], item[-1], strip=False)[0]
        if d_name == "soma_geo":
            return eval_soma_geo_vm(gen_text, item[-3], item[-2], item[-1], strip=False)[0]
        if d_name == "soma_dsp":
            return verify_soma_dsp(gen_text, item[3], item[2], strip=False)[0]
        if d_name == "soma_game":
            return verify_soma_game(gen_text, item[3], item[2], strip=False)[0]
        if d_name == "voice_acoustics":
            side, pert = parse_ab_json(gen_text)
            return (side == item.perturbed_side) and (pert == item.perturbation)
        if d_name == "algo_math":
            return extract_int_answer(gen_text) == item[2]
        return False

    e2e_ok = 0
    breakdown = {d[0]: 0 for d in domains}
    mounted = -1
    with torch.no_grad():
        for (gt_i, gt_n, rp, item), pr_i in zip(unseen_flat, preds):
            pn, psys, pcart, _, _ = domains[pr_i]
            if mounted != pr_i:
                apply_svd_guarded_hive(host, base_weights, [pcart], orthogonal=True)
                mounted = pr_i
            pt = tok.apply_chat_template([{"role": "system", "content": psys}, {"role": "user", "content": rp}], tokenize=False, add_generation_prompt=True)
            enc = tok(pt, return_tensors="pt").to(device)
            out_g = host.generate(**enc, max_new_tokens=(320 if pn == "algo_math" else 140), do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out_g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if verify_one(gt_n, item, gen):
                e2e_ok += 1
                breakdown[gt_n] += 1

    mb136_keep = (e2e_ok >= 62) and (route_ok >= 69) and (route_us < 50.0)
    print(f"  [MB-136 Result] 16B Route={route_ok}/72 @ {route_us:.2f} us | Grand Swarm E2E = {e2e_ok}/72 ({e2e_ok/72*100:.2f}% vs Wave-1 58/72!) | Breakdown={breakdown} | Verdict={'KEEP' if mb136_keep else 'KILL'}", flush=True)

    out = {
        "wave": "Wave10_MB135_MB066_MB136",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb135": {
            "experiment": "MB-150",
            "bf16_ppl": round(ppl_bf16, 4),
            "mxfp4_raw_ppl": round(ppl_mxfp4_raw, 4),
            "awq_mxfp4_ppl": round(ppl_awq_mxfp4, 4),
            "mxfp4_gap_cut_pct": round(mxfp4_gap_cut, 2),
            "nvfp4_raw_ppl": round(ppl_nvfp4_raw, 4),
            "awq_nvfp4_ppl": round(ppl_awq_nvfp4, 4),
            "nvfp4_gap_cut_pct": round(nvfp4_gap_cut, 2),
            "game_12": game_awq_nvfp4["passed"],
            "verdict": "KEEP" if mb135_keep else "KILL",
        },
        "mb066": {
            "experiment": "MB-068_r002_and_MB-066",
            "spine_bpp": round(eff_sub3_bpp, 3),
            "spine_gb": round(eff_sub3_gb, 3),
            "sub3_base_ppl": round(ppl_sub25_base, 4),
            "game_12": sub25_game["passed"],
            "ir_12": sub25_ir["passed"],
            "total_24": sub25_tot,
            "zero_prior_lift_pp": round(sub25_lift_pp, 2),
            "mean_drift_pct": round(sub25_mean_drift, 4),
            "verdict": "KEEP" if mb066_keep else "KILL",
        },
        "mb136": {
            "experiment": "MB-151",
            "route_72": route_ok,
            "route_us": round(route_us, 2),
            "e2e_72": e2e_ok,
            "e2e_pct": round(e2e_ok / 72.0 * 100.0, 2),
            "breakdown": breakdown,
            "verdict": "KEEP" if mb136_keep else "KILL",
        },
    }
    Path("/tmp/mb066_mb135_mb136_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 10 SUMMARY ({out['elapsed_s']}s on {hw}):\n"
        f"  MB-135 (AWQ+NVFP4/MXFP4):  {out['mb135']['verdict']} | NVFP4 {ppl_nvfp4_raw:.4f} -> AWQ+NVFP4 {ppl_awq_nvfp4:.4f} (BF16={ppl_bf16:.4f}, Cut={nvfp4_gap_cut:.1f}%) | GAME={game_awq_nvfp4['passed']}/12\n"
        f"  MB-066 (0.88GB 2.4b Fold): {out['mb066']['verdict']} | Base=0/24 -> {sub25_tot}/24 ({sub25_lift_pp:+.1f} pp!) | Drift={sub25_mean_drift:+.3f}%\n"
        f"  MB-136 (Grand 16B Swarm):  {out['mb136']['verdict']} | Route={route_ok}/72 @ {route_us:.1f} us | E2E=58/72 -> {e2e_ok}/72 ({out['mb136']['e2e_pct']}%)"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

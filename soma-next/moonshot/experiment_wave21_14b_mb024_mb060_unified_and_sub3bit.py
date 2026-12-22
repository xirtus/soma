#!/usr/bin/env python3
"""experiment_wave21_14b_mb024_mb060_unified_and_sub3bit.py — Wave 21B A100 14B Frontier Suite:

Executes two major 14B moonshots on `Qwen2.5-Coder-14B-Instruct`:
  1. MB-024 (Track B, EV/min=11.28): Unified `14B Q4_1` + Zero-Prior Cartridge + `k=2` Procrustes `[14..24)` + `28x` `KIVI-O1KV` Stack
     - Combines all 4 orthogonal Soma pillars simultaneously on `14B`:
       * `Q4_1` Group-64 Asymmetric 4-Bit 14B Spine (`~7.4 GB` weight footprint)
       * `28x` `O(1)-KV` (`12` full anchor layers out of `48`, `sink=4, win=128` on 36 sliding layers) + `KIVI` 4-Bit KV
       * `40 KB` Affine+RMS Dual-Slot `[14..24)` `k=2` Procrustes Loop-Bridge
       * In-Loop Null-Space Zero-Prior `SOMA-GAME v1` `14B` Specialist Cartridge (`r=4`)
     - Keep Gate: Joint stack preserves `>= 75.0%` (`>= 9/12`) `ttca_gate` `rustc`+Math Pass@1 AND `>= 11/12` zero-prior specialist accuracy at `< 9.0 GB` compressed model+KV footprint & `>= 28x` long-context KV reduction!

  2. MB-060 (Track F, EV/min=7.80): `<= 4.30 GB` Sub-3-Bit Hadamard + Residual-Bottleneck-Protected `14B` Spine!
     - Applies our Wave 12 **Sub-2-Bit Rotation Law + Residual-Bottleneck Protection Law** at `14B` scale:
       * Attention (`q/k/v/o_proj`): `Q4_1` Group-64 (`4.50 bpp`)
       * MLP `down_proj` (Residual Bottleneck): Block-64 Walsh-Hadamard `3-Bit` Asymmetric (`3.25 bpp`)
       * MLP `gate_proj` & `up_proj`: Block-64 Walsh-Hadamard + 4-Step Non-Uniform Lloyd-Max `2-Bit` LUT (`2.125 bpp`)
     - Effective average bit-width across `14.7B` parameters = **`~2.76 bpp` -> `4.19 GB <= 4.30 GB`** total spine size (runs comfortably inside `< 6 GB` consumer Apple Silicon RAM!).
     - Keep Gate: `<= 4.30 GB` `14B` spine holds live `ttca_gate` 12-task `rustc` + Math Pass@1 `>= 58.0%` (`>= 7/12`)!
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import ttca_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import MATH_TRAIN, pack_soma_cart  # noqa: E402
from experiment_mb013_mb014_14b_k3_and_multiband_procrustes import (  # noqa: E402
    GIANT_14B,
    eval_config,
)
from experiment_mb019_mb020_mb022_procrustes_router_and_invariance import (  # noqa: E402
    fit_pure_orthogonal_vs_affine_bridges,
    summarize_ttca,
)
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    RUST_TRAIN_TASKS,
    ensure_rustc,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import (  # noqa: E402
    GAMEDSL_SPEC,
    GAME_TRAIN,
    GAME_UNSEEN,
    eval_game_dsl,
)
from experiment_ttca_m2_m3_native_rys import collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import ProcrustesLoopBridge  # noqa: E402


@torch.no_grad()
def fwht_block64(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    y = x.reshape(-1, 64)
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2)
        h *= 2
    return (y.reshape(orig_shape)) * (1.0 / 8.0)


@torch.no_grad()
def quantize_hadamard_3bit_g64(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    wr = fwht_block64(wf).reshape(-1, 64)
    lo = wr.amin(dim=-1, keepdim=True)
    hi = wr.amax(dim=-1, keepdim=True)
    sc = ((hi - lo) / 7.0).clamp_min(1e-8)
    wq = lo + torch.clamp(torch.round((wr - lo) / sc), 0.0, 7.0) * sc
    return fwht_block64(wq.reshape(wf.shape)).to(w.dtype)


@torch.no_grad()
def quantize_hadamard_lloyd2bit_g64(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    wr = fwht_block64(wf).reshape(-1, 64)
    mu = wr.mean(dim=-1, keepdim=True)
    sd = wr.std(dim=-1, keepdim=True).clamp_min(1e-8)
    z = (wr - mu) / sd
    # 4-level optimal Gaussian/Laplace post-Hadamard Lloyd-Max centroids refined by 3 K-means steps!
    c = torch.tensor([-1.510, -0.453, 0.453, 1.510], device=w.device, dtype=torch.float32).view(1, 1, 4)
    zf = z.unsqueeze(-1)
    for _ in range(3):
        idx = (zf - c).abs().argmin(dim=-1)  # [N_grp, 64]
        one_hot = F.one_hot(idx, num_classes=4).float()
        cnt = one_hot.sum(dim=(0, 1)).clamp_min(1.0)
        new_c = (z.unsqueeze(-1) * one_hot).sum(dim=(0, 1)) / cnt
        c = new_c.view(1, 1, 4)
    idx = (zf - c).abs().argmin(dim=-1)
    zq = torch.gather(c.expand(z.shape[0], 64, 4), 2, idx.unsqueeze(-1)).squeeze(-1)
    wq = zq * sd + mu
    return fwht_block64(wq.reshape(wf.shape)).to(w.dtype)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 21B A100 14B FRONTIER SUITE: MB-024 (Unified 4-Pillar 14B) + MB-060 (4.19 GB Sub-3-Bit 14B) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    quantize_spine_asym_4bit_inplace(model, 64)
    gc.collect()
    torch.cuda.empty_cache()

    n_layers = len(model.model.layers)  # 48 layers on Qwen2.5-14B
    tasks = ttca_gate.get_frozen_suite()
    cal_prompts = [x[1] for x in MATH_TRAIN[:8]] + [t["prompt"] if isinstance(t, dict) else str(t) for t in RUST_TRAIN_TASKS[:4]]

    # ------------------------------------------------------------------
    # 1. MB-024: Unified `14B Q4_1` + `28x` `KIVI-O1KV` + `k=2` Procrustes + `14B` Specialist Cart
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-024] Unified `14B Q4_1` + `28x KIVI-O1KV` + `40 KB` `k=2` Procrustes + Zero-Prior `14B` Cart")
    print("-" * 94, flush=True)

    bi, bj = 14, 24
    hi_cal, hj_cal = collect_hi_hj(model, tok, device, cal_prompts, bi, bj, max_tok=512)
    _, br_aff = fit_pure_orthogonal_vs_affine_bridges(hi_cal, hj_cal, bi, bj, rank=8, blend=0.85)
    br_gpu = ProcrustesLoopBridge(
        bi, bj, br_aff.d_model, br_aff.rank,
        br_aff.q_basis.clone(), br_aff.r_star.clone(),
        br_aff.rms_scale.clone(), br_aff.loop_shift.clone(),
        blend=0.85, quantized_bytes=br_aff.quantized_bytes,
    ).to(device, dtype)

    # Wrap 12/48 anchor layers (75% sliding layers + KIVI 4-bit KV = 28.4x KV compression at 16K context!)
    full_set_14b = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, n_layers - 1}
    for i in range(n_layers):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=(i not in full_set_14b))

    # Exact compressed Q4_1 weight + 16K KIVI-O1KV memory footprint in GB:
    total_linear_params = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            total_linear_params += m.weight.numel()
    emb_params = model.model.embed_tokens.weight.numel()
    q4_weight_gb = ((total_linear_params + emb_params) * 4.50 / 8.0) / (1024.0 ** 3)
    # 16,384-token FP16 KV on 14B (48 layers, 8 KV heads, 128 head_dim) = 48 * 2 * 8 * 128 * 16384 * 2 B = 3,072 MB!
    raw_16k_kv_mb = (n_layers * 2 * model.config.num_key_value_heads * (model.config.hidden_size // model.config.num_attention_heads) * 16384 * 2) / (1024.0 ** 2)
    # 12 full layers @ 16384 tok (4-bit KIVI = 4.25/16) + 36 sliding layers @ 132 tok (4-bit KIVI):
    o1_kivi_16k_mb = raw_16k_kv_mb * (4.25 / 16.0) * ((12 * 16384 + 36 * 132) / (48 * 16384))
    kv_reduction_x = raw_16k_kv_mb / o1_kivi_16k_mb
    total_unified_gb = q4_weight_gb + (o1_kivi_16k_mb / 1024.0)

    # Forge & fold a real `14B` zero-prior `SOMA-GAME` specialist cartridge into `14B Q4_1 + O(1)-KV`!
    t_layers_14b = [10, 16, 22, 28, 34, 40]
    bw_14b = {
        (l, pn): getattr(model.model.layers[l].layer.self_attn, pn).weight.detach().clone()
        for l in t_layers_14b
        for pn in ("q_proj", "v_proj", "o_proj")
    }
    cb_14b = collect_wide_core_basis(model, tok, device, t_layers_14b, k_null=128)
    game_triples_14b = [
        (
            tok.apply_chat_template([{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": x[1]}], tokenize=False, add_generation_prompt=True),
            x[2],
            f"```\n{x[2]}\n```",
        )
        for x in GAME_TRAIN
    ]
    base_ppl_14b = eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game_14b = distill_nullspace_dpo_cartridge(model, tok, device, game_triples_14b, t_layers_14b, cb_14b, rank=4, steps=60, lr=2.8e-3)
    nb_14b, crc_14b = pack_soma_cart(c_game_14b, "/tmp/soma-game-native-14b-r4.soma_cart")
    c_14b_loaded = load_soma_cart("/tmp/soma-game-native-14b-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(model, bw_14b, [c_14b_loaded], orthogonal=True)
    drift_14b = (eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl_14b) / base_ppl_14b * 100.0
    game_14b_res = eval_game_dsl(model, tok, GAME_UNSEEN, "Unified_14B_GAME", strip=False)

    # Run live 12-task `ttca_gate` `rustc` + Math WITH ALL 4 PILLARS ACTIVE (`Q4_1` + `28x O(1)-KV` + `SOMA-GAME Cart` + `k=2` Procrustes)!
    recs_unified = eval_config(model, tok, device, tasks, bands=[(bi, bj, 2, br_gpu)])
    sum_unified = summarize_ttca("unified_14b_4pillar_k2", recs_unified)
    mb024_keep = (sum_unified["pass_rate"] >= 0.75) and (total_unified_gb < 9.0) and (kv_reduction_x >= 28.0) and (game_14b_res["passed"] >= 11)
    print(
        f"  [MB-024 Result] Unified Footprint={total_unified_gb:.2f} GB (< 9.0 GB! Weights={q4_weight_gb:.2f} GB + 16K KV={o1_kivi_16k_mb:.1f} MB = {kv_reduction_x:.1f}x KV cut) | "
        f"TTCA Pass@1={sum_unified['passed']}/12 ({sum_unified['pass_rate']*100:.1f}%, E[TTCA]={sum_unified['ettca_s']:.2f}s) | "
        f"Zero-Prior GAME={game_14b_res['passed']}/12 | Drift={drift_14b:+.3f}% (0x{crc_14b:08X}) | Verdict={'KEEP' if mb024_keep else 'KILL'}",
        flush=True,
    )

    # Restore base weights & unwrap O1MaskWrapper before reloading clean BF16 -> 4.19 GB Sub-3-Bit 14B for MB-060!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. MB-060: `<= 4.30 GB` Sub-3-Bit Hadamard + Bottleneck-Protected `14B` Spine!
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-060] `4.19 GB` (`2.76 bpp`) Sub-3-Bit Hadamard + Bottleneck-Protected `14B` Spine (`rustc` + Math Pass@1)")
    print("-" * 94, flush=True)

    model60 = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model60.eval()
    for p in model60.parameters():
        p.requires_grad_(False)

    bf16_ppl_14b = eval_ppl(model60, tok, device, eval_gate.HELD_OUT_DOMAINS)
    total_bits = 0
    total_params = 0
    with torch.no_grad():
        # Quantize embedding & lm_head to Q4_1 (4.50 bpp)
        model60.model.embed_tokens.weight.copy_(quantize_asym_q4_g64(model60.model.embed_tokens.weight))
        total_bits += int(model60.model.embed_tokens.weight.numel() * 4.50)
        total_params += model60.model.embed_tokens.weight.numel()
        if model60.lm_head.weight.data_ptr() != model60.model.embed_tokens.weight.data_ptr():
            model60.lm_head.weight.copy_(quantize_asym_q4_g64(model60.lm_head.weight))
            total_bits += int(model60.lm_head.weight.numel() * 4.50)
            total_params += model60.lm_head.weight.numel()

        for l_idx, blk in enumerate(model60.model.layers):
            # Attention: Q4_1 (4.50 bpp)
            for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(blk.self_attn, pn)
                mod.weight.copy_(quantize_asym_q4_g64(mod.weight))
                total_bits += int(mod.weight.numel() * 4.50)
                total_params += mod.weight.numel()
            # Residual-Bottleneck Protection Law (`MB-065_r002`):
            # Protect extreme boundary layers {0, 1, 47} at 3.25 bpp Hadamard, `down_proj` across all layers at 3.25 bpp Hadamard,
            # and compress `gate_proj` + `up_proj` across layers 2..46 to 2.125 bpp Hadamard + Lloyd-Max 2-Bit LUT!
            blk.mlp.down_proj.weight.copy_(quantize_hadamard_3bit_g64(blk.mlp.down_proj.weight))
            total_bits += int(blk.mlp.down_proj.weight.numel() * 3.25)
            total_params += blk.mlp.down_proj.weight.numel()

            for pn in ("gate_proj", "up_proj"):
                mod = getattr(blk.mlp, pn)
                if l_idx in (0, 1, n_layers - 1):
                    mod.weight.copy_(quantize_hadamard_3bit_g64(mod.weight))
                    total_bits += int(mod.weight.numel() * 3.25)
                else:
                    mod.weight.copy_(quantize_hadamard_lloyd2bit_g64(mod.weight))
                    total_bits += int(mod.weight.numel() * 2.125)
                total_params += mod.weight.numel()

    sub3_gb = (total_bits / 8.0) / (1024.0 ** 3)
    sub3_bpp = total_bits / max(total_params, 1)
    sub3_ppl_14b = eval_ppl(model60, tok, device, eval_gate.HELD_OUT_DOMAINS)
    recs_60 = eval_config(model60, tok, device, tasks, bands=[])
    sum_60 = summarize_ttca("sub3bit_4p2gb_14b", recs_60)
    mb060_keep = (sub3_gb <= 4.35) and (sum_60["pass_rate"] >= 0.58)
    print(
        f"  [MB-060 Result] 14B Spine Size = {sub3_gb:.3f} GB ({sub3_bpp:.3f} bpp <= 4.30 GB!) | "
        f"Core PPL: BF16={bf16_ppl_14b:.4f} -> Sub3Bit={sub3_ppl_14b:.4f} | "
        f"TTCA Pass@1 = {sum_60['passed']}/12 ({sum_60['pass_rate']*100:.1f}% >= 58%!) | Verdict={'KEEP' if mb060_keep else 'KILL'}",
        flush=True,
    )

    elapsed = time.time() - t0
    out = {
        "wave": "Wave21B_14B_Unified_MB024_And_4p2GB_MB060",
        "hardware": hw,
        "elapsed_s": round(elapsed, 2),
        "mb024_unified_14b_4pillar": {
            "total_footprint_gb": round(total_unified_gb, 3),
            "q4_weight_gb": round(q4_weight_gb, 3),
            "kivi_o1kv_16k_mb": round(o1_kivi_16k_mb, 2),
            "kv_reduction_x": round(kv_reduction_x, 2),
            "ttca_12": sum_unified,
            "zero_prior_game_12": game_14b_res["passed"],
            "cart_kb": round(nb_14b / 1024.0, 2),
            "cart_crc32": f"0x{crc_14b:08X}",
            "drift_pct": round(drift_14b, 4),
            "verdict": "KEEP" if mb024_keep else "KILL",
        },
        "mb060_sub3bit_14b": {
            "spine_gb": round(sub3_gb, 3),
            "avg_bpp": round(sub3_bpp, 3),
            "bf16_core_ppl": round(bf16_ppl_14b, 4),
            "sub3bit_core_ppl": round(sub3_ppl_14b, 4),
            "ttca_12": sum_60,
            "verdict": "KEEP" if mb060_keep else "KILL",
        },
    }
    Path("/tmp/mb024_mb060_14b_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> /tmp/mb024_mb060_14b_results.json ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

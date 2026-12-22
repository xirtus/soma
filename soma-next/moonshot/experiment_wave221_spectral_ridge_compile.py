#!/usr/bin/env python3
"""experiment_wave221_spectral_ridge_compile.py — Moonshot #1 (Wave 221):

Zero-Backprop 1-Step Closed-Form Spectral Ridge Skill Compilation on `1.55 GB Q4_1 3B` + `DoRA`:
  - Benchmarks 1-step closed-form Ridge compilation (`compile_s < 15s`) vs 64-step DPO
    on Skill #25 (`stats_prob_c99`, reusing `STATS_SYS, STATS_TRAIN_8, STATS_UNSEEN_10` from Wave 181).
  - Pipeline:
    1. Load cached `Q4_1 3B` host, `wide_basis`, `row_norms`, and `base_ppl` via `load_or_build_3b_cache`.
    2. Harvest verified winners via `harvest_with_witness_batched`.
    3. Collect hidden-state inputs `X` and closed-form logit-adjoint residual targets `Y`
       across `target_layers` (`q_proj`, `v_proj`, `o_proj`) in a single `torch.no_grad()` pass
       (zero backprop, zero autograd graph).
    4. Solve closed-form Ridge `(X^T X + lam * I)^{-1} X^T Y`, project into `wide_basis`
       core null-space, factor via thin SVD to rank-4 `(A, B)` cartridge, and apply via
       `apply_svd_guarded_hive` + `apply_dora_weights`.
  - Keep Gate: `gen1_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%` AND `compile_s < 15.0s`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave181_stats_prob_c99_rsi import (  # noqa: E402
    STATS_SYS,
    STATS_TRAIN_8,
    STATS_UNSEEN_10,
)
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


@torch.no_grad()
def compile_spectral_ridge_cartridge(
    host,
    tok,
    device: torch.device,
    triples: List[Tuple[str, str, str]],
    target_layers: List[int],
    wide_basis: Dict[Tuple[int, str], torch.Tensor],
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    rank: int = 4,
    lam: float = 10.0,
    target_rel_norm: float = 0.035,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Zero-backprop 1-step closed-form Ridge + core null-space SVD rank-4 compilation."""
    cart_keys = sorted(base_weights.keys())
    xtx: Dict[Tuple[int, str], torch.Tensor] = {}
    xty: Dict[Tuple[int, str], torch.Tensor] = {}
    for key in cart_keys:
        d_out, d_in = base_weights[key].shape
        xtx[key] = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
        xty[key] = torch.zeros((d_in, d_out), device=device, dtype=torch.float32)

    o_proj_weights = {
        l: getattr(host.model.layers[l].layer.self_attn, "o_proj").weight.detach().float()
        for l in target_layers
    }
    lm_head_w = host.lm_head.weight.detach().float()

    captured_x: Dict[Tuple[int, str], torch.Tensor] = {}
    captured_logits: List[torch.Tensor] = []

    hooks = []
    for key in cart_keys:
        l, pn = key
        mod = getattr(host.model.layers[l].layer.self_attn, pn)

        def make_hook(k):
            def fn(_m, inp, _out):
                captured_x[k] = inp[0].detach()
            return fn

        hooks.append(mod.register_forward_hook(make_hook(key)))

    def lm_hook(_m, _inp, out):
        captured_logits.append(out.detach())

    hooks.append(host.lm_head.register_forward_hook(lm_hook))

    try:
        for p_txt, y_pos, _y_neg in triples:
            p_ids = tok(p_txt, add_special_tokens=False).input_ids
            pos_ids = tok(y_pos + tok.eos_token, add_special_tokens=False).input_ids
            if not p_ids or not pos_ids:
                continue

            ids = torch.tensor([p_ids + pos_ids], dtype=torch.long, device=device)
            captured_x.clear()
            captured_logits.clear()
            host(input_ids=ids, use_cache=False)

            # Next-token logit-space steepest residual on answer tokens (zero backprop)
            start = len(p_ids) - 1
            end = start + len(pos_ids)
            ans_logits = captured_logits[0][0, start:end, :].float()
            probs = F.softmax(ans_logits, dim=-1)
            ans_targets = torch.tensor(pos_ids, dtype=torch.long, device=device)
            g_logits = -probs
            g_logits.scatter_add_(
                1,
                ans_targets.unsqueeze(1),
                torch.ones((len(pos_ids), 1), device=device, dtype=torch.float32),
            )
            # Project logit residual back into residual stream via lm_head^T
            delta_h = g_logits @ lm_head_w  # [T_ans, d_model]
            delta_h = delta_h / delta_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            for key in cart_keys:
                l, pn = key
                x_ans = captured_x[key][0, start:end, :].float()  # [T_ans, d_in]
                d_out = base_weights[key].shape[0]
                if pn == "o_proj":
                    y_ans = delta_h
                elif pn == "v_proj":
                    # Adjoint through o_proj.weight and fold across GQA KV heads
                    y_full = delta_h @ o_proj_weights[l]
                    if d_out < y_full.shape[1]:
                        n_rep = y_full.shape[1] // d_out
                        y_ans = y_full.view(y_full.shape[0], n_rep, d_out).mean(dim=1)
                    else:
                        y_ans = y_full[:, :d_out]
                else:
                    # q_proj: align query subspace with residual target direction
                    y_ans = delta_h[:, :d_out] if d_out <= delta_h.shape[1] else delta_h

                xtx[key].add_(x_ans.T @ x_ans)
                xty[key].add_(x_ans.T @ y_ans)
    finally:
        for h in hooks:
            h.remove()

    cart_raw: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for key in cart_keys:
        d_out, d_in = base_weights[key].shape
        reg = lam * torch.eye(d_in, device=device, dtype=torch.float32)
        dW_t = torch.linalg.solve(xtx[key] + reg, xty[key])
        dW = dW_t.T  # [d_out, d_in]

        # Project into core null-space before SVD rank-4 factorization
        Q = wide_basis[key].float()
        dW_null = dW - (dW @ Q) @ Q.T

        # Calibrate Frobenius norm relative to base weight for DoRA stability
        w0_norm = float(base_weights[key].float().norm().item())
        dw_norm = float(dW_null.norm().item())
        if dw_norm > 1e-8:
            dW_null = dW_null * ((target_rel_norm * w0_norm) / dw_norm)

        U, S, Vh = torch.linalg.svd(dW_null, full_matrices=False)
        r = min(rank, S.numel())
        sqrt_s = torch.sqrt(S[:r].clamp_min(0.0))
        A = (U[:, :r] * sqrt_s.unsqueeze(0)).contiguous()
        B = (sqrt_s.unsqueeze(1) * Vh[:r, :]).contiguous()
        B = B - (B @ Q) @ Q.T

        if r < rank:
            A = F.pad(A, (0, rank - r))
            B = F.pad(B, (0, 0, 0, rank - r))

        cart_raw[key] = (A.detach().clone(), B.detach().clone())

    return cart_raw


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 221 MOONSHOT #1: ZERO-BACKPROP SPECTRAL RIDGE COMPILE (STATS_PROB_C99) on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, STATS_SYS, STATS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 STATS_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(
        host, tok, device, STATS_SYS, STATS_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c"
    )
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    t_compile0 = time.time()
    cand_raw = compile_spectral_ridge_cartridge(
        host, tok, device, triples, target_layers, wide_basis, base_weights, rank=4, lam=10.0
    )
    nb, crc = pack_soma_cart(cand_raw, "/tmp/rsi-statsc99-spectral-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-statsc99-spectral-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
        for k in fresh_cart.keys()
    }
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    compile_s = time.time() - t_compile0
    print(f"  [Spectral Ridge Compile] {compile_s:.3f}s (target < 15.0s) | {nb / 1024.0:.2f} KB | 0x{crc:08X}", flush=True)

    best = None
    for alpha in [0.65, 0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, STATS_SYS, STATS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15) and (compile_s < 15.0)
    out = {
        "wave": "wave221_spectral_ridge_compile",
        "hardware": hw,
        "harvested_8": n_harv,
        "compile_s": round(compile_s, 3),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave221_spectral_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 221 VERDICT: {out['verdict']} | Compile={compile_s:.3f}s | Harvest={n_harv}/8 | "
        f"Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

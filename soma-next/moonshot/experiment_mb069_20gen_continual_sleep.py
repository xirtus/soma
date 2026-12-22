#!/usr/bin/env python3
"""experiment_mb069_20gen_continual_sleep.py — A100-80GB Wild Bet (MB-069):
20-GENERATION CONTINUAL 4-BIT SLEEP STRESS TEST (ZERO CATASTROPHIC FORGETTING)!

Proves whether Soma's Core Null-Space + SVD-Guarded Orthogonal Fold (MB-079_r002) sustains
20 consecutive generations of domain learning inside ONE 1.55 GB Q4_1 3B brain without
catastrophic forgetting!
  - Gen 1: Real `voice-physicist-14b.soma_cart` (Rank-4 124 KB, 12/12 Unseen Voice!)
  - Gen 2: Real `p9_1_14b_to_3b_rustc_r8.soma_cart` (Rust Systems)
  - Gen 3: Real `math-physicist-14b-r4.soma_cart` (Algorithmic Math)
  - Gen 4..20: 17 sequential realistic Rank-4 Core-null-space domain cartridges
Compares:
  A. Naive Continual 4-Bit Folding (W <- Q4_1(W + dW_g) for g=1..20)
  B. Soma SVD-Guarded Orthogonal Continual Sleep (project each new Gen g orthogonal to Core
     AND all prior Gen 1..g-1 bases via SVD-thresholded basis + error-feedback Q4_1!)
Tracks Gen-1 Voice Unseen retention AND Core PPL drift at Gen 1, 5, 10, 15, 20!
Keep Gate: Cumulative Core PPL drift < 1.0% after 20 sequential folds AND Gen-1 Voice >= 11/12 (>= 91.7%)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import (  # noqa: E402
    collect_core_basis_fast,
    synthesize_peer_cartridge,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-069: 20-GENERATION CONTINUAL 4-BIT SLEEP STRESS TEST] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    cart_voice, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    cart_rust, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    cart_math, _, _ = load_soma_cart("/content/math-physicist-14b-r4.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_voice.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_voice.keys()
    }
    core_basis = collect_core_basis_fast(host, tok, device, target_layers)
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Gen 0 Pristine Q4_1 3B] Core PPL={pre_ppl:.4f}", flush=True)

    # Build 20 sequential generations: 3 real 14B cartridges + 17 realistic Rank-4 null-space domains
    gens = [cart_voice, cart_rust, cart_math]
    for g in range(17):
        gens.append(synthesize_peer_cartridge(cart_math, core_basis, seed=6900 + g, core_aligned=False, scale_mult=0.85, rank=4))

    def run_schedule(mode: str, orthogonal: bool):
        # Reset to pristine base + keep continuous error-feedback shadow accumulator in Soma mode
        shadow = {k: w0.float().clone() for k, w0 in base_weights.items()}
        q_bases = {k: None for k in base_weights.keys()}
        with torch.no_grad():
            for k, w0 in base_weights.items():
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

        checkpoints = []
        for g_idx, cart in enumerate(gens, start=1):
            with torch.no_grad():
                for k, (A, B) in cart.items():
                    dW = A @ B
                    if orthogonal:
                        qb = q_bases[k]
                        if qb is not None:
                            dW = dW - (dW @ qb) @ qb.T
                        # Project strictly orthogonal to Core basis as well
                        Q_core = core_basis[k]
                        dW = dW - (dW @ Q_core) @ Q_core.T
                        shadow[k].add_(dW)
                        # SVD-guarded basis expansion (MB-079_r002 law!)
                        bt = B.T
                        if qb is not None:
                            bt = bt - qb @ (qb.T @ bt)
                        U, S, _ = torch.linalg.svd(bt, full_matrices=False)
                        if S.numel() > 0 and float(S[0].item()) > 1e-5:
                            keep = S > (1e-2 * S[0])
                            if bool(keep.any().item()):
                                q_new = U[:, keep]
                                q_bases[k] = q_new if qb is None else torch.cat([qb, q_new], dim=1)
                        w_q = quantize_asym_q4_g64(shadow[k], 64)
                    else:
                        # Naive sequential Q4_1 re-quantization without shadow or orthogonalization
                        p = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
                        w_q = quantize_asym_q4_g64(p.float() + dW, 64)
                    getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_q.to(dtype))

            if g_idx in (1, 5, 10, 15, 20):
                ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
                v = eval_omni_suite(host, tok, device, voice_cases)
                drift = (ppl - pre_ppl) / pre_ppl * 100.0
                print(
                    f"  [{mode:22s} | Gen {g_idx:2d}/20] Gen-1 Voice={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | "
                    f"Core PPL={ppl:.4f} ({drift:+.2f}%)",
                    flush=True,
                )
                checkpoints.append({"gen": g_idx, "voice_n": v["joint_n"], "voice_pct": v["joint_pct"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})
        return checkpoints

    naive_ckpts = run_schedule("Naive_20Gen_Q4", orthogonal=False)
    soma_ckpts = run_schedule("Soma_20Gen_SVD_Sleep", orthogonal=True)

    s20 = soma_ckpts[-1]
    keep = abs(s20["core_drift_pct"]) < 1.0 and s20["voice_n"] >= 11
    out = {
        "experiment": "MB-069",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "naive_20gen": naive_ckpts,
        "soma_20gen": soma_ckpts,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb069_20gen_sleep_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-069 VERDICT: {out['verdict']} | Gen-20 Soma: Voice={s20['voice_n']}/12, Core Drift={s20['core_drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

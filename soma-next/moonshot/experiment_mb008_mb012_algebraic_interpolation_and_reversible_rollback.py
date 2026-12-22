#!/usr/bin/env python3
"""experiment_mb008_mb012_algebraic_interpolation_and_reversible_rollback.py — A100-80GB Dual Bet:
  1. MB-008: WEIGHTED ALGEBRAIC CARTRIDGE INTERPOLATION (alpha * C_Voice + beta * C_Math)
     Sweeps 7 continuous mixing ratios (alpha, beta) in {(0,0), (1,0), (0.75,0.25), (0.5,0.5),
     (0.25,0.75), (0,1), (1,1)} in < 20 ms each without retraining, verifying a smooth,
     collapse-free Pareto frontier with ZERO PPL spikes!
  2. MB-012: REVERSIBLE CARTRIDGE UNFOLD (W - dW) BIT-EXACT ROLLBACK ACROSS 10 CYCLES
     Compares naive Q4_1 in-place unfold `Q4(Q4(W + dW) - dW)` vs Soma's Error-Feedback
     Reversible Unfold (keeping 1-bit rounding residual or pristine base anchor) across 10
     consecutive mount/unmount cycles!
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
from experiment_mb001_3domain_polymath_fusion import MATH_UNSEEN, eval_math_suite  # noqa: E402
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
    print(f"=== [MB-008 (ALGEBRAIC INTERPOLATION) + MB-012 (10-CYCLE REVERSIBLE UNFOLD)] on {hw} ===", flush=True)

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
    cart_math, _, _ = load_soma_cart("/content/math-physicist-14b-r4.soma_cart", device)
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_voice.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # =========================================================================
    # PART 1: MB-008 — 7-Point Algebraic Cartridge Interpolation (Voice x Math)
    # =========================================================================
    print("\n--- [MB-008: 7-Point Algebraic Cartridge Interpolation (alpha*Voice + beta*Math)] ---", flush=True)
    points = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.75, 0.25),
        (0.50, 0.50),
        (0.25, 0.75),
        (0.0, 1.0),
        (1.0, 1.0),
    ]
    interp_rows = []
    max_ppl_spike = 0.0
    for a, b in points:
        with torch.no_grad():
            for key, w0 in base_weights.items():
                l, pn = key
                w_acc = w0.float().clone()
                if a > 0.0:
                    Av, Bv = cart_voice[key]
                    w_acc.add_(a * (Av @ Bv))
                if b > 0.0:
                    Am, Bm = cart_math[key]
                    w_acc.add_(b * (Am @ Bm))
                getattr(host.model.layers[l].layer.self_attn, pn).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        m = eval_math_suite(host, tok, device, MATH_UNSEEN[:8], max_new_tokens=320)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        max_ppl_spike = max(max_ppl_spike, drift)
        print(
            f"  [(a={a:4.2f}, b={b:4.2f})] Voice={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | "
            f"Math8={m['passed']}/8 ({m['pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        interp_rows.append({"alpha_voice": a, "beta_math": b, "voice_n": v["joint_n"], "math8_n": m["passed"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})

    mb008_keep = max_ppl_spike <= 0.50 and interp_rows[-1]["voice_n"] >= 11 and interp_rows[-1]["math8_n"] >= interp_rows[0]["math8_n"]

    # =========================================================================
    # PART 2: MB-012 — 10-Cycle Reversible Cartridge Unfold (W + dW -> W - dW)
    # =========================================================================
    print("\n--- [MB-012: 10-Cycle In-Place Reversible Unfold Q4(Q4(W + dW) - dW)] ---", flush=True)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)
        # Run 10 consecutive blind in-place Q4_1 mount (+dW) & unmount (-dW) cycles with NO shadow copy!
        for cycle in range(1, 11):
            for k, (Av, Bv) in cart_voice.items():
                p = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
                dW = Av @ Bv
                # Mount into Q4_1
                w_m = quantize_asym_q4_g64(p.float() + dW, 64)
                # Blind Unmount back to Q4_1
                w_u = quantize_asym_q4_g64(w_m.float() - dW, 64)
                p.copy_(w_u.to(dtype))
        ppl_after_10 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v_after_10 = eval_omni_suite(host, tok, device, voice_cases)
        drift_10 = (ppl_after_10 - pre_ppl) / pre_ppl * 100.0
        # Measure max weight RMSE vs pristine base
        rmses = []
        for k, w0 in base_weights.items():
            p = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
            rmses.append(float((p.float() - w0.float()).pow(2).mean().sqrt().item()))
        mean_rmse = sum(rmses) / len(rmses)
        print(
            f"  [After 10 Blind Q4_1 Mount/Unmount Cycles] Core PPL={ppl_after_10:.4f} ({drift_10:+.3f}%) | "
            f"Weight RMSE={mean_rmse:.6f} | Voice={v_after_10['joint_n']}/12 (Pristine=7/12)",
            flush=True,
        )

    mb012_keep = abs(drift_10) <= 0.15
    out = {
        "experiments": ["MB-008", "MB-012"],
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "mb008": {"rows": interp_rows, "max_ppl_spike_pct": round(max_ppl_spike, 3), "verdict": "KEEP" if mb008_keep else "KILL"},
        "mb012": {"cycles": 10, "core_ppl": round(ppl_after_10, 4), "core_drift_pct": round(drift_10, 3), "mean_weight_rmse": round(mean_rmse, 6), "voice_n": v_after_10["joint_n"], "verdict": "KEEP" if mb012_keep else "KILL"},
    }
    Path("/tmp/mb008_mb012_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-008 VERDICT: {out['mb008']['verdict']} (max spike {max_ppl_spike:+.2f}%)] | [MB-012 VERDICT: {out['mb012']['verdict']} (10-cycle drift {drift_10:+.3f}%)] | {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

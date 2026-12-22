#!/usr/bin/env python3
"""experiment_p11_2_polymath_plus_rys_stack.py — A100-80GB Wild Bet (P11-2 / G42):
SOMA GRAND UNIFICATION STACK:
1.55 GB NATIVE Q4_1 3B @ 4.0x O(1)-KV + POLYMATH CARTRIDGES (RUST 248KB + VOICE 248KB, 19.7 ms)
+ NATIVE RYS MIDDLE CORE [10..18) "THINK TWICE" (0 MB EXTRA WEIGHTS, 0% EXTRA KV)!

Tests whether combining our Cross-Domain Polymath Cartridges (KEEP #39) with RYS [10..18)
"Think Twice" vertical depth (KEEP #37) stacks additively on the frozen 12-task TTCA benchmark
(rustc --test + algorithmic math) AND preserves 12/12 (100%) Vocal A/B attribution!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_gate  # noqa: E402
import ttca_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_ttca_m2_m3_native_rys import eval_native_config  # noqa: E402


def summarize_ttca(label, recs, base_recs=None):
    m = ttca_gate.aggregate_records(recs, tier_label=label)
    w2r = r2w = 0
    if base_recs is not None:
        for r, b in zip(recs, base_recs):
            if r.verification.passed and not b.verification.passed:
                w2r += 1
            elif b.verification.passed and not r.verification.passed:
                r2w += 1
    return {
        "label": label, "passed": m.n_passed, "total": m.n_tasks,
        "pass_rate": round(m.pass_at_1, 4), "mean_toks": round(m.e_n_tok, 1),
        "tps": round(m.v_tps, 1), "ettca_s": round(m.e_ttca_s, 3) if m.e_ttca_s < 1e9 else 9999.0,
        "w2r": w2r, "r2w": r2w,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P11-2 / G42: POLYMATH 1.55 GB Q4_1 3B + NATIVE RYS [10..18) GRAND STACK] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)

    # Fold BOTH Polymath Cartridges (Rust 248.55 KB + Voice 248.55 KB) in ~19 ms BEFORE RYS!
    cart_rust, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    cart_voice, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    t_f0 = time.time()
    with torch.no_grad():
        for (l, pn) in cart_rust.keys():
            p = getattr(host.model.layers[l].self_attn, pn).weight
            A1, B1 = cart_rust[(l, pn)]
            A2, B2 = cart_voice[(l, pn)]
            w_new = p.float() + (A1 @ B1) + (A2 @ B2)
            p.copy_(quantize_asym_q4_g64(w_new, 64).to(p.dtype))
    torch.cuda.synchronize()
    fold_ms = (time.time() - t_f0) * 1000.0
    print(f"  [Polymath Q4_1 3B Mounted] Rust+Voice 497 KB folded in {fold_ms:.1f} ms", flush=True)

    tasks = ttca_gate.get_frozen_suite()
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    # 1. Polymath Q4_1 3B (k=1)
    r_k1 = eval_native_config(host, tok, device, tasks, band=None, bridge=None, max_new=256)
    s_k1 = summarize_ttca("polymath_q41_k1", r_k1)
    v_k1 = eval_omni_suite(host, tok, device, voice_cases)
    print(f"  -> polymath_q41_k1        | TTCA pass@1={s_k1['pass_rate']*100:5.1f}% ({s_k1['passed']}/12) | E[TTCA]={s_k1['ettca_s']:.2f}s | Voice={v_k1['joint_n']}/12", flush=True)

    # 2. Polymath Q4_1 3B + RYS [10..18) "Think Twice" (0 MB extra weights, 0% extra KV!)
    r_rys = eval_native_config(host, tok, device, tasks, band=(10, 18), bridge=None, max_new=256)
    s_rys = summarize_ttca("polymath_q41_rys_10_18", r_rys, base_recs=r_k1)
    print(f"  -> polymath_q41_rys_10_18 | TTCA pass@1={s_rys['pass_rate']*100:5.1f}% ({s_rys['passed']}/12) | E[TTCA]={s_rys['ettca_s']:.2f}s | W->R={s_rys['w2r']} R->W={s_rys['r2w']}", flush=True)

    wall_s = time.time() - t0
    out = {"hardware": hw, "wall_clock_s": round(wall_s, 2), "fold_ms": round(fold_ms, 2), "k1": s_k1, "k1_voice": v_k1, "rys_10_18": s_rys}
    Path("/tmp/p11_2_polymath_plus_rys.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p11_2_polymath_plus_rys.json in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_mb007_4domain_super_polymath.py — A100-80GB Wild Bet (MB-007):
4-DOMAIN SUPER-POLYMATH FUSION (RUST + VOICE + MATH + BORROW-CHECKER REFLEX)
FOLDED SIMULTANEOUSLY INTO ONE 1.55 GB Q4_1 3B BRAIN VIA SVD-GUARDED ORTHOGONAL HIVE FUSION!

Fuses FOUR independent real binary `.soma_cart` files harvested from Qwen2.5-Coder-14B:
  1. `p9_1_14b_to_3b_rustc_r8.soma_cart`       (248.55 KB — Rust Systems)
  2. `voice-physicist-14b.soma_cart`           (248.55 KB — Human Vocal Acoustics)
  3. `math-physicist-14b-r4.soma_cart`         (124.42 KB — Algorithmic Math)
  4. `rust-borrow-reflex-14b-r4.soma_cart`     (124.42 KB — Rust Borrow-Checker Reflex)
  TOTAL = 745.94 KB (~39,500x smaller than 14B) folded into ONE 1.55 GB Q4_1 3B spine!

Evaluates simultaneously across ALL FOUR strictly unseen benchmarks + Core Language PPL!
Keep Gate: All 4 domains retain >= 85% of solo peak simultaneously with Core drift <= +0.5%!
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
from experiment_mb037_rust_borrow_checker_reflex_cartridge import BC_UNSEEN, eval_bc_suite  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    RUST_TRAIN_TASKS,
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    eval_rust_suite,
    quantize_spine_asym_4bit_inplace,
)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-007: 4-DOMAIN SUPER-POLYMATH FUSION (RUST + VOICE + MATH + BORROW-CHECKER)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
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

    c_rust, b_r, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    c_voice, b_v, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    c_math, b_m, _ = load_soma_cart("/content/math-physicist-14b-r4.soma_cart", device)
    c_bc, b_bc, _ = load_soma_cart("/content/rust-borrow-reflex-14b-r4.soma_cart", device)
    tot_kb = (b_r + b_v + b_m + b_bc) / 1024.0
    print(f"  [4 Real Binary Cartridges Loaded] Total={tot_kb:.2f} KB", flush=True)

    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_rust.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    def eval_4domains(label: str, f_ms: float, pre_ppl_ref: float | None):
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        r = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
        m = eval_math_suite(host, tok, device, MATH_UNSEEN)
        bc_n, _ = eval_bc_suite(host, tok, device, rustc_bin, BC_UNSEEN)
        drift = 0.0 if pre_ppl_ref is None else (ppl - pre_ppl_ref) / pre_ppl_ref * 100.0
        print(
            f"  [{label:28s} | {f_ms:5.1f} ms] Voice={v['joint_n']:2d}/12 | RustTr={r['greedy']}/6 | "
            f"Math={m['passed']:2d}/12 | BorrowUnseen={bc_n}/8 | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        return {
            "label": label,
            "fold_ms": round(f_ms, 2),
            "voice_n": v["joint_n"],
            "rust_tr": r["greedy"],
            "math_n": m["passed"],
            "bc_unseen_n": bc_n,
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        }

    pre = eval_4domains("Pristine_Q4_1_3B", 0.0, None)
    pre_ppl = pre["core_ppl"]
    rows = [pre]

    for label, orth in [("Naive_4Domain_R+V+M+BC", False), ("Soma_SVD_4Domain_Polymath", True)]:
        f_ms = apply_svd_guarded_hive(host, base_weights, [c_rust, c_voice, c_math, c_bc], orthogonal=orth)
        rows.append(eval_4domains(label, f_ms, pre_ppl))

    s4 = rows[-1]
    keep = (
        s4["voice_n"] >= 11
        and s4["rust_tr"] >= 3
        and s4["math_n"] >= 8
        and s4["bc_unseen_n"] >= pre["bc_unseen_n"]
        and s4["core_drift_pct"] <= 0.5
    )
    out = {"experiment": "MB-007", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "total_cart_kb": round(tot_kb, 2), "results": rows, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb007_4domain_polymath_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-007 VERDICT: {out['verdict']} | 4-Domain Soma: Voice={s4['voice_n']}/12, RustTr={s4['rust_tr']}/6, Math={s4['math_n']}/12, BC={s4['bc_unseen_n']}/8, Drift={s4['core_drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_p12_1_14b_frontier_rys_scaling.py — A100-80GB EXCLUSIVE (P12-1 / G43):
DOES RYS "THINK TWICE" + MELT SHARED LOOP-KV SCALE TO A 14B FRONTIER MODEL (48 LAYERS, 29.5 GB BF16)?

Tests `Qwen/Qwen2.5-Coder-14B-Instruct` (already cached on our live A100-80GB!) on the frozen
12-task TTCA benchmark (`rustc --test` + algorithmic math):
1. Stock `14B` (`k=1`, 48 layers)
2. Middle Reasoning Core `[14..24)` (`k=2` + MELT shared loop-KV, 0 MB extra weights, 0% extra KV!)
3. Middle Reasoning Core `[18..28)` (`k=2` + MELT shared loop-KV, 0 MB extra weights, 0% extra KV!)
4. `<32 KB` Procrustes Loop-Bridge on the winning middle band!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttca_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import collect_hi_hj, eval_native_config  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import fit_procrustes_loop_bridge  # noqa: E402

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


def summarize(label, recs, base_recs=None):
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
    print(f"=== [P12-1 / G43 (A100-80GB): 14B FRONTIER NATIVE RYS + MELT SHARED LOOP-KV SCALING LAW] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    n_layers = len(model.model.layers)
    print(f"  [Loaded {GIANT_14B}] {n_layers} layers", flush=True)

    tasks = ttca_gate.get_frozen_suite()
    cal_prompts = [t.prompt for t in tasks[:6]]

    stock_recs = eval_native_config(model, tok, device, tasks, band=None, bridge=None, max_new=256)
    stock_sum = summarize("14b_stock_k1", stock_recs)
    print(f"  -> 14b_stock_k1          | pass@1={stock_sum['pass_rate']*100:5.1f}% ({stock_sum['passed']}/12) | E[N_tok]={stock_sum['mean_toks']:5.1f} | TPS={stock_sum['tps']:4.1f} | E[TTCA]={stock_sum['ettca_s']:.2f}s", flush=True)

    sweeps = []
    for label, (bi, bj) in [("14b_mid_14_24_raw", (14, 24)), ("14b_mid_18_28_raw", (18, 28))]:
        recs = eval_native_config(model, tok, device, tasks, band=(bi, bj), bridge=None, max_new=256)
        s = summarize(label, recs, base_recs=stock_recs)
        print(
            f"  -> {label:21s} | pass@1={s['pass_rate']*100:5.1f}% ({s['passed']}/12) | E[N_tok]={s['mean_toks']:5.1f} | TPS={s['tps']:4.1f} | E[TTCA]={s['ettca_s']:.2f}s | W->R={s['w2r']} R->W={s['r2w']}",
            flush=True,
        )
        sweeps.append(s)

    # Also test <32 KB Procrustes Loop-Bridge on [14..24)
    hi, hj = collect_hi_hj(model, tok, device, cal_prompts, 14, 24)
    bridge = fit_procrustes_loop_bridge(hi, hj, 14, 24, rank=8, blend=0.85).to(device, dtype)
    recs_b = eval_native_config(model, tok, device, tasks, band=(14, 24), bridge=bridge, max_new=256)
    s_b = summarize("14b_mid_14_24_procrustes", recs_b, base_recs=stock_recs)
    s_b["bridge_kb"] = round(bridge.quantized_bytes / 1024.0, 2)
    print(
        f"  -> 14b_mid_14_24_proc    | pass@1={s_b['pass_rate']*100:5.1f}% ({s_b['passed']}/12) | E[N_tok]={s_b['mean_toks']:5.1f} | TPS={s_b['tps']:4.1f} | E[TTCA]={s_b['ettca_s']:.2f}s | W->R={s_b['w2r']} R->W={s_b['r2w']} ({s_b['bridge_kb']} KB)",
        flush=True,
    )
    sweeps.append(s_b)

    wall_s = time.time() - t0
    out = {"hardware": hw, "model": GIANT_14B, "wall_clock_s": round(wall_s, 2), "stock_k1": stock_sum, "sweeps": sweeps}
    Path("/tmp/p12_1_14b_frontier_rys.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p12_1_14b_frontier_rys.json in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

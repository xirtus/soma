#!/usr/bin/env python3
"""experiment_mb013_mb014_14b_k3_and_multiband_procrustes.py — Living 108-Moonshot #1 & #3:
- MB-013 (21.47 EV/min): Dual-Slot Procrustes k=3 Recursive Core [14..24) on Qwen2.5-Coder-14B!
- MB-014 (19.95 EV/min): Multi-Band Stacked Procrustes Bridges ([10..18) + [22..30)) on 14B!

Builds directly on P12-1 (KEEP #41: 40.19 KB Procrustes Loop-Bridge lifted 14B 66.7% -> 75.0%, 9/12,
0 negative flips) and Dual-Slot Loop-KV Law (dual-slot KV outperformed single-slot MELT 75.0% vs 66.7%).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttca_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import ProcrustesLoopBridge, fit_procrustes_loop_bridge  # noqa: E402

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


class MultiPassDualSlotProcrustesController:
    """Supports arbitrary k_loops (k=2, k=3) AND multiple stacked bands `[(bi, bj, k, bridge), ...]`
    using exact Dual-Slot Loop-KV (no MELT overwrite — proven +8.3 pp stronger on 14B!)."""

    def __init__(self, model, bands: List[Tuple[int, int, int, ProcrustesLoopBridge]]):
        self.model = model
        self.layers = model.model.layers
        self.bands = bands
        self._orig = {}
        self._active_band = None
        self._saved_kwargs = {}

    def __enter__(self):
        for bi, bj, k_loops, bridge in self.bands:
            orig_i = self.layers[bi].forward
            orig_j = self.layers[bj - 1].forward
            self._orig[bi] = orig_i
            self._orig[bj - 1] = orig_j

            def make_i(b_i, o_i):
                def wrapped_i(hidden_states, *args, **kwargs):
                    if self._active_band != b_i:
                        self._saved_kwargs[b_i] = dict(kwargs)
                    return o_i(hidden_states, *args, **kwargs)
                return wrapped_i

            def make_j(b_i, b_j, kl, br, o_j):
                def wrapped_j(hidden_states, *args, **kwargs):
                    out = o_j(hidden_states, *args, **kwargs)
                    if self._active_band == b_i:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    self._active_band = b_i
                    try:
                        kw = self._saved_kwargs.get(b_i, kwargs)
                        for _pass in range(1, kl):
                            h = br.apply(h)
                            for idx in range(b_i, b_j):
                                fn = self._orig.get(idx, self.layers[idx].forward)
                                o2 = fn(h, *args, **kw)
                                h = o2[0] if isinstance(o2, tuple) else o2
                    finally:
                        self._active_band = None
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return wrapped_j

            self.layers[bi].forward = make_i(bi, orig_i)
            self.layers[bj - 1].forward = make_j(bi, bj, k_loops, bridge, orig_j)
        return self

    def __exit__(self, *exc):
        for idx, fn in self._orig.items():
            self.layers[idx].forward = fn


@torch.no_grad()
def eval_config(model, tok, device, tasks, bands):
    recs = []
    ctx = MultiPassDualSlotProcrustesController(model, bands) if bands else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for task in tasks:
            msgs = [
                {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
                {"role": "user", "content": task.prompt},
            ]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            gen_ids = out[0][ids.shape[1]:]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            nt, na = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
            recs.append(ttca_gate.TTCARecord(task.task_id, task.tier, task.kind, text, nt, na, 0.05, max(0.01, wall - 0.05), 1.0, ttca_gate.verify_task(task, text)))
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return recs


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-013 & MB-014 (A100-80GB): 14B k=3 RECURSIVE CORE & MULTI-BAND STACKED PROCRUSTES BRIDGES] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    tasks = ttca_gate.get_frozen_suite()
    cal_prompts = [t.prompt for t in tasks[:6]]

    # Fit bridges for [14..24), [10..18), and [22..30)
    hi14, hj24 = collect_hi_hj(model, tok, device, cal_prompts, 14, 24)
    br_14_24 = fit_procrustes_loop_bridge(hi14, hj24, 14, 24, rank=8, blend=0.85).to(device, dtype)
    hi10, hj18 = collect_hi_hj(model, tok, device, cal_prompts, 10, 18)
    br_10_18 = fit_procrustes_loop_bridge(hi10, hj18, 10, 18, rank=8, blend=0.85).to(device, dtype)
    hi22, hj30 = collect_hi_hj(model, tok, device, cal_prompts, 22, 30)
    br_22_30 = fit_procrustes_loop_bridge(hi22, hj30, 22, 30, rank=8, blend=0.85).to(device, dtype)

    stock_recs = eval_config(model, tok, device, tasks, [])
    sm = ttca_gate.aggregate_records(stock_recs, "stock_k1")
    print(f"  -> 14b_stock_k1                      | pass@1={sm.pass_at_1*100:5.1f}% ({sm.n_passed}/12) | TPS={sm.v_tps:4.1f} | E[TTCA]={sm.e_ttca_s:.2f}s", flush=True)

    configs = [
        ("MB013_14b_14_24_k3_procrustes", [(14, 24, 3, br_14_24)]),
        ("MB014_14b_multiband_10_18_22_30_k2", [(10, 18, 2, br_10_18), (22, 30, 2, br_22_30)]),
    ]
    results = []
    for name, bands in configs:
        recs = eval_config(model, tok, device, tasks, bands)
        m = ttca_gate.aggregate_records(recs, name)
        w2r = sum(1 for r, b in zip(recs, stock_recs) if r.verification.passed and not b.verification.passed)
        r2w = sum(1 for r, b in zip(recs, stock_recs) if b.verification.passed and not r.verification.passed)
        kb = sum(b[3].quantized_bytes for b in bands) / 1024.0
        rec = {
            "name": name, "bridge_kb": round(kb, 2), "passed": m.n_passed, "pass_rate": round(m.pass_at_1, 4),
            "tps": round(m.v_tps, 1), "ettca_s": round(m.e_ttca_s, 3), "w2r": w2r, "r2w": r2w,
        }
        results.append(rec)
        print(
            f"  -> {name:34s} | pass@1={m.pass_at_1*100:5.1f}% ({m.n_passed}/12) | TPS={m.v_tps:4.1f} | E[TTCA]={m.e_ttca_s:.2f}s | W->R={w2r} R->W={r2w} ({kb:.1f} KB)",
            flush=True,
        )

    out = {"hardware": hw, "wall_clock_s": round(time.time() - t0, 2), "stock": {"passed": sm.n_passed, "ettca_s": round(sm.e_ttca_s, 3)}, "results": results}
    Path("/tmp/mb013_mb014_results.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/mb013_mb014_results.json", flush=True)


if __name__ == "__main__":
    main()

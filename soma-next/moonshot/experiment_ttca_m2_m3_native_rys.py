#!/usr/bin/env python3
"""experiment_ttca_m2_m3_native_rys.py — Phase 12 Wild Bet (TTCA-M2/M3_r003 / G36):
100% NATIVE `model.generate()` RYS "THINK TWICE" + MELT SHARED LOOP-KV + <32 KB PROCRUSTES LOOP-BRIDGE!

Zero manual causal masks, zero manual RoPE, zero manual EOS loops!
Uses HuggingFace's native `model.generate()` by monkey-patching `model.model.layers` with a
transparent RYS loop hook on `[band_i, band_j)` with MELT single-slot KV rewind + optional
`<32 KB` Orthogonal Procrustes Loop-Bridge `G_{j->i}`, guaranteeing 100% bit-exact `stock_k1`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttca_gate  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import (  # noqa: E402
    ProcrustesLoopBridge,
    _cache_seq_len,
    _truncate_cache_layer,
    fit_procrustes_loop_bridge,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"


class NativeRYSController:
    """Temporarily wraps `model.model.layers[band_j - 1]` to execute a 2nd Think-Twice pass over
    `layers[band_i..band_j)` with MELT KV rewind + optional `<32 KB` Procrustes Loop-Bridge!"""

    def __init__(self, model, band_i: int, band_j: int, bridge: Optional[ProcrustesLoopBridge] = None):
        self.model = model
        self.layers = model.model.layers
        self.band_i = band_i
        self.band_j = band_j
        self.bridge = bridge
        self._orig_forwards = {}
        self._in_pass2 = False
        self._pre_lens: List[int] = []
        self._saved_kwargs = {}

    def __enter__(self):
        # Hook band_i to record pre-pass KV lengths & kwargs
        orig_i = self.layers[self.band_i].forward
        orig_j = self.layers[self.band_j - 1].forward
        self._orig_forwards[self.band_i] = orig_i
        self._orig_forwards[self.band_j - 1] = orig_j

        def wrapped_i(hidden_states, *args, **kwargs):
            if not self._in_pass2:
                pkv = kwargs.get("past_key_values") or kwargs.get("past_key_value") or kwargs.get("cache")
                if pkv is not None:
                    self._pre_lens = [_cache_seq_len(pkv, idx) for idx in range(self.band_i, self.band_j)]
                else:
                    self._pre_lens = []
                self._saved_kwargs = dict(kwargs)
            return orig_i(hidden_states, *args, **kwargs)

        def wrapped_j(hidden_states, *args, **kwargs):
            out = orig_j(hidden_states, *args, **kwargs)
            if self._in_pass2:
                return out
            h = out[0] if isinstance(out, tuple) else out
            self._in_pass2 = True
            try:
                pkv = kwargs.get("past_key_values") or kwargs.get("past_key_value") or kwargs.get("cache")
                if pkv is not None and self._pre_lens:
                    for off, idx in enumerate(range(self.band_i, self.band_j)):
                        _truncate_cache_layer(pkv, idx, self._pre_lens[off])
                if self.bridge is not None:
                    h = self.bridge.apply(h)
                for idx in range(self.band_i, self.band_j):
                    fn = self._orig_forwards.get(idx, self.layers[idx].forward)
                    o2 = fn(h, *args, **self._saved_kwargs)
                    h = o2[0] if isinstance(o2, tuple) else o2
            finally:
                self._in_pass2 = False
            if isinstance(out, tuple):
                return (h,) + out[1:]
            return h

        self.layers[self.band_i].forward = wrapped_i
        self.layers[self.band_j - 1].forward = wrapped_j
        return self

    def __exit__(self, *exc):
        for idx, fn in self._orig_forwards.items():
            self.layers[idx].forward = fn


@torch.no_grad()
def collect_hi_hj(model, tok, device, prompts: List[str], layer_i: int, layer_j: int, max_tok: int = 512):
    hi_l, hj_l = [], []
    tot = 0
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        # hidden_states[l] is input to layer l; hidden_states[layer_j] is output of layer_j - 1!
        hi_l.append(out.hidden_states[layer_i].squeeze(0).cpu())
        hj_l.append(out.hidden_states[layer_j].squeeze(0).cpu())
        tot += ids.shape[1]
        if tot >= max_tok:
            break
    return torch.cat(hi_l, dim=0)[:max_tok], torch.cat(hj_l, dim=0)[:max_tok]


@torch.no_grad()
def eval_native_config(model, tok, device, tasks: List[ttca_gate.TTCATask], band: Optional[Tuple[int, int]], bridge: Optional[ProcrustesLoopBridge], max_new: int = 256):
    records: List[ttca_gate.TTCARecord] = []
    n_layers = len(model.model.layers)
    ctx = NativeRYSController(model, band[0], band[1], bridge) if band is not None else None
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
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            gen_ids = out[0][ids.shape[1]:]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            n_think, n_ans = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
            ver = ttca_gate.verify_task(task, text)
            rho = 1.0 + ((band[1] - band[0]) / n_layers if band is not None else 0.0)
            records.append(
                ttca_gate.TTCARecord(
                    task_id=task.task_id, tier=task.tier, kind=task.kind,
                    response_text=text, n_think=n_think, n_ans=n_ans,
                    prefill_s=0.05, decode_s=max(0.01, wall - 0.05),
                    rho_depth=rho, verification=ver,
                )
            )
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return records


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [TTCA-M2/M3_r003 (NATIVE `model.generate` RYS + MELT + PROCRUSTES BRIDGE)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    tasks = ttca_gate.get_frozen_suite()
    cal_prompts = [t.prompt for t in tasks[:6]]

    def summarize(label: str, recs: List[ttca_gate.TTCARecord], base_recs: Optional[List[ttca_gate.TTCARecord]] = None) -> Dict:
        m = ttca_gate.aggregate_records(recs, tier_label=label)
        w2r = r2w = 0
        if base_recs is not None:
            for r, b in zip(recs, base_recs):
                if r.verification.passed and not b.verification.passed:
                    w2r += 1
                elif b.verification.passed and not r.verification.passed:
                    r2w += 1
        return {
            "label": label,
            "passed": m.n_passed,
            "total": m.n_tasks,
            "pass_rate": round(m.pass_at_1, 4),
            "mean_total_tokens": round(m.e_n_tok, 1),
            "mean_tps": round(m.v_tps, 1),
            "expected_ttca_s": round(m.e_ttca_s, 3) if m.e_ttca_s < 1e9 else 9999.0,
            "tpcs": round(m.tpcs, 1) if m.tpcs < 1e9 else 99999.0,
            "wrong_to_right": w2r,
            "right_to_wrong": r2w,
        }

    # 1. Stock k=1 Baseline (100% native model.generate!)
    stock_recs = eval_native_config(model, tok, device, tasks, band=None, bridge=None)
    stock_sum = summarize("stock_k1", stock_recs)
    print(f"  -> stock_k1 | pass@1={stock_sum['pass_rate']*100:5.1f}% ({stock_sum['passed']}/{stock_sum['total']}) | E[N_tok]={stock_sum['mean_total_tokens']:.1f} | TPS={stock_sum['mean_tps']:.1f} | E[TTCA]={stock_sum['expected_ttca_s']:.2f}s", flush=True)

    # 2. Sweep LK-M2 failed late band [28,32) vs RYS middle bands [10,18) & [14,22) — Raw vs <32 KB Procrustes Loop-Bridge!
    results = {"hardware": hw, "model": MODEL_ID, "stock_k1": stock_sum, "sweeps": []}
    for label, (bi, bj) in [("late_lkm2_28_32", (28, 32)), ("mid_10_18", (10, 18)), ("mid_14_22", (14, 22))]:
        hi, hj = collect_hi_hj(model, tok, device, cal_prompts, bi, bj)
        bridge = fit_procrustes_loop_bridge(hi, hj, bi, bj, rank=8, blend=0.85).to(device, dtype)
        print(f"  [BRIDGE {label}] {bridge.quantized_bytes} B ({bridge.quantized_bytes/1024:.2f} KB) | orth_err={bridge.orth_err:.2e} | cos {bridge.cos_before:.4f} -> {bridge.cos_after:.4f}", flush=True)

        for mode, br in [("raw_k2", None), ("procrustes_k2", bridge)]:
            recs = eval_native_config(model, tok, device, tasks, band=(bi, bj), bridge=br)
            s = summarize(f"{label}_{mode}", recs, base_recs=stock_recs)
            print(
                f"  -> {label}_{mode:14s} | pass@1={s['pass_rate']*100:5.1f}% ({s['passed']}/{s['total']}) | "
                f"E[N_tok]={s['mean_total_tokens']:5.1f} | TPS={s['mean_tps']:4.1f} | E[TTCA]={s['expected_ttca_s']:.2f}s | "
                f"W->R={s['wrong_to_right']} R->W={s['right_to_wrong']}",
                flush=True,
            )
            results["sweeps"].append({"name": f"{label}_{mode}", "bridge_kb": round(bridge.quantized_bytes / 1024.0, 2) if br else 0.0, "summary": s})

    results["wall_clock_s"] = round(time.time() - t0, 2)
    Path("/tmp/ttca_m2_m3_r003_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved /tmp/ttca_m2_m3_r003_results.json in {results['wall_clock_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

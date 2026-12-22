#!/usr/bin/env python3
"""experiment_p12_2_selective_epistemic_14b_rys.py — A100-80GB Wild Bet (P12-2 / G44):
SELECTIVE EPISTEMIC-GATED `40.19 KB` PROCRUSTES LOOP-BRIDGE ON `Qwen2.5-Coder-14B-Instruct`!

In P12-1 (KEEP #41), our 40.19 KB Procrustes Loop-Bridge lifted 14B pass@1 from 66.7% -> 75.0%
(9/12, 0 negative flips!), beating raw RYS by +16.7 pp. Uniform looping on 100% of tokens cost
~19% TPS (17.4 -> 14.1), putting E[TTCA] at 16.00s vs stock 14.84s.

P12-2 Moonshot: Trigger the 40.19 KB Procrustes Loop-Bridge [14..24) ONLY on high-surprise
epistemic pivot tokens (measured by residual L2 norm / activation-change spike at layer 14 —
matching Soma's 863 ns EpistemicChimeraGate!) during decode, while keeping prefill + easy syntax
tokens at fast k=1! Target: keep 75.0% (9/12) pass@1 AND CRUSH stock 14B E[TTCA] (< 14.5s)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttca_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import (  # noqa: E402
    ProcrustesLoopBridge,
    _cache_seq_len,
    _truncate_cache_layer,
    fit_procrustes_loop_bridge,
)

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


class SelectiveEpistemicRYSController:
    """Triggers Pass-2 (`[band_i..band_j)` + Procrustes Loop-Bridge) ONLY on high-epistemic-surprise
    tokens (when layer-`band_j` residual shift `||h_j - h_i|| / ||h_i||` exceeds `thresh`!),
    with MELT single-slot shared loop-KV (`0%` KV growth)."""

    def __init__(self, model, band_i: int, band_j: int, bridge: ProcrustesLoopBridge, rel_shift_thresh: float):
        self.model = model
        self.layers = model.model.layers
        self.band_i = band_i
        self.band_j = band_j
        self.bridge = bridge
        self.thresh = rel_shift_thresh
        self._orig_forwards = {}
        self._in_pass2 = False
        self._pre_lens: List[int] = []
        self._saved_kwargs = {}
        self._h_i_ref: Optional[torch.Tensor] = None
        self.total_decode_steps = 0
        self.looped_decode_steps = 0

    def __enter__(self):
        orig_i = self.layers[self.band_i].forward
        orig_j = self.layers[self.band_j - 1].forward
        self._orig_forwards[self.band_i] = orig_i
        self._orig_forwards[self.band_j - 1] = orig_j

        def wrapped_i(hidden_states, *args, **kwargs):
            if not self._in_pass2:
                pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
                self._pre_lens = [_cache_seq_len(pkv, idx) for idx in range(self.band_i, self.band_j)] if pkv is not None else []
                self._saved_kwargs = dict(kwargs)
                self._h_i_ref = hidden_states
            return orig_i(hidden_states, *args, **kwargs)

        def wrapped_j(hidden_states, *args, **kwargs):
            out = orig_j(hidden_states, *args, **kwargs)
            if self._in_pass2:
                return out
            h = out[0] if isinstance(out, tuple) else out
            # Gate: always loop prefill (seq_len > 1) or only high-surprise decode tokens!
            is_decode = (h.shape[1] == 1)
            should_loop = True
            if is_decode:
                self.total_decode_steps += 1
                if self._h_i_ref is not None:
                    rel_shift = float((h - self._h_i_ref).float().norm().item() / (self._h_i_ref.float().norm().item() + 1e-6))
                    should_loop = (rel_shift >= self.thresh)
            if not should_loop:
                return out
            if is_decode:
                self.looped_decode_steps += 1
            self._in_pass2 = True
            try:
                pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
                if pkv is not None and self._pre_lens:
                    for off, idx in enumerate(range(self.band_i, self.band_j)):
                        _truncate_cache_layer(pkv, idx, self._pre_lens[off])
                h = self.bridge.apply(h)
                for idx in range(self.band_i, self.band_j):
                    fn = self._orig_forwards.get(idx, self.layers[idx].forward)
                    o2 = fn(h, *args, **self._saved_kwargs)
                    h = o2[0] if isinstance(o2, tuple) else o2
            finally:
                self._in_pass2 = False
            return (h,) + out[1:] if isinstance(out, tuple) else h

        self.layers[self.band_i].forward = wrapped_i
        self.layers[self.band_j - 1].forward = wrapped_j
        return self

    def __exit__(self, *exc):
        for idx, fn in self._orig_forwards.items():
            self.layers[idx].forward = fn


@torch.no_grad()
def run_eval(model, tok, device, tasks, ctrl: Optional[SelectiveEpistemicRYSController]):
    recs = []
    if ctrl is not None:
        ctrl.__enter__()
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
            n_think, n_ans = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
            ver = ttca_gate.verify_task(task, text)
            recs.append(
                ttca_gate.TTCARecord(
                    task_id=task.task_id, tier=task.tier, kind=task.kind,
                    response_text=text, n_think=n_think, n_ans=n_ans,
                    prefill_s=0.05, decode_s=max(0.01, wall - 0.05),
                    rho_depth=1.0, verification=ver,
                )
            )
    finally:
        if ctrl is not None:
            ctrl.__exit__(None, None, None)
    return recs


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [P12-2 / G44 (A100-80GB): SELECTIVE EPISTEMIC-GATED 40.19 KB PROCRUSTES RYS ON 14B] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    tasks = ttca_gate.get_frozen_suite()

    # Calibrate 40.19 KB Procrustes Loop-Bridge [14..24) + measure natural relative shift distribution
    hi, hj = collect_hi_hj(model, tok, device, [t.prompt for t in tasks[:6]], 14, 24)
    rel_shifts = ((hj.float() - hi.float()).norm(dim=-1) / (hi.float().norm(dim=-1) + 1e-6))
    q50 = float(torch.quantile(rel_shifts, 0.50).item())
    q75 = float(torch.quantile(rel_shifts, 0.75).item())
    q85 = float(torch.quantile(rel_shifts, 0.85).item())
    bridge = fit_procrustes_loop_bridge(hi, hj, 14, 24, rank=8, blend=0.85).to(device, dtype)
    print(f"  [Calibrated] Bridge={bridge.quantized_bytes/1024:.2f} KB | rel_shift quantiles: q50={q50:.3f}, q75={q75:.3f}, q85={q85:.3f}", flush=True)

    stock_recs = run_eval(model, tok, device, tasks, None)
    sm = ttca_gate.aggregate_records(stock_recs, "stock_k1")
    print(f"  -> 14b_stock_k1          | pass@1={sm.pass_at_1*100:5.1f}% ({sm.n_passed}/12) | TPS={sm.v_tps:4.1f} | E[TTCA]={sm.e_ttca_s:.2f}s", flush=True)

    results = []
    for name, th in [("selective_q50", q50), ("selective_q75", q75), ("selective_q85", q85)]:
        ctrl = SelectiveEpistemicRYSController(model, 14, 24, bridge, rel_shift_thresh=th)
        recs = run_eval(model, tok, device, tasks, ctrl)
        m = ttca_gate.aggregate_records(recs, name)
        loop_pct = (ctrl.looped_decode_steps / max(1, ctrl.total_decode_steps)) * 100.0
        w2r = sum(1 for r, b in zip(recs, stock_recs) if r.verification.passed and not b.verification.passed)
        r2w = sum(1 for r, b in zip(recs, stock_recs) if b.verification.passed and not r.verification.passed)
        rec = {
            "name": name, "thresh": round(th, 4), "looped_tok_pct": round(loop_pct, 1),
            "passed": m.n_passed, "pass_rate": round(m.pass_at_1, 4),
            "tps": round(m.v_tps, 1), "ettca_s": round(m.e_ttca_s, 3), "w2r": w2r, "r2w": r2w,
        }
        results.append(rec)
        print(
            f"  -> {name:21s} | looped={loop_pct:4.1f}% | pass@1={m.pass_at_1*100:5.1f}% ({m.n_passed}/12) | TPS={m.v_tps:4.1f} | E[TTCA]={m.e_ttca_s:.2f}s | W->R={w2r} R->W={r2w}",
            flush=True,
        )

    out = {"hardware": hw, "wall_clock_s": round(time.time() - t0, 2), "stock_ettca_s": round(sm.e_ttca_s, 3), "stock_passed": sm.n_passed, "sweeps": results}
    Path("/tmp/p12_2_selective_epistemic_14b_rys.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p12_2_selective_epistemic_14b_rys.json", flush=True)


if __name__ == "__main__":
    main()

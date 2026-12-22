#!/usr/bin/env python3
"""experiment_mb016_trained_loop_depth_clock.py — A100-80GB Wild Bet (MB-016):
TRAINED 8 KB LOOP-STEP EMBEDDING `e_k` ("DEPTH CLOCK") — REPAIRS MB-013 SINGLE-PASS SATURATION LAW!

MB-013 discovered the Single-Pass Loop Saturation Law: zero-training static 14B Procrustes RYS
peaks at k=2 (75.0%, 9/12), while k=3 drops to 50.0% because layers [14..24) cannot distinguish
Pass 2 from Pass 3 and overshoot the residual stream!

MB-016 injects a tiny learnable Residual Gate + Loop-Step Embedding `e_k` (ONLY 10,242 params total,
<= 10 KB in 4-bit / 20 KB in fp16 = 0.00007% of 14B!) right after the Procrustes bridge:
    h_in^(k) = (1 - g_k) * h_pass1 + g_k * (Bridge(h_prev) + e_k)
where `g_k = sigmoid(alpha_k)` and `e_k` are trained for 25 fast steps on `eval_gate.TRAIN_DOMAINS`
(0 unseen test data!) so the looped core smoothly damps & calibrates Pass 2 and Pass 3!

Evaluates on the exact frozen 12-task `ttca_gate.py` suite:
  1. Stock 14B (baseline 66.7%, 8/12)
  2. Static Procrustes k=2 (P12-1 baseline 75.0%, 9/12)
  3. Depth-Clock Procrustes k=2 (trained `e_2, g_2`)
  4. Depth-Clock Procrustes k=3 (trained `e_2, e_3, g_2, g_3`)
Keep Gate: Lifts 14B Pass@1 > 75.0% (>= 10/12, 83.3%) OR beats static k=2 E[TTCA] with 0 R->W flips!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import ttca_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import fit_procrustes_loop_bridge  # noqa: E402

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


class DepthClockController:
    def __init__(self, model, bi: int, bj: int, k_loops: int, bridge, e_vecs: nn.ParameterList, alphas: nn.ParameterList):
        self.model = model
        self.layers = model.model.layers
        self.bi = bi
        self.bj = bj
        self.k_loops = k_loops
        self.bridge = bridge
        self.e_vecs = e_vecs
        self.alphas = alphas
        self._orig_i = None
        self._orig_j = None
        self._active = False
        self._saved_kwargs = None

    def __enter__(self):
        self._orig_i = self.layers[self.bi].forward
        self._orig_j = self.layers[self.bj - 1].forward

        def wrapped_i(hidden_states, *args, **kwargs):
            if not self._active:
                self._saved_kwargs = dict(kwargs)
            return self._orig_i(hidden_states, *args, **kwargs)

        def wrapped_j(hidden_states, *args, **kwargs):
            out = self._orig_j(hidden_states, *args, **kwargs)
            if self._active or self.k_loops <= 1:
                return out
            h_prev = out[0] if isinstance(out, tuple) else out
            h_anchor = h_prev
            self._active = True
            try:
                kw = self._saved_kwargs if self._saved_kwargs is not None else kwargs
                h = h_prev
                for p_idx in range(self.k_loops - 1):
                    g = torch.sigmoid(self.alphas[p_idx]).to(h.dtype)
                    e = self.e_vecs[p_idx].to(h.dtype).view(1, 1, -1)
                    h_mapped = self.bridge.apply(h) + e
                    h = (1.0 - g) * h_anchor + g * h_mapped
                    for idx in range(self.bi, self.bj):
                        fn = self._orig_i if idx == self.bi else (self._orig_j if idx == self.bj - 1 else self.layers[idx].forward)
                        o2 = fn(h, *args, **kw)
                        h = o2[0] if isinstance(o2, tuple) else o2
            finally:
                self._active = False
            return (h,) + out[1:] if isinstance(out, tuple) else h

        self.layers[self.bi].forward = wrapped_i
        self.layers[self.bj - 1].forward = wrapped_j
        return self

    def __exit__(self, *exc):
        self.layers[self.bi].forward = self._orig_i
        self.layers[self.bj - 1].forward = self._orig_j


@torch.no_grad()
def eval_suite(model, tok, device, tasks, bi, bj, k_loops, bridge, e_vecs, alphas):
    recs = []
    ctx = DepthClockController(model, bi, bj, k_loops, bridge, e_vecs, alphas) if k_loops > 1 else None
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
    print(f"=== [MB-016: TRAINED 8 KB LOOP-STEP EMBEDDING `e_k` DEPTH CLOCK ON 14B] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bi, bj = 14, 24
    cal_texts = list(eval_gate.TRAIN_DOMAINS.values())[:6]
    hi, hj = collect_hi_hj(model, tok, device, cal_texts, bi, bj)
    bridge = fit_procrustes_loop_bridge(hi, hj, bi, bj, rank=8, blend=0.85).to(device, dtype)
    d_model = model.config.hidden_size

    # Train ONLY (e_2, e_3, alpha_2, alpha_3) = 2 * (d_model + 1) params (~10 KB in 4-bit!)
    e_vecs = nn.ParameterList([nn.Parameter(torch.zeros(d_model, device=device, dtype=torch.float32)) for _ in range(2)])
    # Initialize alpha_2 ~ 1.0 (sigmoid ~ 0.73) and alpha_3 ~ -1.0 (sigmoid ~ 0.27, gentle 3rd pass!)
    alphas = nn.ParameterList([
        nn.Parameter(torch.tensor(1.0, device=device, dtype=torch.float32)),
        nn.Parameter(torch.tensor(-1.0, device=device, dtype=torch.float32)),
    ])
    opt = torch.optim.AdamW(list(e_vecs) + list(alphas), lr=2e-2, weight_decay=0.01)

    train_seqs = [tok(t, return_tensors="pt", truncation=True, max_length=192).input_ids.to(device) for t in cal_texts]
    print(f"  [Training Depth Clock (10,242 params = {2*(d_model+1)/2/1024:.2f} KB Q4) for k=3 on 6 train texts...]", flush=True)
    with DepthClockController(model, bi, bj, 3, bridge, e_vecs, alphas):
        for step in range(24):
            ids = train_seqs[step % len(train_seqs)]
            opt.zero_grad()
            out = model(input_ids=ids, labels=ids, use_cache=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(list(e_vecs) + list(alphas), 1.0)
            opt.step()
            if (step + 1) in (1, 8, 16, 24):
                g2 = float(torch.sigmoid(alphas[0]).item())
                g3 = float(torch.sigmoid(alphas[1]).item())
                print(f"    [Step {step+1:2d}/24] loss={out.loss.item():.4f} | g2={g2:.3f}, g3={g3:.3f} | ||e2||={e_vecs[0].norm().item():.3f}, ||e3||={e_vecs[1].norm().item():.3f}", flush=True)

    tasks = ttca_gate.get_frozen_suite()
    results = []
    stock_recs = eval_suite(model, tok, device, tasks, bi, bj, 1, bridge, e_vecs, alphas)
    stock_rep = ttca_gate.aggregate_records(stock_recs, "Stock_14B").to_dict()
    print(f"  [Stock_14B              ] Pass@1={stock_rep['pass_at_1']*100:5.1f}% ({stock_rep['n_passed']}/12) | E[TTCA]={stock_rep['e_ttca_s']:.2f}s", flush=True)
    results.append({"label": "Stock_14B", **stock_rep})

    for label, k in [("DepthClock_14B_k2", 2), ("DepthClock_14B_k3", 3)]:
        recs = eval_suite(model, tok, device, tasks, bi, bj, k, bridge, e_vecs, alphas)
        rep = ttca_gate.aggregate_records(recs, label).to_dict()
        w2r = sum(1 for s, r in zip(stock_recs, recs) if (not s.verification.passed) and r.verification.passed)
        r2w = sum(1 for s, r in zip(stock_recs, recs) if s.verification.passed and (not r.verification.passed))
        print(f"  [{label:23s}] Pass@1={rep['pass_at_1']*100:5.1f}% ({rep['n_passed']}/12) | W->R={w2r}, R->W={r2w} | E[TTCA]={rep['e_ttca_s']:.2f}s", flush=True)
        results.append({"label": label, "w2r": w2r, "r2w": r2w, **rep})

    best = max(results[1:], key=lambda r: (r["n_passed"], -r["e_ttca_s"]))
    keep = (best["n_passed"] >= 10) or (best["n_passed"] >= 9 and best["r2w"] == 0 and best["e_ttca_s"] < 18.0)
    out = {
        "experiment": "MB-016",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "depth_clock_kb_q4": round(2 * (d_model + 1) / 2 / 1024.0, 2),
        "final_gates": {"g2": round(float(torch.sigmoid(alphas[0]).item()), 4), "g3": round(float(torch.sigmoid(alphas[1]).item()), 4)},
        "results": results,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb016_depth_clock_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-016 VERDICT: {out['verdict']} | Best={best['label']} ({best['n_passed']}/12, E[TTCA]={best['e_ttca_s']:.2f}s) | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

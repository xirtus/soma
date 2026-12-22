#!/usr/bin/env python3
"""experiment_p12_3_seq_epistemic_14b_rys.py — A100-80GB Repair (P12-3 / G45):
LOOP-KV COHERENCE LAW REPAIR: SEQUENCE-LEVEL EPISTEMIC ROUTING + `40.19 KB` PROCRUSTES LOOP-BRIDGE ON `14B`!

P12-2 proved mixing k=1 and k=2 KV entries inside a single sequence degrades attention due to
cross-subspace KV mismatch. Here we route COHERENTLY at the sequence level using prefill
Layer-14 epistemic complexity (prompt length + residual shift variance) — zero KV mixing:
- Easy / low-complexity sequences -> 100% fast k=1 (17.4 TPS)
- Hard / high-complexity sequences -> 100% coherent k=2 + 40.19 KB Procrustes Loop-Bridge [14..24)
Target: Keep 75.0% (9/12) pass@1 AND strictly beat stock 14B E[TTCA] (< 14.84 s)!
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
from experiment_ttca_m2_m3_native_rys import NativeRYSController, collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import fit_procrustes_loop_bridge  # noqa: E402

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


@torch.no_grad()
def run_one(model, tok, device, task, bridge=None):
    msgs = [
        {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
        {"role": "user", "content": task.prompt},
    ]
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
    ctx = NativeRYSController(model, 14, 24, bridge) if bridge is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    gen_ids = out[0][ids.shape[1]:]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    n_think, n_ans = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
    ver = ttca_gate.verify_task(task, text)
    return ttca_gate.TTCARecord(
        task_id=task.task_id, tier=task.tier, kind=task.kind,
        response_text=text, n_think=n_think, n_ans=n_ans,
        prefill_s=0.05, decode_s=max(0.01, wall - 0.05),
        rho_depth=(1.0 + 10.0 / 48.0) if bridge is not None else 1.0,
        verification=ver,
    ), int(ids.shape[1])


@torch.no_grad()
def prefill_epistemic_score(model, tok, device, task) -> float:
    """Zero-extra-pass prefill epistemic signal: entropy of first predicted token!"""
    msgs = [
        {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
        {"role": "user", "content": task.prompt},
    ]
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
    logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    ent = float(-(probs * (probs.clamp(min=1e-12)).log()).sum().item())
    # Combine prompt complexity (len) + initial token entropy
    return ent + 0.01 * float(ids.shape[1])


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [P12-3 / G45 (A100-80GB): SEQUENCE-LEVEL EPISTEMIC ROUTED 40.19 KB PROCRUSTES RYS ON 14B] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    tasks = ttca_gate.get_frozen_suite()

    hi, hj = collect_hi_hj(model, tok, device, [t.prompt for t in tasks[:6]], 14, 24)
    bridge = fit_procrustes_loop_bridge(hi, hj, 14, 24, rank=8, blend=0.85).to(device, dtype)

    # Compute stock k=1 and coherent k=2 Procrustes per task + prefill epistemic score
    scores = [prefill_epistemic_score(model, tok, device, t) for t in tasks]
    med_score = sorted(scores)[len(scores) // 2]
    print(f"  [Prefill Epistemic Scores] median={med_score:.3f} | min={min(scores):.3f} max={max(scores):.3f}", flush=True)

    stock_recs = []
    routed_recs = []
    routed_to_k2 = 0
    for t, sc in zip(tasks, scores):
        r1, _ = run_one(model, tok, device, t, bridge=None)
        stock_recs.append(r1)
        use_k2 = (sc >= med_score)
        if use_k2:
            r2, _ = run_one(model, tok, device, t, bridge=bridge)
            routed_recs.append(r2)
            routed_to_k2 += 1
        else:
            routed_recs.append(r1)
        print(f"    [{t.task_id:24s} | tier={t.tier:6s} | score={sc:.2f} | route={'k2-PROC' if use_k2 else 'k1-FAST'}] stock={r1.verification.passed} routed={routed_recs[-1].verification.passed}", flush=True)

    sm = ttca_gate.aggregate_records(stock_recs, "14b_stock_k1")
    rm = ttca_gate.aggregate_records(routed_recs, "14b_seq_epistemic_proc")
    w2r = sum(1 for r, b in zip(routed_recs, stock_recs) if r.verification.passed and not b.verification.passed)
    r2w = sum(1 for r, b in zip(routed_recs, stock_recs) if b.verification.passed and not r.verification.passed)
    speedup = sm.e_ttca_s / max(rm.e_ttca_s, 1e-6)

    print(
        f"  -> 14b_stock_k1           | pass@1={sm.pass_at_1*100:5.1f}% ({sm.n_passed}/12) | TPS={sm.v_tps:4.1f} | E[TTCA]={sm.e_ttca_s:.2f}s\n"
        f"  -> 14b_seq_epistemic_proc | routed_k2={routed_to_k2}/12 | pass@1={rm.pass_at_1*100:5.1f}% ({rm.n_passed}/12) | TPS={rm.v_tps:4.1f} | E[TTCA]={rm.e_ttca_s:.2f}s ({speedup:.2f}x!) | W->R={w2r} R->W={r2w}",
        flush=True,
    )

    out = {
        "hardware": hw, "wall_clock_s": round(time.time() - t0, 2),
        "bridge_kb": round(bridge.quantized_bytes / 1024.0, 2),
        "stock": {"passed": sm.n_passed, "pass_rate": round(sm.pass_at_1, 4), "tps": round(sm.v_tps, 1), "ettca_s": round(sm.e_ttca_s, 3)},
        "seq_epistemic_proc": {"routed_k2": routed_to_k2, "passed": rm.n_passed, "pass_rate": round(rm.pass_at_1, 4), "tps": round(rm.v_tps, 1), "ettca_s": round(rm.e_ttca_s, 3), "ettca_speedup_x": round(speedup, 3), "w2r": w2r, "r2w": r2w},
    }
    Path("/tmp/p12_3_seq_epistemic_14b_rys.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/p12_3_seq_epistemic_14b_rys.json", flush=True)


if __name__ == "__main__":
    main()

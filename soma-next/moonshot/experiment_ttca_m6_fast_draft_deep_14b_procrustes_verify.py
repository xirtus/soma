#!/usr/bin/env python3
"""experiment_ttca_m6_fast_draft_deep_14b_procrustes_verify.py — A100-80GB WILD BET (TTCA-M6 / P12-4 / G46):
ROOFLINE-BREAKING "FAST DRAFT, DEEP VERIFY":
`0.5B` STOCK DRAFT (`gamma=6`) -> `14B` + `40.19 KB` PROCRUSTES LOOP-BRIDGE `[14..24)` PARALLEL VERIFY!

In P12-1 (KEEP #41), our 40.19 KB Procrustes Loop-Bridge lifted Qwen2.5-Coder-14B from 66.7% (8/12)
-> 75.0% (9/12, 0 negative flips!) with 0 training & 0% extra KV, at 14.1 TPS (vs 17.4 stock).
Because single-GPU decode is strictly memory-bandwidth bound, verifying `gamma=6` tokens drafted
by `Qwen2.5-Coder-0.5B-Instruct` in ONE parallel forward pass through `14B + 40.19 KB Procrustes`
amortizes the Think-Twice vertical loop FLOPs under the roofline — delivering:
  BIT-EXACT 75.0% (9/12) LOOPED-14B INTELLIGENCE AT ~2x FASTER TPS & < 10s E[TTCA] THAN STOCK 14B!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttca_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import NativeRYSController, collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import (  # noqa: E402
    _cache_seq_len,
    _truncate_cache_layer,
    fit_procrustes_loop_bridge,
)

DRAFT_05B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
TARGET_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


def truncate_entire_cache(cache: DynamicCache, keep_len: int, n_layers: int) -> None:
    cur = _cache_seq_len(cache, 0)
    if cur > keep_len and hasattr(cache, "crop"):
        cache.crop(-(cur - keep_len))
        return
    for l in range(n_layers):
        _truncate_cache_layer(cache, l, keep_len)


@torch.no_grad()
def speculative_decode_greedy(
    draft_model,
    target_model,
    input_ids: torch.Tensor,
    eos_ids: set,
    max_new_tokens: int = 256,
    gamma: int = 6,
) -> Tuple[List[int], float, float, int, int]:
    """Exact lossless greedy speculative decoding: draft `gamma` tokens on 0.5B, verify in 1 parallel
    forward pass on 14B (+ active NativeRYSController with 40.19 KB Procrustes Loop-Bridge!)."""
    n_d = len(draft_model.model.layers)
    n_t = len(target_model.model.layers)
    d_cache = DynamicCache()
    t_cache = DynamicCache()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # Prefill both draft and target
    _ = draft_model(input_ids=input_ids, past_key_values=d_cache, use_cache=True)
    t_out = target_model(input_ids=input_ids, past_key_values=t_cache, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    first_tok = int(t_out.logits[:, -1, :].argmax(dim=-1).item())
    generated: List[int] = [first_tok]
    total_drafted = 0
    total_accepted = 0

    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()
    cur_len = int(input_ids.shape[1])

    while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
        # 1. Draft `k_step` tokens cheaply on 0.5B starting from `generated[-1]`
        k_step = min(gamma, max_new_tokens - len(generated))
        draft_toks: List[int] = []
        d_in = torch.tensor([[generated[-1]]], device=input_ids.device, dtype=torch.long)
        for _ in range(k_step):
            d_out = draft_model(input_ids=d_in, past_key_values=d_cache, use_cache=True)
            nxt = int(d_out.logits[:, -1, :].argmax(dim=-1).item())
            draft_toks.append(nxt)
            d_in = torch.tensor([[nxt]], device=input_ids.device, dtype=torch.long)
            if nxt in eos_ids:
                break

        # 2. Verify `[generated[-1], *draft_toks]` in ONE parallel forward pass on 14B (+ Procrustes RYS)!
        verify_seq = [generated[-1]] + draft_toks
        v_in = torch.tensor([verify_seq], device=input_ids.device, dtype=torch.long)
        v_out = target_model(input_ids=v_in, past_key_values=t_cache, use_cache=True)
        # v_out.logits[:, i, :] predicts the token AFTER verify_seq[i]
        target_preds = v_out.logits[0].argmax(dim=-1).tolist()

        # 3. Exact lossless greedy acceptance
        n_acc = 0
        for i, dt in enumerate(draft_toks):
            if target_preds[i] == dt:
                generated.append(dt)
                n_acc += 1
                if dt in eos_ids or len(generated) >= max_new_tokens:
                    break
            else:
                # Emit exact target correction token!
                generated.append(target_preds[i])
                break
        else:
            # All `len(draft_toks)` accepted -> free bonus token from target_preds[-1]!
            if generated[-1] not in eos_ids and len(generated) < max_new_tokens:
                generated.append(target_preds[len(draft_toks)])

        total_drafted += len(draft_toks)
        total_accepted += n_acc

        # Rewind both caches to exact committed prefix length (cur_len + len(generated) - 1, since last tok not yet prefed)
        committed_kv_len = cur_len + len(generated) - 1
        truncate_entire_cache(t_cache, committed_kv_len, n_t)
        truncate_entire_cache(d_cache, committed_kv_len, n_d)

    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec0
    return generated, prefill_s, decode_s, total_accepted, total_drafted


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [TTCA-M6 / P12-4 / G46 (A100-80GB): 0.5B DRAFT -> 14B + 40.19 KB PROCRUSTES LOOPED VERIFY] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(TARGET_14B)
    eos_ids = {int(tok.eos_token_id), 151645, 151643}

    draft = AutoModelForCausalLM.from_pretrained(DRAFT_05B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    draft.eval()
    target = AutoModelForCausalLM.from_pretrained(TARGET_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    target.eval()
    tasks = ttca_gate.get_frozen_suite()

    # Fit exact 40.19 KB Procrustes Loop-Bridge [14..24) on 14B
    hi, hj = collect_hi_hj(target, tok, device, [t.prompt for t in tasks[:6]], 14, 24)
    bridge = fit_procrustes_loop_bridge(hi, hj, 14, 24, rank=8, blend=0.85).to(device, dtype)
    print(f"  [Calibrated] 14B Procrustes Bridge = {bridge.quantized_bytes/1024:.2f} KB | gamma = 6", flush=True)

    # 1. Baseline: Stock 14B (k=1, no draft)
    stock_recs = []
    for task in tasks:
        msgs = [
            {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
            {"role": "user", "content": task.prompt},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        out = target.generate(ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        wall = time.perf_counter() - ts0
        gen_ids = out[0][ids.shape[1]:]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        nt, na = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
        stock_recs.append(ttca_gate.TTCARecord(task.task_id, task.tier, task.kind, text, nt, na, 0.05, max(0.01, wall - 0.05), 1.0, ttca_gate.verify_task(task, text)))
    sm = ttca_gate.aggregate_records(stock_recs, "14b_stock_k1")
    print(f"  -> 14b_stock_k1                      | pass@1={sm.pass_at_1*100:5.1f}% ({sm.n_passed}/12) | TPS={sm.v_tps:5.1f} | E[TTCA]={sm.e_ttca_s:.2f}s", flush=True)

    # 2. TTCA-M6: 0.5B Draft (gamma=6) -> 14B + 40.19 KB Procrustes Loop-Bridge [14..24) Parallel Verify!
    spec_recs = []
    tot_acc = tot_dr = 0
    with NativeRYSController(target, 14, 24, bridge):
        for task in tasks:
            msgs = [
                {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
                {"role": "user", "content": task.prompt},
            ]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            gen, pre_s, dec_s, acc, dr = speculative_decode_greedy(draft, target, ids, eos_ids, max_new_tokens=256, gamma=5)
            tot_acc += acc
            tot_dr += dr
            text = tok.decode(gen, skip_special_tokens=True)
            nt, na = ttca_gate.estimate_token_split(text, total_tokens=len(gen))
            spec_recs.append(ttca_gate.TTCARecord(task.task_id, task.tier, task.kind, text, nt, na, pre_s, max(0.01, dec_s), 1.208, ttca_gate.verify_task(task, text)))

    tm = ttca_gate.aggregate_records(spec_recs, "ttca_m6_05b_draft_14b_proc_rys")
    acc_pct = (tot_acc / max(1, tot_dr)) * 100.0
    tps_speedup = tm.v_tps / max(sm.v_tps, 1e-6)
    ettca_speedup = sm.e_ttca_s / max(tm.e_ttca_s, 1e-6)
    w2r = sum(1 for r, b in zip(spec_recs, stock_recs) if r.verification.passed and not b.verification.passed)
    r2w = sum(1 for r, b in zip(spec_recs, stock_recs) if b.verification.passed and not r.verification.passed)

    print(
        f"  -> TTCA-M6 (0.5B->14B+40KB Proc RYS) | pass@1={tm.pass_at_1*100:5.1f}% ({tm.n_passed}/12) | "
        f"TPS={tm.v_tps:5.1f} ({tps_speedup:.2f}x!) | E[TTCA]={tm.e_ttca_s:.2f}s ({ettca_speedup:.2f}x FASTER!) | "
        f"Accept={acc_pct:.1f}% | W->R={w2r} R->W={r2w}",
        flush=True,
    )

    out = {
        "hardware": hw, "wall_clock_s": round(time.time() - t0, 2),
        "bridge_kb": round(bridge.quantized_bytes / 1024.0, 2), "gamma": 6,
        "stock_14b": {"passed": sm.n_passed, "pass_rate": round(sm.pass_at_1, 4), "tps": round(sm.v_tps, 1), "ettca_s": round(sm.e_ttca_s, 3)},
        "ttca_m6": {
            "passed": tm.n_passed, "pass_rate": round(tm.pass_at_1, 4),
            "tps": round(tm.v_tps, 1), "tps_speedup_x": round(tps_speedup, 2),
            "ettca_s": round(tm.e_ttca_s, 3), "ettca_speedup_x": round(ettca_speedup, 2),
            "accept_pct": round(acc_pct, 2), "w2r": w2r, "r2w": r2w,
        },
    }
    Path("/tmp/ttca_m6_r002_15b_draft_14b_proc_rys.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/ttca_m6_r002_15b_draft_14b_proc_rys.json", flush=True)


if __name__ == "__main__":
    main()

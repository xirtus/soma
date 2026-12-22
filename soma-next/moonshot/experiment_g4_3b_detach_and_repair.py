#!/usr/bin/env python3
"""experiment_g4_3b_detach_and_repair.py — G4 (M13_r006): 7B/14B -> Bare 3B Spine Detach + 4x Causal-dPPL O(1)-KV.

Scales G1's game-changer (7B -> 1.5B @ 7x O(1)-KV: Train 3/12->9/12, Held-Out Bo4 4/12->5/12) up 2x to:
  - Daily-Driver Spine: Qwen/Qwen2.5-Coder-3B-Instruct (36L, d=2048) + 4.0x Causal-dPPL O(1)-KV (9/36 full)!
  - Giant Teacher: Qwen/Qwen2.5-Coder-14B-Instruct (on A100) or Qwen/Qwen2.5-Coder-7B-Instruct (on L4/T4)
    with 1-turn traceback self-repair during Train harvest -> UNPLUGGED & DELETED (0 organs, 0 adapters!).
  - Evaluates bare standalone 3B @ 4.0x O(1)-KV on 12 Train + 12 Strictly Unseen Held-Out algorithms + Core PPL!
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import (  # noqa: E402
    HELDOUT_TASKS,
    TRAIN_TASKS,
    O1MaskWrapper,
    _extract_code,
    eval_ppl,
    eval_suite,
    newton_schulz_3,
)

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"


def _exec_with_err_worker(code: str, test_code: str, q: mp.Queue) -> None:
    ns: Dict[str, Any] = {}
    try:
        exec(code, ns, ns)
        exec(test_code, ns, ns)
        q.put((True, ""))
    except Exception as e:
        q.put((False, f"{type(e).__name__}: {e}"))


def verify_with_err(raw_text: str, test_code: str, timeout_s: float = 2.0) -> Tuple[bool, str]:
    code = _extract_code(raw_text)
    if not code:
        return False, "Empty code output"
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_with_err_worker, args=(code, test_code, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False, "TimeoutError"
    return q.get() if not q.empty() else (False, "UnknownError")


def harvest_with_repair(model, tok, device, tasks: List[Dict[str, str]]) -> Dict[str, str]:
    """Harvests verified solutions with 1-turn traceback self-repair."""
    winners: Dict[str, str] = {}
    model.eval()
    for t in tasks:
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(p_txt, return_tensors="pt").to(device)
        with torch.no_grad():
            og = model.generate(**inp, max_new_tokens=260, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        txt = tok.decode(og[0, inp.input_ids.shape[1] :], skip_special_tokens=True)
        ok, err = verify_with_err(txt, t["test"])
        if ok:
            winners[t["id"]] = txt
            continue
        # 1-Turn traceback self-repair!
        msgs_r = msgs + [
            {"role": "assistant", "content": txt},
            {"role": "user", "content": f"Your code failed the unit test with `{err}`. Fix the bug and return ONLY the corrected Python code."},
        ]
        p_r = tok.apply_chat_template(msgs_r, tokenize=False, add_generation_prompt=True)
        inp_r = tok(p_r, return_tensors="pt").to(device)
        with torch.no_grad():
            og_r = model.generate(**inp_r, max_new_tokens=260, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        txt_r = tok.decode(og_r[0, inp_r.input_ids.shape[1] :], skip_special_tokens=True)
        ok_r, _ = verify_with_err(txt_r, t["test"])
        if ok_r:
            winners[t["id"]] = txt_r
    return winners


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    giant_id = GIANT_14B if vram_gb >= 35.0 else GIANT_7B
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [G4 / M13_r006: {giant_id.split('/')[-1]} -> Bare 3B @ 4.0x Causal O(1)-KV] on {hw} ({vram_gb:.1f} GB) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(giant_id)
    giant = AutoModelForCausalLM.from_pretrained(giant_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    winners = harvest_with_repair(giant, tok, device, TRAIN_TASKS)
    print(f"  [Offline Giant {giant_id.split('/')[-1]} + 1-Turn Repair Harvest] {len(winners)}/12 verified Train wins!", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # Load Bare 3B Spine (36L) & profile zero-gradient Causal-dPPL 4.0x O(1)-KV (9/36 full layers!)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_layers = len(host.model.layers)
    wrappers = []
    for i in range(n_layers):
        w = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=False)
        host.model.layers[i] = w
        wrappers.append(w)

    # Zero-gradient Causal-dPPL profiling on 1024-token Rust calibration
    long_txt = "\n\n".join(list(eval_gate.TRAIN_DOMAINS.values()) * 3)
    cal_ids = tok(long_txt, return_tensors="pt").input_ids[:, :1024].to(device)
    with torch.no_grad():
        base_cal = math.exp(min(float(host(input_ids=cal_ids, labels=cal_ids, use_cache=False).loss.item()), 20.0))
        dppls = []
        for i in range(n_layers):
            wrappers[i].enabled = True
            pi = math.exp(min(float(host(input_ids=cal_ids, labels=cal_ids, use_cache=False).loss.item()), 20.0))
            wrappers[i].enabled = False
            dppls.append((pi - base_cal, i))
    dppls.sort(reverse=True)
    causal_top9 = sorted([int(idx) for _, idx in dppls[:9]])
    for i in range(n_layers):
        wrappers[i].enabled = (i not in causal_top9)
    print(f"  [3B Causal-dPPL 4.0x O(1)-KV] Top-9/36 full layers: {causal_top9}", flush=True)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold Bare 3B @ 4.0x O(1)-KV] Train Greedy={pre_tr['greedy']}/12 | "
        f"STRICTLY UNSEEN Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # No-AdamW Null-Space Muon Fold (q/v/o_proj on 6 mid-upper layers)
    fold_layers = [10, 15, 20, 25, 30, 33]
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(host.model.layers[l].layer.self_attn.q_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(host.model.layers[l].layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    task_by_id = {t["id"]: t for t in TRAIN_TASKS}
    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + sol + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    plastic, p_meta = [], {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)

    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic}
    host.train()
    lr = 2.5e-3
    used_steps, tot_loss = 0, 999.0
    for step in range(36):
        used_steps = step + 1
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / len(samples)
            loss.backward()
            tot_loss += float(loss.item())
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_((-lr * scale * sd).to(p.dtype))
        if (step + 1) % 9 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [G4 3B Fold] step {step+1}/36 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break
    for p in plastic:
        p.requires_grad_(False)
    host.eval()

    post_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - pre_ppl) / pre_ppl * 100.0
    post_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    post_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [POST-FOLD DETACHED BARE 3B @ 4.0x O(1)-KV (0 organs, 0 adapters!)]\n"
        f"    Train Greedy:           {pre_tr['greedy']}/12 -> {post_tr['greedy']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL Drift:    {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}%!)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "giant_teacher": giant_id, "host": HOST_3B,
        "causal_4x_full_layers": causal_top9,
        "giant_harvest_count": len(winners),
        "fold_steps": used_steps, "final_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g4_3b_detach_and_repair.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== G4 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

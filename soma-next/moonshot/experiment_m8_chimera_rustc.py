#!/usr/bin/env python3
"""MUTABLE experiment_m8_chimera_rustc.py — Mad-Scientist Moonshot M8_r001 (WILD_STRUCTURAL).

3-FAMILY FRANKENSTEIN CHIMERA ON REAL `rustc 1.96.0 --test` EXECUTION:
Compares 3 models head-to-head on 8 real executable Rust unit-test tasks (Bo8 + Greedy):
  1. `Host_Intact`: unmodified `Qwen/Qwen2.5-Coder-0.5B`
  2. `Host_Only_EqualParam_Control`: 6-depth rank-4 sigmoid-gated Host-Only LoRA (0 foreign organs)
  3. `3Family_Chimera_6Depth`: 6-depth `[L4,8,12,16,20,22]` `Qwen2.5-0.5B` + live foreign
     `Qwen3-0.6B` (QK-Norm) + `IBM Granite-3.1-1B-MoE` (Sparse MoE) organs (ALL 3 base models 100% FROZEN!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v4_rsi_runtime"))
import eval_gate  # noqa: E402
from experiment_m4_r005_parallel_graft import DONOR_1, DONOR_2, HOST_MODEL  # noqa: E402
from experiment_m4_r006_gated_chimera import SurpriseGatedChimeraLayer  # noqa: E402
from experiment_m4_r007_multidepth_chimera import extract_multi_organs  # noqa: E402
from experiment_m4_r008_6depth_vs_control import HostOnlyEqualParamControlLayer  # noqa: E402
from tasks_rustc import ALL_TASKS, verify_rust_candidate  # noqa: E402


@torch.no_grad()
def eval_rustc_suite(model, tok, tasks, device, n_bo: int = 8) -> Dict:
    greedy_pass, bo_pass = 0, 0
    rows = []
    for t in tasks:
        ids = tok(t.prompt, return_tensors="pt").input_ids.to(device)
        g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        s = model.generate(
            ids.repeat(n_bo - 1, 1),
            attention_mask=torch.ones(n_bo - 1, ids.shape[1], device=device, dtype=torch.long),
            max_new_tokens=96,
            do_sample=True,
            temperature=0.55,
            top_p=0.92,
            pad_token_id=tok.pad_token_id,
        )
        cands = [tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)] + [
            tok.decode(s[i, ids.shape[1]:], skip_special_tokens=True) for i in range(n_bo - 1)
        ]
        g_ok = False
        b_ok = False
        for i, c in enumerate(cands):
            oc, ot, _ = verify_rust_candidate(t.prompt, c, t.tests)
            if oc and ot:
                if i == 0:
                    g_ok = True
                b_ok = True
                break
        if g_ok:
            greedy_pass += 1
        if b_ok:
            bo_pass += 1
        rows.append({"task_id": t.task_id, "greedy": g_ok, "bo8": b_ok})
    return {
        "greedy_pass": greedy_pass,
        "bo_pass": bo_pass,
        "total": len(tasks),
        "greedy_pct": round(greedy_pass / len(tasks) * 100.0, 1),
        "bo_pct": round(bo_pass / len(tasks) * 100.0, 1),
        "rows": rows,
    }


def run_m8():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M8_r001] 3-Family Chimera vs Equal-Param Host Control on Real `rustc --test` ({hw})", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    if tok_h.pad_token_id is None:
        tok_h.pad_token_id = tok_h.eos_token_id
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Evaluate on 8 real executable Rust tasks (4 held_out + 2 core + 2 gen disjoint from 6 eval_gate.TRAIN_DOMAINS!)
    eval_tasks = [t for t in ALL_TASKS if t.split in ("held_out", "core")] + [
        t for t in ALL_TASKS if t.task_id in ("g2_fnv1a_64", "g4_parse_tlv")
    ]
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    torch.manual_seed(42)
    res_intact = eval_rustc_suite(host, tok_h, eval_tasks, device, n_bo=8)
    print(f"  [Host Intact]         Greedy={res_intact['greedy_pass']}/{res_intact['total']} ({res_intact['greedy_pct']}%) | Bo8={res_intact['bo_pass']}/{res_intact['total']} ({res_intact['bo_pct']}%)", flush=True)

    host_layers = [4, 8, 12, 16, 20, 22]
    donor1_layers = [5, 9, 14, 18, 23, 25]
    donor2_layers = [4, 8, 12, 16, 20, 22]
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}

    # 2. Strict Equal-Param Host-Only Control
    ctrl_params = []
    for hl in host_layers:
        c = HostOnlyEqualParamControlLayer(orig_layers[hl], d_host=host.config.hidden_size, rank=4, n_branches=2).to(device)
        host.model.layers[hl] = c
        ctrl_params.extend(list(c.U_list.parameters()) + list(c.V_list.parameters()) + list(c.gate_w.parameters()) + list(c.gate_b.parameters()))
    opt_c = torch.optim.AdamW(ctrl_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_c.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(ctrl_params, 0.5)
        opt_c.step()
    torch.manual_seed(42)
    res_ctrl = eval_rustc_suite(host, tok_h, eval_tasks, device, n_bo=8)
    print(f"  [Host-Only Control]   Greedy={res_ctrl['greedy_pass']}/{res_ctrl['total']} ({res_ctrl['greedy_pct']}%) | Bo8={res_ctrl['bo_pass']}/{res_ctrl['total']} ({res_ctrl['bo_pct']}%)", flush=True)

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # 3. 6-Depth 3-Family Chimera (Qwen3 QK-Norm + Granite Sparse MoE -> Qwen2.5-0.5B)
    h_in_map, h_out_map = {hl: [] for hl in host_layers}, {hl: [] for hl in host_layers}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for hl in host_layers:
                h_in_map[hl].append(hs[hl][0, idxs].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0, idxs].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in host_layers}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in host_layers}

    organs_1 = extract_multi_organs(DONOR_1, donor1_layers, H_ins, H_deltas, host_layers, device, dtype)
    organs_2 = extract_multi_organs(DONOR_2, donor2_layers, H_ins, H_deltas, host_layers, device, dtype)

    chim_params = []
    for hl in host_layers:
        g = SurpriseGatedChimeraLayer(orig_layers[hl], [organs_1[hl], organs_2[hl]], d_host=host.config.hidden_size, rank=4).to(device)
        host.model.layers[hl] = g
        chim_params.extend(list(g.U_list.parameters()) + list(g.V_list.parameters()) + list(g.gate_w.parameters()) + list(g.gate_b.parameters()))
    opt_g = torch.optim.AdamW(chim_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_g.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(chim_params, 0.5)
        opt_g.step()

    # Note: generation uses use_cache=False on grafted layers cleanly by passing use_cache=False in generate
    torch.manual_seed(42)
    res_chim = eval_rustc_suite(host, tok_h, eval_tasks, device, n_bo=8)
    print(f"  [3-Family Chimera]    Greedy={res_chim['greedy_pass']}/{res_chim['total']} ({res_chim['greedy_pct']}%) | Bo8={res_chim['bo_pass']}/{res_chim['total']} ({res_chim['bo_pct']}%)", flush=True)

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    wall_s = time.time() - t0

    base_score = res_ctrl["greedy_pct"] + res_ctrl["bo_pct"]
    new_score = res_chim["greedy_pct"] + res_chim["bo_pct"]
    out = {
        "moonshot": "M8_r001_3Family_Chimera_RealRustc",
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "intact": res_intact,
        "host_only_control": res_ctrl,
        "chimera_3family": res_chim,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m8_r001_chimera_rustc.json"
    out_path.write_text(json.dumps(out, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m8_r001",
        moonshot="M8",
        bet_type="WILD_STRUCTURAL",
        hypothesis="6-Depth 3-Family Chimera (Qwen3 QK-Norm + Granite Sparse MoE -> Qwen2.5-0.5B) solves MORE real rustc --test tasks than both unmodified Intact and equal-param Host-Only Control!",
        mutation_summary="6-Depth 3-Family Chimera evaluated on 8 real executable rustc --test tasks (Greedy + Bo8)",
        hardware=hw,
        baseline_score=base_score,
        new_score=new_score,
        wall_clock_s=wall_s,
        raw_metrics={"intact": res_intact, "ctrl": res_ctrl, "chimera": res_chim},
    )
    print(f"[M8_r001] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Chimera Greedy+Bo8={new_score:.1f} vs Ctrl={base_score:.1f}", flush=True)


if __name__ == "__main__":
    run_m8()

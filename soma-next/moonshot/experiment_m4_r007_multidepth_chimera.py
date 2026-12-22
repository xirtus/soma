#!/usr/bin/env python3
"""MUTABLE experiment_m4_r007_multidepth_chimera.py — Mad-Scientist Moonshot M4_r007 (WILD_STRUCTURAL).

3-DEPTH SURPRISE-GATED MULTI-FAMILY CHIMERA SUPER-MODEL (TUNING M4_r006 KEEP = 100.39%):
- Scales M4_r006 from 1 grafted depth (L12) -> 3 depths ([L6, L12, L18] of Host Qwen2.5-0.5B),
  bolting paired foreign organs from BOTH Qwen3-0.6B (QK-Norm: [L7, L14, L21]) AND
  IBM Granite-3.1-1B-A400M (Sparse MoE: [L6, L12, L18]) in parallel onto intact Host layers!
- All 3 base models remain 100% FROZEN; only the compact rank-4 token-gated bridges train
  for 16 steps on the 6 TRAIN domains!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_m4_r005_parallel_graft import (  # noqa: E402
    DONOR_1,
    DONOR_2,
    HOST_MODEL,
    eval_ppl_dict,
    solve_ridge,
)
from experiment_m4_r006_gated_chimera import SurpriseGatedChimeraLayer  # noqa: E402

HOST_LAYERS = [6, 12, 18]
DONOR1_LAYERS = [7, 14, 21]  # Qwen3-0.6B (28L)
DONOR2_LAYERS = [6, 12, 18]  # Granite-3.1-1B-MoE (24L)


def extract_multi_organs(donor_id: str, donor_layers: List[int], H_ins: Dict[int, torch.Tensor], H_deltas: Dict[int, torch.Tensor], host_layers: List[int], device, dtype):
    tok_d = AutoTokenizer.from_pretrained(donor_id)
    mod_d = AutoModelForCausalLM.from_pretrained(donor_id, dtype=dtype).to(device)
    mod_d.eval()
    for p in mod_d.parameters():
        p.requires_grad_(False)

    d_in_map = {dl: [] for dl in donor_layers}
    d_out_map = {dl: [] for dl in donor_layers}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_d(code, return_tensors="pt").input_ids.to(device)
            hs = mod_d(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for dl in donor_layers:
                d_in_map[dl].append(hs[dl][0, idxs].float().cpu())
                d_out_map[dl].append(hs[dl + 1][0, idxs].float().cpu())

    organs = {}
    rotary = mod_d.model.rotary_emb
    for hl, dl in zip(host_layers, donor_layers):
        D_in = torch.cat(d_in_map[dl], dim=0)
        D_delta = torch.cat(d_out_map[dl], dim=0) - D_in
        P_in, b_in = solve_ridge(H_ins[hl], D_in, lam=12.0)
        P_out, _ = solve_ridge(D_delta, H_deltas[hl], lam=12.0)
        organs[hl] = (mod_d.model.layers[dl], rotary, P_in.to(device), b_in.to(device), P_out.to(device))
    del mod_d
    gc.collect()
    return organs


def run_m4_r007():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M4_r007] 3-Depth Surprise-Gated Multi-Family Chimera ({HOST_LAYERS}) on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_mean = float(np.mean(list(intact_held.values())))

    h_in_map = {hl: [] for hl in HOST_LAYERS}
    h_out_map = {hl: [] for hl in HOST_LAYERS}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for hl in HOST_LAYERS:
                h_in_map[hl].append(hs[hl][0, idxs].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0, idxs].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in HOST_LAYERS}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in HOST_LAYERS}

    organs_1 = extract_multi_organs(DONOR_1, DONOR1_LAYERS, H_ins, H_deltas, HOST_LAYERS, device, dtype)
    organs_2 = extract_multi_organs(DONOR_2, DONOR2_LAYERS, H_ins, H_deltas, HOST_LAYERS, device, dtype)

    orig_layers = {}
    all_params = []
    for hl in HOST_LAYERS:
        orig_layers[hl] = host.model.layers[hl]
        g = SurpriseGatedChimeraLayer(orig_layers[hl], [organs_1[hl], organs_2[hl]], d_host=host.config.hidden_size, rank=4).to(device)
        host.model.layers[hl] = g
        all_params.extend(list(g.U_list.parameters()) + list(g.V_list.parameters()) + list(g.gate_w.parameters()) + list(g.gate_b.parameters()))

    opt = torch.optim.AdamW(all_params, lr=8e-4, weight_decay=0.25)
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]
    for _ in range(16):
        opt.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step()

    graft_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    graft_mean = float(np.mean(list(graft_held.values())))
    gain_pct = (intact_mean - graft_mean) / intact_mean * 100.0
    survival_pct = intact_mean / max(graft_mean, 1e-6) * 100.0
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    wall_s = time.time() - t0

    print(f"  [3-Depth Multi-Family Chimera] Intact={intact_mean:.4f} -> Graft={graft_mean:.4f} ({gain_pct:+.2f}% vs INTACT! Survival={survival_pct:.2f}%)", flush=True)
    for k in intact_held:
        print(f"    {k:20s}: Intact={intact_held[k]:.4f} -> Graft={graft_held[k]:.4f} ({(intact_held[k]-graft_held[k])/intact_held[k]*100:+.2f}%)", flush=True)

    result = {
        "moonshot": "M4_r007_3Depth_MultiFamily_Chimera",
        "grafted_host_layers": HOST_LAYERS,
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "trainable_params": sum(p.numel() for p in all_params),
        "host_intact_ppl": round(intact_mean, 4),
        "graft_final_ppl": round(graft_mean, 4),
        "gain_vs_intact_pct": round(gain_pct, 2),
        "survival_pct": round(survival_pct, 2),
        "per_domain": {k: {"intact": round(intact_held[k], 4), "graft": round(graft_held[k], 4)} for k in intact_held},
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m4_r007_multidepth_chimera.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m4_r007",
        moonshot="M4",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Scaling Surprise-Gated Multi-Family Chimera (Qwen3 QK-Norm + Granite Sparse MoE -> Qwen2.5-0.5B) to 3 depths [L6,L12,L18] pushes survival even higher above 100.39% of Intact!",
        mutation_summary="3-Depth [L6,L12,L18] Surprise-Gated Parallel Qwen3+Granite-MoE -> intact Qwen2.5-0.5B (rank-4)",
        hardware=hw,
        baseline_score=100.0,
        new_score=round(survival_pct, 2),
        wall_clock_s=wall_s,
        raw_metrics=result,
    )
    print(f"[M4_r007] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Survival={survival_pct:.2f}% ({gain_pct:+.2f}% vs Intact!)", flush=True)


if __name__ == "__main__":
    run_m4_r007()

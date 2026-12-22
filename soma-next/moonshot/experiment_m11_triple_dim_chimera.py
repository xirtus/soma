#!/usr/bin/env python3
"""MUTABLE experiment_m11_triple_dim_chimera.py — Mad-Scientist Moonshot M11_r001 (WILD_STRUCTURAL).

TRIPLE-DIMENSION 3x SCALE-UP 3-FAMILY CHIMERA SUPER-MODEL:
  - Host:    Qwen/Qwen2.5-Coder-1.5B (28L, d=1536)
  - Organ 1: Qwen/Qwen3-1.7B (28L, d=2048, QK-Norm!)
  - Organ 2: ibm-granite/granite-3.1-1b-a400m-instruct (24L, d=1024, SPARSE MoE!)

THREE COMPLETELY DIFFERENT HIDDEN DIMENSIONS (1536 + 2048 + 1024) & ARCHITECTURES
fused at 25% depth density ([L4, L9, L14, L19, L23, L25]) — ALL 3 BASE MODELS 100% FROZEN!
Benchmarked head-to-head against:
  1. Unmodified Intact `Qwen/Qwen2.5-Coder-1.5B`
  2. Strict Equal-Parameter `1.5B` Host-Only Gated LoRA Control (0 foreign organs!)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_m4_r005_parallel_graft import eval_ppl_dict  # noqa: E402
from experiment_m4_r006_gated_chimera import SurpriseGatedChimeraLayer  # noqa: E402
from experiment_m4_r007_multidepth_chimera import extract_multi_organs  # noqa: E402
from experiment_m4_r008_6depth_vs_control import HostOnlyEqualParamControlLayer  # noqa: E402

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B"
DONOR_QWEN3_17B = "Qwen/Qwen3-1.7B"
DONOR_GRANITE_MOE = "ibm-granite/granite-3.1-1b-a400m-instruct"


def run_m11():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M11_r001] Triple-Dimension 3x Scale Chimera (d=1536 + d=2048 + d=1024) on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_15B)
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_mean = float(np.mean(list(intact_held.values())))
    print(f"  [Host Intact Qwen2.5-1.5B (d=1536)] Mean Held-Out PPL = {intact_mean:.4f}", flush=True)
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    host_layers = [4, 9, 14, 19, 23, 25]    # 28L host (21% depth density)
    d1_layers = [4, 9, 14, 19, 23, 25]      # 28L Qwen3-1.7B (d=2048)
    d2_layers = [3, 7, 12, 16, 20, 22]      # 24L Granite-1B-MoE (d=1024)
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}

    # 1. Strict Equal-Param 1.5B Host-Only Control (0 foreign organs!)
    ctrl_params = []
    for hl in host_layers:
        c = HostOnlyEqualParamControlLayer(orig_layers[hl], d_host=host.config.hidden_size, rank=4, n_branches=2).to(device)
        host.model.layers[hl] = c
        ctrl_params.extend(list(c.U_list.parameters()) + list(c.V_list.parameters()) + list(c.gate_w.parameters()) + list(c.gate_b.parameters()))
    opt_c = torch.optim.AdamW(ctrl_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_c.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(ctrl_params, 0.5)
        opt_c.step()
    ctrl_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    ctrl_mean = float(np.mean(list(ctrl_held.values())))
    ctrl_surv = intact_mean / ctrl_mean * 100.0
    print(f"  [Control: 1.5B Host-Only Gated LoRA (0 foreign organs)] PPL={ctrl_mean:.4f} (Survival={ctrl_surv:.2f}%)", flush=True)

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # 2. Extract Triple-Dimension Foreign Organs (Qwen3-1.7B d=2048 + Granite-1B-MoE d=1024)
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

    # Offload Host to CPU while extracting foreign organs so peak MPS RAM stays tiny!
    host.cpu()
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    organs_1 = extract_multi_organs(DONOR_QWEN3_17B, d1_layers, H_ins, H_deltas, host_layers, device, dtype)
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    organs_2 = extract_multi_organs(DONOR_GRANITE_MOE, d2_layers, H_ins, H_deltas, host_layers, device, dtype)
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    host.to(device)
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}

    chim_params = []
    for hl in host_layers:
        g = SurpriseGatedChimeraLayer(orig_layers[hl], [organs_1[hl], organs_2[hl]], d_host=host.config.hidden_size, rank=4).to(device)
        host.model.layers[hl] = g
        chim_params.extend(list(g.U_list.parameters()) + list(g.V_list.parameters()) + list(g.gate_w.parameters()) + list(g.gate_b.parameters()))

    opt_g = torch.optim.AdamW(chim_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_g.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(chim_params, 0.5)
        opt_g.step()

    chim_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    chim_mean = float(np.mean(list(chim_held.values())))
    chim_surv = intact_mean / chim_mean * 100.0
    chim_gain = (intact_mean - chim_mean) / intact_mean * 100.0
    delta_vs_ctrl = (ctrl_mean - chim_mean) / ctrl_mean * 100.0

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    wall_s = time.time() - t0

    print(
        f"  [Triple-Dim 1.5B+1.7B+1B-MoE Chimera] PPL={chim_mean:.4f} (Survival={chim_surv:.2f}%, {chim_gain:+.2f}% vs Intact | {delta_vs_ctrl:+.2f}% vs 1.5B Host Control!)",
        flush=True,
    )
    for k in intact_held:
        print(f"    {k:20s}: Intact={intact_held[k]:.4f} | HostCtrl={ctrl_held[k]:.4f} | TripleDimChimera={chim_held[k]:.4f}", flush=True)

    result = {
        "moonshot": "M11_r001_TripleDimension_3xScale_Chimera",
        "models": {"host": HOST_15B, "organ1": DONOR_QWEN3_17B, "organ2": DONOR_GRANITE_MOE},
        "dimensions": [1536, 2048, 1024],
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "host_intact_ppl": round(intact_mean, 4),
        "host_only_control_ppl": round(ctrl_mean, 4),
        "host_only_control_survival_pct": round(ctrl_surv, 2),
        "chimera_ppl": round(chim_mean, 4),
        "chimera_survival_pct": round(chim_surv, 2),
        "chimera_gain_vs_intact_pct": round(chim_gain, 2),
        "chimera_gain_vs_host_control_pct": round(delta_vs_ctrl, 2),
        "beats_host_only_control": chim_mean < ctrl_mean,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m11_r001_triple_dim_chimera.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m11_r001",
        moonshot="M11",
        bet_type="WILD_STRUCTURAL",
        hypothesis="3x Scale Triple-Dimension Chimera (Qwen2.5-1.5B d=1536 + Qwen3-1.7B d=2048 QK-Norm + Granite-1B-MoE d=1024) beats BOTH Intact 1.5B and strict equal-param 1.5B Host-Only Control!",
        mutation_summary="6-Depth Triple-Dimension [1536+2048+1024] 3-Family Chimera vs equal-param 1.5B Host Control",
        hardware=hw,
        baseline_score=round(ctrl_surv, 2),
        new_score=round(chim_surv, 2),
        wall_clock_s=wall_s,
        raw_metrics=result,
    )
    print(f"[M11_r001] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Chimera={chim_surv:.2f}% vs 1.5B Ctrl={ctrl_surv:.2f}% ({delta_vs_ctrl:+.2f}% pure cross-family lift!)", flush=True)


if __name__ == "__main__":
    run_m11()

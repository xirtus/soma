#!/usr/bin/env python3
"""MUTABLE experiment_m4_r009_12depth_frontier.py — M4_r009: 12-Depth 3-Family Chimera vs 12-Depth Equal-Param Control."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_m4_r005_parallel_graft import DONOR_1, DONOR_2, HOST_MODEL, eval_ppl_dict  # noqa: E402
from experiment_m4_r006_gated_chimera import SurpriseGatedChimeraLayer  # noqa: E402
from experiment_m4_r007_multidepth_chimera import extract_multi_organs  # noqa: E402
from experiment_m4_r008_6depth_vs_control import HostOnlyEqualParamControlLayer  # noqa: E402


def run_m4_r009():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M4_r009] 12-Depth 3-Family Chimera vs 12-Depth Equal-Param Host Control on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_mean = float(np.mean(list(intact_held.values())))
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    host_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23]
    donor1_layers = [2, 5, 7, 9, 12, 14, 16, 19, 21, 23, 25, 27]  # Qwen3-0.6B (28L)
    donor2_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 23]  # Granite-3.1-1B-MoE (24L)

    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}

    # 1. 12-Depth Host-Only Equal-Param Control
    ctrl_params = []
    for hl in host_layers:
        c = HostOnlyEqualParamControlLayer(orig_layers[hl], d_host=host.config.hidden_size, rank=4, n_branches=2).to(device)
        host.model.layers[hl] = c
        ctrl_params.extend(list(c.U_list.parameters()) + list(c.V_list.parameters()) + list(c.gate_w.parameters()) + list(c.gate_b.parameters()))
    opt_c = torch.optim.AdamW(ctrl_params, lr=6e-4, weight_decay=0.3)
    for _ in range(16):
        opt_c.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(ctrl_params, 0.5)
        opt_c.step()
    ctrl_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    ctrl_mean = float(np.mean(list(ctrl_held.values())))
    ctrl_surv = intact_mean / ctrl_mean * 100.0
    print(f"  [Control: 12-Depth Host-Only Gated LoRA] PPL={ctrl_mean:.4f} (Survival={ctrl_surv:.2f}%)", flush=True)

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # 2. 12-Depth 3-Family Chimera
    h_in_map = {hl: [] for hl in host_layers}
    h_out_map = {hl: [] for hl in host_layers}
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

    opt_g = torch.optim.AdamW(chim_params, lr=6e-4, weight_decay=0.3)
    for _ in range(16):
        opt_g.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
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

    print(f"  [12-Depth 3-Family Chimera] PPL={chim_mean:.4f} (Survival={chim_surv:.2f}%, {chim_gain:+.2f}% vs Intact | {delta_vs_ctrl:+.2f}% vs 12-Depth Host Control!)", flush=True)
    result = {
        "moonshot": "M4_r009_12Depth_Chimera_Frontier",
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "host_intact_ppl": round(intact_mean, 4),
        "host_only_control_ppl": round(ctrl_mean, 4),
        "host_only_control_survival_pct": round(ctrl_surv, 2),
        "chimera_12depth_ppl": round(chim_mean, 4),
        "chimera_12depth_survival_pct": round(chim_surv, 2),
        "chimera_gain_vs_intact_pct": round(chim_gain, 2),
        "chimera_gain_vs_host_control_pct": round(delta_vs_ctrl, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m4_r009_12depth_frontier.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m4_r009",
        moonshot="M4",
        bet_type="REFINEMENT",
        hypothesis="Scaling 3-Family Chimera to 12 depths pushes past M4_r008 (107.60%) and widens pure cross-family lift over equal-param Host-Only control.",
        mutation_summary="12-Depth (50% of model) 3-Family Chimera vs 12-Depth equal-param Host-Only Control",
        hardware=hw,
        baseline_score=round(ctrl_surv, 2),
        new_score=round(chim_surv, 2),
        wall_clock_s=wall_s,
        raw_metrics=result,
    )
    print(f"[M4_r009] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Chimera={chim_surv:.2f}% vs HostCtrl={ctrl_surv:.2f}% ({delta_vs_ctrl:+.2f}% lift!)", flush=True)


if __name__ == "__main__":
    run_m4_r009()

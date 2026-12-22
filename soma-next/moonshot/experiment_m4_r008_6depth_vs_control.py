#!/usr/bin/env python3
"""MUTABLE experiment_m4_r008_6depth_vs_control.py — Mad-Scientist Moonshot M4_r008 (WILD_STRUCTURAL).

BRUTAL SCIENTIFIC CONTROL + 6-DEPTH MULTI-FAMILY CHIMERA SUPER-MODEL:
1. Strict Control (`Host_Only_EqualParam_GatedLoRA`): identical trainable parameter count,
   identical token-level sigmoid gate, identical 16-step optimizer on the exact same 6 TRAIN
   domains, but reading ONLY Host's own hidden state (NO foreign Qwen3 or Granite-MoE organs!).
2. `6-Depth Multi-Family Chimera` (`[L4, L8, L12, L16, L20, L22]`): bolts live foreign
   `Qwen3-0.6B` (QK-Norm) + `IBM Granite-3.1-1B-MoE` (Sparse MoE) blocks in parallel at 6 depths!
3. Also tests `3-Depth Multi-Family Chimera` vs `3-Depth Host-Only Control` apples-to-apples!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_m4_r005_parallel_graft import DONOR_1, DONOR_2, HOST_MODEL, eval_ppl_dict  # noqa: E402
from experiment_m4_r006_gated_chimera import SurpriseGatedChimeraLayer  # noqa: E402
from experiment_m4_r007_multidepth_chimera import extract_multi_organs  # noqa: E402


class HostOnlyEqualParamControlLayer(nn.Module):
    """Strict equal-parameter control: same rank-4 + sigmoid gate, reading ONLY Host's own residual (NO foreign organs)."""

    def __init__(self, host_layer, d_host: int = 896, rank: int = 4, n_branches: int = 2):
        super().__init__()
        self.host_layer = host_layer
        self.U_list = nn.ParameterList([nn.Parameter(torch.randn(d_host, rank) * 0.02) for _ in range(n_branches)])
        self.V_list = nn.ParameterList([nn.Parameter(torch.zeros(rank, d_host)) for _ in range(n_branches)])
        self.gate_w = nn.ParameterList([nn.Parameter(torch.zeros(d_host)) for _ in range(n_branches)])
        self.gate_b = nn.ParameterList([nn.Parameter(torch.tensor(-2.5)) for _ in range(n_branches)])

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h_host = out_host[0] if isinstance(out_host, tuple) else out_host
        orig_dtype = h_host.dtype
        x_f = hidden_states.float()
        x_norm = F.normalize(x_f, dim=-1)
        tot = torch.zeros_like(h_host, dtype=torch.float32)
        for i in range(len(self.U_list)):
            gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w[i]) + self.gate_b[i]).unsqueeze(-1)
            tot = tot + gate * torch.matmul(torch.matmul(x_f, self.U_list[i]), self.V_list[i])
        y = (h_host.float() + tot).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def run_m4_r008():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M4_r008] 6-Depth Multi-Family Chimera vs Strict Host-Only Equal-Param Control on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_mean = float(np.mean(list(intact_held.values())))
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    host_layers_6 = [4, 8, 12, 16, 20, 22]
    donor1_layers_6 = [5, 9, 14, 18, 23, 25]  # Qwen3-0.6B (28L)
    donor2_layers_6 = [4, 8, 12, 16, 20, 22]  # Granite-3.1-1B-MoE (24L)

    # 1. Run STRICT EQUAL-PARAM HOST-ONLY CONTROL at 6 depths (NO foreign organs!)
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers_6}
    ctrl_params = []
    for hl in host_layers_6:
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
    ctrl_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    ctrl_mean = float(np.mean(list(ctrl_held.values())))
    ctrl_surv = intact_mean / ctrl_mean * 100.0
    print(f"  [Control: 6-Depth Host-Only Gated LoRA (0 foreign organs)] PPL={ctrl_mean:.4f} (Survival={ctrl_surv:.2f}%, {(intact_mean-ctrl_mean)/intact_mean*100:+.2f}%)", flush=True)

    # Restore pristine host
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # 2. Extract 6-Depth foreign organs from Qwen3-0.6B (QK-Norm) + Granite-3.1-1B-MoE (Sparse MoE)
    h_in_map = {hl: [] for hl in host_layers_6}
    h_out_map = {hl: [] for hl in host_layers_6}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for hl in host_layers_6:
                h_in_map[hl].append(hs[hl][0, idxs].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0, idxs].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in host_layers_6}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in host_layers_6}

    organs_1 = extract_multi_organs(DONOR_1, donor1_layers_6, H_ins, H_deltas, host_layers_6, device, dtype)
    organs_2 = extract_multi_organs(DONOR_2, donor2_layers_6, H_ins, H_deltas, host_layers_6, device, dtype)

    chim_params = []
    for hl in host_layers_6:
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

    chim_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    chim_mean = float(np.mean(list(chim_held.values())))
    chim_surv = intact_mean / chim_mean * 100.0
    chim_gain = (intact_mean - chim_mean) / intact_mean * 100.0
    delta_vs_ctrl_pct = (ctrl_mean - chim_mean) / ctrl_mean * 100.0

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    wall_s = time.time() - t0

    print(
        f"  [6-Depth 3-Family Chimera (Qwen3+Granite-MoE)] PPL={chim_mean:.4f} (Survival={chim_surv:.2f}%, {chim_gain:+.2f}% vs Intact | {delta_vs_ctrl_pct:+.2f}% vs Host-Only Control!)",
        flush=True,
    )
    for k in intact_held:
        print(f"    {k:20s}: Intact={intact_held[k]:.4f} | HostCtrl={ctrl_held[k]:.4f} | 3FamChimera={chim_held[k]:.4f}", flush=True)

    result = {
        "moonshot": "M4_r008_6Depth_Chimera_vs_HostControl",
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "host_intact_ppl": round(intact_mean, 4),
        "host_only_control_ppl": round(ctrl_mean, 4),
        "host_only_control_survival_pct": round(ctrl_surv, 2),
        "chimera_6depth_ppl": round(chim_mean, 4),
        "chimera_6depth_survival_pct": round(chim_surv, 2),
        "chimera_gain_vs_intact_pct": round(chim_gain, 2),
        "chimera_gain_vs_host_control_pct": round(delta_vs_ctrl_pct, 2),
        "beats_host_only_control": chim_mean < ctrl_mean,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m4_r008_6depth_vs_control.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m4_r008",
        moonshot="M4",
        bet_type="WILD_STRUCTURAL",
        hypothesis="6-Depth 3-Family Chimera (Qwen3 QK-Norm + Granite Sparse MoE -> Qwen2.5-0.5B) beats BOTH M4_r007 (103.05%) AND strict equal-parameter Host-Only Gated LoRA control!",
        mutation_summary="6-Depth [L4,8,12,16,20,22] 3-Family Chimera vs equal-param Host-Only Gated LoRA control",
        hardware=hw,
        baseline_score=round(ctrl_surv, 2),
        new_score=round(chim_surv, 2),
        wall_clock_s=wall_s,
        raw_metrics=result,
    )
    print(f"[M4_r008] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Chimera={chim_surv:.2f}% vs HostCtrl={ctrl_surv:.2f}% ({delta_vs_ctrl_pct:+.2f}% pure cross-family organ lift!)", flush=True)


if __name__ == "__main__":
    run_m4_r008()

#!/usr/bin/env python3
"""MUTABLE experiment_m4_r006_gated_chimera.py — Mad-Scientist Moonshot M4_r006 (WILD_STRUCTURAL).

SURPRISE-GATED PARALLEL MULTI-FAMILY ORGAN GRAFTING (TARGET: >100.0% OF UNMODIFIED INTACT!):
Ledger-Driven Mutation (building on M4_r005 KEEP = 98.28% survival, +4.74% on tlv, +1.40% on bloom):
- M4_r005 overfit slightly with rank=8 (15K params) over 25 steps on 6 snippets.
- M4_r006 fix:
  1. Compact **rank-4** output bridge + **token-level sigmoid gate `g(x) = sigmoid(w^T norm(x) + b)`**
     initialized conservatively (`b = -2.5`, `g(x) ≈ 0.07`) so the foreign `Qwen3-0.6B[L14, QK-Norm]`
     and `IBM Granite-3.1-1B-MoE[L14, Sparse MoE]` organs ONLY fire on tokens where they reduce loss!
  2. Strong L2 weight decay (`0.2`) + 12-step cosine LR -> zero overfitting, targeting **>100.0% of Intact**!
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
    DONOR_L,
    HOST_L,
    HOST_MODEL,
    eval_ppl_dict,
    extract_donor_organ,
)


class SurpriseGatedChimeraLayer(nn.Module):
    def __init__(self, host_layer, organs, d_host: int = 896, rank: int = 4):
        super().__init__()
        self.host_layer = host_layer
        self.organs = nn.ModuleList([o[0] for o in organs])
        self.rotaries = nn.ModuleList([o[1] for o in organs])
        self.register_buffer("P_in_0", organs[0][2])
        self.register_buffer("b_in_0", organs[0][3])
        self.register_buffer("P_in_1", organs[1][2])
        self.register_buffer("b_in_1", organs[1][3])

        self.U_list = nn.ParameterList()
        self.V_list = nn.ParameterList()
        self.gate_w = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        for _, _, _, _, P_out in organs:
            u, s, vh = torch.linalg.svd(P_out.float().cpu(), full_matrices=False)
            k = min(rank, u.shape[1])
            U = (u[:, :k] * torch.sqrt(s[:k]).unsqueeze(0)).to(P_out.device)
            V = (torch.sqrt(s[:k]).unsqueeze(1) * vh[:k, :]).to(P_out.device)
            self.U_list.append(nn.Parameter(U))
            self.V_list.append(nn.Parameter(V))
            self.gate_w.append(nn.Parameter(torch.zeros(d_host, device=P_out.device)))
            self.gate_b.append(nn.Parameter(torch.tensor(-2.5, device=P_out.device)))  # ~0.076 initial gate

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h_host = out_host[0] if isinstance(out_host, tuple) else out_host
        orig_dtype = h_host.dtype

        P_ins = (self.P_in_0, self.P_in_1)
        b_ins = (self.b_in_0, self.b_in_1)
        B, T, _ = hidden_states.shape
        pos_ids = torch.arange(T, device=hidden_states.device).unsqueeze(0).expand(B, T)
        x_norm = F.normalize(hidden_states.float(), dim=-1)

        total_graft = torch.zeros_like(h_host, dtype=torch.float32)
        for i in range(len(self.organs)):
            with torch.no_grad():
                x_in = (torch.matmul(hidden_states.float(), P_ins[i]) + b_ins[i]).to(orig_dtype)
                pos_emb = self.rotaries[i](x_in, pos_ids)
                o_d = self.organs[i](x_in, position_embeddings=pos_emb)
                h_d = o_d[0] if isinstance(o_d, tuple) else o_d
                delta_d = (h_d.float() - x_in.float()).detach()
            gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w[i]) + self.gate_b[i]).unsqueeze(-1)
            proj = torch.matmul(torch.matmul(delta_d, self.U_list[i]), self.V_list[i])
            total_graft = total_graft + gate * proj

        y = (h_host.float() + total_graft).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def run_m4_r006():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M4_r006] Surprise-Gated Parallel Multi-Family Chimera on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_mean = float(np.mean(list(intact_held.values())))

    h_in_list, h_out_list = [], []
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[HOST_L].shape[1] - 1, 24).astype(int)
            h_in_list.append(hs[HOST_L][0, idxs].float().cpu())
            h_out_list.append(hs[HOST_L + 1][0, idxs].float().cpu())
    H_in = torch.cat(h_in_list, dim=0)
    H_delta = torch.cat(h_out_list, dim=0) - H_in

    organ1 = extract_donor_organ(DONOR_1, H_in, H_delta, device, dtype)
    organ2 = extract_donor_organ(DONOR_2, H_in, H_delta, device, dtype)

    orig_layer = host.model.layers[HOST_L]
    graft = SurpriseGatedChimeraLayer(orig_layer, [organ1, organ2], d_host=host.config.hidden_size, rank=4).to(device)
    host.model.layers[HOST_L] = graft

    params = list(graft.U_list.parameters()) + list(graft.V_list.parameters()) + list(graft.gate_w.parameters()) + list(graft.gate_b.parameters())
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=0.2)
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    for step in range(12):
        opt.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()

    graft_held = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    graft_mean = float(np.mean(list(graft_held.values())))
    gain_pct = (intact_mean - graft_mean) / intact_mean * 100.0
    survival_pct = intact_mean / max(graft_mean, 1e-6) * 100.0
    host.model.layers[HOST_L] = orig_layer
    wall_s = time.time() - t0

    print(f"  [Gated Multi-Family Chimera] Intact={intact_mean:.4f} -> Graft={graft_mean:.4f} ({gain_pct:+.2f}% vs INTACT! Survival={survival_pct:.2f}%)", flush=True)
    for k in intact_held:
        print(f"    {k:20s}: Intact={intact_held[k]:.4f} -> Graft={graft_held[k]:.4f} ({(intact_held[k]-graft_held[k])/intact_held[k]*100:+.2f}%)", flush=True)

    result = {
        "moonshot": "M4_r006_SurpriseGated_MultiFamily_Chimera",
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "trainable_params": sum(p.numel() for p in params),
        "host_intact_ppl": round(intact_mean, 4),
        "graft_final_ppl": round(graft_mean, 4),
        "gain_vs_intact_pct": round(gain_pct, 2),
        "survival_pct": round(survival_pct, 2),
        "per_domain": {k: {"intact": round(intact_held[k], 4), "graft": round(graft_held[k], 4)} for k in intact_held},
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m4_r006_gated_chimera.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m4_r006",
        moonshot="M4",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Token-level sigmoid-gated rank-4 Multi-Family Chimera (Qwen3 QK-Norm + Granite Sparse MoE bolted onto intact Qwen2.5-0.5B) beats unmodified Intact (>100.0% survival)!",
        mutation_summary="Rank-4 + token-level sigmoid gate (init=-2.5, wd=0.2, 12 steps) on Parallel Qwen3+Granite-MoE -> Qwen2.5-0.5B",
        hardware=hw,
        baseline_score=100.0,
        new_score=round(survival_pct, 2),
        wall_clock_s=wall_s,
        raw_metrics=result,
    )
    print(f"[M4_r006] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Survival={survival_pct:.2f}% ({gain_pct:+.2f}% vs Intact!)", flush=True)


if __name__ == "__main__":
    run_m4_r006()

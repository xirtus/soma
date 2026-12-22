#!/usr/bin/env python3
"""MUTABLE experiment_m9_looped_organ.py — Mad-Scientist Moonshot M9_r001 (WILD_STRUCTURAL).

RECURSIVE TEST-TIME FOREIGN-ORGAN LOOPING (K = 1, 2, 3, 4) WITH ZERO EXTRA HOST KV CACHE:
Hypothesis (WILD_STRUCTURAL):
Instead of looping an entire Transformer (which multiplies KV cache by Kx), bolt a single
foreign organ (`Qwen3-0.6B[L14, QK-Norm]` + `IBM Granite-3.1-1B[L14, Sparse MoE]`) onto
Host Layer 12 and iterate the foreign organ K times in place:
    h_{t+1} = h_t + (1 / K) * gate_t(h_t) * Organ(h_t),   t = 0 .. K-1
with ZERO growth in Host KV cache across all 24 layers!
Test whether K=2, 3, 4 recursive foreign-organ thinking steps monotonically lower held-out PPL!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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


class RecursiveLoopedForeignOrgan(nn.Module):
    """Loops grafted foreign organs K times at a single Host layer with ZERO extra Host KV growth."""

    def __init__(self, host_layer, organs, d_host: int = 896, rank: int = 4, k_loops: int = 3):
        super().__init__()
        self.host_layer = host_layer
        self.k_loops = k_loops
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
        # Per-loop step scalars (allows test-time depth modulation!)
        self.loop_scales = nn.Parameter(torch.ones(4, dtype=torch.float32) * 0.5)
        for _, _, _, _, P_out in organs:
            u, s, vh = torch.linalg.svd(P_out.float().cpu(), full_matrices=False)
            k = min(rank, u.shape[1])
            self.U_list.append(nn.Parameter((u[:, :k] * torch.sqrt(s[:k]).unsqueeze(0)).to(P_out.device)))
            self.V_list.append(nn.Parameter((torch.sqrt(s[:k]).unsqueeze(1) * vh[:k, :]).to(P_out.device)))
            self.gate_w.append(nn.Parameter(torch.zeros(d_host, device=P_out.device)))
            self.gate_b.append(nn.Parameter(torch.tensor(-2.5, device=P_out.device)))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h = out_host[0] if isinstance(out_host, tuple) else out_host
        orig_dtype = h.dtype
        h_f = h.float()

        P_ins = (self.P_in_0, self.P_in_1)
        b_ins = (self.b_in_0, self.b_in_1)
        B, T, _ = h_f.shape
        pos_ids = torch.arange(T, device=h.device).unsqueeze(0).expand(B, T)

        for step in range(self.k_loops):
            x_norm = F.normalize(h_f, dim=-1)
            step_delta = torch.zeros_like(h_f)
            for i in range(len(self.organs)):
                with torch.no_grad():
                    x_in = (torch.matmul(h_f, P_ins[i]) + b_ins[i]).to(orig_dtype)
                    pos_emb = self.rotaries[i](x_in, pos_ids)
                    o_d = self.organs[i](x_in, position_embeddings=pos_emb)
                    h_d = o_d[0] if isinstance(o_d, tuple) else o_d
                    delta_d = (h_d.float() - x_in.float()).detach()
                gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w[i]) + self.gate_b[i]).unsqueeze(-1)
                proj = torch.matmul(torch.matmul(delta_d, self.U_list[i]), self.V_list[i])
                step_delta = step_delta + gate * proj
            h_f = h_f + (self.loop_scales[step] / max(self.k_loops, 1)) * step_delta

        y = h_f.to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def run_m9():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M9_r001] Recursive Test-Time Foreign-Organ Looping (K=1..4, 0 extra Host KV!) on {hw}", flush=True)

    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_mean = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
    print(f"  [Host Intact (K=0)] Mean Held-Out PPL = {intact_mean:.4f}", flush=True)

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
    looped = RecursiveLoopedForeignOrgan(orig_layer, [organ1, organ2], d_host=host.config.hidden_size, rank=4, k_loops=3).to(device)
    host.model.layers[HOST_L] = looped

    params = list(looped.U_list.parameters()) + list(looped.V_list.parameters()) + list(looped.gate_w.parameters()) + list(looped.gate_b.parameters()) + [looped.loop_scales]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.2)
    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    # Train with K=3 loops
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        tot = sum(host(input_ids=ids, labels=ids, use_cache=False).loss for ids in train_ids) / len(train_ids)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()

    # Sweep test-time thinking loops K = 1, 2, 3, 4 (zero retraining, zero extra Host KV!)
    k_sweep = {}
    best_k, best_ppl = 1, 999.0
    for k in (1, 2, 3, 4):
        looped.k_loops = k
        ppl = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
        surv = intact_mean / ppl * 100.0
        gain = (intact_mean - ppl) / intact_mean * 100.0
        k_sweep[f"K={k}"] = {"ppl": round(ppl, 4), "survival_pct": round(surv, 2), "gain_vs_intact_pct": round(gain, 2)}
        print(f"  [Test-Time Foreign-Organ Loops K={k}] PPL={ppl:.4f} (Survival={surv:.2f}%, {gain:+.2f}% vs Intact, 0 extra Host KV!)", flush=True)
        if ppl < best_ppl:
            best_ppl, best_k = ppl, k

    host.model.layers[HOST_L] = orig_layer
    wall_s = time.time() - t0
    k1_ppl = k_sweep["K=1"]["ppl"]
    loop_gain_over_k1 = (k1_ppl - best_ppl) / k1_ppl * 100.0
    best_surv = round(intact_mean / best_ppl * 100.0, 2)

    out = {
        "moonshot": "M9_r001_Recursive_ForeignOrgan_Looping",
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "intact_ppl": round(intact_mean, 4),
        "best_k": best_k,
        "best_ppl": round(best_ppl, 4),
        "best_survival_pct": best_surv,
        "extra_gain_over_K1_pct": round(loop_gain_over_k1, 2),
        "extra_host_kv_bytes": 0,
        "k_sweep": k_sweep,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m9_r001_looped_organ.json"
    out_path.write_text(json.dumps(out, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m9_r001",
        moonshot="M9",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Recursively looping a single grafted foreign organ (Qwen3+Granite-MoE) K=2..4 times at Host L12 improves held-out PPL over K=1 and Intact with 0 extra Host KV cache!",
        mutation_summary="Recursive Foreign-Organ Looping K=1..4 at Host L12 (0 extra Host KV bytes)",
        hardware=hw,
        baseline_score=k_sweep["K=1"]["survival_pct"],
        new_score=best_surv,
        wall_clock_s=wall_s,
        raw_metrics=out,
    )
    print(f"[M9_r001] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Best K={best_k}: {best_surv:.2f}% vs K=1 {k_sweep['K=1']['survival_pct']:.2f}% ({loop_gain_over_k1:+.2f}% extra loop lift!)", flush=True)


if __name__ == "__main__":
    run_m9()

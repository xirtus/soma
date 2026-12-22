#!/usr/bin/env python3
"""MUTABLE experiment_m4_chimera.py — Mad-Scientist Moonshot M4 (WILD_STRUCTURAL).

FRANKENSTEIN CROSS-FAMILY LAYER SPLICE (CHIMERA SPINE):
  - Host Model A:  Qwen/Qwen2.5-Coder-0.5B (24 layers, hidden_size=896)
  - Donor Model B: Qwen/Qwen3-0.6B (28 layers, hidden_size=1024, QK-Norm architecture!)

HYPOTHESIS (WILD_STRUCTURAL):
Can we physically RIP OUT Layer k of Host Model A (d=896) and SPLICE IN a live Transformer
block from a completely different model family/dimension Donor Model B (d=1024, QK-Norm)
using ONLY a closed-form ridge/Procrustes residual bridge (P_in: 896->1024, P_out: 1024->896)
computed from 6 tiny Rust training snippets (ZERO pretraining, ZERO backprop through the donor!)?

Compare on 4 strictly HELD-OUT Rust domains:
  1. `Host_Intact_PPL`: unmodified Qwen2.5-Coder-0.5B
  2. `Host_LayerK_Deleted_PPL`: ripping out Layer k with identity bypass (ablation reference)
  3. `Naive_Random_Splice_PPL`: splicing Donor B's layer with unaligned random orthogonal bridge
  4. `Chimera_Procrustes_Splice_PPL`: splicing Donor B's live QK-Norm block via closed-form
     ridge/Procrustes bridges P_in, P_out (0 gradient steps!)
  5. `Chimera_Plus_15Step_Bridge_Polish_PPL`: polishing ONLY the tiny P_in/P_out bridge (donor frozen!)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

HOST_MODEL = os.environ.get("M4_HOST_MODEL", "Qwen/Qwen2.5-Coder-0.5B")
DONOR_MODEL = os.environ.get("M4_DONOR_MODEL", "Qwen/Qwen3-0.6B")
HOST_LAYER_IDX = 12   # Middle layer of 24-layer Host (50% depth)
DONOR_LAYER_IDX = 14  # Middle layer of 28-layer Donor (50% depth)


class ChimeraSplicedLayer(nn.Module):
    """Residual-Delta Frankenstein Splice: preserves Host's 896-d identity residual intact
    and injects ONLY the foreign Donor block's delta: y = x + alpha * P_out(Donor(P_in(x)) - P_in(x)).
    """

    def __init__(self, donor_layer: nn.Module, donor_rotary: nn.Module, P_in: torch.Tensor, b_in: torch.Tensor, P_out: torch.Tensor, b_out: torch.Tensor, alpha: float = 0.5):
        super().__init__()
        self.donor_layer = donor_layer
        self.donor_rotary = donor_rotary
        self.P_in = nn.Parameter(P_in.float())
        self.b_in = nn.Parameter(b_in.float())
        self.P_out = nn.Parameter(P_out.float())
        self.b_out = nn.Parameter(b_out.float())
        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        orig_dtype = hidden_states.dtype
        x_in = (torch.matmul(hidden_states.float(), self.P_in) + self.b_in).to(orig_dtype)
        B, T, _ = x_in.shape
        pos_ids = torch.arange(T, device=x_in.device).unsqueeze(0).expand(B, T)
        pos_emb = self.donor_rotary(x_in, pos_ids)

        out = self.donor_layer(x_in, position_embeddings=pos_emb)
        h_donor = out[0] if isinstance(out, tuple) else out
        delta_donor = h_donor.float() - x_in.float()

        delta_host = torch.matmul(delta_donor, self.P_out) + self.b_out
        y_out = (hidden_states.float() + self.alpha * delta_host).to(orig_dtype)
        return (y_out,) if isinstance(out, tuple) else y_out


class IdentityBypassLayer(nn.Module):
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return hidden_states


def solve_ridge_bridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-1):
    """Closed-form affine ridge map X @ P + b ≈ Y (zero backprop!)."""
    Xf = X.double()
    Yf = Y.double()
    xm = Xf.mean(dim=0, keepdim=True)
    ym = Yf.mean(dim=0, keepdim=True)
    Xc = Xf - xm
    Yc = Yf - ym
    d = Xc.shape[1]
    P = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(d, dtype=torch.float64), Xc.T @ Yc)
    b = (ym - xm @ P).squeeze(0)
    return P.float(), b.float()


@torch.no_grad()
def eval_held_ppl(model, tok, device) -> Dict[str, float]:
    out = {}
    for n, code in eval_gate.HELD_OUT_DOMAINS.items():
        ids = tok(code, return_tensors="pt").input_ids.to(device)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        out[n] = float(math.exp(min(20.0, float(loss.item()))))
    return out


def run_m4_chimera():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M4-Chimera] Hardware={hw} | Host={HOST_MODEL}[L{HOST_LAYER_IDX}] <- Donor={DONOR_MODEL}[L{DONOR_LAYER_IDX}]", flush=True)

    # 1. Load Host Model A & capture input/output activations around Host Layer k on TRAIN domains
    tok_h = AutoTokenizer.from_pretrained(HOST_MODEL)
    host = AutoModelForCausalLM.from_pretrained(HOST_MODEL, dtype=dtype).to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_ppls = eval_held_ppl(host, tok_h, device)
    intact_mean = float(np.mean(list(intact_ppls.values())))
    print(f"  [Host Intact] Mean Held-Out PPL = {intact_mean:.4f}", flush=True)

    # Capture per-domain pooled/aligned residual streams on 6 TRAIN domains
    host_in_vecs, host_out_vecs = [], []
    with torch.no_grad():
        for n, code in eval_gate.TRAIN_DOMAINS.items():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            # Take 16 evenly spaced token positions per snippet so tokenizers align cleanly across families!
            T = hs[HOST_LAYER_IDX].shape[1]
            idxs = np.linspace(0, T - 1, 24).astype(int)
            host_in_vecs.append(hs[HOST_LAYER_IDX][0, idxs].float().cpu())
            host_out_vecs.append(hs[HOST_LAYER_IDX + 1][0, idxs].float().cpu())
    H_in = torch.cat(host_in_vecs, dim=0)    # [144, 896]
    H_out = torch.cat(host_out_vecs, dim=0)  # [144, 896]

    # 2. Load Donor Model B, capture its Layer m in/out, extract ONLY Layer m + rotary, then unload rest of Donor B!
    tok_d = AutoTokenizer.from_pretrained(DONOR_MODEL)
    donor_full = AutoModelForCausalLM.from_pretrained(DONOR_MODEL, dtype=dtype).to(device)
    donor_full.eval()
    for p in donor_full.parameters():
        p.requires_grad_(False)

    donor_in_vecs, donor_out_vecs = [], []
    with torch.no_grad():
        for n, code in eval_gate.TRAIN_DOMAINS.items():
            ids = tok_d(code, return_tensors="pt").input_ids.to(device)
            hs = donor_full(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            T = hs[DONOR_LAYER_IDX].shape[1]
            idxs = np.linspace(0, T - 1, 24).astype(int)
            donor_in_vecs.append(hs[DONOR_LAYER_IDX][0, idxs].float().cpu())
            donor_out_vecs.append(hs[DONOR_LAYER_IDX + 1][0, idxs].float().cpu())
    D_in = torch.cat(donor_in_vecs, dim=0)    # [144, 1024]
    D_out = torch.cat(donor_out_vecs, dim=0)  # [144, 1024]

    donor_layer = donor_full.model.layers[DONOR_LAYER_IDX]
    donor_rotary = donor_full.model.rotary_emb
    del donor_full
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Compute Closed-Form Residual-Delta Bridges P_in (H_in->D_in) and P_out (D_delta->H_delta)!
    tb0 = time.perf_counter()
    P_in, b_in = solve_ridge_bridge(H_in, D_in, lam=10.0)
    P_out, b_out = solve_ridge_bridge(D_out - D_in, H_out - H_in, lam=10.0)
    bridge_ms = (time.perf_counter() - tb0) * 1000.0
    print(f"  [Closed-Form Delta Bridge] Solved P_in={tuple(P_in.shape)}, P_out={tuple(P_out.shape)} in {bridge_ms:.1f} ms", flush=True)

    orig_host_layer = host.model.layers[HOST_LAYER_IDX]

    # 4. Ablation A: Host Layer k deleted (identity bypass)
    host.model.layers[HOST_LAYER_IDX] = IdentityBypassLayer()
    bypass_mean = float(np.mean(list(eval_held_ppl(host, tok_h, device).values())))
    print(f"  [Host Layer Deleted / Bypass] Mean Held-Out PPL = {bypass_mean:.4f}", flush=True)

    # 5. Ablation B: Naive Random Orthogonal Splice (unaligned)
    torch.manual_seed(0)
    R_in = torch.randn_like(P_in) / math.sqrt(P_in.shape[0])
    R_out = torch.randn_like(P_out) / math.sqrt(P_out.shape[0])
    host.model.layers[HOST_LAYER_IDX] = ChimeraSplicedLayer(
        donor_layer, donor_rotary, R_in.to(device), torch.zeros_like(b_in).to(device), R_out.to(device), torch.zeros_like(b_out).to(device)
    )
    naive_mean = float(np.mean(list(eval_held_ppl(host, tok_h, device).values())))
    print(f"  [Naive Random Splice] Mean Held-Out PPL = {naive_mean:.4f}", flush=True)

    # 6. MOONSHOT: Closed-Form Cross-Family Frankenstein Chimera Splice (0 grad steps!)
    chimera = ChimeraSplicedLayer(
        donor_layer, donor_rotary, P_in.to(device), b_in.to(device), P_out.to(device), b_out.to(device)
    )
    host.model.layers[HOST_LAYER_IDX] = chimera
    zero_step_chimera_ppls = eval_held_ppl(host, tok_h, device)
    zero_step_mean = float(np.mean(list(zero_step_chimera_ppls.values())))
    print(f"  [Chimera Closed-Form Splice (0 grad steps!)] Mean Held-Out PPL = {zero_step_mean:.4f}", flush=True)

    # 7. Zero-Backprop Scalar Alpha Sweep (0 gradient steps, 0 backprop — pure closed-form!)
    best_alpha, best_ppl, best_ppls = 0.5, zero_step_mean, zero_step_chimera_ppls
    with torch.no_grad():
        for a_try in (0.25, 0.4, 0.5, 0.65, 0.8, 1.0):
            chimera.alpha.fill_(a_try)
            # Select alpha on TRAIN domains ONLY (zero held-out leakage!)
            tr_loss = np.mean([
                float(host(input_ids=tok_h(code, return_tensors="pt").input_ids.to(device), labels=tok_h(code, return_tensors="pt").input_ids.to(device), use_cache=False).loss.item())
                for code in eval_gate.TRAIN_DOMAINS.values()
            ])
            if a_try == 0.25 or tr_loss < best_tr_loss:
                best_tr_loss = tr_loss
                best_alpha = a_try
        chimera.alpha.fill_(best_alpha)
        best_ppls = eval_held_ppl(host, tok_h, device)
        best_ppl = float(np.mean(list(best_ppls.values())))
    polished_mean = best_ppl
    polished_ppls = best_ppls
    print(f"  [Chimera Zero-Backprop (alpha={best_alpha}, 0 grad steps!)] Mean Held-Out PPL = {polished_mean:.4f} (vs Intact {intact_mean:.4f}, Bypass {bypass_mean:.4f})", flush=True)

    host.model.layers[HOST_LAYER_IDX] = orig_host_layer
    wall_s = time.time() - t0

    # Score: % survival relative to intact vs random splice (100% = matches intact, >100% = beats intact!)
    survival_pct = round(intact_mean / max(polished_mean, 1e-6) * 100.0, 2)
    zero_step_survival_pct = round(intact_mean / max(zero_step_mean, 1e-6) * 100.0, 2)
    beats_bypass = polished_mean < bypass_mean

    result = {
        "moonshot": "M4_Frankenstein_CrossFamily_Layer_Splice",
        "host_model": HOST_MODEL,
        "donor_model": DONOR_MODEL,
        "host_layer_idx": HOST_LAYER_IDX,
        "donor_layer_idx": DONOR_LAYER_IDX,
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "bridge_solve_ms": round(bridge_ms, 2),
        "host_intact_ppl": round(intact_mean, 4),
        "host_bypass_ppl": round(bypass_mean, 4),
        "naive_random_splice_ppl": round(naive_mean, 4),
        "chimera_0step_ppl": round(zero_step_mean, 4),
        "chimera_polished_ppl": round(polished_mean, 4),
        "zero_step_survival_pct": zero_step_survival_pct,
        "polished_survival_pct": survival_pct,
        "beats_layer_bypass": beats_bypass,
        "per_domain_polished": {k: round(v, 4) for k, v in polished_ppls.items()},
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m4_chimera_result.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    # Baseline score = bypass survival% (must beat simply deleting the layer to prove the foreign donor block is genuinely computing!)
    bypass_survival = round(intact_mean / max(bypass_mean, 1e-6) * 100.0, 2)
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id=os.environ.get("M4_RUN_ID", "m4_r003"),
        moonshot="M4",
        bet_type="WILD_STRUCTURAL",
        hypothesis=f"Zero-backprop Closed-Form Residual-Delta Frankenstein Splice ({DONOR_MODEL}[L{DONOR_LAYER_IDX}] -> {HOST_MODEL}[L{HOST_LAYER_IDX}]) beats Layer-12 deletion bypass with 0 gradient steps!",
        mutation_summary=f"0-grad-step Closed-Form Residual-Delta Splice {DONOR_MODEL}[L{DONOR_LAYER_IDX}] -> {HOST_MODEL}[L{HOST_LAYER_IDX}] (train-selected alpha={best_alpha})",
        hardware=hw,
        baseline_score=bypass_survival,
        new_score=survival_pct,
        wall_clock_s=wall_s,
        raw_metrics={
            "intact_ppl": result["host_intact_ppl"],
            "bypass_ppl": result["host_bypass_ppl"],
            "naive_splice_ppl": result["naive_random_splice_ppl"],
            "chimera_0step_ppl": result["chimera_0step_ppl"],
            "chimera_polished_ppl": result["chimera_polished_ppl"],
            "beats_bypass": beats_bypass,
        },
    )
    print(f"[M4-Chimera] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Survival={survival_pct:.1f}% vs Bypass={bypass_survival:.1f}% (Intact={intact_mean:.3f}, Chimera={polished_mean:.3f}, Bypass={bypass_mean:.3f})", flush=True)


if __name__ == "__main__":
    run_m4_chimera()

#!/usr/bin/env python3
"""MUTABLE experiment_m3.py — Moonshot M3: 20-Gen Active LLM-JEPA Living Spine + Wildcard Optimizer Arena.

Hypothesis (WILD_STRUCTURAL):
Evolving a quantized 4-bit plastic Q/V Living Spine across 20 sequential generations using
(1) Joint Active LLM-JEPA loss (L_CE + lambda * L_JEPA + gamma * L_SIGReg),
(2) Muon Newton-Schulz spectral orthogonalization on plastic Q/V updates (no AdamW!),
(3) Silent-DOF Null-Space Projection + Energy-Gated Batch Skipping
beats standard AdamW CE-only evolution on BOTH 20-gen retention AND core general PPL in <5 min on Colab.
"""
from __future__ import annotations

import copy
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

MODEL_ID = os.environ.get("M3_MODEL", "Qwen/Qwen2.5-Coder-0.5B")
NUM_GENS = 20
NS_STEPS = 3


def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 3) -> torch.Tensor:
    """Fast Muon-style Newton-Schulz orthogonalization (zero AdamW second-moment buffers!)."""
    X = G.float()
    norm = X.norm() + 1e-7
    X = X / norm
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = 1.5 * X - 0.5 * (A @ X)
    return (X.T if transposed else X) * norm.clamp(max=1.0)


def quantize_4bit_symmetric(W: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = W.shape
    w = W.float().reshape(-1, group_size)
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.round(w / scale).clamp(-8, 7)
    return (q * scale).reshape(orig_shape).to(W.dtype)


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    """Anti-collapse variance + covariance isotropic regularizer."""
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).mean()
    return var_loss + 0.1 * cov_loss


@torch.no_grad()
def eval_ppl(model: nn.Module, ids: torch.Tensor) -> float:
    return float(math.exp(min(20.0, float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()))))


def build_20_gen_tasks() -> List[Tuple[str, str, str]]:
    """20 distinct Rust micro-generations: (name, spec_prefix, full_code)."""
    base = list(eval_gate.TRAIN_DOMAINS.items()) + list(eval_gate.HELD_OUT_DOMAINS.items())
    extra = [
        ("popcount_u64", "pub fn popcount_u64(mut x: u64) -> u32 {\n    let mut c = 0u32;\n    while x != 0 { x &= x - 1; c += 1; }\n    c\n}\n"),
        ("rotl32", "pub fn rotl32(x: u32, r: u32) -> u32 { (x << (r & 31)) | (x >> ((32 - r) & 31)) }\n"),
        ("clamp_i16", "pub fn sat_add_i16(a: i16, b: i16) -> i16 { (a as i32 + b as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16 }\n"),
        ("is_pow2", "pub const fn is_pow2(n: usize) -> bool { n != 0 && (n & (n - 1)) == 0 }\n"),
        ("next_pow2", "pub fn next_pow2(mut n: usize) -> usize { if n <= 1 { return 1; } n -= 1; n |= n >> 1; n |= n >> 2; n |= n >> 4; n |= n >> 8; n |= n >> 16; n + 1 }\n"),
        ("be_u32", "pub fn read_be_u32(b: &[u8]) -> Option<u32> { if b.len() < 4 { None } else { Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]])) } }\n"),
        ("le_u16", "pub fn read_le_u16(b: &[u8]) -> Option<u16> { if b.len() < 2 { None } else { Some(u16::from_le_bytes([b[0], b[1]])) } }\n"),
        ("xor_fold", "pub fn xor_checksum(data: &[u8]) -> u8 { let mut x = 0u8; for &b in data { x ^= b; } x }\n"),
        ("gcd_u64", "pub fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = b; b = a % b; a = t; } a }\n"),
        ("lerp_f32", "pub fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t.clamp(0.0, 1.0) }\n"),
    ]
    all_20 = (base + extra)[:NUM_GENS]
    out = []
    for name, code in all_20:
        first_line = code.splitlines()[0]
        out.append((name, first_line, code))
    return out


def run_regime(
    model: nn.Module,
    tok,
    tasks: List[Tuple[str, str, str]],
    core_ids: torch.Tensor,
    plastic_layers: List[int],
    mode: str,
    device: torch.device,
) -> Dict:
    """mode: 'adamw_ce' vs 'muon_jepa_silent_dof'"""
    t0 = time.time()
    d_model = model.config.hidden_size
    jepa_pred = nn.Sequential(nn.Linear(d_model, 256), nn.GELU(), nn.Linear(256, d_model)).to(device)
    jepa_opt = torch.optim.Adam(jepa_pred.parameters(), lr=5e-3)

    # Collect plastic Q/V params (4-bit repacked after every generation!)
    plastic_params = []
    for l_idx in plastic_layers:
        attn = model.model.layers[l_idx].self_attn
        attn.q_proj.weight.requires_grad_(True)
        attn.v_proj.weight.requires_grad_(True)
        plastic_params.extend([attn.q_proj.weight, attn.v_proj.weight])

    # Snapshot base core PPL & per-gen base PPLs
    base_core_ppl = eval_ppl(model, core_ids)
    base_gen_ppls = [eval_ppl(model, tok(code, return_tensors="pt").input_ids.to(device)) for _, _, code in tasks]

    # Compute core activation subspace (for Silent-DOF null-space projection)
    core_basis = {}
    if mode == "muon_jepa_silent_dof":
        hooks = []
        acts = {}
        for l_idx in plastic_layers:
            def mk(li):
                def _h(_m, inp, _out):
                    acts[li] = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                return _h
            hooks.append(model.model.layers[l_idx].self_attn.q_proj.register_forward_hook(mk(l_idx)))
        with torch.no_grad():
            model(input_ids=core_ids, use_cache=False)
        for h in hooks:
            h.remove()
        for li, A in acts.items():
            _, _, Vh = torch.linalg.svd(A, full_matrices=False)
            core_basis[li] = Vh[:16].to(device)  # top-16 active core directions protected!

    skipped_steps = 0
    total_steps = 0

    for g_idx, (name, spec, code) in enumerate(tasks):
        ids = tok(code, return_tensors="pt").input_ids.to(device)
        spec_ids = tok(spec, return_tensors="pt").input_ids.to(device)

        if mode == "adamw_ce":
            opt = torch.optim.AdamW(plastic_params, lr=5e-4)
            for _ in range(4):
                total_steps += 1
                opt.zero_grad(set_to_none=True)
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                loss.backward()
                opt.step()
        else:
            # Wildcard: Muon Newton-Schulz + Active LLM-JEPA + Energy-Gated Skipping + Silent-DOF!
            for step in range(4):
                total_steps += 1
                out = model(input_ids=ids, labels=ids, output_hidden_states=True, use_cache=False)
                ce_loss = out.loss
                # Energy-gated skip if already low surprise
                if step >= 2 and float(ce_loss.item()) < 0.35:
                    skipped_steps += 1
                    continue
                z_full = out.hidden_states[-2].float().mean(dim=1)
                with torch.no_grad():
                    z_spec = model(input_ids=spec_ids, output_hidden_states=True, use_cache=False).hidden_states[-2].float().mean(dim=1)
                z_hat = jepa_pred(z_spec)
                l_jepa = F.mse_loss(z_hat, z_full.detach()) + 0.2 * F.mse_loss(z_full, z_hat.detach())
                l_sig = sigreg_loss(out.hidden_states[-2][0].float())
                loss = ce_loss + 0.15 * l_jepa + 0.05 * l_sig

                for p in plastic_params:
                    p.grad = None
                jepa_opt.zero_grad(set_to_none=True)
                loss.backward()
                jepa_opt.step()

                # Muon Newton-Schulz + Silent-DOF Null-Space Projection (ZERO AdamW!)
                with torch.no_grad():
                    for l_idx in plastic_layers:
                        U = core_basis[l_idx]  # [16, d_in]
                        for proj in (model.model.layers[l_idx].self_attn.q_proj, model.model.layers[l_idx].self_attn.v_proj):
                            g = proj.weight.grad
                            if g is None:
                                continue
                            # Project gradient strictly into Silent DOFs orthogonal to core subspace
                            g_f = g.float()
                            g_silent = g_f - (g_f @ U.T) @ U
                            g_muon = newton_schulz_orthogonalize(g_silent, steps=NS_STEPS)
                            proj.weight.data -= (1.2e-3 * g_muon).to(proj.weight.dtype)

        # Native 4-bit repack after every generation (Living Spine invariant!)
        with torch.no_grad():
            for p in plastic_params:
                p.data.copy_(quantize_4bit_symmetric(p.data, group_size=64))

    final_core_ppl = eval_ppl(model, core_ids)
    final_gen_ppls = [eval_ppl(model, tok(code, return_tensors="pt").input_ids.to(device)) for _, _, code in tasks]
    gen_gains = [(b - f) / b * 100.0 for b, f in zip(base_gen_ppls, final_gen_ppls)]
    core_drift_pct = (final_core_ppl - base_core_ppl) / base_core_ppl * 100.0

    for p in plastic_params:
        p.requires_grad_(False)

    return {
        "mode": mode,
        "wall_s": round(time.time() - t0, 2),
        "base_core_ppl": round(base_core_ppl, 4),
        "final_core_ppl": round(final_core_ppl, 4),
        "core_drift_pct": round(core_drift_pct, 2),
        "mean_20gen_gain_pct": round(float(np.mean(gen_gains)), 2),
        "gen1_retention_gain_pct": round(gen_gains[0], 2),
        "gen10_retention_gain_pct": round(gen_gains[9], 2),
        "gen20_gain_pct": round(gen_gains[-1], 2),
        "skipped_steps": skipped_steps,
        "total_steps": total_steps,
        "skip_rate_pct": round(skipped_steps / max(total_steps, 1) * 100.0, 1),
    }


def run_m3():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "M5-CPU"
    print(f"[M3] Hardware={hw} model={MODEL_ID} ({NUM_GENS}-Gen Arena)", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tasks = build_20_gen_tasks()
    core_text = "\n\n".join(list(eval_gate.TRAIN_DOMAINS.values())[:3])
    core_ids = tok(core_text, return_tensors="pt").input_ids.to(device)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    num_layers = len(model.model.layers)
    plastic_layers = [num_layers // 2, (3 * num_layers) // 4, num_layers - 2]

    # Save pristine initial plastic weights so both regimes start bit-identical
    init_weights = {
        l: (
            model.model.layers[l].self_attn.q_proj.weight.detach().clone(),
            model.model.layers[l].self_attn.v_proj.weight.detach().clone(),
        )
        for l in plastic_layers
    }

    res_adam = run_regime(model, tok, tasks, core_ids, plastic_layers, "adamw_ce", device)
    print(f"  [AdamW CE-Only 20-Gen] Core drift={res_adam['core_drift_pct']:+.2f}% | 20-Gen Gain={res_adam['mean_20gen_gain_pct']:+.2f}% | G1={res_adam['gen1_retention_gain_pct']:+.2f}%", flush=True)

    # Restore exact initial weights
    with torch.no_grad():
        for l, (wq, wv) in init_weights.items():
            model.model.layers[l].self_attn.q_proj.weight.data.copy_(wq)
            model.model.layers[l].self_attn.v_proj.weight.data.copy_(wv)

    res_wild = run_regime(model, tok, tasks, core_ids, plastic_layers, "muon_jepa_silent_dof", device)
    print(f"  [Muon+JEPA+SilentDOF 20-Gen] Core drift={res_wild['core_drift_pct']:+.2f}% | 20-Gen Gain={res_wild['mean_20gen_gain_pct']:+.2f}% | G1={res_wild['gen1_retention_gain_pct']:+.2f}% | Skip={res_wild['skip_rate_pct']}%", flush=True)

    wall_s = time.time() - t0
    # Composite score = 20-gen mean gain - max(0, core_drift_pct)
    base_score = res_adam["mean_20gen_gain_pct"] - max(0.0, res_adam["core_drift_pct"])
    wild_score = res_wild["mean_20gen_gain_pct"] - max(0.0, res_wild["core_drift_pct"])

    result = {
        "moonshot": "M3_20Gen_Active_LLM_JEPA_Muon_SilentDOF_LivingSpine",
        "model": MODEL_ID,
        "hardware": hw,
        "num_generations": NUM_GENS,
        "wall_clock_s": round(wall_s, 2),
        "adamw_ce_baseline": res_adam,
        "muon_jepa_silent_dof": res_wild,
        "composite_baseline_score": round(base_score, 2),
        "composite_wild_score": round(wild_score, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m3_result.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id=os.environ.get("MOONSHOT_RUN_ID", "m3_r001"),
        moonshot="M3",
        bet_type="WILD_STRUCTURAL",
        hypothesis="20-Gen 4-bit Living Spine with Muon NS + Active LLM-JEPA + Silent-DOF + Energy Skipping beats AdamW CE.",
        mutation_summary="No-AdamW Muon(NS=3) + L_JEPA + L_SIGReg + top-16 Silent-DOF projection + CE<0.35 skip",
        hardware=hw,
        baseline_score=base_score,
        new_score=wild_score,
        wall_clock_s=wall_s,
        raw_metrics={"adamw": res_adam, "wild": res_wild},
    )
    print(f"[M3] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Wild={wild_score:+.2f} vs AdamW={base_score:+.2f}", flush=True)


if __name__ == "__main__":
    run_m3()

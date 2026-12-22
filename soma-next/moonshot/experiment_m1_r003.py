#!/usr/bin/env python3
"""MUTABLE experiment_m1_r003.py — Moonshot M1 Mutation #3 (WILD_STRUCTURAL).

Ledger-Driven Mutation (fixing M1_r002 KILL):
- M1_r002 diagnosed a 20x coordinate-scale mismatch: raw LoRA projections `mat[i] @ atoms.T`
  had norm ~40 while basis-fitted coordinates live at norm ~1.5.
- M1_r003 fix:
  1. Fit `C_b_train` directly inside the 8-atom basis (identical manifold to target eval)
     with L2 coordinate regularization so every anchor lives on the exact stable basin.
  2. Beam via **Convex Semantic Z_soma Attention** (`w = softmax(tau * z_src @ Z_train.T)`)
     using Qwen2.5-Coder-1.5B's hidden states ONLY -> Granite-3.1-1B-MoE's 16B coordinates,
     with trust-region shrinkage (`BEAM_SHRINK = 0.65`) and 0 target-family data / 0 target grad steps!
"""
from __future__ import annotations

import gc
import json
import math
import os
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

SOURCE_MODEL = os.environ.get("M1_SOURCE_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
TARGET_MODEL = os.environ.get("M1_TARGET_MODEL", "ibm-granite/granite-3.1-1b-a400m-instruct")
M_ATOMS = 8          # 8 FP16 scalars = 16 bytes!
LORA_RANK = 4
LORA_ALPHA = 16.0
FIT_STEPS = 12
FIT_LR = 1.5e-2
TARGET_LAYERS_FRAC = (0.35, 0.50, 0.65, 0.80)  # 4 layers
ATTN_TEMP = 8.0
BEAM_SHRINK = 0.65


class SpectralQVHook:
    def __init__(self, model: nn.Module, layer_indices: List[int], basis_q: List[torch.Tensor], basis_v: List[torch.Tensor]):
        self.basis_q = basis_q
        self.basis_v = basis_v
        self.coords = None
        self.handles = []
        layers = model.model.layers
        for idx, l_idx in enumerate(layer_indices):
            attn = layers[l_idx].self_attn
            self.handles.append(attn.q_proj.register_forward_hook(self._make_hook(idx, True)))
            self.handles.append(attn.v_proj.register_forward_hook(self._make_hook(idx, False)))

    def _make_hook(self, idx: int, is_q: bool):
        def hook(_mod, inp, out):
            if self.coords is None:
                return out
            x = inp[0]
            basis = self.basis_q[idx] if is_q else self.basis_v[idx]
            dw = torch.einsum("m,moi->oi", self.coords.to(basis.dtype), basis)
            return out + F.linear(x, dw.to(x.dtype))
        return hook

    def set_coords(self, coords: torch.Tensor | None):
        self.coords = coords

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def eval_ppl(model: nn.Module, input_ids: torch.Tensor) -> float:
    out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    return float(math.exp(min(20.0, float(out.loss.item()))))


@torch.no_grad()
def extract_pooled_state(model: nn.Module, input_ids: torch.Tensor, layer_idx: int) -> np.ndarray:
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[layer_idx].float().mean(dim=1).squeeze(0)
    h = h / (h.norm() + 1e-8)
    return h.cpu().numpy()


def fit_domain_lora_deltas(model: nn.Module, input_ids: torch.Tensor, layer_indices: List[int], device: torch.device):
    layers = model.model.layers
    lora_params, handles, pairs = [], [], []
    scale = LORA_ALPHA / LORA_RANK
    for l_idx in layer_indices:
        attn = layers[l_idx].self_attn
        dq_o, dq_i = attn.q_proj.weight.shape
        dv_o, dv_i = attn.v_proj.weight.shape
        Aq = nn.Parameter(torch.randn(LORA_RANK, dq_i, device=device) * 0.02)
        Bq = nn.Parameter(torch.zeros(dq_o, LORA_RANK, device=device))
        Av = nn.Parameter(torch.randn(LORA_RANK, dv_i, device=device) * 0.02)
        Bv = nn.Parameter(torch.zeros(dv_o, LORA_RANK, device=device))
        lora_params.extend([Aq, Bq, Av, Bv])
        pairs.append((Aq, Bq, Av, Bv))

        def mk(A, B):
            def _h(_m, inp, out):
                return out + (F.linear(F.linear(inp[0].float(), A), B) * scale).to(out.dtype)
            return _h

        handles.append(attn.q_proj.register_forward_hook(mk(Aq, Bq)))
        handles.append(attn.v_proj.register_forward_hook(mk(Av, Bv)))

    opt = torch.optim.AdamW(lora_params, lr=FIT_LR, weight_decay=0.01)
    for _ in range(FIT_STEPS):
        opt.zero_grad(set_to_none=True)
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
        opt.step()
    for h in handles:
        h.remove()

    with torch.no_grad():
        dq = [((Bq @ Aq) * scale).detach().cpu().float() for Aq, Bq, _, _ in pairs]
        dv = [((Bv @ Av) * scale).detach().cpu().float() for _, _, Av, Bv in pairs]
    return dq, dv


def build_orthonormal_basis(domain_deltas: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]], m_atoms: int):
    names = list(domain_deltas.keys())
    shapes_q = [t.shape for t in domain_deltas[names[0]][0]]
    shapes_v = [t.shape for t in domain_deltas[names[0]][1]]
    mat = torch.stack([
        torch.cat([t.reshape(-1) for t in domain_deltas[n][0]] + [t.reshape(-1) for t in domain_deltas[n][1]])
        for n in names
    ], dim=0)
    _, _, Vh = torch.linalg.svd(mat, full_matrices=False)
    atoms = Vh[:m_atoms]
    basis_q, basis_v = [], []
    off = 0
    for sh in shapes_q:
        sz = sh[0] * sh[1]
        basis_q.append(atoms[:, off : off + sz].reshape(m_atoms, sh[0], sh[1]))
        off += sz
    for sh in shapes_v:
        sz = sh[0] * sh[1]
        basis_v.append(atoms[:, off : off + sz].reshape(m_atoms, sh[0], sh[1]))
        off += sz
    return basis_q, basis_v


def fit_spectral_coords(model, hook, input_ids, init_coords, steps, lr, device, l2_reg: float = 0.01):
    c = torch.tensor(
        init_coords if init_coords is not None else np.zeros(M_ATOMS, dtype=np.float32),
        device=device, dtype=torch.float32, requires_grad=True,
    )
    opt = torch.optim.Adam([c], lr=lr)
    hook.set_coords(c)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss + l2_reg * (c ** 2).mean()
        loss.backward()
        opt.step()
    out = c.detach().cpu().numpy().astype(np.float32)
    hook.set_coords(None)
    return out


def convex_z_soma_beam(z_src_held: np.ndarray, Z_src_train: np.ndarray, C_tgt_train: np.ndarray) -> np.ndarray:
    sims = (Z_src_train @ z_src_held) * ATTN_TEMP
    sims = sims - np.max(sims)
    w = np.exp(sims)
    w = w / (np.sum(w) + 1e-8)
    return (BEAM_SHRINK * (w @ C_tgt_train)).astype(np.float32)


def run_m1_r003():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "M5-CPU"
    print(f"[M1_r003] Hardware={hw} Norm-Calibrated Convex Z_soma Beaming (16B)", flush=True)

    train_items: Dict[str, str] = {}
    for n, code in eval_gate.TRAIN_DOMAINS.items():
        train_items[n] = code
        lines = [ln for ln in code.splitlines() if ln.strip()]
        if len(lines) >= 4:
            train_items[f"{n}_sub"] = "\n".join(lines[1:])
    train_names = list(train_items.keys())
    held_names = list(eval_gate.HELD_OUT_DOMAINS.keys())

    # PHASE 1: Source Family A (Qwen2.5-Coder-1.5B)
    tok_a = AutoTokenizer.from_pretrained(SOURCE_MODEL)
    mod_a = AutoModelForCausalLM.from_pretrained(SOURCE_MODEL, dtype=dtype).to(device)
    mod_a.eval()
    for p in mod_a.parameters():
        p.requires_grad_(False)
    mid_a = int(round(0.65 * len(mod_a.model.layers)))

    Z_a_train = np.stack([
        extract_pooled_state(mod_a, tok_a(train_items[n], return_tensors="pt").input_ids.to(device), mid_a)
        for n in train_names
    ], axis=0)
    Z_a_held = {
        n: extract_pooled_state(mod_a, tok_a(eval_gate.HELD_OUT_DOMAINS[n], return_tensors="pt").input_ids.to(device), mid_a)
        for n in held_names
    }
    del mod_a
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # PHASE 2: Target Family B (Granite-3.1-1B-A400M MoE)
    tok_b = AutoTokenizer.from_pretrained(TARGET_MODEL)
    mod_b = AutoModelForCausalLM.from_pretrained(TARGET_MODEL, dtype=dtype).to(device)
    mod_b.eval()
    for p in mod_b.parameters():
        p.requires_grad_(False)
    num_l = len(mod_b.model.layers)
    layers_b = sorted({min(num_l - 1, max(1, int(round(f * num_l)))) for f in TARGET_LAYERS_FRAC})

    deltas_b = {n: fit_domain_lora_deltas(mod_b, tok_b(train_items[n], return_tensors="pt").input_ids.to(device), layers_b, device) for n in train_names}
    basis_qb, basis_vb = build_orthonormal_basis(deltas_b, M_ATOMS)
    hook_b = SpectralQVHook(mod_b, layers_b, [b.to(device) for b in basis_qb], [b.to(device) for b in basis_vb])

    # KEY FIX: Fit C_b_train directly inside the 8-atom basis (norm-calibrated!)
    C_b_train = np.stack([
        fit_spectral_coords(mod_b, hook_b, tok_b(train_items[n], return_tensors="pt").input_ids.to(device), None, steps=15, lr=0.25, device=device)
        for n in train_names
    ], axis=0)
    print(f"[M1_r003] Calibrated ||C_b_train|| mean={np.linalg.norm(C_b_train, axis=1).mean():.3f}", flush=True)

    # PHASE 3: Zero-Data Convex Z_soma Beaming Qwen -> Granite on 4 HELD-OUT domains!
    rows = []
    for n in held_names:
        ids = tok_b(eval_gate.HELD_OUT_DOMAINS[n], return_tensors="pt").input_ids.to(device)
        base_ppl = eval_ppl(mod_b, ids)

        tb0 = time.perf_counter()
        c_beamed = convex_z_soma_beam(Z_a_held[n], Z_a_train, C_b_train)
        beam_ms = (time.perf_counter() - tb0) * 1000.0

        hook_b.set_coords(torch.tensor(c_beamed, device=device))
        beamed_ppl = eval_ppl(mod_b, ids)
        hook_b.set_coords(None)

        unmount_ppl = eval_ppl(mod_b, ids)
        drift_pct = abs(unmount_ppl - base_ppl) / max(base_ppl, 1e-8) * 100.0

        tp0 = time.perf_counter()
        c_pol = fit_spectral_coords(mod_b, hook_b, ids, c_beamed, steps=3, lr=0.20, device=device)
        polish_ms = (time.perf_counter() - tp0) * 1000.0
        hook_b.set_coords(torch.tensor(c_pol, device=device))
        polish_ppl = eval_ppl(mod_b, ids)
        hook_b.set_coords(None)

        c_ora = fit_spectral_coords(mod_b, hook_b, ids, None, steps=20, lr=0.25, device=device)
        hook_b.set_coords(torch.tensor(c_ora, device=device))
        oracle_ppl = eval_ppl(mod_b, ids)
        hook_b.set_coords(None)

        beamed_gain = (base_ppl - beamed_ppl) / base_ppl * 100.0
        polish_gain = (base_ppl - polish_ppl) / base_ppl * 100.0
        oracle_gain = (base_ppl - oracle_ppl) / base_ppl * 100.0
        oracle_rec = (beamed_gain / oracle_gain * 100.0) if oracle_gain > 1e-6 else 0.0

        rows.append({
            "domain": n,
            "target_base_ppl": round(base_ppl, 4),
            "target_beamed_0data_ppl": round(beamed_ppl, 4),
            "target_beamed_plus3_ppl": round(polish_ppl, 4),
            "target_oracle_ppl": round(oracle_ppl, 4),
            "beamed_gain_pct": round(beamed_gain, 2),
            "polish_gain_pct": round(polish_gain, 2),
            "oracle_gain_pct": round(oracle_gain, 2),
            "oracle_recovery_pct": round(oracle_rec, 1),
            "beam_ms": round(beam_ms, 4),
            "polish_ms": round(polish_ms, 2),
            "unmount_drift_pct": round(drift_pct, 6),
        })
        print(
            f"  [Granite-MoE] {n}: Base={base_ppl:.3f} -> Beam(0-data,{beam_ms:.3f}ms)={beamed_ppl:.3f} "
            f"({beamed_gain:+.2f}%, {oracle_rec:.0f}% oracle) -> +3step={polish_ppl:.3f} ({polish_gain:+.2f}%) | Oracle={oracle_ppl:.3f} ({oracle_gain:+.2f}%)",
            flush=True,
        )

    hook_b.remove()
    wall_s = time.time() - t0
    mean_beamed = float(np.mean([r["beamed_gain_pct"] for r in rows]))
    mean_polish = float(np.mean([r["polish_gain_pct"] for r in rows]))
    mean_oracle = float(np.mean([r["oracle_gain_pct"] for r in rows]))
    mean_rec = float(np.mean([r["oracle_recovery_pct"] for r in rows]))
    mean_beam_ms = float(np.mean([r["beam_ms"] for r in rows]))

    result = {
        "moonshot": "M1_r003_Calibrated_Convex_Zsoma_Beaming",
        "source_family": SOURCE_MODEL,
        "target_family": TARGET_MODEL,
        "hardware": hw,
        "m_atoms": M_ATOMS,
        "skill_bytes_fp16": M_ATOMS * 2,
        "wall_clock_s": round(wall_s, 2),
        "mean_beamed_0data_gain_pct": round(mean_beamed, 2),
        "mean_beamed_plus3_gain_pct": round(mean_polish, 2),
        "mean_oracle_gain_pct": round(mean_oracle, 2),
        "mean_oracle_recovery_pct": round(mean_rec, 1),
        "mean_beam_ms": round(mean_beam_ms, 4),
        "max_unmount_drift_pct": round(max(r["unmount_drift_pct"] for r in rows), 6),
        "rows": rows,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m1_r003_result.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m1_r003",
        moonshot="M1",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Basis-fitted C_b_train + Convex Z_soma Attention Beaming eliminates 20x scale bug and achieves positive zero-data Qwen2.5-1.5B -> Granite-MoE 16B skill beaming.",
        mutation_summary="Basis-fitted C_b_train + Convex Z_soma cosine-attention (tau=8.0, shrink=0.65)",
        hardware=hw,
        baseline_score=0.0,
        new_score=mean_beamed,
        wall_clock_s=wall_s,
        raw_metrics={
            "mean_beamed_0data_gain_pct": round(mean_beamed, 2),
            "mean_beamed_plus3_gain_pct": round(mean_polish, 2),
            "mean_oracle_gain_pct": round(mean_oracle, 2),
            "mean_oracle_recovery_pct": round(mean_rec, 1),
            "mean_beam_ms": round(mean_beam_ms, 4),
        },
    )
    print(f"[M1_r003] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Zero-Data Beamed={mean_beamed:+.2f}% ({mean_rec:.1f}% oracle) | +3step={mean_polish:+.2f}%", flush=True)


if __name__ == "__main__":
    run_m1_r003()

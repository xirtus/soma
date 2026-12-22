#!/usr/bin/env python3
"""experiment_mb025_10target_47kb_autonomous_voice_lab.py — A100-80GB Wild Bet (MB-025 / OMNI-M5 v2):
10-TARGET MULTI-DEFECT (2-4 SIMULTANEOUS DEFECTS!) AUTONOMOUS CLOSED-LOOP VOICE SYNTHESIS LAB
POWERED BY SOMA'S 46.88 KB (614,583x SMALLER THAN 14B!) DYNAMIC WATER-FILLED CARTRIDGE!

Combines OMNI-M5 (KEEP #42) + MB-011 (KEEP #58, 46.88 KB Dynamic SVD Water-Filling):
  - Tests 10 strictly unseen hard multi-defect vocal-tract targets (up to 4 simultaneous unknown defects!)
  - Compares:
    1. Blind Random Search (18 renders = 3x compute budget!)
    2. Soma 46.88 KB Dynamic Water-Filled Autonomous Closed-Loop Lab (6 renders = 1x budget!)
Keep Gate: >= 70% mean multi-defect error reduction in <= 6 renders AND beats 3x-budget random search by >= 20 pp!
"""
from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_gate  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6, parse_ab_json  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, SYSTEM_PROMPT  # noqa: E402
from experiment_omni_m5_autonomous_voice_lab import acoustic_distance, apply_dsp_fix, random_dsp_mutate  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

ALL_DEFECTS = [
    "f2_shift_up",
    "spectral_tilt_darker",
    "aspiration_breathiness",
    "pitch_drift_up",
    "metallic_comb_ring",
    "nasal_antiformant_dip",
]


def inject_defect(p: omni_gate.VocalTractParams, defect: str) -> omni_gate.VocalTractParams:
    if defect == "f2_shift_up":
        return replace(p, f2_hz=p.f2_hz * 1.15)
    if defect == "pitch_drift_up":
        return replace(p, f0_hz=p.f0_hz * 1.052)
    if defect == "spectral_tilt_darker":
        return replace(p, tilt_db=p.tilt_db - 6.0)
    if defect == "aspiration_breathiness":
        return replace(p, breathiness=min(0.45, p.breathiness + 0.16))
    if defect == "metallic_comb_ring":
        return replace(p, comb_gain=min(0.55, p.comb_gain + 0.22))
    if defect == "nasal_antiformant_dip":
        return replace(p, nasal_dip_db=min(18.0, p.nasal_dip_db + 9.0))
    return p


@torch.no_grad()
def fold_dynamic_48kb_cart(host, cart_full) -> float:
    """Fold exact MB-011 46.88 KB (614,583x smaller than 14B!) water-filled cartridge into Q4_1 3B."""
    svds = {}
    atoms = []
    for k, (A, B) in cart_full.items():
        d_out, r0 = A.shape
        _, d_in = B.shape
        U, S, Vh = torch.linalg.svd(A @ B, full_matrices=False)
        svds[k] = (U, S, Vh)
        bpr = 16 + ((d_out + 1) // 2) + ((d_in + 1) // 2)
        for idx in range(r0):
            atoms.append((float(S[idx].item()) / bpr, bpr, k))
    atoms.sort(key=lambda x: x[0], reverse=True)
    budget_b = int(48.0 * 1024)
    used_b = 16
    alloc = {k: 0 for k in cart_full.keys()}
    for _sc, bpr, k in atoms:
        ov = 16 if alloc[k] == 0 else 0
        if used_b + bpr + ov <= budget_b:
            alloc[k] += 1
            used_b += bpr + ov
    for k, r_k in alloc.items():
        if r_k > 0:
            U, S, Vh = svds[k]
            p = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight
            w_new = quantize_asym_q4_g64(p.float() + (U[:, :r_k] * S[:r_k].unsqueeze(0)) @ Vh[:r_k, :], 64)
            p.copy_(w_new.to(p.dtype))
    return used_b / 1024.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-025 / OMNI-M5 v2: 10-TARGET MULTI-DEFECT VOICE LAB WITH 46.88 KB CARTRIDGE] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    cart_full, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    cart_kb = fold_dynamic_48kb_cart(host, cart_full)
    print(f"  [Mounted Dynamic Water-Filled Cartridge] {cart_kb:.2f} KB ({29.5e9/(cart_kb*1024):,.0f}x smaller than 14B!)", flush=True)

    # Build 10 unseen multi-defect (2, 3, and 4 simultaneous defects!) synthesis targets
    rng = random.Random(20261214)
    scenarios = [
        ("t01_2def_f2_tilt", 132.0, 580.0, 1480.0, 2550.0, ["f2_shift_up", "spectral_tilt_darker"]),
        ("t02_2def_pitch_breath", 155.0, 490.0, 1820.0, 2720.0, ["pitch_drift_up", "aspiration_breathiness"]),
        ("t03_2def_comb_nasal", 122.0, 540.0, 1620.0, 2640.0, ["metallic_comb_ring", "nasal_antiformant_dip"]),
        ("t04_3def_f2_breath_comb", 142.0, 610.0, 1520.0, 2610.0, ["f2_shift_up", "aspiration_breathiness", "metallic_comb_ring"]),
        ("t05_3def_pitch_tilt_nasal", 175.0, 450.0, 1920.0, 2820.0, ["pitch_drift_up", "spectral_tilt_darker", "nasal_antiformant_dip"]),
        ("t06_3def_f2_pitch_nasal", 128.0, 530.0, 1680.0, 2680.0, ["f2_shift_up", "pitch_drift_up", "nasal_antiformant_dip"]),
        ("t07_3def_tilt_breath_comb", 148.0, 570.0, 1580.0, 2590.0, ["spectral_tilt_darker", "aspiration_breathiness", "metallic_comb_ring"]),
        ("t08_4def_quad_a", 138.0, 510.0, 1740.0, 2710.0, ["f2_shift_up", "spectral_tilt_darker", "aspiration_breathiness", "metallic_comb_ring"]),
        ("t09_4def_quad_b", 165.0, 470.0, 1880.0, 2780.0, ["pitch_drift_up", "spectral_tilt_darker", "metallic_comb_ring", "nasal_antiformant_dip"]),
        ("t10_4def_quad_c", 125.0, 560.0, 1640.0, 2660.0, ["f2_shift_up", "pitch_drift_up", "aspiration_breathiness", "nasal_antiformant_dip"]),
    ]

    soma_drops, rand_drops = [], []
    rows = []
    for idx, (name, f0_hz, f1_hz, f2_hz, f3_hz, defects) in enumerate(scenarios):
        seed_i = 9000 + idx * 19
        ref_p = omni_gate.VocalTractParams(name=f"{name}_ref", f0_hz=f0_hz, f1_hz=f1_hz, f2_hz=f2_hz, f3_hz=f3_hz)
        w_ref = omni_gate.synthesize_vocal_clip(ref_p, duration_s=0.32, seed=seed_i)
        f_ref = omni_gate.analyze_acoustics(w_ref)
        s_ref = omni_gate.compute_band_spectrogram(w_ref)

        start_p = ref_p
        for d in defects:
            start_p = omni_gate._apply_perturbation(start_p, d)
        w0 = omni_gate.synthesize_vocal_clip(start_p, duration_s=0.32, seed=seed_i + 1)
        f0 = omni_gate.analyze_acoustics(w0)
        s0 = omni_gate.compute_band_spectrogram(w0)
        d0 = acoustic_distance(f_ref, f0, s_ref, s0)

        # 1. Soma 46.88 KB Closed-Loop Autonomous Lab (6 renders = 1x budget)
        cur_p, cur_f, cur_s, cur_d = start_p, f0, s0, d0
        for _step in range(6):
            delta = omni_gate.compute_delta_physics(f_ref, cur_f)
            pseudo_case = SimpleNamespace(delta=delta, spec_a_matrix=s_ref, spec_b_matrix=cur_s)
            user_txt, _ = build_prompt_cond3_omni_m6(pseudo_case)
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_txt}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = host.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            _side, pred_def = parse_ab_json(gen)
            cand_p = apply_dsp_fix(cur_p, pred_def, step_scale=0.85)
            cw = omni_gate.synthesize_vocal_clip(cand_p, duration_s=0.32, seed=seed_i + 1)
            cf = omni_gate.analyze_acoustics(cw)
            cs = omni_gate.compute_band_spectrogram(cw)
            cd = acoustic_distance(f_ref, cf, s_ref, cs)
            if cd < cur_d:
                cur_p, cur_f, cur_s, cur_d = cand_p, cf, cs, cd
        soma_drop = (d0 - cur_d) / max(d0, 1e-6) * 100.0
        soma_drops.append(soma_drop)

        # 2. Blind Random Search (18 renders = 3x budget!)
        rp, rd = start_p, d0
        for _step in range(18):
            cand_p = random_dsp_mutate(rp, rng)
            cw = omni_gate.synthesize_vocal_clip(cand_p, duration_s=0.32, seed=seed_i + 1)
            cf = omni_gate.analyze_acoustics(cw)
            cs = omni_gate.compute_band_spectrogram(cw)
            cd = acoustic_distance(f_ref, cf, s_ref, cs)
            if cd < rd:
                rp, rd = cand_p, cd
        rand_drop = (d0 - rd) / max(d0, 1e-6) * 100.0
        rand_drops.append(rand_drop)
        print(f"  [{name:26s}] Init={d0:.3f} | Soma(6r)={cur_d:.3f} (-{soma_drop:5.1f}%) | Random(18r)={rd:.3f} (-{rand_drop:5.1f}%)", flush=True)
        rows.append({"target": name, "n_defects": len(defects), "init_err": d0, "soma_err": cur_d, "soma_drop_pct": round(soma_drop, 1), "rand_err": rd, "rand_drop_pct": round(rand_drop, 1)})

    mean_soma = sum(soma_drops) / len(soma_drops)
    mean_rand = sum(rand_drops) / len(rand_drops)
    margin = mean_soma - mean_rand
    keep = mean_soma >= 70.0 and margin >= 20.0
    out = {
        "experiment": "MB-025",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "cart_kb": round(cart_kb, 2),
        "mean_soma_drop_pct": round(mean_soma, 2),
        "mean_rand_3x_drop_pct": round(mean_rand, 2),
        "margin_pp": round(margin, 2),
        "targets": rows,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb025_10target_voice_lab_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-025 VERDICT: {out['verdict']} | Soma 46.88KB (6 renders): -{mean_soma:.1f}% vs 3x Random (18 renders): -{mean_rand:.1f}% (+{margin:.1f} pp!) | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

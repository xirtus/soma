#!/usr/bin/env python3
"""experiment_omni_m5_autonomous_voice_lab.py — A100-80GB WILD BET (OMNI-M5 / G47):
AUTONOMOUS CLOSED-LOOP PHYSICAL VOICE SYNTHESIS LAB:
`Render synth_t.wav -> Tier-0 Physics Probe + DTW ΔZ -> 1.55 GB Q4_1 3B + 248.55 KB voice-physicist-14b.soma_cart
 -> Diagnose Dominant Defect & Emit Bounded DSP Patch -> Re-Render -> Keep/Kill Acoustic Gate`!

Tests 6 unseen MULTI-DEFECT physical vocal-tract synthesis targets (each starting with 2–3 simultaneous
unknown acoustic defects vs a clean human reference target):
- Compares **Soma Autonomous Closed-Loop (5 iterations = 5 renders)** vs **Blind Random Search (15 renders = 3x budget!)**
- KEEP Gate (from OMNI_SENSORY_VOICE_MOONSHOTS.md): Shrink multi-resolution acoustic distance by >= 35%
  over 5 iterations AND strictly beat 3x-budget blind random search!
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_gate  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6, parse_ab_json  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, SYSTEM_PROMPT  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402


def acoustic_distance(ref_f: omni_gate.AcousticFeatures, cur_f: omni_gate.AcousticFeatures, ref_spec, cur_spec) -> float:
    """Multi-resolution physical + spectral L1 distance between synth render and reference target."""
    d = omni_gate.compute_delta_physics(ref_f, cur_f)
    phys_err = (
        abs(d.df0_pct) / 2.5
        + abs(d.df2_pct) / 6.0
        + abs(d.dh1_h2_db) / 1.8
        + abs(d.dhnr_db) / 4.0
        + abs(d.dcomb_rippleness) / 0.045
        + abs(d.dnotch_1100_db) / 3.0
    ) / 6.0
    # Spectral band L1 distance (dB)
    n_t = min(len(ref_spec), len(cur_spec))
    n_b = len(ref_spec[0])
    spec_l1 = sum(abs(ref_spec[t][b] - cur_spec[t][b]) for t in range(n_t) for b in range(n_b)) / max(1, n_t * n_b)
    return round(phys_err + 0.15 * spec_l1, 4)


def apply_dsp_fix(p: omni_gate.VocalTractParams, defect: str, step_scale: float = 0.85) -> omni_gate.VocalTractParams:
    """Bounded physical DSP repair operator mapped from Soma's acoustic diagnosis."""
    if defect == "f2_shift_up":
        return replace(p, f2_hz=p.f2_hz * (1.0 - 0.13 * step_scale))
    if defect == "pitch_drift_up":
        return replace(p, f0_hz=p.f0_hz * (1.0 - 0.048 * step_scale))
    if defect == "spectral_tilt_darker":
        return replace(p, tilt_db=min(0.0, p.tilt_db + 5.5 * step_scale))
    if defect == "aspiration_breathiness":
        return replace(p, aspiration_ratio=max(0.015, p.aspiration_ratio - 0.10 * step_scale))
    if defect == "metallic_comb_ring":
        return replace(p, comb_gain=max(0.0, p.comb_gain - 0.42 * step_scale))
    if defect == "nasal_antiformant_dip":
        return replace(p, nasal_notch_db=min(0.0, p.nasal_notch_db + 9.5 * step_scale))
    return p


def random_dsp_mutate(p: omni_gate.VocalTractParams, rng: random.Random) -> omni_gate.VocalTractParams:
    """Blind black-box random search perturbation (no ear, no physics probe!)."""
    choice = rng.choice(omni_gate.PERTURBATION_LABELS)
    sign = rng.choice([-1.0, 1.0])
    return apply_dsp_fix(p, choice, step_scale=sign * rng.uniform(0.3, 1.0))


def build_multi_defect_targets():
    """6 unseen multi-defect vocal synthesis problems (each has 2–3 simultaneous unknown defects!)."""
    scenarios = [
        ("voice_lab_01_f2_plus_breath",  135.0, 620.0, 1450.0, 2550.0, ["f2_shift_up", "aspiration_breathiness"]),
        ("voice_lab_02_pitch_plus_tilt", 160.0, 480.0, 1850.0, 2750.0, ["pitch_drift_up", "spectral_tilt_darker"]),
        ("voice_lab_03_comb_plus_nasal", 120.0, 550.0, 1600.0, 2650.0, ["metallic_comb_ring", "nasal_antiformant_dip"]),
        ("voice_lab_04_triple_glottal",  145.0, 600.0, 1500.0, 2600.0, ["pitch_drift_up", "aspiration_breathiness", "spectral_tilt_darker"]),
        ("voice_lab_05_triple_tract",    180.0, 440.0, 1950.0, 2850.0, ["f2_shift_up", "metallic_comb_ring", "nasal_antiformant_dip"]),
        ("voice_lab_06_full_chaos",      130.0, 520.0, 1700.0, 2700.0, ["f2_shift_up", "pitch_drift_up", "aspiration_breathiness"]),
    ]
    out = []
    for idx, (name, f0, f1, f2, f3, defects) in enumerate(scenarios):
        ref = omni_gate.VocalTractParams(name=f"{name}_ref", f0_hz=f0, f1_hz=f1, f2_hz=f2, f3_hz=f3)
        cur = ref
        for d in defects:
            cur = omni_gate._apply_perturbation(cur, d)
        out.append((name, ref, cur, defects, 5000 + idx * 17))
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [OMNI-M5 / G47 (A100-80GB): AUTONOMOUS CLOSED-LOOP PHYSICAL VOICE SYNTHESIS LAB] on {hw} ===", flush=True)

    # Load 1.55 GB Native Q4_1 3B @ 4.0x O(1)-KV + fold 248.55 KB voice-physicist-14b.soma_cart!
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

    cart_voice, _, crc = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    with torch.no_grad():
        for (l, pn), (A, B) in cart_voice.items():
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.copy_(quantize_asym_q4_g64(p.float() + (A @ B), 64).to(p.dtype))
    print(f"  [Mounted] 1.55 GB Q4_1 3B + 248.55 KB voice-physicist-14b.soma_cart (CRC32=0x{crc:08X})", flush=True)

    scenarios = build_multi_defect_targets()
    soma_reductions, rand_reductions = [], []
    records = []

    for name, ref_p, init_p, true_defects, seed in scenarios:
        w_ref = omni_gate.synthesize_vocal_clip(ref_p, duration_s=0.32, seed=seed)
        f_ref = omni_gate.analyze_acoustics(w_ref)
        s_ref = omni_gate.compute_band_spectrogram(w_ref)

        w0 = omni_gate.synthesize_vocal_clip(init_p, duration_s=0.32, seed=seed + 1)
        f0 = omni_gate.analyze_acoustics(w0)
        s0 = omni_gate.compute_band_spectrogram(w0)
        d_init = acoustic_distance(f_ref, f0, s_ref, s0)

        # --- SOMA AUTONOMOUS CLOSED-LOOP (5 renders!) ---
        cur_p, cur_f, cur_s, cur_d = init_p, f0, s0, d_init
        kept_patches = []
        for it in range(5):
            # Construct ABPairCase: Clip A = Human Reference, Clip B = Current Synth Render
            delta = omni_gate.compute_delta_physics(f_ref, cur_f)
            ds = omni_gate.compute_signed_diff_spectrogram(s_ref, cur_s)
            from types import SimpleNamespace
            case = SimpleNamespace(delta=delta, spec_a_matrix=s_ref, spec_b_matrix=cur_s)
            prompt, _ = build_prompt_cond3_omni_m6(case)
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = host.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            _side, diag_defect = parse_ab_json(resp)

            cand_p = apply_dsp_fix(cur_p, diag_defect, step_scale=0.85)
            w_c = omni_gate.synthesize_vocal_clip(cand_p, duration_s=0.32, seed=seed + 1)
            f_c = omni_gate.analyze_acoustics(w_c)
            s_c = omni_gate.compute_band_spectrogram(w_c)
            d_c = acoustic_distance(f_ref, f_c, s_ref, s_c)
            if d_c < cur_d:
                cur_p, cur_f, cur_s, cur_d = cand_p, f_c, s_c, d_c
                kept_patches.append(diag_defect)

        soma_red = (d_init - cur_d) / max(d_init, 1e-6) * 100.0
        soma_reductions.append(soma_red)

        # --- BLIND RANDOM SEARCH BASELINE (15 renders = 3x budget!) ---
        rng = random.Random(seed + 999)
        rp, rd = init_p, d_init
        for _ in range(15):
            cp = random_dsp_mutate(rp, rng)
            wc = omni_gate.synthesize_vocal_clip(cp, duration_s=0.32, seed=seed + 1)
            fc = omni_gate.analyze_acoustics(wc)
            sc = omni_gate.compute_band_spectrogram(wc)
            dc = acoustic_distance(f_ref, fc, s_ref, sc)
            if dc < rd:
                rp, rd = cp, dc
        rand_red = (d_init - rd) / max(d_init, 1e-6) * 100.0
        rand_reductions.append(rand_red)

        records.append({
            "name": name, "true_defects": true_defects, "d_init": d_init,
            "soma_5_renders_d": cur_d, "soma_reduction_pct": round(soma_red, 1), "kept_patches": kept_patches,
            "rand_15_renders_d": rd, "rand_reduction_pct": round(rand_red, 1),
        })
        print(
            f"  [{name:28s}] init={d_init:.3f} -> Soma(5 renders)={cur_d:.3f} (-{soma_red:5.1f}%!) | "
            f"Rand(15 renders)={rd:.3f} (-{rand_red:5.1f}%) | kept={kept_patches}",
            flush=True,
        )

    mean_soma = round(sum(soma_reductions) / len(soma_reductions), 2)
    mean_rand = round(sum(rand_reductions) / len(rand_reductions), 2)
    keep = (mean_soma >= 35.0) and (mean_soma > mean_rand)
    print(
        f"\n  === [OMNI-M5 VERDICT] Soma(5 renders): -{mean_soma:.1f}% error vs Blind Random(15 renders = 3x budget!): -{mean_rand:.1f}% | KEEP={keep} ===",
        flush=True,
    )
    out = {
        "hardware": hw, "wall_clock_s": round(time.time() - t0, 2),
        "mean_soma_5renders_reduction_pct": mean_soma,
        "mean_rand_15renders_reduction_pct": mean_rand,
        "keep_gate_passed": keep, "scenarios": records,
    }
    Path("/tmp/omni_m5_autonomous_voice_lab.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/omni_m5_autonomous_voice_lab.json", flush=True)


if __name__ == "__main__":
    main()

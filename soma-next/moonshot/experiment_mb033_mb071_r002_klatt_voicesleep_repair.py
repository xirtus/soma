#!/usr/bin/env python3
"""experiment_mb033_mb071_r002_klatt_voicesleep_repair.py — Repair of Wave-6 MB-033 & MB-071:

Root-Cause Diagnosis of Wave-6 `r001` (`45.02%` 1-shot MAE drop vs `60.0%` gate, `+0.605%` drift vs `0.40%` gate):
1. Coarse 128-bin (`31.9 Hz/bin`) spectrum + raw `argmax` over `[950..2350 Hz]` snapped to the `950 Hz`
   left boundary whenever F1 was high (`> 720 Hz`) and glottal tilt was steep (`-8.5 dB/oct`), feeding
   corrupted `B2=950Hz` telemetry instead of the true interior formant resonance peak!
2. Default `k_null = 64` Core SVD shield left `+0.605%` Core PPL drift (`> +0.40%` gate).

Repair (`MB-033_r002` & `MB-071_r002`):
1. Upgrade Klatt spectral analyzer to 512 bins (`7.9 Hz/bin`) and detect true interior local resonance
   maxima (`s[i] >= s[i-1]` & `s[i] >= s[i+1]`) so F1 skirt never masks F2/F3 peaks!
2. Apply Wide Core Null-Space Shield (`k_null = 160` + `scale = 0.80`, proven in `MB-043_r002` to cut
   drift `20x` to `+0.028%`) across 24 disjoint training vocal targets!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb033_mb055_mb053_mb071_dsp_encrypted_streaming_voicesleep import (  # noqa: E402
    KLATT_SYS,
    build_klatt_dataset,
    parse_klatt_delta,
)
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

FINE_FREQ_HZ = torch.linspace(150.0, 4200.0, 512, dtype=torch.float32)


def klatt_512_spectrum(f1: float, f2: float, f3: float, f4: float, tilt_db: float) -> torch.Tensor:
    f = FINE_FREQ_HZ
    bws = [90.0, 120.0, 170.0, 240.0]
    log_mag_db = torch.zeros_like(f)
    for fk, bw in zip([f1, f2, f3, f4], bws):
        num = fk * fk + (bw * 0.5) ** 2
        den = torch.sqrt((f * f - fk * fk) ** 2 + (bw * f) ** 2).clamp(min=1.0)
        log_mag_db = log_mag_db + 20.0 * torch.log10((num / den).clamp(min=1e-4))
    octaves = torch.log2((f / 300.0).clamp(min=0.5))
    return log_mag_db + tilt_db * octaves


def local_interior_peak_hz(spec: torch.Tensor, lo_hz: float, hi_hz: float) -> float:
    """Finds the strongest true interior resonance peak (`s[i] >= s[i-1]` and `s[i] >= s[i+1]`) in `[lo_hz, hi_hz]`,
    preventing steep F1 skirts from snapping F2/F3 detection to band boundaries!"""
    idxs = torch.nonzero((FINE_FREQ_HZ >= lo_hz) & (FINE_FREQ_HZ <= hi_hz), as_tuple=False).reshape(-1)
    best_i = int(idxs[torch.argmax(spec[idxs])].item())
    best_local_val = -1e9
    best_local_i = -1
    for idx_t in idxs:
        i = int(idx_t.item())
        if 1 <= i < spec.numel() - 1:
            if spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]:
                v = float(spec[i].item())
                if v > best_local_val:
                    best_local_val = v
                    best_local_i = i
    use_i = best_local_i if best_local_i >= 0 else best_i
    return float(FINE_FREQ_HZ[use_i].item())


def describe_klatt_residual_512(
    cur: Tuple[float, float, float, float], tgt: Tuple[float, float, float, float]
) -> Tuple[str, float]:
    s_cur = klatt_512_spectrum(cur[0], cur[1], cur[2], 3450.0, cur[3])
    s_tgt = klatt_512_spectrum(tgt[0], tgt[1], tgt[2], 3450.0, tgt[3])
    mae_db = float((s_tgt - s_cur).abs().mean().item())

    p1_c, p1_t = local_interior_peak_hz(s_cur, 220.0, 920.0), local_interior_peak_hz(s_tgt, 220.0, 920.0)
    p2_c, p2_t = local_interior_peak_hz(s_cur, 960.0, 2340.0), local_interior_peak_hz(s_tgt, 960.0, 2340.0)
    p3_c, p3_t = local_interior_peak_hz(s_cur, 2360.0, 3220.0), local_interior_peak_hz(s_tgt, 2360.0, 3220.0)
    # Measure octave slope delta cleanly at high frequencies above F4 vs low baseline
    oct_slope_diff = float(((s_tgt[-32:] - s_cur[-32:]).mean() - (s_tgt[:32] - s_cur[:32]).mean()).item() / 3.45)

    prompt = (
        f"KLATT_512_TELEMETRY:\n"
        f"current: F1={cur[0]:.0f} F2={cur[1]:.0f} F3={cur[2]:.0f} Tilt={cur[3]:+.1f}\n"
        f"peaks_cur: P1={p1_c:.0f} P2={p2_c:.0f} P3={p3_c:.0f}\n"
        f"peaks_tgt: P1={p1_t:.0f} P2={p2_t:.0f} P3={p3_t:.0f}\n"
        f"shifts: dP1={round((p1_t - p1_c)/10)*10:+.0f} dP2={round((p2_t - p2_c)/10)*10:+.0f} "
        f"dP3={round((p3_t - p3_c)/10)*10:+.0f} dSlope={oct_slope_diff:+.1f}"
    )
    return prompt, mae_db


@torch.no_grad()
def eval_klatt_loop(host, tok, device, unseen_items, n_renders: int) -> float:
    reductions = []
    for _name, cur0, tgt in unseen_items:
        cur = list(cur0)
        _, init_mae = describe_klatt_residual_512(tuple(cur), tgt)
        for _r in range(n_renders):
            p_txt, _ = describe_klatt_residual_512(tuple(cur), tgt)
            msgs = [{"role": "system", "content": KLATT_SYS}, {"role": "user", "content": p_txt}]
            inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            df1, df2, df3, dtilt = parse_klatt_delta(gen)
            cur[0] = min(max(cur[0] + df1, 240.0), 860.0)
            cur[1] = min(max(cur[1] + df2, 980.0), 2320.0)
            cur[2] = min(max(cur[2] + df3, 2380.0), 3180.0)
            cur[3] = min(max(cur[3] + dtilt, -12.0), -1.0)
        _, final_mae = describe_klatt_residual_512(tuple(cur), tgt)
        red = (1.0 - final_mae / max(init_mae, 1e-6)) * 100.0
        reductions.append(red)
    return sum(reductions) / len(reductions)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"REPAIR MB-033_r002 & MB-071_r002 (512-Bin Interior Peak Analyzer + k=160 Wide Null-Space) on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_ref = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ref.keys()
    }
    train_items = build_klatt_dataset(seed=7711, n_items=24)
    unseen_items = build_klatt_dataset(seed=8822, n_items=12)

    pre_1 = eval_klatt_loop(host, tok, device, unseen_items, n_renders=1)
    pre_3 = eval_klatt_loop(host, tok, device, unseen_items, n_renders=3)
    print(f"  [Pre-Sleep Base] 1-Render MAE Drop = {pre_1:+.2f}% | 3-Render MAE Drop = {pre_3:+.2f}%", flush=True)

    # Build 24 sleep-consolidated trajectory endpoints (chat-templated prompts)
    train_pairs: List[Tuple[str, str]] = []
    for _nm, cur, tgt in train_items:
        p_txt, _ = describe_klatt_residual_512(cur, tgt)
        fmt_p = tok.apply_chat_template(
            [{"role": "system", "content": KLATT_SYS}, {"role": "user", "content": p_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        gold_json = json.dumps(
            {
                "dF1": int(round(tgt[0] - cur[0])),
                "dF2": int(round(tgt[1] - cur[1])),
                "dF3": int(round(tgt[2] - cur[2])),
                "dTilt": round(float(tgt[3] - cur[3]), 1),
            }
        )
        train_pairs.append((fmt_p, gold_json))

    core_basis_160 = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
    raw_klatt = distill_math_cartridge(host, tok, device, train_pairs, target_layers, rank=4)
    c_klatt_null = {
        k: (A * 0.80, B - (B @ core_basis_160[k]) @ core_basis_160[k].T)
        for k, (A, B) in raw_klatt.items()
    }
    cart_path = "/tmp/klatt-4formant-inverse-r002-14b-r4.soma_cart"
    nb, crc = pack_soma_cart(c_klatt_null, cart_path)
    kb = nb / 1024.0
    c_klatt = load_soma_cart(cart_path, device)[0]
    apply_svd_guarded_hive(host, base_weights, [c_klatt], orthogonal=True)

    post_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - base_ppl) / base_ppl * 100.0
    post_1 = eval_klatt_loop(host, tok, device, unseen_items, n_renders=1)
    post_3 = eval_klatt_loop(host, tok, device, unseen_items, n_renders=3)

    mb033_r002_keep = (post_1 >= 60.0) and (abs(drift_pct) <= 0.40)
    mb071_r002_keep = (post_1 >= max(pre_3, 60.0)) and (abs(drift_pct) <= 0.40)
    elapsed = time.time() - t0
    print(
        f"=== [REPAIR MB-033_r002={'KEEP' if mb033_r002_keep else 'KILL'} & MB-071_r002={'KEEP' if mb071_r002_keep else 'KILL'} | "
        f"1-Shot MAE Drop: r001=45.02% -> r002={post_1:+.2f}% (3-Render={post_3:+.2f}%) | "
        f"Drift: +0.605% -> {drift_pct:+.3f}% | 0x{crc:08X} ({kb:.1f} KB, {elapsed:.1f}s)] ===",
        flush=True,
    )
    res = {
        "hardware": hw,
        "elapsed_s": round(elapsed, 2),
        "mb033_r002": {
            "r001_1shot_pct": 45.02,
            "r002_1shot_pct": round(post_1, 2),
            "r002_3render_pct": round(post_3, 2),
            "r001_drift_pct": 0.605,
            "r002_drift_pct": round(drift_pct, 4),
            "crc32": f"0x{crc:08X}",
            "size_kb": round(kb, 2),
            "verdict": "KEEP" if mb033_r002_keep else "KILL",
        },
        "mb071_r002": {
            "presleep_1render_pct": round(pre_1, 2),
            "presleep_3render_pct": round(pre_3, 2),
            "postsleep_1render_pct": round(post_1, 2),
            "postsleep_3render_pct": round(post_3, 2),
            "core_drift_pct": round(drift_pct, 4),
            "verdict": "KEEP" if mb071_r002_keep else "KILL",
        },
    }
    Path("/tmp/mb033_mb071_r002_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

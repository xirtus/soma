#!/usr/bin/env python3
"""experiment_sf13_unified_media_studio_brain.py — SOMA MEDIA CREATION GRAND UNIFICATION (SF-13):
UNIFIED 4-DOMAIN SOMA MEDIA STUDIO BRAIN ON ONE `1.55 GB Q4_1 3B` SPINE (`622 KB` TOTAL, 0 MB EXTRA VRAM!)

Fuses ALL 4 Media-Creation & Audio/Video Engineering cartridges simultaneously via SVD-Guarded
Orthogonal Fusion (`MB-079_r002`):
  1. Vocal Acoustics Physicist (`voice-physicist-14b.soma_cart`, 248.8 KB)
  2. Local Video Gen (`WANVideo`/`Wanswift`) + Voice Cloning (`MOSSlanding`) Director (`media-director-wan-moss-14b-r4.soma_cart`, 124.4 KB)
  3. FFmpeg Video & Audio Filtergraph Engineer (`ffmpeg-video-engineer-14b-r4.soma_cart`, 124.4 KB)
  4. Physical Modeling Synthesis & Real-Time Rust Audio DSP (`pms-audio-dsp-rust-14b-r4.soma_cart`, 124.4 KB)

Evaluates ALL 48 strictly unseen deterministic Media-Creation oracle tasks:
  - 12 Vocal Acoustics A/B Diagnosis (`omni_gate`)
  - 12 Hardware-Aware `WANVideo` + `MOSSlanding` Media Jobs (strict JSON)
  - 12 Real `ffmpeg` + `ffprobe` Video/Audio Filtergraph Executions
  - 12 Real `rustc 1.75.0 --test` Physical-Modeling Audio DSP Kernels
Keep Gate: Unified Media Studio Brain beats Pristine 3B by >= +35.0 pp (+17/48 unseen tasks!)
at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import (  # noqa: E402
    HOST_3B,
    eval_omni_suite,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf10_pms_audio_dsp_rust_cartridge import PMS_UNSEEN, eval_pms_suite  # noqa: E402
from experiment_sf11_wanvideo_mosslanding_director_cartridge import (  # noqa: E402
    MEDIA_UNSEEN,
    eval_media_suite,
)
from experiment_sf12_ffmpeg_video_engineer_cartridge import (  # noqa: E402
    FF_UNSEEN,
    eval_ff_suite,
    seed_media_sandbox,
)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-13: UNIFIED 4-DOMAIN SOMA MEDIA STUDIO BRAIN (48 UNSEEN TASKS)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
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

    cart_paths = [
        "/content/voice-physicist-14b.soma_cart",
        "/tmp/media-director-wan-moss-14b-r4.soma_cart",
        "/tmp/ffmpeg-video-engineer-14b-r4.soma_cart",
        "/tmp/pms-audio-dsp-rust-14b-r4.soma_cart",
    ]
    carts = [load_soma_cart(p, device)[0] for p in cart_paths]
    total_kb = sum(Path(p).stat().st_size for p in cart_paths) / 1024.0
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in carts[0].keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite()

    with tempfile.TemporaryDirectory(prefix="soma_studio_ff_") as sd:
        seed_dir = Path(sd)
        seed_media_sandbox(seed_dir)

        # 1. Baseline Pristine 3B across 48 unseen Media-Creation tasks
        base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        b_vox = int(eval_omni_suite(host, tok, device, voice_cases)["joint_n"])
        b_dir, _ = eval_media_suite(host, tok, device, MEDIA_UNSEEN, "Base_Director")
        b_ff, _ = eval_ff_suite(host, tok, device, seed_dir, FF_UNSEEN, "Base_FFmpeg")
        b_pms, _ = eval_pms_suite(host, tok, device, rustc_bin, PMS_UNSEEN, "Base_PMS")
        b_tot = b_vox + b_dir + b_ff + b_pms
        print(f"\n  [Pristine 3B Q4_1] Voice={b_vox}/12 | WAN+MOSS={b_dir}/12 | FFmpeg={b_ff}/12 | PMS_DSP={b_pms}/12 | Total={b_tot}/48 ({100*b_tot/48:.1f}%) | PPL={base_ppl:.4f}", flush=True)

        # 2. Fuse ALL 4 Media-Creation Cartridges Simultaneously!
        fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl
        p_vox = int(eval_omni_suite(host, tok, device, voice_cases)["joint_n"])
        p_dir, _ = eval_media_suite(host, tok, device, MEDIA_UNSEEN, "Studio_Director")
        p_ff, _ = eval_ff_suite(host, tok, device, seed_dir, FF_UNSEEN, "Studio_FFmpeg")
        p_pms, _ = eval_pms_suite(host, tok, device, rustc_bin, PMS_UNSEEN, "Studio_PMS")
        p_tot = p_vox + p_dir + p_ff + p_pms
        lift_pp = 100.0 * (p_tot - b_tot) / 48.0
        print(f"\n  [Soma Media Studio ({total_kb:.1f} KB, {fold_ms:.1f} ms)] Voice={p_vox}/12 | WAN+MOSS={p_dir}/12 | FFmpeg={p_ff}/12 | PMS_DSP={p_pms}/12 | Total={p_tot}/48 ({100*p_tot/48:.1f}%, {lift_pp:+.1f} pp!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)", flush=True)

    keep = (p_tot >= b_tot + 17) and (drift_pct <= 0.50)
    out = {
        "experiment": "SF-13",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "total_cart_kb": round(total_kb, 2),
        "fold_ms": round(fold_ms, 2),
        "base": {"voice": b_vox, "director": b_dir, "ffmpeg": b_ff, "pms_dsp": b_pms, "total": b_tot, "pct": round(100 * b_tot / 48, 2), "ppl": round(base_ppl, 4)},
        "media_studio": {"voice": p_vox, "director": p_dir, "ffmpeg": p_ff, "pms_dsp": p_pms, "total": p_tot, "pct": round(100 * p_tot / 48, 2), "ppl": round(p_ppl, 4), "drift_pct": round(drift_pct, 3)},
        "lift_pp": round(lift_pp, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf13_media_studio_brain_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [SF-13 VERDICT: {out['verdict']} | Soma Media Studio={p_tot}/48 vs Base={b_tot}/48 ({lift_pp:+.1f} pp!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

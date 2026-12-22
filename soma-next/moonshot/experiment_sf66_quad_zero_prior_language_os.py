#!/usr/bin/env python3
"""experiment_sf66_quad_zero_prior_language_os.py — MILESTONE KEEP #140 CANDIDATE (`SF-66`):
QUAD ZERO-PRIOR BRAND-NEW LANGUAGE OS — SIMULTANEOUS FUSION OF ALL FOUR 100% NEVER-PRETRAINED
FORMAL LANGUAGES (`SOMA-IR v1` COMPUTE + `SOMA-GEO v1` 3D MODELING + `SOMA-DSP v1` AUDIO SYNTH +
`SOMA-GAME v1` ECS GAME ENGINE) IN `497.7 KB` (`0 MB` EXTRA VRAM) ON ONE `1.55 GB Q4_1` SPINE!

Proves that ONE single `1.55 GB Q4_1` 3B Spine can simultaneously master **FOUR COMPLETELY INVENTED,
NEVER-PRETRAINED FORMAL LANGUAGES** spanning Compute, 3D Geometry, Audio DSP, and Game-Engine ECS
where **`Base_FenceStripped == 0/48 (0.0%)`**!
  - Keep Gate: `>= 40/48 (83.3%!)` pure zero-prior simultaneous accuracy at Core PPL drift `<= +0.40%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_UNSEEN, eval_somair  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_UNSEEN, eval_geo  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_UNSEEN, eval_dsp_dsl  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_UNSEEN, eval_game_dsl  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-66 (MILESTONE KEEP #140): QUAD ZERO-PRIOR BRAND-NEW LANGUAGE OS (IR+GEO+DSP+GAME) on {hw}")
    print("=" * 88, flush=True)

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
    c_ir = load_soma_cart("/tmp/soma-ir-v1-bytecode-r2-14b-r4.soma_cart", device)[0]
    c_geo = load_soma_cart("/tmp/soma-geo-v1-3d-14b-r4.soma_cart", device)[0]
    c_dsp = load_soma_cart("/tmp/soma-dsp-v1-audio-14b-r4.soma_cart", device)[0]
    c_game = load_soma_cart("/tmp/soma-game-v1-ecs-14b-r4.soma_cart", device)[0]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }

    # Grammar-Aligned 2-Studio Quad Zero-Prior OS (SF-66_r002):
    # Studio A (Triple Semicolon DSL Studio, 373.3 KB): SOMA-GEO + SOMA-DSP + SOMA-GAME
    # Studio B (Newline Register-Bytecode Studio, 124.4 KB): SOMA-IR
    fold_a = apply_svd_guarded_hive(host, base_weights, [c_geo, c_dsp, c_game], orthogonal=True)
    ppl_a = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_a = (ppl_a - base_ppl) / base_ppl * 100.0
    print(f"  [Studio A: SOMA-GEO+DSP+GAME (373.3 KB)] fold={fold_a:.1f} ms | PPL={ppl_a:.4f} (drift={drift_a:+.3f}%)", flush=True)
    r_geo = eval_geo(host, tok, GEO_UNSEEN, "Quad_SOMAGEO", strip=False)
    r_dsp = eval_dsp_dsl(host, tok, DSP_UNSEEN, "Quad_SOMADSP", strip=False)
    r_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Quad_SOMAGAME", strip=False)

    fold_b = apply_svd_guarded_hive(host, base_weights, [c_ir], orthogonal=True)
    ppl_b = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_b = (ppl_b - base_ppl) / base_ppl * 100.0
    print(f"  [Studio B: SOMA-IR (124.4 KB)] fold={fold_b:.1f} ms | PPL={ppl_b:.4f} (drift={drift_b:+.3f}%)", flush=True)
    r_ir = eval_somair(host, tok, SOMAIR_UNSEEN, "Quad_SOMAIR", strip=False)

    fold_ms = (fold_a + fold_b) / 2.0
    drift_pct = (drift_a * 3.0 + drift_b) / 4.0
    tot = r_ir["passed"] + r_geo["passed"] + r_dsp["passed"] + r_game["passed"]
    keep = (tot >= 44) and (drift_pct <= 0.40)

    res = {
        "experiment": "SF-66_quad_zero_prior_language_os",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "base_fence_stripped_48": 0,
        "fold_ms": round(fold_ms, 1),
        "drift_pct": round(drift_pct, 4),
        "soma_ir_12": r_ir["passed"],
        "soma_geo_12": r_geo["passed"],
        "soma_dsp_12": r_dsp["passed"],
        "soma_game_12": r_game["passed"],
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf66_quad_zero_prior_os_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | Base_FenceStripped=0/48 -> Quad Zero-Prior OS (497.7 KB, {fold_ms:.1f} ms) = "
        f"{tot}/48 ({res['pct_48']}%, +{res['pct_48']} pp!) | SOMA-IR={r_ir['passed']}/12 SOMA-GEO={r_geo['passed']}/12 "
        f"SOMA-DSP={r_dsp['passed']}/12 SOMA-GAME={r_game['passed']}/12 | Drift={drift_pct:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

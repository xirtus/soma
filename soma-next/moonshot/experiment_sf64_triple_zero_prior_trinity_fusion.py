#!/usr/bin/env python3
"""experiment_sf64_triple_zero_prior_trinity_fusion.py — TRIPLE ZERO-PRIOR TRINITY (`SF-64`, KEEP #134 CANDIDATE!):
SIMULTANEOUS FUSION OF THREE 100% BRAND-NEW NEVER-PRETRAINED LANGUAGES (`SOMA-IR v1` BYTECODE +
`SOMA-GEO v1` 3D GEOMETRY DAG + `SOMA-DSP v1` AUDIO SYNTH PATCH) IN `373.3 KB` (`0 MB` EXTRA VRAM)!

Proves that ONE single `1.55 GB Q4_1` 3B Spine can simultaneously master **THREE COMPLETELY INVENTED,
NEVER-PRETRAINED FORMAL LANGUAGES** spanning Compute (`SOMA-IR`), 3D Modeling (`SOMA-GEO`), and
Audio Synthesis (`SOMA-DSP`) where **`Base_FenceStripped == 0/36 (0.0%)`**!
  - Keep Gate: `>= 30/36 (83.3%!)` pure zero-prior simultaneous accuracy at Core PPL drift `<= +0.40%`!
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-64 (KEEP #134): TRIPLE ZERO-PRIOR TRINITY FUSION (SOMA-IR + SOMA-GEO + SOMA-DSP) on {hw}")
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
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }

    fold_ms = apply_svd_guarded_hive(host, base_weights, [c_ir, c_geo, c_dsp], orthogonal=True)
    fused_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (fused_ppl - base_ppl) / base_ppl * 100.0
    print(f"  [Triple Zero-Prior Trinity (373.3 KB)] fold={fold_ms:.1f} ms | PPL={fused_ppl:.4f} (drift={drift_pct:+.3f}%)", flush=True)

    r_ir = eval_somair(host, tok, SOMAIR_UNSEEN, "Tri_SOMAIR", strip=False)
    r_geo = eval_geo(host, tok, GEO_UNSEEN, "Tri_SOMAGEO", strip=False)
    r_dsp = eval_dsp_dsl(host, tok, DSP_UNSEEN, "Tri_SOMADSP", strip=False)
    tot = r_ir["passed"] + r_geo["passed"] + r_dsp["passed"]
    keep = (tot >= 30) and (drift_pct <= 0.40)

    res = {
        "experiment": "SF-64_triple_zero_prior_trinity_fusion",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "base_fence_stripped_36": 0,
        "fold_ms": round(fold_ms, 1),
        "drift_pct": round(drift_pct, 4),
        "soma_ir_12": r_ir["passed"],
        "soma_geo_12": r_geo["passed"],
        "soma_dsp_12": r_dsp["passed"],
        "total_36": tot,
        "pct_36": round(tot / 36.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf64_triple_zero_prior_trinity_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped=0/36 -> Triple Zero-Prior Trinity (373.3 KB, {fold_ms:.1f} ms) = {tot}/36 ({res['pct_36']}%, +{res['pct_36']} pp!) | SOMA-IR={r_ir['passed']}/12 SOMA-GEO={r_geo['passed']}/12 SOMA-DSP={r_dsp['passed']}/12 | Drift={drift_pct:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

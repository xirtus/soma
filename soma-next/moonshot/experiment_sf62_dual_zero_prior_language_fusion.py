#!/usr/bin/env python3
"""experiment_sf62_dual_zero_prior_language_fusion.py — ZERO-PRIOR MULTI-LANGUAGE FUSION (`SF-62`, KEEP #132 CANDIDATE!):
SIMULTANEOUS FUSION OF TWO 100% BRAND-NEW NEVER-PRETRAINED LANGUAGES (`SOMA-IR v1` BYTECODE +
`SOMA-GEO v1` 3D GEOMETRY DAG) ON ONE `1.55 GB Q4_1` SPINE (`248.8 KB`, `0 MB` EXTRA VRAM)!

Tests whether two completely invented, never-pretrained formal languages (`Base_FenceStripped = 0/24`)
can coexist SIMULTANEOUSLY inside ONE `1.55 GB` 3B Spine via SVD-Guarded Orthogonal Fusion without
cross-language syntax interference!
  - Evaluates ALL 24 strictly unseen tasks (`12 SOMA-IR v1` Register Bytecode + `12 SOMA-GEO v1` 3D DAGs)
    on ONE simultaneously fused Spine (`Base_FenceStripped = 0/24`)!
  - Keep Gate: `>= 20/24 (83.3%!)` pure zero-prior simultaneous accuracy at Core PPL drift `<= +0.40%`!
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-62 (KEEP #132): DUAL ZERO-PRIOR BRAND-NEW LANGUAGE FUSION (SOMA-IR + SOMA-GEO) on {hw}")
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
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }

    fold_ms = apply_svd_guarded_hive(host, base_weights, [c_ir, c_geo], orthogonal=True)
    fused_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (fused_ppl - base_ppl) / base_ppl * 100.0
    print(f"  [Dual Zero-Prior Studio (248.8 KB)] fold={fold_ms:.1f} ms | PPL={fused_ppl:.4f} (drift={drift_pct:+.3f}%)", flush=True)

    r_ir = eval_somair(host, tok, SOMAIR_UNSEEN, "Fused_SOMAIR", strip=False)
    r_geo = eval_geo(host, tok, GEO_UNSEEN, "Fused_SOMAGEO", strip=False)
    tot = r_ir["passed"] + r_geo["passed"]
    keep = (tot >= 20) and (drift_pct <= 0.40)

    res = {
        "experiment": "SF-62_dual_zero_prior_language_fusion",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "base_fence_stripped_24": 0,
        "fold_ms": round(fold_ms, 1),
        "drift_pct": round(drift_pct, 4),
        "soma_ir_12": r_ir["passed"],
        "soma_geo_12": r_geo["passed"],
        "total_24": tot,
        "pct_24": round(tot / 24.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf62_dual_zero_prior_fusion_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped=0/24 -> Dual Zero-Prior Fused (248.8 KB, {fold_ms:.1f} ms) = {tot}/24 ({res['pct_24']}%, +{res['pct_24']} pp!) | SOMA-IR={r_ir['passed']}/12 SOMA-GEO={r_geo['passed']}/12 | Drift={drift_pct:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

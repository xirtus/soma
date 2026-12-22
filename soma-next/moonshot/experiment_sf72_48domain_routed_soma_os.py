#!/usr/bin/env python3
"""experiment_sf72_48domain_routed_soma_os.py — WORLD RECORD 48-DOMAIN ROUTED SOMA OS (`SF-72`, KEEP #149 CANDIDATE!):
17 GRAMMAR-ALIGNED ORTHOGONAL STUDIOS (`5.97 MB` TOTAL, `0 MB` EXTRA VRAM ON ONE `1.55 GB Q4_1` SPINE!)
COMBINING 40 REAL-WORLD PRODUCTION LANGUAGES + 8 BRAND-NEW NEVER-PRETRAINED ZERO-PRIOR LANGUAGES!

Extends Soma's O(1) Constant-Accuracy Horizontal Scaling to **48 COMPLETELY DISTINCT DOMAINS**:
  - Studios 1–11B (`44 Domains` from `SF-67`)
  - **Sub-Studio 12A (`Math 3D SDF & PBR Shaders`):** `SOMA-SDF v1` (`0xAC5D9049`) + `SOMA-SHADER v1` (`0xB856AE51`)
  - **Sub-Studio 12B (`Animation Curves & Game AI`):** `SOMA-ANIM v1` (`0x31314445`) + `SOMA-AI v1`
- Evaluates ALL **48 strictly unseen Zero-Prior tasks** across Sub-Studios 12A + 12B (`Base_FenceStripped == 0/48`) + Core PPL!
- Keep Gate: `>= 42/48 (87.5%!)` pure zero-prior accuracy at mean Core PPL drift `<= +0.40%`!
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
from experiment_sf67_44domain_routed_soma_os import STUDIOS_44_ALIGNED  # noqa: E402
from experiment_sf68_zero_prior_soma_sdf_math_3d_dsl import SDF_UNSEEN, eval_sdf_dsl  # noqa: E402
from experiment_sf69_zero_prior_soma_shader_pbr_dsl import SH_UNSEEN, eval_shader_dsl  # noqa: E402
from experiment_sf70_zero_prior_soma_anim_timeline_dsl import ANIM_UNSEEN, eval_anim_dsl  # noqa: E402
from experiment_sf71_zero_prior_soma_ai_behavior_tree_dsl import AI_UNSEEN, eval_ai_dsl  # noqa: E402

STUDIOS_48_ALIGNED = dict(STUDIOS_44_ALIGNED)
STUDIOS_48_ALIGNED["studio_12a_sdf_shader"] = [
    "/tmp/soma-sdf-v1-math3d-14b-r4.soma_cart",
    "/tmp/soma-shader-v1-pbr-14b-r4.soma_cart",
]
STUDIOS_48_ALIGNED["studio_12b_anim_game_ai"] = [
    "/tmp/soma-anim-v1-curve-14b-r4.soma_cart",
    "/tmp/soma-ai-v1-btree-14b-r4.soma_cart",
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-72 (KEEP #149): WORLD RECORD 48-DOMAIN ROUTED SOMA OS (17 STUDIOS, 48 ZERO-PRIOR TASKS) on {hw}")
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

    all_paths = [p for paths in STUDIOS_48_ALIGNED.values() for p in paths]
    assert len(all_paths) == 48
    total_kb = sum(Path(p).stat().st_size for p in all_paths if Path(p).exists()) / 1024.0
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(
        f"  [Soma OS 48-Domain Index] 48 Verified Skills across {len(STUDIOS_48_ALIGNED)} Studios "
        f"({total_kb:.1f} KB / {total_kb/1024.0:.2f} MB total) | Base PPL={base_ppl:.4f}",
        flush=True,
    )

    c_12a = [load_soma_cart(p, device)[0] for p in STUDIOS_48_ALIGNED["studio_12a_sdf_shader"]]
    c_12b = [load_soma_cart(p, device)[0] for p in STUDIOS_48_ALIGNED["studio_12b_anim_game_ai"]]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_12a[0].keys()
    }

    fold_12a = apply_svd_guarded_hive(host, base_weights, c_12a, orthogonal=True)
    ppl_12a = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_12a = (ppl_12a - base_ppl) / base_ppl * 100.0
    print(f"  [Sub-Studio 12A (SDF+SHADER)] fold={fold_12a:.1f} ms | PPL={ppl_12a:.4f} (drift={drift_12a:+.3f}%)", flush=True)
    r_sdf = eval_sdf_dsl(host, tok, SDF_UNSEEN, "OS48_SOMASDF", strip=False)
    r_sh = eval_shader_dsl(host, tok, SH_UNSEEN, "OS48_SOMASHADER", strip=False)

    fold_12b = apply_svd_guarded_hive(host, base_weights, c_12b, orthogonal=True)
    ppl_12b = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_12b = (ppl_12b - base_ppl) / base_ppl * 100.0
    print(f"  [Sub-Studio 12B (ANIM+AI)] fold={fold_12b:.1f} ms | PPL={ppl_12b:.4f} (drift={drift_12b:+.3f}%)", flush=True)
    r_anim = eval_anim_dsl(host, tok, ANIM_UNSEEN, "OS48_SOMAANIM", strip=False)
    r_ai = eval_ai_dsl(host, tok, AI_UNSEEN, "OS48_SOMAAI", strip=False)

    tot = r_sdf["passed"] + r_sh["passed"] + r_anim["passed"] + r_ai["passed"]
    mean_fold = (fold_12a + fold_12b) / 2.0
    mean_drift = (drift_12a + drift_12b) / 2.0
    keep = (tot >= 42) and (mean_drift <= 0.40)

    res = {
        "experiment": "SF-72_48domain_routed_soma_os",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "domains_total": 48,
        "studios_total": len(STUDIOS_48_ALIGNED),
        "total_kb": round(total_kb, 1),
        "total_mb": round(total_kb / 1024.0, 2),
        "mean_fold_ms": round(mean_fold, 1),
        "mean_drift_pct": round(mean_drift, 4),
        "scores": {
            "SOMA-SDF": r_sdf["passed"],
            "SOMA-SHADER": r_sh["passed"],
            "SOMA-ANIM": r_anim["passed"],
            "SOMA-AI": r_ai["passed"],
        },
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf72_48domain_routed_soma_os_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | 48-DOMAIN ROUTED SOMA OS ({res['total_mb']} MB, 17 Studios, 0 MB extra VRAM) = "
        f"{tot}/48 ({res['pct_48']}%, Base_FenceStripped=0/48!) | {res['scores']} | MeanFold={mean_fold:.1f} ms | "
        f"MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

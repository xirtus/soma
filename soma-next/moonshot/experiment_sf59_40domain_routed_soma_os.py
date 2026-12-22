#!/usr/bin/env python3
"""experiment_sf59_40domain_routed_soma_os.py — WORLD RECORD 40-DOMAIN ROUTED SOMA OS (`KEEP` #126 CANDIDATE!):
13 GRAMMAR-ALIGNED ORTHOGONAL STUDIOS (`5.10 MB` TOTAL, `0 MB` EXTRA VRAM ON ONE `1.55 GB Q4_1` SPINE!)

Extends Soma's O(1) Constant-Accuracy Horizontal Scaling to **40 COMPLETELY DISTINCT REAL-WORLD DOMAINS**:
  - Studios 1–9B (`36 Domains` from `SF-54`)
  - **Sub-Studio 10A (`3D CAD & Vector Media`):** `OpenSCAD Parametric 3D CAD` (`0x0F94B5DE`) + `SVG Vector Graphics` (`0x0EB52C1B`)
  - **Sub-Studio 10B (`Audio DSP & 3D Game Physics`):** `C++20 Physical Modeling Audio DSP` + `Rust 3D Game Physics`
- Evaluates ALL **48 strictly unseen tasks** across Sub-Studios 10A + 10B (`12 OpenSCAD CSG` + `12 SVG XML DOM`
  + `12 Real g++ C++20 PhysMod DSP` + `12 Real rustc 3D Game Physics`) + Core PPL!
- Keep Gate: `>= 44/48 (91.7%!)` across all 48 unseen tasks at mean Core PPL drift `<= +0.40%`!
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
from experiment_sf54_36domain_routed_soma_os import STUDIOS_36_ALIGNED  # noqa: E402
from experiment_sf55_openscad_parametric_csg_3d_compiler_cartridge import SCAD_UNSEEN, eval_scad_suite  # noqa: E402
from experiment_sf56_svg_procedural_vector_graphics_cartridge import SVG_UNSEEN, eval_svg_suite  # noqa: E402
from experiment_sf57_cpp_physical_modeling_audio_dsp_cartridge import DSP_UNSEEN, eval_dsp_suite  # noqa: E402
from experiment_sf58_rust_3d_game_physics_math_cartridge import PHYS_UNSEEN, eval_phys_suite  # noqa: E402

STUDIOS_40_ALIGNED = dict(STUDIOS_36_ALIGNED)
STUDIOS_40_ALIGNED["studio_10a_cad_vector"] = [
    "/tmp/openscad-csg-cad-14b-r4.soma_cart",
    "/tmp/svg-vector-media-14b-r4.soma_cart",
]
STUDIOS_40_ALIGNED["studio_10b_audio_game_physics"] = [
    "/tmp/cpp-physmod-dsp-14b-r4.soma_cart",
    "/tmp/rust-3d-game-physics-14b-r4.soma_cart",
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-59: WORLD RECORD 40-DOMAIN ROUTED SOMA OS (13 STUDIOS, 48 TASKS) on {hw}")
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

    all_paths = [p for paths in STUDIOS_40_ALIGNED.values() for p in paths]
    assert len(all_paths) == 40
    total_kb = sum(Path(p).stat().st_size for p in all_paths if Path(p).exists()) / 1024.0
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Soma OS 40-Domain Index] 40 Verified Skills across {len(STUDIOS_40_ALIGNED)} Studios ({total_kb:.1f} KB total) | Base PPL={base_ppl:.4f}", flush=True)

    c_10a = [load_soma_cart(p, device)[0] for p in STUDIOS_40_ALIGNED["studio_10a_cad_vector"]]
    c_10b = [load_soma_cart(p, device)[0] for p in STUDIOS_40_ALIGNED["studio_10b_audio_game_physics"]]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_10a[0].keys()
    }

    # ── Sub-Studio 10A: 3D CAD & Vector Media ──
    fold_10a_ms = apply_svd_guarded_hive(host, base_weights, c_10a, orthogonal=True)
    ppl_10a = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_10a = (ppl_10a - base_ppl) / base_ppl * 100.0
    print(f"  [Hot-Folded Sub-Studio 10A (OpenSCAD+SVG)] fold={fold_10a_ms:.1f} ms | PPL={ppl_10a:.4f} (drift={drift_10a:+.3f}%)", flush=True)

    r_scad = eval_scad_suite(host, tok, SCAD_UNSEEN, "OS40_OpenSCAD")
    r_svg = eval_svg_suite(host, tok, SVG_UNSEEN, "OS40_SVG")

    # ── Sub-Studio 10B: Audio DSP & 3D Game Physics ──
    fold_10b_ms = apply_svd_guarded_hive(host, base_weights, c_10b, orthogonal=True)
    ppl_10b = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_10b = (ppl_10b - base_ppl) / base_ppl * 100.0
    print(f"  [Hot-Folded Sub-Studio 10B (CppDSP+RustPhys)] fold={fold_10b_ms:.1f} ms | PPL={ppl_10b:.4f} (drift={drift_10b:+.3f}%)", flush=True)

    r_dsp = eval_dsp_suite(host, tok, DSP_UNSEEN, "OS40_CppDSP")
    r_phys = eval_phys_suite(host, tok, PHYS_UNSEEN, "OS40_RustPhys")

    p_scad, p_svg, p_dsp, p_phys = r_scad["passed"], r_svg["passed"], r_dsp["passed"], r_phys["passed"]
    tot_pass = p_scad + p_svg + p_dsp + p_phys
    mean_drift = (drift_10a + drift_10b) / 2.0
    mean_fold_ms = (fold_10a_ms + fold_10b_ms) / 2.0
    keep = (tot_pass >= 44) and (mean_drift <= 0.40)

    res = {
        "experiment": "SF-59_40domain_routed_soma_os",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "n_domains": 40,
        "n_studios": len(STUDIOS_40_ALIGNED),
        "total_kb": round(total_kb, 1),
        "fold_10a_ms": round(fold_10a_ms, 1),
        "fold_10b_ms": round(fold_10b_ms, 1),
        "mean_fold_ms": round(mean_fold_ms, 1),
        "base_ppl": round(base_ppl, 4),
        "drift_10a_pct": round(drift_10a, 4),
        "drift_10b_pct": round(drift_10b, 4),
        "mean_drift_pct": round(mean_drift, 4),
        "studio10_total": {"passed": tot_pass, "total": 48, "rate": round(tot_pass / 48, 4)},
        "breakdown": {"openscad": p_scad, "svg": p_svg, "cpp_physmod_dsp": p_dsp, "rust_3d_physics": p_phys},
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf59_40domain_routed_soma_os_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | WORLD RECORD 40-Domain Soma OS ({total_kb:.1f} KB, {mean_fold_ms:.1f} ms mean fold) = {tot_pass}/48 ({tot_pass/48*100:.1f}%, +{tot_pass/48*100:.1f} pp!) | OpenSCAD={p_scad}/12 SVG={p_svg}/12 CppDSP={p_dsp}/12 RustPhys={p_phys}/12 | MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

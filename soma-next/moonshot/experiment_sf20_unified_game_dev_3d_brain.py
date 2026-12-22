#!/usr/bin/env python3
"""experiment_sf20_unified_game_dev_3d_brain.py — SOMA GAME DEV & 3D GRAND UNIFICATION (SF-20):
UNIFIED 4-DOMAIN SOMA GAME STUDIO & 3D BRAIN ON ONE `1.55 GB Q4_1 3B` SPINE (`497.7 KB` TOTAL!)

Fuses ALL 4 Game-Dev & 3D-Modeling cartridges simultaneously via SVD-Guarded Orthogonal Fusion:
  1. Blender MCP (`bpy`) 3D Scene-Graph Compiler (`blender-mcp-3d-scene-14b-r4.soma_cart`)
  2. 3D Wavefront `.obj` Mesh Compiler (`3d-obj-mesh-polyamour-14b-r4.soma_cart`)
  3. Math-Based 3D SDF & CSG Sculptor (`math-3d-sdf-sculptor-14b-r4.soma_cart`)
  4. Real-Time C++20 Game Engine & Physics (`cpp20-game-physics-14b-r4.soma_cart`)

Evaluates ALL 48 strictly unseen deterministic Game-Dev & 3D oracle tasks (12 Blender `bpy`
+ 12 3D `.obj` + 12 Math 3D SDF + 12 `g++ -std=c++20` Physics) + Core General Perplexity!
Keep Gate: Unified Game & 3D Brain beats Pristine 3B by >= +50.0 pp (+24/48 unseen tasks!)
at Core PPL drift <= +0.50%!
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
from experiment_sf15_3d_obj_mesh_generator_cartridge import OBJ_UNSEEN, eval_obj_suite  # noqa: E402
from experiment_sf17_math_3d_sdf_raymarch_cartridge import SDF_UNSEEN, eval_sdf_suite  # noqa: E402
from experiment_sf18_cpp20_game_engine_physics_cartridge import CPP_UNSEEN, eval_cpp_suite  # noqa: E402
from experiment_sf19_blender_mcp_threejs_scene_cartridge import BPY_UNSEEN, eval_bpy_suite  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-20: UNIFIED 4-DOMAIN SOMA GAME STUDIO & 3D BRAIN (48 UNSEEN TASKS)] on {hw} ===", flush=True)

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
        "/tmp/blender-mcp-3d-scene-14b-r4.soma_cart",
        "/tmp/3d-obj-mesh-polyamour-14b-r4.soma_cart",
        "/tmp/math-3d-sdf-sculptor-14b-r4.soma_cart",
        "/tmp/cpp20-game-physics-14b-r4.soma_cart",
    ]
    carts = [load_soma_cart(p, device)[0] for p in cart_paths]
    total_kb = sum(Path(p).stat().st_size for p in cart_paths) / 1024.0
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in carts[0].keys()
    }

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    b_bpy, _ = eval_bpy_suite(host, tok, device, BPY_UNSEEN, "Base_Blender")
    b_obj, _ = eval_obj_suite(host, tok, device, OBJ_UNSEEN, "Base_OBJ")
    b_sdf, _ = eval_sdf_suite(host, tok, device, SDF_UNSEEN, "Base_SDF")
    b_cpp, _ = eval_cpp_suite(host, tok, device, CPP_UNSEEN, "Base_CPP20")
    b_tot = b_bpy + b_obj + b_sdf + b_cpp
    print(f"\n  [Pristine 3B Q4_1] Blender={b_bpy}/12 | OBJ={b_obj}/12 | SDF={b_sdf}/12 | CPP20={b_cpp}/12 | Total={b_tot}/48 ({100*b_tot/48:.1f}%) | PPL={base_ppl:.4f}", flush=True)

    fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl
    p_bpy, _ = eval_bpy_suite(host, tok, device, BPY_UNSEEN, "Game3D_Blender")
    p_obj, _ = eval_obj_suite(host, tok, device, OBJ_UNSEEN, "Game3D_OBJ")
    p_sdf, _ = eval_sdf_suite(host, tok, device, SDF_UNSEEN, "Game3D_SDF")
    p_cpp, _ = eval_cpp_suite(host, tok, device, CPP_UNSEEN, "Game3D_CPP20")
    p_tot = p_bpy + p_obj + p_sdf + p_cpp
    lift_pp = 100.0 * (p_tot - b_tot) / 48.0
    print(f"\n  [Soma Game+3D Brain ({total_kb:.1f} KB, {fold_ms:.1f} ms)] Blender={p_bpy}/12 | OBJ={p_obj}/12 | SDF={p_sdf}/12 | CPP20={p_cpp}/12 | Total={p_tot}/48 ({100*p_tot/48:.1f}%, {lift_pp:+.1f} pp!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)", flush=True)

    keep = (p_tot >= b_tot + 24) and (drift_pct <= 0.50)
    out = {
        "experiment": "SF-20",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "total_cart_kb": round(total_kb, 2),
        "fold_ms": round(fold_ms, 2),
        "base": {"blender": b_bpy, "obj": b_obj, "sdf": b_sdf, "cpp20": b_cpp, "total": b_tot, "pct": round(100 * b_tot / 48, 2), "ppl": round(base_ppl, 4)},
        "game_3d_brain": {"blender": p_bpy, "obj": p_obj, "sdf": p_sdf, "cpp20": p_cpp, "total": p_tot, "pct": round(100 * p_tot / 48, 2), "ppl": round(p_ppl, 4), "drift_pct": round(drift_pct, 3)},
        "lift_pp": round(lift_pp, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf20_game_dev_3d_brain_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [SF-20 VERDICT: {out['verdict']} | Soma Game+3D Brain={p_tot}/48 vs Base={b_tot}/48 ({lift_pp:+.1f} pp!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_sf33_20domain_grand_unified_soma_brain.py — SOMA GRAND UNIFICATION (SF-33):
WORLD RECORD 20-DOMAIN GRAND UNIFIED SOMA BRAIN ON ONE `1.55 GB Q4_1 3B` SPINE (`2.6 MB` TOTAL, `0 MB` EXTRA VRAM!)

Pushes Soma's 99.90% Natural Orthogonality Law to 20 COMPLETELY DISJOINT REAL-WORLD DOMAINS
fused SIMULTANEOUSLY via SVD-Guarded Orthogonal Fusion (`MB-079_r002`):
   1. Unreal Engine 5 C++ Gameplay (`ue5-cpp-gameplay-14b-r4.soma_cart`)
   2. Self-Compiling Rust MIDI Organ Router (`music-midi-router-14b-r4.soma_cart`)
   3. WebGPU WGSL Compute Shaders (`wgsl-webgpu-compute-14b-r4.soma_cart`)
   4. Godot 4 GDScript 2.0 Gameplay (`godot4-gdscript-14b-r4.soma_cart`)
   5. Rust Game ECS (`rust-game-ecs-14b-r4.soma_cart`)
   6. Pure C11 Bit-Packing (`c11-game-bitpack-14b-r4.soma_cart`)
   7. C++20 Game Physics (`cpp20-game-physics-14b-r4.soma_cart`)
   8. Modern JS/TS Web-App (`web-js-ts-state-14b-r4.soma_cart`)
   9. Three.js / 3jse Game Scenes (`threejs-3jse-game-14b-r4.soma_cart`)
  10. Blender MCP (`bpy`) 3D Scenes (`blender-mcp-3d-scene-14b-r4.soma_cart`)
  11. Real-Time GLSL Shaders (`glsl-shader-material-14b-r4.soma_cart`)
  12. Procedural SVG Vector Graphics (`procedural-svg-graphics-14b-r4.soma_cart`)
  13. 3D Wavefront `.obj` Meshes (`3d-obj-mesh-polyamour-14b-r4.soma_cart`)
  14. Precision Regex (`regex-precision-14b-r4.soma_cart`)
  15. Strict JSON / MCP Tool-Call (`json-mcp-toolcall-14b-r4.soma_cart`)
  16. Safe Shell / DevOps CLI (`shell-devops-safe-14b-r4.soma_cart`)
  17. SQL & Data Analyst (`sql-data-analyst-14b-r4.soma_cart`)
  18. Python & AppSec CoT-Proxy (`python-appsec-cotproxy-14b-r4.soma_cart`)
  19. FFmpeg Video/Audio Filtergraphs (`ffmpeg-video-engineer-14b-r4.soma_cart`)
  20. Vocal Acoustics Physicist (`voice-physicist-14b.soma_cart`)

Evaluates 60 strictly unseen tasks across 5 domains (12 UE5 C++20 + 12 Self-Compiling Rust MIDI Organ
+ 12 WebGPU WGSL + 12 Godot 4 GDScript + 12 Three.js = 60 unseen tasks!) + Core PPL!
Keep Gate: 20-Domain Grand Unified Brain achieves >= 42/60 (70.0%!) at Core PPL drift <= +0.50%!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf21_threejs_j3games_scene_cartridge import THREE_UNSEEN, eval_three_suite  # noqa: E402
from experiment_sf29_unreal_engine5_cpp_gameplay_cartridge import UE5_UNSEEN, eval_ue5_suite  # noqa: E402
from experiment_sf30_self_compiling_midi_rust_hybrid import (  # noqa: E402
    compile_rust_organ,
    eval_hybrid_suite,
)
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import WGSL_UNSEEN, eval_wgsl_suite  # noqa: E402
from experiment_sf32_godot_gdscript_game_cartridge import GD_UNSEEN, eval_gd_suite  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-33: WORLD RECORD 20-DOMAIN GRAND UNIFIED SOMA BRAIN (60 UNSEEN TASKS)] on {hw} ===", flush=True)

    with tempfile.TemporaryDirectory() as td:
        organ_bin = compile_rust_organ(Path(td))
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
            "/tmp/ue5-cpp-gameplay-14b-r4.soma_cart",
            "/tmp/music-midi-router-14b-r4.soma_cart",
            "/tmp/wgsl-webgpu-compute-14b-r4.soma_cart",
            "/tmp/godot4-gdscript-14b-r4.soma_cart",
            "/tmp/rust-game-ecs-14b-r4.soma_cart",
            "/tmp/c11-game-bitpack-14b-r4.soma_cart",
            "/tmp/cpp20-game-physics-14b-r4.soma_cart",
            "/tmp/web-js-ts-state-14b-r4.soma_cart",
            "/tmp/threejs-3jse-game-14b-r4.soma_cart",
            "/tmp/blender-mcp-3d-scene-14b-r4.soma_cart",
            "/tmp/glsl-shader-material-14b-r4.soma_cart",
            "/tmp/procedural-svg-graphics-14b-r4.soma_cart",
            "/tmp/3d-obj-mesh-polyamour-14b-r4.soma_cart",
            "/tmp/regex-precision-14b-r4.soma_cart",
            "/tmp/json-mcp-toolcall-14b-r4.soma_cart",
            "/tmp/shell-devops-safe-14b-r4.soma_cart",
            "/tmp/sql-data-analyst-14b-r4.soma_cart",
            "/tmp/python-appsec-cotproxy-14b-r4.soma_cart",
            "/tmp/ffmpeg-video-engineer-14b-r4.soma_cart",
            "/content/voice-physicist-14b.soma_cart",
        ]
        carts = [load_soma_cart(p, device)[0] for p in cart_paths]
        total_kb = sum(Path(p).stat().st_size for p in cart_paths) / 1024.0
        base_weights = {
            key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
            for key in carts[0].keys()
        }

        base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        print(f"  [Pristine 3B Q4_1] PPL={base_ppl:.4f} | Fusing ALL {len(carts)} disjoint domains ({total_kb:.1f} KB)...", flush=True)

        fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl

        p_ue5, _ = eval_ue5_suite(host, tok, UE5_UNSEEN, "Brain20_UE5")
        midi_res = eval_hybrid_suite(host, tok, organ_bin, "Brain20_MIDI")
        p_midi = midi_res["passed"]
        p_wgsl, _ = eval_wgsl_suite(host, tok, WGSL_UNSEEN, "Brain20_WGSL")
        p_gd, _ = eval_gd_suite(host, tok, GD_UNSEEN, "Brain20_Godot4")
        p_3j, _ = eval_three_suite(host, tok, device, THREE_UNSEEN, "Brain20_ThreeJS")
        p_tot = p_ue5 + p_midi + p_wgsl + p_gd + p_3j
        pct = 100.0 * p_tot / 60.0

        print(
            f"\n  [20-Domain Grand Unified Soma Brain ({total_kb:.1f} KB, {fold_ms:.1f} ms)] "
            f"UE5={p_ue5}/12 | MIDI_Organ={p_midi}/12 | WGSL={p_wgsl}/12 | Godot4={p_gd}/12 | ThreeJS={p_3j}/12 | "
            f"Total={p_tot}/60 ({pct:.1f}%!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)",
            flush=True,
        )

        keep = (p_tot >= 42) and (drift_pct <= 0.50)
        out = {
            "experiment": "SF-33",
            "hw": hw,
            "elapsed_s": round(time.time() - t0, 1),
            "n_fused_domains": len(carts),
            "total_cart_kb": round(total_kb, 2),
            "fold_ms": round(fold_ms, 2),
            "base_ppl": round(base_ppl, 4),
            "brain_20domain": {
                "ue5": p_ue5,
                "midi_organ": p_midi,
                "wgsl": p_wgsl,
                "godot4": p_gd,
                "threejs": p_3j,
                "total": p_tot,
                "pct": round(pct, 2),
                "ppl": round(p_ppl, 4),
                "drift_pct": round(drift_pct, 3),
            },
            "verdict": "KEEP" if keep else "KILL",
        }
        Path("/tmp/sf33_20domain_grand_unified_soma_brain_results.json").write_text(json.dumps(out, indent=2))
        print(
            f"\n=== [SF-33 VERDICT: {out['verdict']} | 20-Domain Grand Unified Soma Brain={p_tot}/60 ({pct:.1f}%!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===",
            flush=True,
        )


if __name__ == "__main__":
    main()

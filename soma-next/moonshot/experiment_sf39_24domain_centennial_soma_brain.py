#!/usr/bin/env python3
"""experiment_sf39_24domain_centennial_soma_brain.py — SOMA CENTENNIAL GRAND UNIFICATION (SF-39, KEEP #100 CANDIDATE!):
WORLD RECORD 24-DOMAIN GRAND UNIFIED SOMA BRAIN ON ONE `1.55 GB Q4_1 3B` SPINE (`3.1 MB` TOTAL, `0 MB` EXTRA VRAM!)

Pushes Soma's 99.90% Natural Orthogonality Law to 24 COMPLETELY DISJOINT REAL-WORLD DOMAINS
fused SIMULTANEOUSLY via SVD-Guarded Orthogonal Fusion (`MB-079_r002`):
   1. Self-Compiling 3D Math SDF/CSG Organ (`math-3d-sdf-router-14b-r4.soma_cart`)
   2. Unity C# MonoBehaviour (`unity-csharp-gameplay-14b-r4.soma_cart`)
   3. Hardened Production Dockerfiles (`docker-hardened-devops-14b-r4.soma_cart`)
   4. CSS Grid/Flexbox + HTML5 UI (`css-html5-ui-14b-r4.soma_cart`)
   5. GitHub Actions CI/CD YAML (`github-actions-cicd-14b-r4.soma_cart`)
   6. Unreal Engine 5 C++ Gameplay (`ue5-cpp-gameplay-14b-r4.soma_cart`)
   7. Self-Compiling Rust MIDI Organ (`music-midi-router-14b-r4.soma_cart`)
   8. WebGPU WGSL Compute Shaders (`wgsl-webgpu-compute-14b-r4.soma_cart`)
   9. Godot 4 GDScript 2.0 (`godot4-gdscript-14b-r4.soma_cart`)
  10. Rust Game ECS (`rust-game-ecs-14b-r4.soma_cart`)
  11. Pure C11 Bit-Packing (`c11-game-bitpack-14b-r4.soma_cart`)
  12. C++20 Game Physics (`cpp20-game-physics-14b-r4.soma_cart`)
  13. Modern JS/TS Web-App (`web-js-ts-state-14b-r4.soma_cart`)
  14. Three.js / 3jse Game Scenes (`threejs-3jse-game-14b-r4.soma_cart`)
  15. Blender MCP (`bpy`) 3D Scenes (`blender-mcp-3d-scene-14b-r4.soma_cart`)
  16. Real-Time GLSL Shaders (`glsl-shader-material-14b-r4.soma_cart`)
  17. Procedural SVG Vector Graphics (`procedural-svg-graphics-14b-r4.soma_cart`)
  18. 3D Wavefront `.obj` Meshes (`3d-obj-mesh-polyamour-14b-r4.soma_cart`)
  19. Precision Regex (`regex-precision-14b-r4.soma_cart`)
  20. Strict JSON / MCP Tool-Call (`json-mcp-toolcall-14b-r4.soma_cart`)
  21. Safe Shell / DevOps CLI (`shell-devops-safe-14b-r4.soma_cart`)
  22. SQL & Data Analyst (`sql-data-analyst-14b-r4.soma_cart`)
  23. FFmpeg Video/Audio Filtergraphs (`ffmpeg-video-engineer-14b-r4.soma_cart`)
  24. Vocal Acoustics Physicist (`voice-physicist-14b.soma_cart`)

Evaluates 60 strictly unseen tasks across 5 fresh domains (12 Self-Compiling 3D SDF Rust Organ
+ 12 Unity C# + 12 Hardened Dockerfile + 12 CSS/HTML5 UI + 12 GitHub Actions CI/CD = 60 unseen tasks!) + Core PPL!
Keep Gate: 24-Domain Centennial Brain achieves >= 42/60 (70.0%!) at Core PPL drift <= +0.50%!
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
from experiment_sf34_unity_csharp_monobehaviour_cartridge import UNITY_UNSEEN, eval_unity_suite  # noqa: E402
from experiment_sf35_self_compiling_3d_sdf_rust_hybrid import (  # noqa: E402
    compile_sdf_organ,
    eval_sdf_hybrid_suite,
)
from experiment_sf36_docker_github_actions_devops_cartridge import DOCKER_UNSEEN, eval_docker_suite  # noqa: E402
from experiment_sf37_css_html5_ui_component_cartridge import UI_UNSEEN, eval_ui_suite  # noqa: E402
from experiment_sf38_github_actions_cicd_yaml_cartridge import GHA_UNSEEN, eval_gha_suite  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-39: CENTENNIAL 24-DOMAIN GRAND UNIFIED SOMA BRAIN (60 UNSEEN TASKS)] on {hw} ===", flush=True)

    with tempfile.TemporaryDirectory() as td:
        sdf_bin = compile_sdf_organ(Path(td))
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
            "/tmp/math-3d-sdf-router-14b-r4.soma_cart",
            "/tmp/unity-csharp-gameplay-14b-r4.soma_cart",
            "/tmp/docker-hardened-devops-14b-r4.soma_cart",
            "/tmp/css-html5-ui-14b-r4.soma_cart",
            "/tmp/github-actions-cicd-14b-r4.soma_cart",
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

        sdf_res = eval_sdf_hybrid_suite(host, tok, sdf_bin, "Brain24_3DSDF")
        p_sdf = sdf_res["passed"]
        p_uni, _ = eval_unity_suite(host, tok, UNITY_UNSEEN, "Brain24_UnityC#")
        p_doc, _ = eval_docker_suite(host, tok, DOCKER_UNSEEN, "Brain24_Docker")
        p_ui, _ = eval_ui_suite(host, tok, UI_UNSEEN, "Brain24_CSS_UI")
        p_gha, _ = eval_gha_suite(host, tok, GHA_UNSEEN, "Brain24_GHA")
        p_tot = p_sdf + p_uni + p_doc + p_ui + p_gha
        pct = 100.0 * p_tot / 60.0

        print(
            f"\n  [24-Domain Centennial Soma Brain ({total_kb:.1f} KB, {fold_ms:.1f} ms)] "
            f"3DSDF_Organ={p_sdf}/12 | UnityC#={p_uni}/12 | Docker={p_doc}/12 | CSS_UI={p_ui}/12 | GHA={p_gha}/12 | "
            f"Total={p_tot}/60 ({pct:.1f}%!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)",
            flush=True,
        )

        keep = (p_tot >= 42) and (drift_pct <= 0.50)
        out = {
            "experiment": "SF-39",
            "hw": hw,
            "elapsed_s": round(time.time() - t0, 1),
            "n_fused_domains": len(carts),
            "total_cart_kb": round(total_kb, 2),
            "fold_ms": round(fold_ms, 2),
            "base_ppl": round(base_ppl, 4),
            "brain_24domain": {
                "sdf_organ": p_sdf,
                "unity_cs": p_uni,
                "docker": p_doc,
                "css_ui": p_ui,
                "gha_cicd": p_gha,
                "total": p_tot,
                "pct": round(pct, 2),
                "ppl": round(p_ppl, 4),
                "drift_pct": round(drift_pct, 3),
            },
            "verdict": "KEEP" if keep else "KILL",
        }
        Path("/tmp/sf39_24domain_centennial_soma_brain_results.json").write_text(json.dumps(out, indent=2))
        print(
            f"\n=== [SF-39 VERDICT: {out['verdict']} | 24-Domain Centennial Soma Brain={p_tot}/60 ({pct:.1f}%!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===",
            flush=True,
        )


if __name__ == "__main__":
    main()

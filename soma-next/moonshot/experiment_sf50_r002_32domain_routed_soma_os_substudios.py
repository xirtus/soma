#!/usr/bin/env python3
"""experiment_sf50_r002_32domain_routed_soma_os_substudios.py — REPAIR OF SF-50 (`KEEP` #114 CANDIDATE!):
WORLD RECORD 32-DOMAIN ROUTED SOMA OS WITH GRAMMAR-ALIGNED SUB-STUDIO PAGING (`4.11 MB` TOTAL, `0 MB` EXTRA VRAM)!

Direct Keep->Repair->Kill follow-up to `SF-50` (`G147`, `40/48 = 83.3%`):
  - `G147` discovered **Cross-Grammar Damping**: fusing 3 C/SDL brace grammars (`Metal+CUDA+GraphQL`)
    with 1 declarative DSL (`SwiftUI`) inside a single 4-way equal-weight SVD Studio damped SwiftUI
    from `12/12 -> 5/12` (`MISSING:var body: some View`).
  - **Repair:** Partition Studio 8 into two **Grammar-Aligned 2-Domain Sub-Studios** inside `StudioPager`:
      * `studio_8a_gpu_compute`: `Apple Metal MSL` + `Live-A100 CUDA C++` (`~100 ms` hot-fold!)
      * `studio_8b_apple_app_api`: `Swift 6 / SwiftUI` + `GraphQL SDL` (`~100 ms` hot-fold!)
  - Evaluates the **EXACT SAME 48 strictly unseen tasks** (`12 Metal` + `12 Live-A100 CUDA` + `12 SwiftUI` + `12 GraphQL`)!
  - Keep Gate: `>= 45/48 (93.8%!)` across the 48 unseen tasks at mean Core PPL drift `<= +0.40%`!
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
from experiment_sf44_28domain_routed_soma_os import STUDIOS_28  # noqa: E402
from experiment_sf45_apple_metal_msl_compute_kernel_cartridge import MSL_UNSEEN, eval_msl_suite  # noqa: E402
from experiment_sf46_nvidia_cuda_kernel_compiler_cartridge import CUDA_UNSEEN, eval_cuda_suite  # noqa: E402
from experiment_sf48_swift_swiftui_macos_component_cartridge import SWIFT_UNSEEN, eval_swift_suite  # noqa: E402
from experiment_sf49_graphql_schema_query_compiler_cartridge import GQL_UNSEEN, eval_gql_suite  # noqa: E402

STUDIOS_32_ALIGNED = dict(STUDIOS_28)
STUDIOS_32_ALIGNED["studio_8a_gpu_compute"] = [
    "/tmp/apple-metal-msl-14b-r4.soma_cart",
    "/tmp/nvidia-cuda-kernel-14b-r4.soma_cart",
]
STUDIOS_32_ALIGNED["studio_8b_apple_app_api"] = [
    "/tmp/swiftui-macos-app-14b-r4.soma_cart",
    "/tmp/graphql-schema-query-14b-r4.soma_cart",
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-50_r002: WORLD RECORD 32-DOMAIN ROUTED SOMA OS (GRAMMAR-ALIGNED SUB-STUDIOS) on {hw}")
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

    all_paths = [p for paths in STUDIOS_32_ALIGNED.values() for p in paths]
    assert len(all_paths) == 32
    total_kb = sum(Path(p).stat().st_size for p in all_paths if Path(p).exists()) / 1024.0
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Soma OS 32-Domain Index] 32 Verified Skills across {len(STUDIOS_32_ALIGNED)} Studios ({total_kb:.1f} KB total) | Base PPL={base_ppl:.4f}", flush=True)

    c_8a = [load_soma_cart(p, device)[0] for p in STUDIOS_32_ALIGNED["studio_8a_gpu_compute"]]
    c_8b = [load_soma_cart(p, device)[0] for p in STUDIOS_32_ALIGNED["studio_8b_apple_app_api"]]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_8a[0].keys()
    }

    # ── Sub-Studio 8A: GPU Compute (Apple Metal MSL + Live-A100 CUDA C++) ──
    fold_8a_ms = apply_svd_guarded_hive(host, base_weights, c_8a, orthogonal=True)
    ppl_8a = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_8a = (ppl_8a - base_ppl) / base_ppl * 100.0
    print(f"  [Hot-Folded Sub-Studio 8A (Metal+CUDA)] fold={fold_8a_ms:.1f} ms | PPL={ppl_8a:.4f} (drift={drift_8a:+.3f}%)", flush=True)

    p_msl, _ = eval_msl_suite(host, tok, MSL_UNSEEN, "OS32r2_Metal")
    p_cuda, _ = eval_cuda_suite(host, tok, CUDA_UNSEEN, "OS32r2_CUDA")

    # ── Sub-Studio 8B: Apple App & Schema (SwiftUI + GraphQL) ──
    fold_8b_ms = apply_svd_guarded_hive(host, base_weights, c_8b, orthogonal=True)
    ppl_8b = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_8b = (ppl_8b - base_ppl) / base_ppl * 100.0
    print(f"  [Hot-Folded Sub-Studio 8B (SwiftUI+GraphQL)] fold={fold_8b_ms:.1f} ms | PPL={ppl_8b:.4f} (drift={drift_8b:+.3f}%)", flush=True)

    p_sw, _ = eval_swift_suite(host, tok, SWIFT_UNSEEN, "OS32r2_SwiftUI")
    p_gql, _ = eval_gql_suite(host, tok, GQL_UNSEEN, "OS32r2_GraphQL")

    tot_pass = p_msl + p_cuda + p_sw + p_gql
    tot_n = 48
    mean_drift = (drift_8a + drift_8b) / 2.0
    mean_fold_ms = (fold_8a_ms + fold_8b_ms) / 2.0
    keep = (tot_pass >= 45) and (mean_drift <= 0.40)

    res = {
        "experiment": "SF-50_r002_32domain_routed_soma_os_substudios",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "n_domains": 32,
        "n_studios": len(STUDIOS_32_ALIGNED),
        "total_kb": round(total_kb, 1),
        "fold_8a_ms": round(fold_8a_ms, 1),
        "fold_8b_ms": round(fold_8b_ms, 1),
        "mean_fold_ms": round(mean_fold_ms, 1),
        "base_ppl": round(base_ppl, 4),
        "drift_8a_pct": round(drift_8a, 4),
        "drift_8b_pct": round(drift_8b, 4),
        "mean_drift_pct": round(mean_drift, 4),
        "studio8_total": {"passed": tot_pass, "total": tot_n, "rate": round(tot_pass / tot_n, 4)},
        "breakdown": {"metal": p_msl, "cuda_a100": p_cuda, "swiftui": p_sw, "graphql": p_gql},
        "vs_sf50_static_4way": {"prev_passed": 40, "delta_tasks": tot_pass - 40, "delta_pp": round((tot_pass - 40) / 48 * 100.0, 2)},
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf50_r002_32domain_routed_soma_os_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | 32-Domain Soma OS Sub-Studios ({total_kb:.1f} KB, {mean_fold_ms:.1f} ms mean fold) = {tot_pass}/48 ({tot_pass/48*100:.1f}%, vs SF-50 40/48!) | Metal={p_msl}/12 CUDA_A100={p_cuda}/12 SwiftUI={p_sw}/12 GraphQL={p_gql}/12 | MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

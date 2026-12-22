#!/usr/bin/env python3
"""experiment_mb120_40domain_universal_skill_genome.py — WILD BET #10 AT 40-DOMAIN SCALE (`MB-120`, KEEP #127 CANDIDATE!):
THE ALPHABET OF INTELLIGENCE — LEARNING A UNIVERSAL SHARED BASIS ACROSS 36+ REAL `.soma_cart` SKILLS
AND RECONSTRUCTING HELD-OUT SKILLS FROM `< 1 KB` SPARSE COEFFICIENTS!

Tests Wild Bet #10 at unprecedented 40-domain scale:
  ΔW_skill = Σ_{i=1}^{K} c_i · D_i
  "The deeper question is whether apparently unrelated skills share a compact set of underlying
   computational primitives — could we discover something resembling an alphabet of intelligence?"

Protocol on Live NVIDIA A100-SXM4-80GB:
  1. Loads ALL 40 verified `.soma_cart` binaries from `STUDIOS_40_ALIGNED` (spanning Rust, C11, C++20,
     UE5, Unity, Godot 4, Three.js, WGSL, Apple Metal MSL, CUDA C++, SwiftUI, GraphQL, SQL, Docker,
     GitHub Actions, Blender 3D, OpenSCAD, SVG, FFmpeg, WebAudio, Canvas2D, Rust WASM, 3D Physics, etc.).
  2. Splits into **36 Basis-Discovery Skills** + **4 Strictly Held-Out Test Skills** (`OpenSCAD`, `SVG`,
     `C++20 PhysMod DSP`, `Rust 3D Game Physics` — NEVER seen when building the dictionary!).
  3. For each `(layer, proj)` tensor across the 18 target projections, computes the exact SVD basis
     `D_1..D_K` (`K ∈ {4, 8, 16, 24, 32}`) of the 36 training skills — measuring:
       - Exact variance captured across the 36-skill universe
       - Out-of-sample cosine reconstruction fidelity on the 4 NEVER-SEEN skills!
  4. **LIVE END-TO-END INFERENCE PROOF ON HELD-OUT SKILLS:**
       - Projects each of the 4 strictly held-out skills onto the `K=24` shared dictionary (`24 × 18 = 432`
         float16/int8 coefficients = **`432 bytes` at `int8` / `864 bytes` at `fp16` — `< 1 KB` per skill = `144×`–`288×` smaller than a `124.42 KB` cartridge!**)
       - Folds the `< 1 KB` reconstructed skill into the `1.55 GB Q4_1` Spine and evaluates live on ALL
         **48 strictly unseen tasks** (`12 OpenSCAD` + `12 SVG` + `12 Real g++ C++20 DSP` + `12 Real rustc 3D Physics`)!
  - Keep Gate: Reconstructing 4 NEVER-SEEN skills from `<= 1 KB` coefficients in the 36-skill shared dictionary
    achieves `>= 36/48 (75.0%!)` unseen accuracy (vs Base `0/48`) at mean Core PPL drift `<= +0.40%`!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf55_openscad_parametric_csg_3d_compiler_cartridge import SCAD_UNSEEN, eval_scad_suite  # noqa: E402
from experiment_sf56_svg_procedural_vector_graphics_cartridge import SVG_UNSEEN, eval_svg_suite  # noqa: E402
from experiment_sf57_cpp_physical_modeling_audio_dsp_cartridge import DSP_UNSEEN, eval_dsp_suite  # noqa: E402
from experiment_sf58_rust_3d_game_physics_math_cartridge import PHYS_UNSEEN, eval_phys_suite  # noqa: E402
from experiment_sf59_40domain_routed_soma_os import STUDIOS_40_ALIGNED  # noqa: E402


def cart_to_flat_dict(cart: dict) -> dict[tuple[int, str], torch.Tensor]:
    return {k: (A.float() @ B.float()).reshape(-1) for k, (A, B) in cart.items()}


@torch.no_grad()
def fold_flat(host, base_weights: dict, flat_deltas: dict) -> float:
    t0 = time.perf_counter()
    for key, orig in base_weights.items():
        w = getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight
        w.copy_(orig)
        if key in flat_deltas:
            w.add_(flat_deltas[key].view_as(w).to(device=w.device, dtype=w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-120 (WILD BET #10 AT 40-DOMAIN SCALE): UNIVERSAL SKILL GENOME (<1 KB!) on {hw}")
    print("=" * 88, flush=True)

    held_out_paths = [
        "/tmp/openscad-csg-cad-14b-r4.soma_cart",
        "/tmp/svg-vector-media-14b-r4.soma_cart",
        "/tmp/cpp-physmod-dsp-14b-r4.soma_cart",
        "/tmp/rust-3d-game-physics-14b-r4.soma_cart",
    ]
    held_out_set = set(held_out_paths)
    train_paths = [p for paths in STUDIOS_40_ALIGNED.values() for p in paths if p not in held_out_set and Path(p).exists()]
    print(f"  [Skill Corpus] Loading {len(train_paths)} Basis-Discovery Skills + {len(held_out_paths)} Strictly Held-Out Skills...", flush=True)

    train_carts = [cart_to_flat_dict(load_soma_cart(p, device)[0]) for p in train_paths]
    test_carts = [cart_to_flat_dict(load_soma_cart(p, device)[0]) for p in held_out_paths]
    keys = sorted(test_carts[0].keys())

    # Build orthonormal shared dictionary per (layer, proj) from the 36 training skills ONLY!
    basis = {}
    sv_ratios = {}
    for k in keys:
        # Stack all training carts that contain key k
        vecs = [c[k] for c in train_carts if k in c and c[k].shape == test_carts[0][k].shape]
        M = torch.stack(vecs, dim=0)  # [N_tr, D]
        # Gram SVD in N_tr x N_tr space (fast, exact!)
        G = M @ M.T
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=1e-12)
        evecs = evecs[:, order]
        # Orthonormal basis rows U_k: [N_tr, D]
        U = (evecs.T @ M) / torch.sqrt(evals).unsqueeze(1)
        basis[k] = U
        tot_var = float(evals.sum().item())
        sv_ratios[k] = [float(evals[:kk].sum().item()) / tot_var for kk in [4, 8, 16, 24, 32]]

    mean_var = {kk: round(sum(sv_ratios[k][i] for k in keys) / len(keys) * 100.0, 2) for i, kk in enumerate([4, 8, 16, 24, 32])}
    print(f"  [Shared Dictionary Variance Captured (36 Skills)] {mean_var}", flush=True)

    # Measure out-of-sample cosine fidelity on the 4 NEVER-SEEN skills across K = 4..32
    cos_sweep = {}
    for kk in [4, 8, 16, 24, 32]:
        coss = []
        for tc in test_carts:
            for k in keys:
                U_k = basis[k][:kk]  # [kk, D]
                v = tc[k]
                coeff = U_k @ v  # [kk]
                recon = coeff @ U_k
                c = float(torch.dot(v, recon) / (v.norm() * recon.norm() + 1e-12))
                coss.append(c)
        bytes_int8 = kk * len(keys)  # 1 byte per coefficient!
        cos_sweep[f"K={kk}"] = {"int8_bytes": bytes_int8, "mean_oos_cosine": round(sum(coss) / len(coss), 4)}
        print(f"    [K={kk:2d} atoms | {bytes_int8:4d} B int8 ({124.42*1024/bytes_int8:5.1f}x smaller!)] Held-Out 4-Skill Mean Cosine = {cos_sweep[f'K={kk}']['mean_oos_cosine']:.4f}", flush=True)

    # Live end-to-end inference on the 4 NEVER-SEEN skills reconstructed from K=24 int8 coefficients (432 bytes!)
    K_LIVE = 24
    live_bytes = K_LIVE * len(keys)  # 24 * 18 = 432 bytes!

    def reconstruct_int8_genome(tc: dict, kk: int) -> dict:
        out = {}
        for k in keys:
            U_k = basis[k][:kk]
            c = U_k @ tc[k]
            scale = c.abs().max().clamp(min=1e-8) / 127.0
            q = torch.round(c / scale).clamp(-127, 127)
            c_hat = q * scale
            out[k] = c_hat @ U_k
        return out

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
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in keys
    }

    suites = [
        ("OpenSCAD", test_carts[0], lambda: eval_scad_suite(host, tok, SCAD_UNSEEN, "G432B_SCAD")["passed"]),
        ("SVG", test_carts[1], lambda: eval_svg_suite(host, tok, SVG_UNSEEN, "G432B_SVG")["passed"]),
        ("CppDSP", test_carts[2], lambda: eval_dsp_suite(host, tok, DSP_UNSEEN, "G432B_DSP")["passed"]),
        ("RustPhys", test_carts[3], lambda: eval_phys_suite(host, tok, PHYS_UNSEEN, "G432B_Phys")["passed"]),
    ]
    scores = {}
    drifts = []
    for name, tc, eval_fn in suites:
        recon = reconstruct_int8_genome(tc, K_LIVE)
        fms = fold_flat(host, base_weights, recon)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = (ppl - base_ppl) / base_ppl * 100.0
        drifts.append(dr)
        sc = eval_fn()
        scores[name] = sc
        print(f"  [Held-Out `{name:8s}` from {live_bytes} B Genome!] score={sc}/12 | fold={fms:.2f} ms | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    mean_drift = sum(drifts) / len(drifts)
    keep = (tot >= 36) and (mean_drift <= 0.40)

    res = {
        "experiment": "MB-120_40domain_universal_skill_genome",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "n_basis_skills": len(train_paths),
        "n_held_out_skills": len(held_out_paths),
        "variance_captured_pct": mean_var,
        "oos_cosine_sweep": cos_sweep,
        "live_genome_bytes_int8": live_bytes,
        "compression_vs_124kb_cart": round(124.42 * 1024 / live_bytes, 1),
        "held_out_scores": scores,
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "mean_drift_pct": round(mean_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb120_40domain_universal_skill_genome_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | 4 NEVER-SEEN Skills Reconstructed from {live_bytes} BYTES ({res['compression_vs_124kb_cart']}x smaller than 124 KB!) = {tot}/48 ({res['pct_48']}%) | {scores} | MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

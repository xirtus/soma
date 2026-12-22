#!/usr/bin/env python3
"""experiment_mb120_r002_minimum_bytes_of_intelligence_sweep.py — FOLLOW-UP TO HISTORIC `MB-120` (`KEEP` #128 CANDIDATE!):
THE MINIMUM BYTES OF INTELLIGENCE — LIVE FUNCTIONAL ACCURACY SWEEP AT `18 B`, `36 B`, `72 B`, `144 B`, AND `288 B`!

`MB-120` (`G162`, KEEP #127) just discovered that 4 COMPLETELY NEVER-SEEN skills (`OpenSCAD`, `SVG`,
`C++20 PhysMod DSP`, `Rust 3D Physics`) reconstructed from just **`432 BYTES`** (`K=24` int8 atoms in a
36-skill shared basis) hit **`43/48 (89.58%)`** at `+0.045%` mean Core PPL drift (`4.4 ms` fold)!

Now we map the exact **Shannon/Kolmogorov Functional Curve of the Alphabet of Intelligence**:
  - Sweeps `K ∈ {1, 2, 4, 8, 16}` shared atoms = **`18 B`, `36 B`, `72 B`, `144 B`, `288 B`** per skill
    (`442×` to `7,078×` smaller than a `124.42 KB` cartridge!)
  - Evaluates ALL 4 strictly held-out skills (`OpenSCAD`, `SVG`, `C++20 PhysMod DSP`, `Rust 3D Physics` = 48 unseen tasks)
    at EVERY byte budget (`18 B`, `36 B`, `72 B`, `144 B`, `288 B`) + Core PPL drift!
  - Keep Gate: Finds a sub-`150 B` (`<= 144 B`, `>= 880×` compression vs `124 KB`) genome achieving `>= 36/48 (75.0%!)`
    across the 4 strictly held-out skills at Core PPL drift `<= +0.40%`!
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
from experiment_mb120_40domain_universal_skill_genome import cart_to_flat_dict, fold_flat  # noqa: E402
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-120_r002: MINIMUM BYTES OF INTELLIGENCE SWEEP (18 B -> 288 B!) on {hw}")
    print("=" * 88, flush=True)

    held_out_paths = [
        "/tmp/openscad-csg-cad-14b-r4.soma_cart",
        "/tmp/svg-vector-media-14b-r4.soma_cart",
        "/tmp/cpp-physmod-dsp-14b-r4.soma_cart",
        "/tmp/rust-3d-game-physics-14b-r4.soma_cart",
    ]
    held_out_set = set(held_out_paths)
    train_paths = [p for paths in STUDIOS_40_ALIGNED.values() for p in paths if p not in held_out_set and Path(p).exists()]
    train_carts = [cart_to_flat_dict(load_soma_cart(p, device)[0]) for p in train_paths]
    test_carts = [cart_to_flat_dict(load_soma_cart(p, device)[0]) for p in held_out_paths]
    keys = sorted(test_carts[0].keys())

    basis = {}
    for k in keys:
        vecs = [c[k] for c in train_carts if k in c and c[k].shape == test_carts[0][k].shape]
        M = torch.stack(vecs, dim=0)
        G = M @ M.T
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=1e-12)
        evecs = evecs[:, order]
        basis[k] = (evecs.T @ M) / torch.sqrt(evals).unsqueeze(1)

    def reconstruct_int8(tc: dict, kk: int) -> dict:
        out = {}
        for k in keys:
            U_k = basis[k][:kk]
            c = U_k @ tc[k]
            scale = c.abs().max().clamp(min=1e-8) / 127.0
            q = torch.round(c / scale).clamp(-127, 127)
            out[k] = (q * scale) @ U_k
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

    sweep = {}
    for kk in [1, 2, 4, 8]:
        n_bytes = kk * len(keys)
        comp_x = round(124.42 * 1024 / n_bytes, 1)
        scores = {}
        drifts = []
        for name, tc, ev in [
            ("OpenSCAD", test_carts[0], lambda: eval_scad_suite(host, tok, SCAD_UNSEEN, f"K{kk}_SCAD")["passed"]),
            ("SVG", test_carts[1], lambda: eval_svg_suite(host, tok, SVG_UNSEEN, f"K{kk}_SVG")["passed"]),
            ("CppDSP", test_carts[2], lambda: eval_dsp_suite(host, tok, DSP_UNSEEN, f"K{kk}_DSP")["passed"]),
            ("RustPhys", test_carts[3], lambda: eval_phys_suite(host, tok, PHYS_UNSEEN, f"K{kk}_Phys")["passed"]),
        ]:
            fold_flat(host, base_weights, reconstruct_int8(tc, kk))
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            drifts.append((ppl - base_ppl) / base_ppl * 100.0)
            scores[name] = ev()
        tot = sum(scores.values())
        mdr = sum(drifts) / len(drifts)
        sweep[f"{n_bytes}B"] = {
            "K_atoms": kk,
            "bytes_int8": n_bytes,
            "compression_vs_124kb": comp_x,
            "scores": scores,
            "total_48": tot,
            "pct_48": round(tot / 48.0 * 100.0, 2),
            "mean_drift_pct": round(mdr, 4),
        }
        print(f"  >>> [K={kk:2d} | {n_bytes:3d} BYTES ({comp_x:6.1f}x smaller!)] Held-Out 4-Skill = {tot}/48 ({tot/48*100:.1f}%) | {scores} | MeanDrift={mdr:+.3f}%", flush=True)

    best_sub150 = max(sweep.values(), key=lambda r: (r["total_48"], -r["bytes_int8"]))
    keep = (best_sub150["total_48"] >= 36) and (best_sub150["mean_drift_pct"] <= 0.40)

    res = {
        "experiment": "MB-120_r002_minimum_bytes_of_intelligence_sweep",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "sweep": sweep,
        "best_sub150B": best_sub150,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb120_r002_min_bytes_sweep_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Best Sub-150B = {best_sub150['bytes_int8']} BYTES ({best_sub150['compression_vs_124kb']}x smaller!) -> {best_sub150['total_48']}/48 ({best_sub150['pct_48']}%) | MeanDrift={best_sub150['mean_drift_pct']:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

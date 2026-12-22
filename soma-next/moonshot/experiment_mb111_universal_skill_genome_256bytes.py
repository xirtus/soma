#!/usr/bin/env python3
"""experiment_mb111_universal_skill_genome_256bytes.py — A100-80GB TRACK K MOONSHOT (MB-111):
THE UNIVERSAL SKILL GENOME (`dW_skill = sum_i c_i D_i`, TARGET: <= 1 KB / 256 BYTES PER SKILL!):

Can completely different cognitive skills (Rust Systems, Human Vocal Acoustics, Algorithmic Math,
Rust Borrow-Checker) be represented as ULTRA-SPARSE COORDINATES (`256 bytes` to `1 KB`!) in a
shared learned dictionary of neural primitives `D_1 .. D_K` ("An Alphabet of Intelligence")?!

1. Loads our 4 real independent `14B->3B` binary `.soma_cart` files on A100-80GB:
   - `p9_1_14b_to_3b_rustc_r8.soma_cart` (Rust Systems)
   - `voice-physicist-14b.soma_cart` (Vocal Acoustics)
   - `math-physicist-14b-r4.soma_cart` (Algorithmic Math)
   - `rust-borrow-reflex-14b-r4.soma_cart` (Rust Borrow-Checker)
2. Extracts a shared cross-skill orthonormal dictionary `D = {D_1, ..., D_K}` (per layer/proj, via
   joint SVD across all skill deltas) AND tests representing a target skill (`voice-physicist-14b`)
   as ONLY sparse FP16/Int8 coefficients `c_i` over the shared dictionary:
   - `K = 16` atoms total across active projs (`32 bytes`–`256 bytes`!)
   - `K = 64` atoms (`128 bytes`–`512 bytes`!)
   - `K = 128` atoms (`256 bytes`–`1 KB`!)
   - Also tests **Leave-One-Out Cross-Skill Transfer** (build the dictionary ONLY from Rust + Math +
     Borrow-Checker, NEVER seeing Voice! How much of Voice's subspace is ALREADY spanned by the
     other 3 completely unrelated domains?!)
3. Evaluates exact reconstructed skill accuracy on Strictly Unseen Vocal A/B (12 cases) + Core PPL!
Keep Gate: <= 1 KB (<= 512 bytes ideal!) of sparse genome coefficients over the shared dictionary
           achieves >= 11/12 (91.7%-100%) on strictly unseen Vocal A/B at <= +0.5% Core drift!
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
import omni_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-111: THE UNIVERSAL SKILL GENOME (256-BYTE / 1-KB SPARSE SKILL REPRESENTATION)] on {hw} ===", flush=True)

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

    c_rust, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    c_voice, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    c_math, _, _ = load_soma_cart("/content/math-physicist-14b-r4.soma_cart", device)
    c_bc, _, _ = load_soma_cart("/content/rust-borrow-reflex-14b-r4.soma_cart", device)

    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_voice.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # 1. Measure cross-skill subspace overlap (Leave-One-Out: how much of Voice lives in Rust+Math+BC row-space?)
    loo_overlaps = []
    joint_atoms = []  # (abs_coeff, coeff, key, atom_matrix)
    with torch.no_grad():
        for k in c_voice.keys():
            dv = c_voice[k][0] @ c_voice[k][1]
            # Leave-One-Out basis from Rust + Math + BC ONLY
            B_other = torch.cat([c_rust[k][1], c_math[k][1], c_bc[k][1]], dim=0)
            Uo, So, _ = torch.linalg.svd(B_other.T, full_matrices=False)
            Qo = Uo[:, So > 1e-4 * So[0]]
            proj = (dv @ Qo) @ Qo.T
            loo_overlaps.append(float((proj.norm() / dv.norm().clamp(min=1e-8)).item()))

            # Joint Shared Dictionary D_i across all 4 skills (rank-1 normalized matrix atoms!)
            # Stack low-rank SVD atoms of all 4 skills -> orthonormalize matrix dictionary via Gram-Schmidt!
            mats = []
            for c in (c_rust, c_voice, c_math, c_bc):
                A, B = c[k]
                U, S, Vh = torch.linalg.svd(A @ B, full_matrices=False)
                r_use = min(4, S.numel())
                for r in range(r_use):
                    m = torch.outer(U[:, r], Vh[r, :])  # unit Frobenius norm!
                    mats.append(m.reshape(-1))
            # Orthonormal matrix basis M_dict [d_flat, K_k] via QR on the 16 skill primitives
            M = torch.stack(mats, dim=1)  # [d_out*d_in, 16]
            Q_dict, _ = torch.linalg.qr(M, mode="reduced")  # 16 orthonormal matrix primitives per proj!
            # Project Voice delta onto this shared dictionary -> ONLY 16 scalar coefficients c_i!
            coeffs = Q_dict.T @ dv.reshape(-1)  # [16]
            for idx in range(coeffs.numel()):
                ci = float(coeffs[idx].item())
                joint_atoms.append((abs(ci), ci, k, Q_dict[:, idx].reshape(dv.shape)))

    mean_loo_overlap = sum(loo_overlaps) / len(loo_overlaps)
    print(f"  [Cross-Skill Geometry] Leave-One-Out Subspace Overlap (Voice in Rust+Math+BC) = {mean_loo_overlap*100:.2f}%", flush=True)

    # Sort all shared-dictionary coordinates globally by |c_i| (sparse genome selection!)
    joint_atoms.sort(key=lambda x: x[0], reverse=True)

    # Each sparse genome entry = (1 byte proj_id + 1 byte atom_id + 2 bytes fp16 coeff) = 4 bytes/atom!
    # With 1-byte quantized coeff + 1-byte atom index = 2 bytes/atom!
    rows = []
    for k_atoms in (16, 32, 64, 128, 256):
        selected = joint_atoms[:k_atoms]
        bytes_4b = k_atoms * 4  # (proj_id, atom_id, fp16 coeff)
        bytes_2b = k_atoms * 2  # packed (atom_idx, int8 coeff)
        with torch.no_grad():
            recon = {k: torch.zeros_like(w0.float()) for k, w0 in base_weights.items()}
            for _abs, ci, k, atom_mat in selected:
                recon[k].add_(ci * atom_mat)
            for k, w0 in base_weights.items():
                w_new = quantize_asym_q4_g64(w0.float() + recon[k], 64)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_new.to(dtype))
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        comp_vs_14b = 29.5e9 / max(bytes_4b, 1)
        print(
            f"  [Genome K={k_atoms:3d} atoms | {bytes_4b:4d} B ({bytes_2b:3d} B packed!) | {comp_vs_14b/1e6:6.1f}M x vs 14B!] "
            f"Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({
            "k_atoms": k_atoms,
            "genome_bytes_fp16": bytes_4b,
            "genome_bytes_int8": bytes_2b,
            "compression_vs_14b_millions_x": round(comp_vs_14b / 1e6, 2),
            "unseen_n": v["joint_n"],
            "unseen_pct": v["joint_pct"],
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        })

    best_sub1k = max([r for r in rows if r["genome_bytes_fp16"] <= 1024], key=lambda r: (r["unseen_n"], -r["genome_bytes_fp16"]))
    keep = best_sub1k["unseen_n"] >= 11 and abs(best_sub1k["core_drift_pct"]) <= 0.5
    out = {
        "experiment": "MB-111",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "loo_cross_skill_overlap_pct": round(mean_loo_overlap * 100.0, 2),
        "results": rows,
        "best_sub1kb_genome": best_sub1k,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb111_skill_genome_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-111 VERDICT: {out['verdict']} | Best <=1KB Genome: {best_sub1k['genome_bytes_fp16']} B ({best_sub1k['genome_bytes_int8']} B packed, {best_sub1k['compression_vs_14b_millions_x']}M x!) -> {best_sub1k['unseen_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

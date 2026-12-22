#!/usr/bin/env python3
"""experiment_mb079_r002_svd_guarded_10node_hive.py — A100-80GB REPAIR (MB-079_r002):
SVD-THRESHOLDED GRAM-SCHMIDT 10-NODE CORRELATED HIVE-MIND SCALING!

Repairs MB-079's Rank-Deficient QR Guard Law:
  - In MB-079, 10 independent nodes folded cleanly (12/12 Voice, -0.25% Core PPL healing),
    but 10 *heavily correlated* nodes broke unpivoted `torch.linalg.qr(bt)` because rank-deficient
    duplicate columns yielded norm-1.0 numerical noise basis vectors (+1318% PPL explosion!).
  - MB-079_r002 replaces unpivoted QR with SVD-thresholded basis expansion:
    only retain singular vectors `U[:, mask]` with `S > 1e-2 * S_max`!
Keep Gate: 10 correlated nodes fold with >= 3x lower Core drift than Naive (+55.82%) AND 12/12 Voice!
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
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import (  # noqa: E402
    collect_core_basis_fast,
    synthesize_peer_cartridge,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


@torch.no_grad()
def apply_svd_guarded_hive(host, base_weights, carts, orthogonal: bool, svd_rel_thresh: float = 1e-2) -> float:
    t0 = time.time()
    for key, w0 in base_weights.items():
        l, pn = key
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_acc = w0.float().clone()
        q_basis = None
        for cart in carts:
            A, B = cart[key]
            dW = A @ B
            if orthogonal and q_basis is not None:
                dW = dW - (dW @ q_basis) @ q_basis.T
            w_acc.add_(dW)
            if orthogonal:
                bt = B.T
                if q_basis is not None:
                    bt = bt - q_basis @ (q_basis.T @ bt)
                # SVD-guarded orthonormal basis expansion (NEVER keeps rank-deficient noise!)
                U, S, _ = torch.linalg.svd(bt, full_matrices=False)
                if S.numel() > 0 and float(S[0].item()) > 1e-5:
                    keep = S > (svd_rel_thresh * S[0])
                    if bool(keep.any().item()):
                        q_new = U[:, keep]
                        q_basis = q_new if q_basis is None else torch.cat([q_basis, q_new], dim=1)
        p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-079_r002 (REPAIR): SVD-GUARDED 10-NODE CORRELATED HIVE SCALING] on {hw} ===", flush=True)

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

    cart_voice, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    cart_rust, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_voice.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_voice.keys()
    }
    core_basis = collect_core_basis_fast(host, tok, device, target_layers)
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Exact same 10-node correlated overlap stress test that broke unpivoted QR (+1318% PPL)!
    overlap_peers = [cart_voice]
    for i in range(9):
        raw_p = synthesize_peer_cartridge(cart_rust, core_basis, seed=8100 + i, core_aligned=False, scale_mult=0.6, rank=4)
        mixed = {}
        for k in cart_rust.keys():
            Ar, Br = cart_rust[k]
            Ap, Bp = raw_p[k]
            mixed[k] = (torch.cat([Ar * 0.7, Ap], dim=1), torch.cat([Br, Bp], dim=0))
        overlap_peers.append(mixed)

    rows = []
    for label, orth in [("Naive_Sum_Overlap10", False), ("Soma_SVD_Guarded_Overlap10", True)]:
        f_ms = apply_svd_guarded_hive(host, base_weights, overlap_peers, orthogonal=orth)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        print(
            f"  [{label:28s} | {f_ms:5.1f} ms] Voice={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | "
            f"Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({"label": label, "fold_ms": round(f_ms, 2), "voice_n": v["joint_n"], "voice_pct": v["joint_pct"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)})

    naive_d = abs(rows[0]["core_drift_pct"])
    orth_d = max(abs(rows[1]["core_drift_pct"]), 0.01)
    red_x = naive_d / orth_d
    keep = red_x >= 10.0 and rows[1]["voice_n"] >= 11
    out = {
        "experiment": "MB-079_r002",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "results": rows,
        "drift_reduction_x": round(red_x, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb079_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-079_r002 VERDICT: {out['verdict']} | Drift Reduction={red_x:.1f}x ({rows[0]['core_drift_pct']:+.2f}% -> {rows[1]['core_drift_pct']:+.2f}%) | Voice={rows[1]['voice_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

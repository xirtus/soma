#!/usr/bin/env python3
"""experiment_mb009_differential_ota_patch_cartridge.py — A100-80GB Wild Bet (MB-009):
DIFFERENTIAL OVER-THE-AIR (OTA) PATCH CARTRIDGES (`dC = C_v2 - C_v1`, <= 32 KB)!

Proves incremental binary skill upgrades without re-downloading full cartridges:
  - Base v1 cartridge: `voice-physicist.soma_cart` (7B-harvested, 66.7% Unseen Voice) — or
    Rank-1 31 KB v1 base (`83.3%`) upgraded to full v2 (`100.0%`)!
  - Target v2 cartridge: `voice-physicist-14b.soma_cart` (14B-harvested, 100.0% Unseen Voice)
  - Computes the exact residual `dW_patch = (A_v2 @ B_v2) - (A_v1 @ B_v1)`, compresses `dW_patch`
    via SVD to Rank-1 (`~31 KB`, or Top-3L Rank-1 = `~15.7 KB`!) and Rank-2 (`~62 KB`), and tests
    whether applying `C_v1 + dC_patch` reproduces `>= 95%` of full `C_v2`'s 12/12 unseen accuracy!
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
from experiment_mb004_layer_pruned_cartridge import svd_truncate_cart  # noqa: E402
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
    print(f"=== [MB-009: DIFFERENTIAL OTA PATCH CARTRIDGES (dC = C_v2 - C_v1, <= 32 KB)] on {hw} ===", flush=True)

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

    cart_v2, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_v2.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Create a realistic v1 cartridge (Rank-1 baseline: 9/12 = 75.0%, 31.3 KB) and upgrade it via tiny OTA delta patches!
    all_layers = {k[0] for k in cart_v2.keys()}
    cart_v1, v1_bytes = svd_truncate_cart(cart_v2, all_layers, rank=1)

    # Compute exact residual delta dW_patch = dW_v2 - dW_v1
    patch_full = {}
    layer_energy = {}
    with torch.no_grad():
        for k in cart_v2.keys():
            d2 = cart_v2[k][0] @ cart_v2[k][1]
            d1 = cart_v1[k][0] @ cart_v1[k][1]
            diff = d2 - d1
            U, S, Vh = torch.linalg.svd(diff, full_matrices=False)
            patch_full[k] = (U[:, :8] * S[:8].unsqueeze(0), Vh[:8, :])
            layer_energy[k[0]] = layer_energy.get(k[0], 0.0) + float(diff.norm().item())
    ranked_layers = [l for l, _ in sorted(layer_energy.items(), key=lambda kv: kv[1], reverse=True)]

    def eval_merged(label: str, patch_cart, patch_kb: float):
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_acc = w0.float() + (cart_v1[k][0] @ cart_v1[k][1])
                if patch_cart is not None and k in patch_cart:
                    w_acc = w_acc + (patch_cart[k][0] @ patch_cart[k][1])
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        print(f"  [{label:28s} | Patch={patch_kb:5.2f} KB] Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | Core PPL={ppl:.4f} ({drift:+.2f}%)", flush=True)
        return {"label": label, "patch_kb": round(patch_kb, 2), "unseen_n": v["joint_n"], "unseen_pct": v["joint_pct"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)}

    rows = [eval_merged("Base_v1_r1_31KB", None, 0.0)]
    for name, kl, r in [
        ("OTA_Patch_Top2L_r1_10KB", 2, 1),
        ("OTA_Patch_Top3L_r1_15KB", 3, 1),
        ("OTA_Patch_All6L_r1_31KB", 6, 1),
        ("OTA_Patch_Top3L_r2_31KB", 3, 2),
        ("OTA_Patch_Top4L_r2_41KB", 4, 2),
    ]:
        p_sub, p_b = svd_truncate_cart(patch_full, set(ranked_layers[:kl]), rank=r)
        rows.append(eval_merged(name, p_sub, p_b / 1024.0))

    best_20k = max([r for r in rows[1:] if r["patch_kb"] <= 32.0], key=lambda r: (r["unseen_n"], -r["patch_kb"]))
    keep = best_20k["unseen_n"] >= 11 and abs(best_20k["core_drift_pct"]) <= 0.5
    out = {"experiment": "MB-009", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "results": rows, "best_sub32kb_patch": best_20k, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb009_ota_patch_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-009 VERDICT: {out['verdict']} | Best <=32KB OTA Patch: {best_20k['label']} ({best_20k['patch_kb']} KB) -> {best_20k['unseen_n']}/12 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

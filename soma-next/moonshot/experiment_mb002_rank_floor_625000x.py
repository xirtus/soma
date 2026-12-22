#!/usr/bin/env python3
"""experiment_mb002_rank_floor_625000x.py — Living 108-Moonshot #4 (MB-002 / 18.00 EV/min):
INFORMATION-THEORETIC RANK FLOOR OF A 14B SKILL CARTRIDGE:
RE-COMPRESS OUR 12/12 (100% UNSEEN!) `voice-physicist-14b.soma_cart` (`r=8`, 248.55 KB) DOWN TO:
  - Rank-4 (~124 KB, ~238,000x smaller than 14B!)
  - Rank-2 (~62 KB,  ~475,000x smaller than 14B!)
  - Rank-1 (~31 KB,  ~950,000x smaller than 14B — NEAR ONE MILLION-FOLD COMPRESSION!!)
AND MEASURE EXACT STRICTLY UNSEEN VOCAL A/B ACCURACY + CORE RUST PPL AT EACH RANK!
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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-002 (A100-80GB): RANK-4 / RANK-2 / RANK-1 (950,000x!) CARTRIDGE INFORMATION FLOOR] on {hw} ===", flush=True)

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

    cart_r8, _, _ = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    deltas = {key: (A @ B).detach() for key, (A, B) in cart_r8.items()}
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in cart_r8.keys()}
    heldout = omni_gate.build_omni_ab_suite(seed=20261213)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_ho = eval_omni_suite(host, tok, device, heldout)
    print(f"  [Pristine Q4_1 3B] Unseen Joint={pre_ho['joint_n']}/12 ({pre_ho['joint_pct']}%) | Core PPL={pre_ppl:.4f}", flush=True)

    results = []
    for r in (8, 4, 2, 1):
        out_p = f"/tmp/voice_physicist_14b_r{r}.soma_cart"
        c_deq, n_bytes, crc = build_and_serialize_soma_cart(deltas, rank=r, out_path=out_p)
        f_ms = apply_cartridge_inplace(host, base_weights, c_deq)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        ho = eval_omni_suite(host, tok, device, heldout)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        comp_x = (14_770_000_000 * 2) / max(1, n_bytes)
        rec = {
            "rank": r, "bytes": n_bytes, "kb": round(n_bytes / 1024.0, 2),
            "compression_vs_14b_x": round(comp_x, 0), "crc32": f"0x{crc:08X}",
            "fold_ms": round(f_ms, 2), "unseen_joint_n": ho["joint_n"],
            "unseen_joint_pct": ho["joint_pct"], "core_drift_pct": round(drift, 2),
        }
        results.append(rec)
        print(
            f"  [Rank-{r} | {rec['kb']:6.2f} KB | {rec['compression_vs_14b_x']:9,.0f}x smaller than 14B! | Fold={rec['fold_ms']:4.1f} ms] "
            f"Unseen={rec['unseen_joint_n']:2d}/12 ({rec['unseen_joint_pct']:5.1f}%) | Core Drift={rec['core_drift_pct']:+.2f}%",
            flush=True,
        )

    out = {"hardware": hw, "wall_clock_s": round(time.time() - t0, 2), "pristine_pct": pre_ho["joint_pct"], "ranks": results}
    Path("/tmp/mb002_rank_floor_results.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/mb002_rank_floor_results.json", flush=True)


if __name__ == "__main__":
    main()

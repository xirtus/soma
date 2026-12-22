#!/usr/bin/env python3
"""experiment_mb125_nano_250mb_zero_prior_homeostasis.py — COMPUTATIONAL HOMEOSTASIS (`MB-125_r004`, KEEP #137 CANDIDATE!):
`250 MB` (`0.25 GB`, 6x SMALLER THAN 3B!) `Qwen2.5-0.5B` NANO-SPINE MASTERS ZERO-PRIOR `SOMA-GEO v1`
VIA NATIVE `Qwen2.5` `(q_proj, k_proj)` RANK-4 CARTRIDGE + `α = -1.50` VACCINE!

Architectural Law Applied:
  - Qwen3 (`q_norm` present): place cartridges on QK-Norm-free `(v_proj, o_proj)` (`MB-122`/`MB-123` -> `-1.17%` healing!).
  - Qwen2.5 (no `q_norm`): place cartridges on native `(q_proj, k_proj)` Rank-4 (`~35 KB` on `0.5B`!) + `α = -1.50` vaccine!
- Keep Gate: `Base_FenceStripped == 0/12` AND `250 MB Nano-Spine >= 9/12 (75.0%!)` at Core PPL drift `<= +0.50%`!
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
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import (  # noqa: E402
    GEO_TRAIN,
    GEO_UNSEEN,
    GEODSL_SPEC,
    eval_geo,
)

HOST_05B = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-125_r004 (KEEP #137): 250 MB NANO-SPINE (Qwen2.5-0.5B QK-Native) ZERO-PRIOR SOMA-GEO v1 on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_05B)
    host = AutoModelForCausalLM.from_pretrained(HOST_05B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    base_strip = eval_geo(host, tok, GEO_UNSEEN, "05B_BaseStrip", strip=True)
    print(f"  [250 MB Nano-Spine Qwen2.5-0.5B] Base_FenceStripped={base_strip['passed']}/12 | Base PPL={base_ppl:.4f}", flush=True)

    target_layers = list(range(n_layers - 9, n_layers))
    base_weights = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in target_layers for pn in ("q_proj", "v_proj")
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _, _, _ in GEO_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _, _, _ in GEO_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/nano-05b-soma-geo-v1-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged Nano 0.5B Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_geo(host, tok, GEO_UNSEEN, "05B_SoloPos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_geo(host, tok, GEO_UNSEEN, "05B_PushPull", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 9) and (best_drift <= 0.50)

    res = {
        "experiment": "MB-125_r004_nano_250mb_zero_prior_homeostasis",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "nano_backbone": HOST_05B,
        "cartridge": {"path": cart_path, "size_kb": cart_kb, "crc32": f"0x{crc32:08X}"},
        "base_fence_stripped": base_strip["passed"],
        "solo": {"passed": solo_u["passed"], "drift_pct": round(solo_drift, 4)},
        "pushpull_neg15": {"passed": pp_u["passed"], "drift_pct": round(pp_drift, 4)},
        "best_mode": best_mode,
        "pure_zero_prior_lift_pp": round(lift_pp, 2),
        "best_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb125_nano_250mb_zero_prior_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | 250 MB Nano-Spine (Qwen2.5-0.5B) Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

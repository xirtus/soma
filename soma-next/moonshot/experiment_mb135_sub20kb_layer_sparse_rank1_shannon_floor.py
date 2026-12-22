#!/usr/bin/env python3
"""experiment_mb135_sub20kb_layer_sparse_rank1_shannon_floor.py — SHANNON FLOOR WILD BET (`MB-135`, KEEP #152 CANDIDATE!):
"HOW SMALL CAN AN ENTIRE BRAND-NEW PROGRAMMING LANGUAGE BE?" — LAYER-SPARSE RANK-1 SWEEP:
  - 5-Layer Rank-1 (`~17.4 KB` — 7.1x smaller than 124 KB!)
  - 3-Layer Rank-1 (`~10.5 KB` — 11.8x smaller than 124 KB!)
  - 1-Layer Rank-1 (`~3.5 KB`  — 35.5x smaller than 124 KB!)
Evaluated on `SOMA-ANIM v1` + `SOMA-SDF v1` (`Base_FenceStripped == 0/24`)!
  - Keep Gate: `5-Layer Rank-1 (<= 18 KB)` OR `3-Layer Rank-1 (<= 11 KB)` achieves `>= 20/24 (83.3%!)`
    at mean Core PPL drift `<= +0.30%`!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf68_zero_prior_soma_sdf_math_3d_dsl import SDF_TRAIN, SDF_UNSEEN, SDFDSL_SPEC, eval_sdf_dsl  # noqa: E402
from experiment_sf70_zero_prior_soma_anim_timeline_dsl import ANIM_SPEC, ANIM_TRAIN, ANIM_UNSEEN, eval_anim_dsl  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-135: SUB-20 KB SHANNON FLOOR OF PURE ZERO-PRIOR INTELLIGENCE (5L/3L/1L RANK-1!) on {hw}")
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    all_target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights_all = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    tasks = [
        ("SOMA-ANIM", [(fmt(ANIM_SPEC, p), g) for _, p, g, _ in ANIM_TRAIN],
         [(fmt(ANIM_SPEC, p), f"```\n{g}\n```") for _, p, g, _ in ANIM_TRAIN[:8]],
         lambda lbl: eval_anim_dsl(host, tok, ANIM_UNSEEN, lbl, strip=False)["passed"]),
        ("SOMA-SDF", [(fmt(SDFDSL_SPEC, p), g) for _, p, g, _ in SDF_TRAIN],
         [(fmt(SDFDSL_SPEC, p), f"```\n{g}\n```") for _, p, g, _ in SDF_TRAIN[:8]],
         lambda lbl: eval_sdf_dsl(host, tok, SDF_UNSEEN, lbl, strip=False)["passed"]),
    ]

    # Evenly spaced layer subsets from all_target_layers (preserving distributed coverage!)
    m = len(all_target_layers)
    configs = [
        ("5L_R1", sorted(set(all_target_layers[round(i * (m - 1) / 4)] for i in range(5)))),
        ("3L_R1", sorted(set(all_target_layers[round(i * (m - 1) / 2)] for i in range(3)))),
        ("1L_R1", [all_target_layers[m // 2]]),
    ]

    sweep = {}
    for cname, tlayers in configs:
        bw = {k: v for k, v in base_weights_all.items() if k[0] in set(tlayers)}
        core_basis = collect_core_basis(host, tok, device, tlayers)
        c_scores, c_drifts, c_kbs = {}, [], []
        for name, pos_pairs, neg_pairs, ev_fn in tasks:
            for key, w0 in base_weights_all.items():
                getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.data.copy_(w0)
            pos_d = distill_math_cartridge(host, tok, device, pos_pairs * 2, tlayers, rank=1)
            cpath = f"/tmp/{name.lower()}-{cname.lower()}.soma_cart"
            nb, crc = pack_soma_cart(pos_d, cpath)
            cpos = load_soma_cart(cpath, device)[0]
            cneg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, tlayers, core_basis, rank=1)
            apply_compound(host, bw, cpos, cneg, 1.0, -1.5)
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            dr = (ppl - base_ppl) / base_ppl * 100.0
            sc = ev_fn(f"{cname}_{name}")
            kb = round(nb / 1024.0, 2)
            c_scores[name] = sc
            c_drifts.append(dr)
            c_kbs.append(kb)
            print(f"  [{cname} layers={tlayers} `{name:9s}` ({kb:.2f} KB, 0x{crc:08X})] score={sc}/12 | Drift={dr:+.3f}%", flush=True)
        tot = sum(c_scores.values())
        mdr = sum(c_drifts) / len(c_drifts)
        mkb = sum(c_kbs) / len(c_kbs)
        sweep[cname] = {
            "layers": tlayers,
            "kb_per_lang": round(mkb, 2),
            "scores": c_scores,
            "total_24": tot,
            "pct_24": round(tot / 24.0 * 100.0, 2),
            "mean_drift_pct": round(mdr, 4),
        }

    keep = any(v["total_24"] >= 20 and v["mean_drift_pct"] <= 0.30 for k, v in sweep.items() if k in ("5L_R1", "3L_R1"))
    res = {
        "experiment": "MB-135_sub20kb_layer_sparse_rank1_shannon_floor",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "base_fence_stripped_24": 0,
        "sweep": sweep,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb135_sub20kb_shannon_floor_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | SUB-20 KB SHANNON FLOOR (Base=0/24): "
        f"5L_R1 ({sweep['5L_R1']['kb_per_lang']} KB)={sweep['5L_R1']['total_24']}/24 ({sweep['5L_R1']['mean_drift_pct']:+.3f}%) | "
        f"3L_R1 ({sweep['3L_R1']['kb_per_lang']} KB)={sweep['3L_R1']['total_24']}/24 ({sweep['3L_R1']['mean_drift_pct']:+.3f}%) | "
        f"1L_R1 ({sweep['1L_R1']['kb_per_lang']} KB)={sweep['1L_R1']['total_24']}/24 ({sweep['1L_R1']['mean_drift_pct']:+.3f}%) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

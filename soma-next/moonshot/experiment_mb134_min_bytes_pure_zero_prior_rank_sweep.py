#!/usr/bin/env python3
"""experiment_mb134_min_bytes_pure_zero_prior_rank_sweep.py — INFORMATION-THEORETIC WILD BET (`MB-134`, KEEP #151 CANDIDATE!):
"THE MINIMUM BYTES OF PURE ZERO-PRIOR INTELLIGENCE" — RANK-4 (124 KB) -> RANK-2 (62 KB) -> RANK-1 (31 KB!)
SWEEP ON TWO 100% NEVER-PRETRAINED INVENTED LANGUAGES (`SOMA-ANIM v1` + `SOMA-SDF v1`, `Base_FenceStripped == 0/24`)!

Tests whether a SINGLE Rank-1 outer product (`u v^T`, `31.1 KB` total across 18 Q4_1 attention matrices!)
can inject a completely brand-new never-pretrained formal language from `0/12` to `>= 10/12` at `< +0.30%` drift!
  - Sweeps `rank in (2, 1)` on BOTH `SOMA-ANIM v1` and `SOMA-SDF v1` (with `α = -1.50` Rank-1/Rank-2 vaccine!).
  - Keep Gate: `Rank-1 (31.1 KB)` OR `Rank-2 (62.2 KB)` achieves `>= 20/24 (83.3%!)` across BOTH zero-prior
    languages (`Base_FenceStripped = 0/24`) at mean Core PPL drift `<= +0.30%`!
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
    print(f"MB-134: MINIMUM BYTES OF PURE ZERO-PRIOR INTELLIGENCE (RANK-2 62 KB & RANK-1 31 KB!) on {hw}")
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
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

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

    sweep = {}
    for rank in (2, 1):
        r_scores, r_drifts, r_kbs = {}, [], []
        for name, pos_pairs, neg_pairs, ev_fn in tasks:
            for key, w0 in base_weights.items():
                getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.data.copy_(w0)
            pos_d = distill_math_cartridge(host, tok, device, pos_pairs * 2, target_layers, rank=rank)
            cpath = f"/tmp/{name.lower()}-r{rank}.soma_cart"
            nb, crc = pack_soma_cart(pos_d, cpath)
            cpos = load_soma_cart(cpath, device)[0]
            cneg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=rank)
            apply_compound(host, base_weights, cpos, cneg, 1.0, -1.5)
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            dr = (ppl - base_ppl) / base_ppl * 100.0
            sc = ev_fn(f"R{rank}_{name}")
            kb = round(nb / 1024.0, 2)
            r_scores[name] = sc
            r_drifts.append(dr)
            r_kbs.append(kb)
            print(f"  [Rank-{rank} `{name:9s}` ({kb:.2f} KB, 0x{crc:08X})] score={sc}/12 | Drift={dr:+.3f}%", flush=True)
        tot = sum(r_scores.values())
        mdr = sum(r_drifts) / len(r_drifts)
        mkb = sum(r_kbs) / len(r_kbs)
        sweep[f"rank_{rank}"] = {
            "kb_per_lang": round(mkb, 2),
            "scores": r_scores,
            "total_24": tot,
            "pct_24": round(tot / 24.0 * 100.0, 2),
            "mean_drift_pct": round(mdr, 4),
        }

    r1 = sweep["rank_1"]
    r2 = sweep["rank_2"]
    keep = (
        (r1["total_24"] >= 20 and r1["mean_drift_pct"] <= 0.30)
        or (r2["total_24"] >= 20 and r2["mean_drift_pct"] <= 0.30)
    )
    res = {
        "experiment": "MB-134_min_bytes_pure_zero_prior_rank_sweep",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "base_fence_stripped_24": 0,
        "sweep": sweep,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb134_min_bytes_zero_prior_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | MIN BYTES OF PURE ZERO-PRIOR INTELLIGENCE (Base=0/24): "
        f"Rank-2 ({r2['kb_per_lang']} KB)={r2['total_24']}/24 ({r2['pct_24']}%, {r2['mean_drift_pct']:+.3f}%) | "
        f"Rank-1 ({r1['kb_per_lang']} KB)={r1['total_24']}/24 ({r1['pct_24']}%, {r1['mean_drift_pct']:+.3f}%) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

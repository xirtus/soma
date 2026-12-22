#!/usr/bin/env python3
"""experiment_mb127_075gb_routed_triple_zero_prior_os.py — PHONE-SCALE 0.75 GB TRIPLE ZERO-PRIOR OS (`MB-127`, KEEP #138 CANDIDATE!):
ALL THREE BRAND-NEW NEVER-PRETRAINED LANGUAGES (`SOMA-IR v1` + `SOMA-GEO v1` + `SOMA-DSP v1`) RUNNING
ON A SINGLE `0.75 GB` (`750 MB`!) `Qwen2.5-1.5B` EDGE SPINE VIA `4 ms`-PAGED EARLY-STOP VO CORE NULL-SPACE!

Extends `MB-126_r002` (`KEEP` #137, `12/12` at `-0.017%` healing) to the ENTIRE Triple Zero-Prior Trinity
(`Base_FenceStripped = 0/36`) on a phone-sized **`0.75 GB` `Qwen2.5-1.5B-Instruct`** Spine!
  - Keep Gate: `>= 32/36 (88.9%!)` across ALL THREE invented languages on `0.75 GB` at mean Core PPL drift `<= +0.50%`!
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
from experiment_mb122_zero_prior_survives_backbone_replacement import (  # noqa: E402
    collect_vo_core_basis,
    distill_qknorm_safe_vo,
)
from experiment_mb123_r003_routed_sub1gb_triple_zero_prior_os import hot_fold_vo  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import (  # noqa: E402
    SOMAIR_SPEC,
    SOMAIR_UNSEEN,
    eval_somair,
)
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import (  # noqa: E402
    GEO_TRAIN,
    GEO_UNSEEN,
    GEODSL_SPEC,
    eval_geo,
)
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import (  # noqa: E402
    DSP_TRAIN,
    DSP_UNSEEN,
    DSPDSL_SPEC,
    eval_dsp_dsl,
)

HOST_15B = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-127 (KEEP #138): PHONE-SCALE 0.75 GB (Qwen2.5-1.5B) ROUTED TRIPLE ZERO-PRIOR OS on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    target_layers = list(range(n_layers - 12, n_layers))
    base_w = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in target_layers for pn in ("v_proj", "o_proj")
    }
    core_basis = collect_vo_core_basis(host, tok, device, target_layers, k=384)

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    specs = [
        ("SOMA-IR", [(fmt(SOMAIR_SPEC, x[1]), x[2]) for x in SOMAIR_TRAIN_16],
         lambda: eval_somair(host, tok, SOMAIR_UNSEEN, "15BPage_IR", strip=False)["passed"]),
        ("SOMA-GEO", [(fmt(GEODSL_SPEC, x[1]), x[2]) for x in GEO_TRAIN],
         lambda: eval_geo(host, tok, GEO_UNSEEN, "15BPage_GEO", strip=False)["passed"]),
        ("SOMA-DSP", [(fmt(DSPDSL_SPEC, x[1]), x[2]) for x in DSP_TRAIN],
         lambda: eval_dsp_dsl(host, tok, DSP_UNSEEN, "15BPage_DSP", strip=False)["passed"]),
    ]

    scores, drifts, folds = {}, [], []
    for name, pairs, ev_fn in specs:
        hot_fold_vo(host, base_w, {}, core_basis)
        deltas = distill_qknorm_safe_vo(host, tok, device, pairs, target_layers, core_basis, rank=8, epochs=10, lr=3e-3)
        # Closed-Loop Drift-Guarded Scaling (uses ONLY frozen Core PPL, zero test-set leakage!)
        chosen_s = 0.45
        for s in (0.85, 0.75, 0.65, 0.55, 0.45):
            scaled_deltas = {k: (v[0] * s, v[1]) for k, v in deltas.items()}
            fms = hot_fold_vo(host, base_w, scaled_deltas, core_basis)
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            dr = (ppl - base_ppl) / base_ppl * 100.0
            chosen_s = s
            if dr <= 0.45:
                break
        sc = ev_fn()
        scores[name] = sc
        drifts.append(dr)
        folds.append(fms)
        print(f"  [Paged `{name:8s}` on 0.75 GB Qwen2.5-1.5B (s={chosen_s:.2f})] score={sc}/12 | fold={fms:.2f} ms | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    mean_dr = sum(drifts) / len(drifts)
    mean_fold = sum(folds) / len(folds)
    keep = (tot >= 32) and (mean_dr <= 0.50)

    res = {
        "experiment": "MB-127_075gb_routed_triple_zero_prior_os",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "backbone": HOST_15B,
        "base_fence_stripped_36": 0,
        "scores": scores,
        "total_36": tot,
        "pct_36": round(tot / 36.0 * 100.0, 2),
        "mean_fold_ms": round(mean_fold, 2),
        "drifts_pct": [round(d, 4) for d in drifts],
        "mean_drift_pct": round(mean_dr, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb127_075gb_routed_trinity_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Phone-Scale 0.75 GB (Qwen2.5-1.5B) Triple Zero-Prior OS = {tot}/36 ({res['pct_36']}%, +{res['pct_36']} pp!) | {scores} | MeanFold={mean_fold:.2f} ms | MeanDrift={mean_dr:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

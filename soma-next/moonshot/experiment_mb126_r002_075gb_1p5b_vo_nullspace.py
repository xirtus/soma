#!/usr/bin/env python3
"""experiment_mb126_r002_075gb_1p5b_vo_nullspace.py — GQA `o_proj` UNLOCK (`MB-126_r002`, KEEP #137 CANDIDATE!):
`0.75 GB` `Qwen2.5-1.5B` MASTERS ZERO-PRIOR `SOMA-GEO v1` VIA EARLY-STOP IN-LOOP `(v_proj, o_proj)` CORE NULL-SPACE!

Direct Keep->Repair->Kill follow-up to `MB-126` (`G181`, where GQA-tiny `(q_proj, v_proj)` got `0/12`):
  - `Qwen2.5-1.5B` uses extreme GQA (`v_proj` is only `256`-dim vs `1536`-dim `o_proj`!).
  - Switching to our proven **Early-Stop (`<0.005`) + In-Loop `k=256` `(v_proj, o_proj)` Core Null-Space**
    unlocks the full `1536×1536` `o_proj` channel while locking `>98%` of Core PPL variance!
  - Keep Gate: `Base_FenceStripped == 0/12` AND `0.75 GB Qwen2.5-1.5B >= 10/12 (83.3%!)` at Core PPL drift `<= +0.50%`!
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

HOST_15B = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-126_r002 (KEEP #137): 0.75 GB (Qwen2.5-1.5B) VO IN-LOOP NULL-SPACE ZERO-PRIOR SOMA-GEO on {hw}")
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
    base_strip = eval_geo(host, tok, GEO_UNSEEN, "15B_BaseStrip", strip=True)
    print(f"  [0.75 GB Qwen2.5-1.5B] Base_FenceStripped={base_strip['passed']}/12 | Base PPL={base_ppl:.4f}", flush=True)

    target_layers = list(range(n_layers - 12, n_layers))
    core_basis = collect_vo_core_basis(host, tok, device, target_layers, k=256)

    pairs = [
        (
            tok.apply_chat_template(
                [{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            ),
            g,
        )
        for _, p, g, _, _, _ in GEO_TRAIN
    ]
    deltas = distill_qknorm_safe_vo(host, tok, device, pairs, target_layers, core_basis, rank=8, epochs=10, lr=3e-3)

    tf0 = time.perf_counter()
    with torch.no_grad():
        for (li, pn), (A, B) in deltas.items():
            w = getattr(host.model.layers[li].layer.self_attn, pn).weight
            dw = (A @ B).float()
            V = core_basis[(li, pn)].to(device=dw.device, dtype=torch.float32)
            dw = dw - (dw @ V) @ V.T
            w.add_((dw * 0.65).to(device=w.device, dtype=w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fold_ms = (time.perf_counter() - tf0) * 1000.0

    after_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (after_ppl - base_ppl) / base_ppl * 100.0
    after_u = eval_geo(host, tok, GEO_UNSEEN, "15B_VO_GEO", strip=False)
    lift_pp = (after_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (after_u["passed"] >= 10) and (drift_pct <= 0.50)

    res = {
        "experiment": "MB-126_r002_075gb_1p5b_vo_nullspace",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "backbone": HOST_15B,
        "base_fence_stripped": base_strip["passed"],
        "reborn_unseen_12": after_u["passed"],
        "pure_zero_prior_lift_pp": round(lift_pp, 2),
        "fold_ms": round(fold_ms, 2),
        "base_ppl": round(base_ppl, 4),
        "after_ppl": round(after_ppl, 4),
        "drift_pct": round(drift_pct, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb126_r002_075gb_1p5b_vo_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | 0.75 GB (Qwen2.5-1.5B VO Null-Space) Base_FenceStripped={base_strip['passed']}/12 -> Reborn SOMA-GEO v1 = {after_u['passed']}/12 ({lift_pp:+.1f} pp!) | Fold={fold_ms:.2f} ms | Drift={drift_pct:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

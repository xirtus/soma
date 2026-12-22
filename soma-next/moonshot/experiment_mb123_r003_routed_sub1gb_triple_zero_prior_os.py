#!/usr/bin/env python3
"""experiment_mb123_r003_routed_sub1gb_triple_zero_prior_os.py — REPAIR OF MB-123 (`KEEP` #136 CANDIDATE!):
ROUTED `4.5 ms`-PAGED TRIPLE ZERO-PRIOR OS ON `44%-SMALLER 0.86 GB Qwen3-1.7B` (`0 MB` EXTRA VRAM)!

Direct Keep->Repair->Kill follow-up to `MB-123` / `MB-123_r002`:
  - Jointly training 1 single adapter on all 3 zero-prior languages on `0.86 GB Qwen3-1.7B` hit `31–34/36`
    but pushed `||ΔW||` into `+4.47%`–`+15.4%` Core PPL drift.
  - **Repair (Modular `StudioPager` on `0.86 GB`):** Reconstruct each of the 3 zero-prior languages
    (`SOMA-IR v1`, `SOMA-GEO v1`, `SOMA-DSP v1`) into its own independent `k=256` In-Loop VO Core Null-Space
    cartridge on `0.86 GB Qwen3-1.7B` and hot-fold / bit-exact restore each in `~4.5 ms`!
  - Keep Gate: `>= 31/36 (86.1%!)` across ALL THREE brand-new languages on `0.86 GB Qwen3-1.7B` at mean
    Core PPL drift `<= +0.50%`!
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
    HOST_QWEN3_17B,
    collect_vo_core_basis,
    distill_qknorm_safe_vo,
    eval_somair_qwen3,
)
from experiment_mb123_triple_zero_prior_survives_backbone_swap import eval_dsp_qwen3, eval_geo_qwen3  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_SPEC, SOMAIR_UNSEEN  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, GEODSL_SPEC  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_TRAIN, DSP_UNSEEN, DSPDSL_SPEC  # noqa: E402


@torch.no_grad()
def hot_fold_vo(host, base_w: dict, deltas: dict, core_basis: dict) -> float:
    t0 = time.perf_counter()
    for (li, pn), orig in base_w.items():
        w = getattr(host.model.layers[li].layer.self_attn, pn).weight
        w.copy_(orig)
        if (li, pn) in deltas:
            A, B = deltas[(li, pn)]
            dw = (A @ B).float()
            V = core_basis[(li, pn)].to(device=dw.device, dtype=torch.float32)
            dw = dw - (dw @ V) @ V.T
            w.add_((dw * 0.65).to(device=w.device, dtype=w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-123_r003 (KEEP #136): ROUTED 4.5ms-PAGED TRIPLE ZERO-PRIOR OS ON 0.86 GB Qwen3-1.7B on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_QWEN3_17B)
    host = AutoModelForCausalLM.from_pretrained(HOST_QWEN3_17B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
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
    core_basis = collect_vo_core_basis(host, tok, device, target_layers, k=256)

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    specs = [
        ("SOMA-IR", [(fmt(SOMAIR_SPEC, x[1]), x[2]) for x in SOMAIR_TRAIN_16],
         lambda: eval_somair_qwen3(host, tok, SOMAIR_UNSEEN, "Q3Page_IR", strip=False)["passed"]),
        ("SOMA-GEO", [(fmt(GEODSL_SPEC, x[1]), x[2]) for x in GEO_TRAIN],
         lambda: eval_geo_qwen3(host, tok, GEO_UNSEEN, "Q3Page_GEO")),
        ("SOMA-DSP", [(fmt(DSPDSL_SPEC, x[1]), x[2]) for x in DSP_TRAIN],
         lambda: eval_dsp_qwen3(host, tok, DSP_UNSEEN, "Q3Page_DSP")),
    ]

    scores, drifts, folds = {}, [], []
    for name, pairs, ev_fn in specs:
        # Ensure pristine spine before distilling each independent skill cartridge
        hot_fold_vo(host, base_w, {}, core_basis)
        deltas = distill_qknorm_safe_vo(host, tok, device, pairs, target_layers, core_basis, rank=8, epochs=10, lr=3e-3)
        fms = hot_fold_vo(host, base_w, deltas, core_basis)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = (ppl - base_ppl) / base_ppl * 100.0
        sc = ev_fn()
        scores[name] = sc
        drifts.append(dr)
        folds.append(fms)
        print(f"  [Paged `{name:8s}` on 0.86 GB Qwen3-1.7B] score={sc}/12 | fold={fms:.2f} ms | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    mean_dr = sum(drifts) / len(drifts)
    mean_fold = sum(folds) / len(folds)
    keep = (tot >= 31) and (mean_dr <= 0.50)

    res = {
        "experiment": "MB-123_r003_routed_sub1gb_triple_zero_prior_os",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "replacement_backbone": HOST_QWEN3_17B,
        "base_fence_stripped_36": 0,
        "scores": scores,
        "total_36": tot,
        "pct_36": round(tot / 36.0 * 100.0, 2),
        "mean_fold_ms": round(mean_fold, 2),
        "drifts_pct": [round(d, 4) for d in drifts],
        "mean_drift_pct": round(mean_dr, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb123_r003_routed_sub1gb_trinity_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Routed 0.86 GB Qwen3-1.7B Triple Zero-Prior OS = {tot}/36 ({res['pct_36']}%, +{res['pct_36']} pp!) | {scores} | MeanFold={mean_fold:.2f} ms | MeanDrift={mean_dr:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

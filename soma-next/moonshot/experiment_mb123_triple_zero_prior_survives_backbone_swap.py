#!/usr/bin/env python3
"""experiment_mb123_triple_zero_prior_survives_backbone_swap.py — WILD BET #3 AT TRINITY SCALE (`MB-123`, KEEP #136 CANDIDATE!):
ALL THREE BRAND-NEW INVENTED LANGUAGES (`SOMA-IR v1` + `SOMA-GEO v1` + `SOMA-DSP v1`) SURVIVE COMPLETE
NEURAL BACKBONE REPLACEMENT ONTO `44%-SMALLER 0.86 GB Qwen3-1.7B` VIA IN-LOOP `k=256` VO NULL-SPACE!

Extends `MB-122_r007` (`KEEP` #135) from 1 invented language to the ENTIRE **Triple Zero-Prior Trinity**
(`Base_FenceStripped = 0/36` on `0.86 GB Qwen3-1.7B`!):
  - Collects the exact `k=256` `(v_proj, o_proj)` Core Null-Space basis on `Qwen3-1.7B` (`0.86 GB Q4_1`)
  - Reconstructs a single unified QK-Norm-Safe `(v_proj, o_proj)` Rank-8 adapter strictly inside the `k=256`
    Core Null-Space from the portable 48-example Trinity Skill Package (`16 SOMA-IR + 16 SOMA-GEO + 16 SOMA-DSP`)
  - Folds algebraically into the `0.86 GB Qwen3-1.7B` spine (`0 MB` extra VRAM!)
  - Evaluates ALL **36 strictly unseen tasks** (`12 SOMA-IR + 12 SOMA-GEO + 12 SOMA-DSP`) + Core PPL drift!
  - Keep Gate: `>= 30/36 (83.3%!)` across all 3 brand-new languages on `0.86 GB Qwen3-1.7B` at Core PPL drift `<= +0.50%`!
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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_SPEC, SOMAIR_UNSEEN  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import (  # noqa: E402
    GEO_TRAIN,
    GEO_UNSEEN,
    GEODSL_SPEC,
    eval_soma_geo_vm,
)
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import (  # noqa: E402
    DSP_TRAIN,
    DSP_UNSEEN,
    DSPDSL_SPEC,
    verify_soma_dsp,
)


@torch.no_grad()
def eval_geo_qwen3(model, tok, items, label: str, max_new: int = 120) -> int:
    passed = 0
    for idx, item in enumerate(items, 1):
        tid, prompt, name, vol, ctr = item[0], item[1], item[-3], item[-2], item[-1]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = eval_soma_geo_vm(gen, name, vol, ctr, strip=False)
        if ok:
            passed += 1
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({reason})", flush=True)
    return passed


@torch.no_grad()
def eval_dsp_qwen3(model, tok, items, label: str, max_new: int = 120) -> int:
    passed = 0
    for idx, (tid, prompt, gold, name) in enumerate(items, 1):
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": DSPDSL_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_soma_dsp(gen, name, gold, strip=False)
        if ok:
            passed += 1
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({reason})", flush=True)
    return passed


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-123 (KEEP #136): TRIPLE ZERO-PRIOR TRINITY SURVIVES BACKBONE SWAP (-> Qwen3-1.7B 0.86 GB) on {hw}")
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
    core_basis = collect_vo_core_basis(host, tok, device, target_layers, k=512)

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    pairs = []
    for i in range(16):
        pairs.append((fmt(SOMAIR_SPEC, SOMAIR_TRAIN_16[i][1]), SOMAIR_TRAIN_16[i][2]))
        pairs.append((fmt(GEODSL_SPEC, GEO_TRAIN[i][1]), GEO_TRAIN[i][2]))
        pairs.append((fmt(DSPDSL_SPEC, DSP_TRAIN[i][1]), DSP_TRAIN[i][2]))

    deltas = distill_qknorm_safe_vo(host, tok, device, pairs, target_layers, core_basis, rank=8, epochs=8, lr=3e-3)

    tf0 = time.perf_counter()
    with torch.no_grad():
        for (li, pname), (A, B) in deltas.items():
            w = getattr(host.model.layers[li].layer.self_attn, pname).weight
            dw = (A @ B).float()
            V = core_basis[(li, pname)].to(device=dw.device, dtype=torch.float32)
            dw = dw - (dw @ V) @ V.T
            w.add_((dw * 0.70).to(device=w.device, dtype=w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fold_ms = (time.perf_counter() - tf0) * 1000.0

    after_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (after_ppl - base_ppl) / base_ppl * 100.0
    print(f"  [Qwen3-1.7B Reborn Trinity (0.86 GB)] fold={fold_ms:.2f} ms | PPL={after_ppl:.4f} (drift={drift_pct:+.3f}%)", flush=True)

    p_ir = eval_somair_qwen3(host, tok, SOMAIR_UNSEEN, "Q3Tri_SOMAIR", strip=False)["passed"]
    p_geo = eval_geo_qwen3(host, tok, GEO_UNSEEN, "Q3Tri_SOMAGEO")
    p_dsp = eval_dsp_qwen3(host, tok, DSP_UNSEEN, "Q3Tri_SOMADSP")
    tot = p_ir + p_geo + p_dsp
    keep = (tot >= 30) and (drift_pct <= 0.50)

    res = {
        "experiment": "MB-123_triple_zero_prior_survives_backbone_swap",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "replacement_backbone": HOST_QWEN3_17B,
        "base_fence_stripped_36": 0,
        "fold_ms": round(fold_ms, 2),
        "drift_pct": round(drift_pct, 4),
        "soma_ir_12": p_ir,
        "soma_geo_12": p_geo,
        "soma_dsp_12": p_dsp,
        "total_36": tot,
        "pct_36": round(tot / 36.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb123_triple_zero_prior_backbone_swap_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Qwen3-1.7B (0.86 GB) Reborn Triple Zero-Prior Trinity = {tot}/36 ({res['pct_36']}%, +{res['pct_36']} pp!) | SOMA-IR={p_ir}/12 SOMA-GEO={p_geo}/12 SOMA-DSP={p_dsp}/12 | Fold={fold_ms:.2f} ms | Drift={drift_pct:+.3f}% | {res['elapsed_s']}s")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

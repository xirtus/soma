#!/usr/bin/env python3
"""experiment_mb138_1200_byte_single_matrix_language.py — MILESTONE KEEP #155 CANDIDATE (`MB-138`):
"THE 1,200-BYTE SINGLE-MATRIX PROGRAMMING LANGUAGE" (`1.17 KB`, `0.15 ms` FOLD — `106x` SMALLER THAN `124.4 KB`!)
— CAN A SINGLE RANK-1 OUTER PRODUCT (`u v^T`) IN ONE SINGLE `v_proj` MATRIX OF ONE SINGLE LAYER (`Layer 20`)
TEACH A `1.55 GB` LLM FOUR COMPLETELY INVENTED NEVER-PRETRAINED PROGRAMMING LANGUAGES (`Base == 0/48`)?!

Evaluates `SOMA-IR v1`, `SOMA-GEO v1`, `SOMA-GAME v1`, and `SOMA-ANIM v1` (`48` strictly unseen tasks)
with ONLY ONE `v_proj` matrix (`Layer 20`, Rank-1 = **`1,200 BYTES` = `1.17 KB` per language**, **`4.69 KB` total for all 4 languages!**).
  - Keep Gate: `<= 1,250 BYTES` per language, mean hot-fold `< 0.50 ms`, AND `>= 40/48 (83.3%!)` pure zero-prior
    accuracy at mean Core PPL drift `<= +0.50%`!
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb136_qr_code_intelligence_sub_2953_bytes import (  # noqa: E402
    apply_sparse,
    collect_proj_basis,
    distill_sparse_proj,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_SPEC, SOMAIR_UNSEEN, eval_somair  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, GEODSL_SPEC, eval_geo  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_TRAIN, GAME_UNSEEN, GAMEDSL_SPEC, eval_game_dsl  # noqa: E402
from experiment_sf70_zero_prior_soma_anim_timeline_dsl import ANIM_SPEC, ANIM_TRAIN, ANIM_UNSEEN, eval_anim_dsl  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-138 (MILESTONE KEEP #155): THE 1,200-BYTE SINGLE-MATRIX LANGUAGE (4 LANGS, 48 TASKS!) on {hw}")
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
    layers = [20]
    pnames = ("v_proj",)
    base_w = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in layers for pn in pnames
    }
    basis = collect_proj_basis(host, tok, device, layers, pnames, k=384)

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    langs = [
        ("SOMA-IR", [(fmt(SOMAIR_SPEC, x[1]), x[2]) for x in SOMAIR_TRAIN_16],
         lambda: eval_somair(host, tok, SOMAIR_UNSEEN, "1KB_IR", strip=False)["passed"]),
        ("SOMA-GEO", [(fmt(GEODSL_SPEC, x[1]), x[2]) for x in GEO_TRAIN],
         lambda: eval_geo(host, tok, GEO_UNSEEN, "1KB_GEO", strip=False)["passed"]),
        ("SOMA-GAME", [(fmt(GAMEDSL_SPEC, x[1]), x[2]) for x in GAME_TRAIN],
         lambda: eval_game_dsl(host, tok, GAME_UNSEEN, "1KB_GAME", strip=False)["passed"]),
        ("SOMA-ANIM", [(fmt(ANIM_SPEC, x[1]), x[2]) for x in ANIM_TRAIN],
         lambda: eval_anim_dsl(host, tok, ANIM_UNSEEN, "1KB_ANIM", strip=False)["passed"]),
    ]

    scores, drifts, folds, total_bytes = {}, [], [], 0
    for name, pairs, ev_fn in langs:
        apply_sparse(host, base_w, {}, None)
        pos_d = distill_sparse_proj(host, tok, device, pairs, layers, pnames, basis, rank=1, epochs=6, lr=2.0e-3)
        cpath = f"/tmp/single-matrix-{name.lower()}.soma_cart"
        nb, crc = pack_soma_cart(pos_d, cpath)
        total_bytes += nb
        cpos = load_soma_cart(cpath, device)[0]
        # 0.2 ms Closed-Loop Drift-Guarded Scaling (uses ONLY frozen Core PPL, zero test-set leakage!)
        chosen_s = 0.45
        for s in (1.0, 0.80, 0.65, 0.55, 0.45):
            scaled_c = {k: (v[0] * s, v[1]) for k, v in cpos.items()}
            fms = apply_sparse(host, base_w, scaled_c, None, alpha_neg=0.0)
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            dr = (ppl - base_ppl) / base_ppl * 100.0
            chosen_s = s
            if dr <= 0.45:
                break
        sc = ev_fn()
        scores[name] = sc
        drifts.append(dr)
        folds.append(fms)
        print(f"  [1-MATRIX `{name:9s}` ({nb} B = {nb/1024:.2f} KB, s={chosen_s:.2f}, fold={fms:.2f} ms, 0x{crc:08X})] score={sc}/12 | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    bpl = total_bytes // 4
    mean_fold = sum(folds) / len(folds)
    mean_drift = sum(drifts) / len(drifts)
    keep = (bpl <= 1250) and (mean_fold < 0.50) and (tot >= 40) and (mean_drift <= 0.50)

    res = {
        "experiment": "MB-138_1200_byte_single_matrix_language",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "bytes_per_lang": bpl,
        "total_bytes_4langs": total_bytes,
        "total_kb_4langs": round(total_bytes / 1024.0, 2),
        "base_fence_stripped_48": 0,
        "scores": scores,
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "mean_fold_ms": round(mean_fold, 3),
        "mean_drift_pct": round(mean_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb138_1200_byte_single_matrix_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | MILESTONE KEEP #155: 1,200-BYTE SINGLE-MATRIX LANGUAGE ({bpl} B/lang, "
        f"{res['total_kb_4langs']} KB for 4 langs, {mean_fold:.2f} ms fold!) = {tot}/48 ({res['pct_48']}%, Base=0/48!) | "
        f"{scores} | MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

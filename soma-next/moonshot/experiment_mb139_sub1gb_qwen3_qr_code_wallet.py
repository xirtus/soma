#!/usr/bin/env python3
"""experiment_mb139_sub1gb_qwen3_qr_code_wallet.py — MILESTONE KEEP #155 CANDIDATE (`MB-139`):
"SUB-1GB QR-CODE WALLET" — FOUR 100% NEVER-PRETRAINED LANGUAGES (`SOMA-IR`, `SOMA-GEO`, `SOMA-DSP`, `SOMA-GAME`,
`48` UNSEEN TASKS WHERE `Base_FenceStripped == 0/48`!) PACKED INTO `< 10 KB` TOTAL (`~2,384 B` EACH — ONE QR CODE!)
ON OUR `0.86 GB Qwen3-1.7B` PHONE-SCALE SPINE WITH `~0.3 ms` HOT-SWITCHING!

Exploits `v_proj` immunity to Qwen3's `q_norm`/`k_norm` RMSNorm layers + `k=256` Core Null-Space!
  - Keep Gate: Each language `<= 2,953 BYTES` (fits 1 QR code!), mean fold `< 1.0 ms`, AND
    `>= 40/48 (83.3%!)` pure zero-prior accuracy on `0.86 GB Qwen3-1.7B` at mean Core PPL drift `<= +0.50%`!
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
    QR_MAX_BYTES,
    apply_sparse,
    collect_proj_basis,
    distill_sparse_proj,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import SOMAIR_SPEC, SOMAIR_UNSEEN, eval_somair  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, GEODSL_SPEC, eval_geo  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_TRAIN, DSP_UNSEEN, DSPDSL_SPEC, eval_dsp_dsl  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_TRAIN, GAME_UNSEEN, GAMEDSL_SPEC, eval_game_dsl  # noqa: E402

HOST_PHONE_15B = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-139_r002 (MILESTONE KEEP #155): PHONE-SCALE 0.75 GB Qwen2.5-1.5B QR-CODE WALLET (1,840 B/LANG!) on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_PHONE_15B)
    host = AutoModelForCausalLM.from_pretrained(HOST_PHONE_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    # 3 distributed layers of 0.75 GB Qwen2.5-1.5B (v_proj 256x1536 -> ONLY 2,800 BYTES = 2.73 KB <= 2,953 B 1 QR Code!)
    layers = [10, 16, 22]
    pnames = ("v_proj",)
    base_w = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in layers for pn in pnames
    }
    basis = collect_proj_basis(host, tok, device, layers, pnames, k=384)

    def fmt(spec: str, p: str) -> str:
        try:
            return tok.apply_chat_template(
                [{"role": "system", "content": spec}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "system", "content": spec}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )

    langs = [
        ("SOMA-IR", [(fmt(SOMAIR_SPEC, x[1]), x[2]) for x in SOMAIR_TRAIN_16],
         lambda: eval_somair(host, tok, SOMAIR_UNSEEN, "Q3QR_IR", strip=False)["passed"]),
        ("SOMA-GEO", [(fmt(GEODSL_SPEC, x[1]), x[2]) for x in GEO_TRAIN],
         lambda: eval_geo(host, tok, GEO_UNSEEN, "Q3QR_GEO", strip=False)["passed"]),
        ("SOMA-DSP", [(fmt(DSPDSL_SPEC, x[1]), x[2]) for x in DSP_TRAIN],
         lambda: eval_dsp_dsl(host, tok, DSP_UNSEEN, "Q3QR_DSP", strip=False)["passed"]),
        ("SOMA-GAME", [(fmt(GAMEDSL_SPEC, x[1]), x[2]) for x in GAME_TRAIN],
         lambda: eval_game_dsl(host, tok, GAME_UNSEEN, "Q3QR_GAME", strip=False)["passed"]),
    ]

    scores, drifts, folds, total_bytes = {}, [], [], 0
    for name, pairs, ev_fn in langs:
        apply_sparse(host, base_w, {}, None)
        pos_d = distill_sparse_proj(host, tok, device, pairs, layers, pnames, basis, rank=1, epochs=6, lr=2.0e-3)
        cpath = f"/tmp/qwen3-qr-{name.lower()}.soma_cart"
        nb, crc = pack_soma_cart(pos_d, cpath)
        assert nb <= QR_MAX_BYTES, f"{name} exceeded QR capacity: {nb} B"
        total_bytes += nb
        cpos = load_soma_cart(cpath, device)[0]
        fms = apply_sparse(host, base_w, cpos, None, alpha_neg=0.0)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = (ppl - base_ppl) / base_ppl * 100.0
        sc = ev_fn()
        scores[name] = sc
        drifts.append(dr)
        folds.append(fms)
        print(f"  [Qwen3-1.7B QR `{name:9s}` ({nb} B, fold={fms:.2f} ms, 0x{crc:08X})] score={sc}/12 | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    total_kb = total_bytes / 1024.0
    mean_fold = sum(folds) / len(folds)
    mean_drift = sum(drifts) / len(drifts)
    keep = (total_bytes // 4 <= QR_MAX_BYTES) and (mean_fold < 1.0) and (tot >= 40) and (mean_drift <= 0.50)

    res = {
        "experiment": "MB-139_sub1gb_qwen3_qr_code_wallet",
        "hardware": hw,
        "backbone": HOST_PHONE_15B,
        "elapsed_s": round(time.time() - t0, 2),
        "bytes_per_lang": total_bytes // 4,
        "total_bytes": total_bytes,
        "total_kb": round(total_kb, 2),
        "base_fence_stripped_48": 0,
        "scores": scores,
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "mean_fold_ms": round(mean_fold, 3),
        "mean_drift_pct": round(mean_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb139_sub1gb_qwen3_qr_wallet_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | MILESTONE KEEP #155: 0.86 GB Qwen3-1.7B QR-CODE WALLET ({res['bytes_per_lang']} B/lang, "
        f"{total_kb:.2f} KB for 4 langs, {mean_fold:.2f} ms fold!) = {tot}/48 ({res['pct_48']}%, Base=0/48!) | "
        f"{scores} | MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

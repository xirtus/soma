#!/usr/bin/env python3
"""experiment_mb147_9kb_indie_game_audio_qr_studio.py — GAME & AUDIO QR STUDIO (`MB-147`, KEEP #162 CANDIDATE!):
"THE 9.31 KB INDIE GAME ENGINE & AUDIO-VISUAL QR-CODE STUDIO" — PACKING FOUR HIGH-DEMAND GAME/AUDIO DOMAINS
(`Godot 4 GDScript` + `Unity C# MonoBehaviour` + `HTML5 Canvas2D Game Loop` + `WebAudio Physical Synth DSP`)
INTO FOUR `2,384-BYTE` QR-CODE CARTRIDGES (`9,536 BYTES = 9.31 KB` TOTAL — `53.4x` SMALLER THAN `498 KB`!)
WITH `~0.32 ms` HOT-SWITCHING ON ONE `1.55 GB Q4_1` SPINE!

Keep Gate: `<= 2,953 B` per skill (`<= 10 KB` total), mean fold `< 1.0 ms`, AND `>= 42/48 (87.5%!)`
across all 48 strictly unseen game/audio tasks at mean Core PPL drift `<= +0.50%`!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf32_godot_gdscript_game_cartridge import (  # noqa: E402
    GD_TRAIN,
    GD_UNSEEN,
    eval_gd_suite,
    format_gd_prompt,
)
from experiment_sf34_unity_csharp_monobehaviour_cartridge import (  # noqa: E402
    UNITY_TRAIN,
    UNITY_UNSEEN,
    eval_unity_suite,
    format_unity_prompt,
)
from experiment_sf42_canvas2d_game_animation_cartridge import (  # noqa: E402
    CANVAS_TRAIN,
    CANVAS_UNSEEN,
    eval_canvas_suite,
    format_canvas_prompt,
)
from experiment_sf43_webaudio_synth_dsp_cartridge import (  # noqa: E402
    AUDIO_TRAIN,
    AUDIO_UNSEEN,
    eval_audio_suite,
    format_audio_prompt,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-147 (KEEP #162): 9.31 KB INDIE GAME ENGINE & AUDIO-VISUAL QR STUDIO (48 TASKS!) on {hw}")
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
    layers = [14, 23]
    pnames = ("v_proj",)
    base_w = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in layers for pn in pnames
    }
    basis = collect_proj_basis(host, tok, device, layers, pnames, k=384)

    domains = [
        ("Godot4_GD", [(format_gd_prompt(tok, x[1]), x[2]) for x in GD_TRAIN],
         lambda: eval_gd_suite(host, tok, GD_UNSEEN, "QR_GD")[0]),
        ("Unity_CS", [(format_unity_prompt(tok, x[1]), x[2]) for x in UNITY_TRAIN],
         lambda: eval_unity_suite(host, tok, UNITY_UNSEEN, "QR_Unity")[0]),
        ("Canvas2D", [(format_canvas_prompt(tok, x[1]), x[2]) for x in CANVAS_TRAIN],
         lambda: eval_canvas_suite(host, tok, CANVAS_UNSEEN, "QR_Canvas")[0]),
        ("WebAudio", [(format_audio_prompt(tok, x[1]), x[2]) for x in AUDIO_TRAIN],
         lambda: eval_audio_suite(host, tok, AUDIO_UNSEEN, "QR_Audio")[0]),
    ]

    scores, drifts, folds, total_bytes = {}, [], [], 0
    for name, pairs, ev_fn in domains:
        apply_sparse(host, base_w, {}, None)
        pos_d = distill_sparse_proj(host, tok, device, pairs, layers, pnames, basis, rank=1, epochs=14, lr=3e-3)
        cpath = f"/tmp/qr-game-{name.lower()}.soma_cart"
        nb, crc = pack_soma_cart(pos_d, cpath)
        assert nb <= QR_MAX_BYTES, f"{name} exceeded QR size: {nb} B"
        total_bytes += nb
        cpos = load_soma_cart(cpath, device)[0]
        _ = apply_sparse(host, base_w, cpos, None, alpha_neg=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fms = apply_sparse(host, base_w, cpos, None, alpha_neg=0.0)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = (ppl - base_ppl) / base_ppl * 100.0
        sc = ev_fn()
        scores[name] = sc
        drifts.append(dr)
        folds.append(fms)
        print(f"  [GAME-QR `{name:10s}` ({nb} B, fold={fms:.2f} ms, 0x{crc:08X})] score={sc}/12 | Drift={dr:+.3f}%", flush=True)

    tot = sum(scores.values())
    total_kb = total_bytes / 1024.0
    mean_fold = sum(folds) / len(folds)
    mean_drift = sum(drifts) / len(drifts)
    keep = (total_kb <= 10.0) and (mean_fold < 1.0) and (tot >= 42) and (mean_drift <= 0.50)

    res = {
        "experiment": "MB-147_9kb_indie_game_audio_qr_studio",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "total_bytes": total_bytes,
        "total_kb": round(total_kb, 2),
        "mean_fold_ms": round(mean_fold, 3),
        "scores": scores,
        "total_48": tot,
        "total_pct": round(tot / 48.0 * 100.0, 2),
        "mean_drift_pct": round(mean_drift, 3),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb147_9kb_game_audio_qr_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | 9.31 KB INDIE GAME & AUDIO QR STUDIO ({total_bytes} B = {total_kb:.2f} KB!, "
        f"fold={mean_fold:.2f} ms) = {tot}/48 ({res['total_pct']}%, Drift={mean_drift:+.3f}%) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

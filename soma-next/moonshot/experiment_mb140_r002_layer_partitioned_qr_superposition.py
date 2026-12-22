#!/usr/bin/env python3
"""experiment_mb140_r002_layer_partitioned_qr_superposition.py — WILD BET (`MB-140_r002`, KEEP #156 CANDIDATE!):
"LAYER-PARTITIONED QR-CODE HARDWARE BUS" — FOUR `2,384-BYTE` INVENTED LANGUAGES (`9.31 KB` TOTAL!)
SIMULTANEOUSLY ACTIVE WITH `0.00 ms` SWITCHING VIA COMPLETELY DISJOINT `v_proj` LAYER SLOTS!

Slots (ZERO matrix overlap across the 36-layer spine!):
  - Slot 1 (`SOMA-GEO v1`,  2,384 B): `Layers [12, 20] v_proj`
  - Slot 2 (`SOMA-DSP v1`,  2,384 B): `Layers [14, 22] v_proj`
  - Slot 3 (`SOMA-GAME v1`, 2,384 B): `Layers [16, 24] v_proj`
  - Slot 4 (`SOMA-ANIM v1`, 2,384 B): `Layers [18, 26] v_proj`

All four `2,384-BYTE` QR-Code cartridges are folded ONCE (`~0.8 ms` total, `9.31 KB`), and then ALL 48
unseen zero-prior tasks (`Base_FenceStripped == 0/48`) are evaluated with **ZERO switching (`0.00 ms`)**!
  - Keep Gate: `Total <= 10.0 KB`, `0.00 ms` per-query switching, AND `>= 40/48 (83.3%!)` simultaneously
    at Core PPL drift `<= +0.80%`!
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
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, GEODSL_SPEC, eval_geo  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_TRAIN, DSP_UNSEEN, DSPDSL_SPEC, eval_dsp_dsl  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_TRAIN, GAME_UNSEEN, GAMEDSL_SPEC, eval_game_dsl  # noqa: E402
from experiment_sf70_zero_prior_soma_anim_timeline_dsl import ANIM_SPEC, ANIM_TRAIN, ANIM_UNSEEN, eval_anim_dsl  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-140_r002: LAYER-PARTITIONED QR-CODE HARDWARE BUS (4 LANGS IN 9.31 KB, 0.00 ms SWITCH!) on {hw}")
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

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    slots = [
        ("SOMA-GEO", [12, 20], [(fmt(GEODSL_SPEC, x[1]), x[2]) for x in GEO_TRAIN]),
        ("SOMA-DSP", [14, 22], [(fmt(DSPDSL_SPEC, x[1]), x[2]) for x in DSP_TRAIN]),
        ("SOMA-GAME", [16, 24], [(fmt(GAMEDSL_SPEC, x[1]), x[2]) for x in GAME_TRAIN]),
        ("SOMA-ANIM", [18, 26], [(fmt(ANIM_SPEC, x[1]), x[2]) for x in ANIM_TRAIN]),
    ]

    all_layers = [li for _, ls, _ in slots for li in ls]
    assert len(all_layers) == len(set(all_layers)), "Slots must be strictly disjoint!"
    pnames = ("v_proj",)
    base_w_all = {
        (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
        for li in all_layers for pn in pnames
    }
    basis_all = collect_proj_basis(host, tok, device, all_layers, pnames, k=256)

    # Distill each QR-Code language independently into its own dedicated disjoint layer slot!
    slot_carts = {}
    total_bytes = 0
    for name, ls, pairs in slots:
        apply_sparse(host, base_w_all, {}, None)
        pos_d = distill_sparse_proj(host, tok, device, pairs, ls, pnames, basis_all, rank=1, epochs=7, lr=2e-3)
        cpath = f"/tmp/qr-bus-{name.lower()}.soma_cart"
        nb, crc = pack_soma_cart(pos_d, cpath)
        assert nb <= QR_MAX_BYTES
        total_bytes += nb
        slot_carts[name] = load_soma_cart(cpath, device)[0]
        print(f"  [Forged Disjoint Slot `{name:9s}` layers={ls}] {nb} B (CRC32=0x{crc:08X})", flush=True)

    # Fold ALL FOUR disjoint QR cartridges SIMULTANEOUSLY once!
    merged_cart = {}
    for c in slot_carts.values():
        merged_cart.update(c)
    fold_ms = apply_sparse(host, base_w_all, merged_cart, None, alpha_neg=0.0)
    ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift = (ppl - base_ppl) / base_ppl * 100.0
    print(
        f"  [Simultaneous 4-Slot QR Bus ({total_bytes} B = {total_bytes/1024:.2f} KB, 0.00 ms switch!)] "
        f"fold={fold_ms:.2f} ms | PPL={ppl:.4f} (drift={drift:+.3f}%)",
        flush=True,
    )

    r_geo = eval_geo(host, tok, GEO_UNSEEN, "QRBus_GEO", strip=False)["passed"]
    r_dsp = eval_dsp_dsl(host, tok, DSP_UNSEEN, "QRBus_DSP", strip=False)["passed"]
    r_game = eval_game_dsl(host, tok, GAME_UNSEEN, "QRBus_GAME", strip=False)["passed"]
    r_anim = eval_anim_dsl(host, tok, ANIM_UNSEEN, "QRBus_ANIM", strip=False)["passed"]
    tot = r_geo + r_dsp + r_game + r_anim
    keep = (total_bytes / 1024.0 <= 10.0) and (tot >= 40) and (drift <= 0.80)

    res = {
        "experiment": "MB-140_r002_layer_partitioned_qr_superposition",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "total_bytes": total_bytes,
        "total_kb": round(total_bytes / 1024.0, 2),
        "fold_ms": round(fold_ms, 2),
        "drift_pct": round(drift, 4),
        "scores": {"SOMA-GEO": r_geo, "SOMA-DSP": r_dsp, "SOMA-GAME": r_game, "SOMA-ANIM": r_anim},
        "total_48": tot,
        "pct_48": round(tot / 48.0 * 100.0, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb140_r002_qr_bus_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | LAYER-PARTITIONED QR HARDWARE BUS ({total_bytes} B = {res['total_kb']} KB, "
        f"{fold_ms:.2f} ms fold, 0.00 ms switch!) = {tot}/48 ({res['pct_48']}%, Base=0/48!) | {res['scores']} | "
        f"Drift={drift:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

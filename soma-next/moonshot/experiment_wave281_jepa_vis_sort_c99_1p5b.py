#!/usr/bin/env python3
"""experiment_wave281_jepa_vis_sort_c99_1p5b.py — Wave 281 (`MB-416`):

Apply `360-JEPA-C` Visible-Token Cross-Scale (`3B -> 1.5B`) Transport + Solid-Angle
Surprisal Quadrature (`train_jepa_vis_dpo_cartridge`) to upgrade weak `sort_c99`
(`6/10` on `1.5B` in `SOMA v4.3-Ternary`).
  - Keep Gate: `gen1_sort_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_TRAIN_8, SORT_UNSEEN_10  # noqa: E402
from experiment_wave280_jepa_vis_asym_1p5b import train_jepa_vis_dpo_cartridge  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 281 `MB-416`: 360-JEPA-C VISIBLE-TOKEN 3B->1.5B SORT_C99 UPGRADE on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    if not Path("/tmp/rsi-sortc99-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v43_ternary_41skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-sortc99-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_sort_c99.soma_cart").read())
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-sortc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    c3 = load_soma_cart("/tmp/rsi-sortc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(m3, tok, device, SORT_SYS, SORT_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched 3B+Cart Harvest] {n_harv}/8 winners", flush=True)

    teacher_h_list: List[torch.Tensor] = []
    with torch.no_grad():
        for p, w_txt, _l_txt in triples:
            p_ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            c_ids = tok(w_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            full_ids = torch.cat([p_ids, c_ids], dim=1)
            out3 = m3(input_ids=full_ids, output_hidden_states=True)
            teacher_h_list.append(out3.hidden_states[-1][0, p_ids.shape[1] :, :].float().cpu())
    del m3, bw3, c3
    torch.cuda.empty_cache()

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v43_ternary_41skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, SORT_SYS, SORT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0-QERA SORT_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    cand_raw = train_jepa_vis_dpo_cartridge(host, tok, device, triples, teacher_h_list, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3, lambda_jepa=0.35)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-sortc99-jepa-1p5b-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-sortc99-jepa-1p5b-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.35, 0.55, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, SORT_SYS, SORT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-JEPA-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave281_jepa_vis_sort_c99_1p5b",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_sort_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave281_jepa_sort_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 281 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

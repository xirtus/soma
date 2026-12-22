#!/usr/bin/env python3
"""experiment_wave220b_fast_1p5b_graph_bfs_distill.py — Wave 220b:

Fast Cached+Batched Cross-Model `3B -> 1.5B` Distillation of **Skill #33
(`graph_bfs_c99`)** onto `QERA`-healed `0.80 GB 1.5B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_graph_bfs_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave220_graph_bfs_c99_rsi import (  # noqa: E402
    GRAPH_SYS,
    GRAPH_TRAIN_8,
    GRAPH_UNSEEN_10,
)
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
    print(f"WAVE 220b FAST BATCHED 3B->1.5B GRAPH_BFS_C99 DISTILL on {hw}")
    print("=" * 94, flush=True)

    if not Path("/tmp/rsi-c99-gen1-r4.soma_cart").exists():
        import deepseek_colab_bootstrap_wave220

        deepseek_colab_bootstrap_wave220.main()

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    c3 = load_soma_cart("/tmp/rsi-graphc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples, n_harv = harvest_with_witness_batched(
        m3, tok, device, GRAPH_SYS, GRAPH_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c"
    )
    print(f"  [Batched 3B+Cart Harvest] {n_harv}/8 winners", flush=True)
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

    ref_path = Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart")
    if not ref_path.exists():
        with tarfile.open("/tmp/soma_v31_31skill.soma_cascade", "r:gz") as tf:
            ref_path.write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart(str(ref_path), device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in ref_cart.keys()
    }
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, GRAPH_SYS, GRAPH_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0-QERA GRAPH_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(
        host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3
    )
    nb, crc = pack_soma_cart(
        {k: (A * 0.55, B) for k, (A, B) in cand_raw.items()},
        "/tmp/rsi-graphc99-1p5b-gen1-r4.soma_cart",
    )
    fresh_cart = load_soma_cart("/tmp/rsi-graphc99-1p5b-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
        for k in fresh_cart.keys()
    }

    sweep = []
    best = None
    for alpha in [0.45, 0.65, 0.85]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GRAPH_SYS, GRAPH_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        sweep.append(
            {"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "drift_pct": round(drift, 4)}
        )
        if (
            best is None
            or (g_bo4 >= 8 and drift <= 0.15 and (not (best[0] >= 8 and best[2] <= 0.15) or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2])))
            or (not (best[0] >= 8 and best[2] <= 0.15) and (g_bo4, -drift) > (best[0], -best[2]))
        ):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave220b_fast_1p5b_graph_bfs_distill",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "sweep": sweep,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_graph_bfs_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave220b_graph_bfs_1p5b_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 220b VERDICT: {out['verdict']} | Harvest={n_harv}/8 | "
        f"Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | "
        f"Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

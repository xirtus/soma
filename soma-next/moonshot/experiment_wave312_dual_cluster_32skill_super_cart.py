#!/usr/bin/env python3
"""experiment_wave312_dual_cluster_32skill_super_cart.py — Wave 312 (`Wave 299 + Wave 300 Fix`):

**Dual-Cluster `2 x 62 KB` (`124 KB` Total) `1.58-Bit` Ternary Super-Cartridges Across All 32 Skills (`320` Tasks)**:
  - In Wave 300, fusing all 32 heterogeneous skills into ONE `61.92 KB` rank-4 cartridge hit
    `257/320 (80.31%)` Bo4 (`225/320` greedy) with `+0.2412%` Core drift (`KILL`) due to cross-domain
    interference between C99 systems and DSLs (`awk`, `math`, `regex`, `py_alg`).
  - Wave 312 splits the 32 skills into TWO domain-coherent `16-skill` clusters:
      * Cluster A (`~62 KB` rank-4): `ARMS_16` (16 C99 systems/numeric/DSP skills -> `160` tasks)
      * Cluster B (`~62 KB` rank-4): `EXTRA_16` (16 multi-lang/DSL/algo skills -> `160` tasks)
  - Total storage: **`~124 KB`** (`3.88 KB/skill`), hot-swapped once between Cluster A and Cluster B!
  - Keep Gate: `total_bo4_320 >= 264/320 (82.5%+)` AND `max_core_drift_pct <= +0.15%`.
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from experiment_wave299_super_cart_16skill import ARMS_16  # noqa: E402
from experiment_wave300_super_cart_32skill import EXTRA_16, eval_arm_tasks  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def build_and_eval_cluster(
    host, tok, device, dtype, base_weights, row_norms, base_ppl: float, cluster_name: str, arms: list
):
    deltas = []
    cart_keys = None
    for arm_tup in arms:
        name, cpath = arm_tup[0], arm_tup[1]
        cart = resolve_cart_from_v47(name, cpath, device)
        if cart_keys is None:
            cart_keys = sorted(cart.keys())
        apply_svd_guarded_hive(host, base_weights, [cart], orthogonal=True)
        d = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in cart_keys}
        deltas.append(d)

    mean_delta = {k: sum(d[k] for d in deltas) / len(deltas) for k in cart_keys}
    r4 = svd_rank_k_factorize(mean_delta, rank=4)
    blob, _ = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in r4.items()}, tau=0.55)
    kb = round(len(blob) / 1024.0, 2)
    dense = {k: (A.float() @ B.float()).to(dtype) for k, (A, B) in r4.items()}
    apply_dora_weights(host, base_weights, row_norms, dense, alpha=0.65)
    drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0

    g_tot, b_tot = 0, 0
    per_arm = {}
    for arm_tup in arms:
        name, _cp, sys_p, items = arm_tup[0], arm_tup[1], arm_tup[2], arm_tup[3]
        max_t = arm_tup[4] if len(arm_tup) > 4 else 220
        g, b = eval_arm_tasks(host, tok, device, name, sys_p, items, max_t)
        g_tot += g
        b_tot += b
        per_arm[name] = {"greedy_10": g, "bo4_10": b}
    print(f"  [{cluster_name} ({kb} KB)] greedy={g_tot}/160 | bo4={b_tot}/160 | Drift={drift:+.4f}%", flush=True)
    return {"kb": kb, "greedy_160": g_tot, "bo4_160": b_tot, "drift_pct": round(drift, 4), "per_arm": per_arm}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 312: Dual-Cluster 2x62KB Super-Cartridges (32 Skills / 320 Tasks) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    n1 = len(host.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = resolve_cart_from_v47(ARMS_16[0][0], ARMS_16[0][1], device)
    cart_keys = sorted(ref_cart.keys())
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
    row_norms = compute_row_norms(base_weights)

    res_a = build_and_eval_cluster(host, tok, device, dtype, base_weights, row_norms, base_ppl, "ClusterA_C99_16", ARMS_16)
    res_b = build_and_eval_cluster(host, tok, device, dtype, base_weights, row_norms, base_ppl, "ClusterB_Multi_16", EXTRA_16)

    tot_g = res_a["greedy_160"] + res_b["greedy_160"]
    tot_b = res_a["bo4_160"] + res_b["bo4_160"]
    tot_kb = round(res_a["kb"] + res_b["kb"], 2)
    max_drift = max(res_a["drift_pct"], res_b["drift_pct"])
    verdict = "KEEP" if (tot_b >= 264 and max_drift <= 0.15) else "KILL"

    out = {
        "wave": "wave312_dual_cluster_32skill_super_cart",
        "total_kb": tot_kb,
        "kb_per_skill": round(tot_kb / 32.0, 2),
        "total_greedy_320": tot_g,
        "total_bo4_320": tot_b,
        "max_core_drift_pct": max_drift,
        "cluster_a": res_a,
        "cluster_b": res_b,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave312_dual_cluster_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 312 VERDICT: {verdict} | {tot_b}/320 Bo4 ({tot_g}/320 greedy) | {tot_kb} KB ({out['kb_per_skill']} KB/skill) | MaxDrift={max_drift:+.4f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

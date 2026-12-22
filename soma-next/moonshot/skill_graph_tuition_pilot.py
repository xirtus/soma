#!/usr/bin/env python3
"""skill_graph_tuition_pilot.py — first matched-update tuition test.

The v0 adjacency probe at the v4.7 per-skill alphas found a weak mutual
positive adjacency for `queue_stack_c99 <-> dsu_graph_c99`
(queue->dsu +2/10 greedy; dsu->queue +1/10) and a stronger one for
`queue_stack_c99 <-> vec_c99` (queue->vec +3; vec->queue +1). Adjacency is not
tuition.

This pilot asks the harder question for one reciprocal pair:
does first mounting queue_stack_c99 make a fixed-budget DSU learning update
more effective on DSU_UNSEEN_10?

- Same Q4_1/O(1)-KV 1.5B host and same 8 DSU training witnesses for both arms.
- 32 steps of the same null-space DPO cartridge recipe in both arms.
- Arm N: fresh base host. Arm P: base + queue_stack v4.7 cartridge at its
  assigned v4.7 per-skill alpha (1.05).
- Evaluate greedy and Bo4 before/after at alpha {0.35, 0.65, 0.95}.

This is an exploratory one-seed pilot on the used 10-task DSU panel.  It is not
a confirmatory result; it is meant to choose whether a larger fresh-panel
teaching-transfer experiment is worth running.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_TRAIN_8, DSU_UNSEEN_10  # noqa: E402
from experiment_wave295_soma_v47_ternary_44skill import ALPHA_15_MAP  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_tasks_batched,
    harvest_with_witness_batched,
    verify_c99_fenced,
)

from skill_graph_probe_v0 import HOST_1P5B, SEED, reset_weights, resolve_cart  # noqa: E402

TARGET = "dsu_graph_c99"
PRIOR = "queue_stack_c99"
STEPS = 32
ALPHAS = (0.35, 0.65, 0.95)
PRIOR_ALPHA = ALPHA_15_MAP[PRIOR]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"=== Skill Graph Tuition Pilot: {PRIOR} -> {TARGET} | steps={STEPS} | on {torch.cuda.get_device_name(0)} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n = len(host.model.layers)
    full = {0, 4, 8, 12, 16, 20, 24, n - 1}
    for i in range(n):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full))

    carts = {s: resolve_cart(s, device) for s in (TARGET, PRIOR)}
    keys = sorted(carts[TARGET].keys())
    if set(carts[PRIOR].keys()) != set(keys):
        raise RuntimeError("key mismatch")
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in keys
    }
    row_norms = compute_row_norms(base_weights)
    target_layers = sorted({k[0] for k in keys})
    print(f"keys={len(keys)} target_layers={target_layers}", flush=True)

    # Baseline and same witness triples for both arms.
    base_g, base_bo4 = eval_tasks_batched(
        host, tok, device, DSU_SYS, DSU_UNSEEN_10, verify_c99_fenced, max_new_tokens=220
    )
    print(f"[base] dsu greedy={base_g}/10 bo4={base_bo4}/10", flush=True)
    triples, n_harvest = harvest_with_witness_batched(
        host, tok, device, DSU_SYS, DSU_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c"
    )
    print(f"[harvest] {n_harvest}/8 DSU training witnesses; triples={len(triples)} elapsed={time.time()-t0:.1f}s", flush=True)
    if not triples:
        raise RuntimeError("no positive training witnesses")

    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
    print(f"[basis] ready elapsed={time.time()-t0:.1f}s", flush=True)

    def arm_weights(use_prior: bool):
        reset_weights(host, base_weights)
        if use_prior:
            apply_svd_guarded_hive(host, base_weights, [carts[PRIOR]], orthogonal=True)
            orth = {
                k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
                for k in keys
            }
            apply_dora_weights(host, base_weights, row_norms, orth, alpha=PRIOR_ALPHA)
        cur = {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            for k in keys
        }
        return cur

    def evaluate(label: str):
        g, b = eval_tasks_batched(
            host, tok, device, DSU_SYS, DSU_UNSEEN_10, verify_c99_fenced, max_new_tokens=220
        )
        print(f"  [{label}] greedy={g}/10 bo4={b}/10 elapsed={time.time()-t0:.1f}s", flush=True)
        return {"greedy": g, "bo4": b}

    out = {
        "pilot": "skill_graph_tuition_pilot",
        "prior": PRIOR,
        "target": TARGET,
        "steps": STEPS,
        "alphas": list(ALPHAS),
        "prior_alpha": PRIOR_ALPHA,
        "seed": SEED,
        "host": HOST_1P5B,
        "harvested": n_harvest,
        "baseline": {"greedy": base_g, "bo4": base_bo4},
        "arms": {},
    }

    for arm in ("no_prior", "with_prior"):
        use_prior = arm == "with_prior"
        cond_base = arm_weights(use_prior)
        row_norms_cond = compute_row_norms(cond_base)
        zero = evaluate(f"{arm} zero-shot before training")

        torch.manual_seed(SEED)
        cand_raw = distill_nullspace_dpo_cartridge(
            host,
            tok,
            device,
            triples,
            target_layers,
            wide_basis,
            rank=4,
            steps=STEPS,
            lr=3.2e-3,
        )
        out_path = f"/tmp/skillgraph_tuition_{arm}.soma_cart"
        nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, out_path)
        fresh = load_soma_cart(out_path, device)[0]

        reset_weights(host, cond_base)
        apply_svd_guarded_hive(host, cond_base, [fresh], orthogonal=True)
        orth_learned = {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - cond_base[k]
            for k in keys
        }
        per_alpha = {}
        for alpha in ALPHAS:
            apply_dora_weights(host, cond_base, row_norms_cond, orth_learned, alpha=alpha)
            ev = evaluate(f"{arm} after {STEPS} steps alpha={alpha}")
            per_alpha[str(alpha)] = ev

        out["arms"][arm] = {
            "zero_shot_before_training": zero,
            "learned_cart_kb": round(nb / 1024.0, 2),
            "learned_crc32": f"0x{crc:08X}",
            "after_training_by_alpha": per_alpha,
        }
        print(f"[{arm}] zero={zero} after={per_alpha}", flush=True)
        reset_weights(host, base_weights)

    out["elapsed_s"] = round(time.time() - t0, 2)
    Path("/tmp/skill_graph_tuition_pilot_results.json").write_text(json.dumps(out, indent=2))
    print(f"WROTE /tmp/skill_graph_tuition_pilot_results.json elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

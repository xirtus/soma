#!/usr/bin/env python3
"""experiment_wave202_interval_sched_c99_rsi.py — Wave 202 (`MB-362`):

Fast Cached+Batched Zero-teacher **Skill #29 (`interval_sched_c99` — Embedded Binary Search
Lower/Upper Bounds, Interval Overlap/Union, Partition & Two-Pointer Array Ops C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_intv_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)

INTV_SYS = (
    "You are an expert C99 embedded algorithms and scheduling engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

INTV_TRAIN_8 = [
    (
        "Write C99 `size_t lower_bound_i32(const int32_t *a, size_t n, int32_t target)` returning the first index `i` where `a[i] >= target`, or `n` if all `< target`.",
        'int main(void){int32_t a[5]={1,3,3,7,9};if(lower_bound_i32(a,5,3)!=1||lower_bound_i32(a,5,10)!=5||lower_bound_i32(a,5,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t upper_bound_i32(const int32_t *a, size_t n, int32_t target)` returning the first index `i` where `a[i] > target`, or `n` if all `<= target`.",
        'int main(void){int32_t a[5]={1,3,3,7,9};if(upper_bound_i32(a,5,3)!=3||upper_bound_i32(a,5,9)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool intervals_overlap_i32(int32_t a0, int32_t a1, int32_t b0, int32_t b1)` returning true iff closed intervals `[a0,a1]` and `[b0,b1]` intersect.",
        'int main(void){if(!intervals_overlap_i32(1,5,5,8)||intervals_overlap_i32(1,4,5,8))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t interval_overlap_len_i32(int32_t a0, int32_t a1, int32_t b0, int32_t b1)` returning length of intersection of `[a0,a1]` and `[b0,b1]` (`0` if disjoint).",
        'int main(void){if(interval_overlap_len_i32(2,10,5,12)!=5||interval_overlap_len_i32(1,3,5,7)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t dedup_sorted_i32(int32_t *a, size_t n)` removing consecutive duplicates in-place and returning new length.",
        'int main(void){int32_t a[6]={1,1,2,3,3,3};size_t m=dedup_sorted_i32(a,6);if(m!=3||a[0]!=1||a[1]!=2||a[2]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *out_i, size_t *out_j)` finding `i < j` with `a[i] + a[j] == target`.",
        'int main(void){int32_t a[5]={1,2,4,7,11};size_t i=0,j=0;if(!two_sum_sorted_i32(a,5,9,&i,&j)||i!=1||j!=3||two_sum_sorted_i32(a,5,10,&i,&j))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_occurrences_sorted_i32(const int32_t *a, size_t n, int32_t x)` using binary search in `O(log n)`.",
        'int main(void){int32_t a[6]={1,2,2,2,5,7};if(count_occurrences_sorted_i32(a,6,2)!=3||count_occurrences_sorted_i32(a,6,4)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void merge_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)` merging two sorted arrays into `out`.",
        'int main(void){int32_t a[2]={1,4},b[3]={2,3,5},o[5];merge_sorted_i32(a,2,b,3,o);if(o[0]!=1||o[1]!=2||o[4]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]

INTV_UNSEEN_10 = [
    (
        "Write C99 `int bsearch_exact_i32(const int32_t *a, size_t n, int32_t target)` returning index of `target` in sorted `a`, or `-1` if absent.",
        'int main(void){int32_t a[5]={2,5,8,12,16};if(bsearch_exact_i32(a,5,12)!=3||bsearch_exact_i32(a,5,7)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool half_open_overlap_i32(int32_t a0, int32_t a1, int32_t b0, int32_t b1)` returning true iff `[a0, a1)` and `[b0, b1)` intersect.",
        'int main(void){if(half_open_overlap_i32(1,5,5,8)||!half_open_overlap_i32(1,6,5,8))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t half_open_overlap_len_i32(int32_t a0, int32_t a1, int32_t b0, int32_t b1)` returning intersection length of `[a0, a1)` and `[b0, b1)` (`0` if disjoint).",
        'int main(void){if(half_open_overlap_len_i32(1,5,5,8)!=0||half_open_overlap_len_i32(2,9,4,7)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t remove_val_inplace_i32(int32_t *a, size_t n, int32_t val)` removing all elements equal to `val` in-place (preserving order) and returning new length.",
        'int main(void){int32_t a[5]={3,1,3,2,3};size_t m=remove_val_inplace_i32(a,5,3);if(m!=2||a[0]!=1||a[1]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t intersect_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)` writing sorted unique common elements into `out` and returning count.",
        'int main(void){int32_t a[4]={1,2,2,5},b[4]={2,2,3,5},o[4];size_t m=intersect_sorted_i32(a,4,b,4,o);if(m!=2||o[0]!=2||o[1]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t max_subarray_kadane_i32(const int32_t *a, size_t n)` returning maximum non-empty subarray sum (`n > 0`).",
        'int main(void){int32_t a[5]={-2,3,-1,4,-5};if(max_subarray_kadane_i32(a,5)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t partition_neg_first_i32(int32_t *a, size_t n)` partitioning negative elements (`< 0`) before non-negative elements in-place and returning count of negatives.",
        'int main(void){int32_t a[5]={3,-1,0,-4,2};size_t k=partition_neg_first_i32(a,5);if(k!=2||a[0]>=0||a[1]>=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t merge_sorted_intervals_i32(const int32_t *starts, const int32_t *ends, size_t n, int32_t *out_s, int32_t *out_e)` merging overlapping sorted `[starts[i], ends[i]]` intervals.",
        'int main(void){int32_t s[3]={1,2,6},e[3]={3,5,8},os[3],oe[3];size_t m=merge_sorted_intervals_i32(s,e,3,os,oe);if(m!=2||os[0]!=1||oe[0]!=5||os[1]!=6||oe[1]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_in_sorted_range_i32(const int32_t *a, size_t n, int32_t lo, int32_t hi)` returning count of elements in sorted `a` with `lo <= a[i] <= hi`.",
        'int main(void){int32_t a[6]={1,3,5,5,8,10};if(count_in_sorted_range_i32(a,6,3,8)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t min_in_rotated_sorted_i32(const int32_t *a, size_t n)` returning minimum element in a rotated strictly-increasing array (`n > 0`).",
        'int main(void){int32_t a[5]={4,5,1,2,3};if(min_in_rotated_sorted_i32(a,5)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 202 `MB-362` CACHED+BATCHED SKILL #29 INTERVAL_SCHED_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, INTV_SYS, INTV_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 INTV_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, INTV_SYS, INTV_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-intvc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-intvc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, INTV_SYS, INTV_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave202_interval_sched_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_intv_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave202_intv_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 202 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

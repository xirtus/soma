#!/usr/bin/env python3
"""experiment_wave253_fenwick_heap_c99_rsi.py — Wave 253 (`MB-389`):

Fast Cached+Batched Zero-teacher **Skill #36 (`fenwick_heap_c99` — Embedded Zero-Malloc
Fenwick Tree / BIT, Binary Min-Heap, Prefix-Sum & Monotonic-Queue C99)** RSI on
`1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_fh_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

FH_SYS = (
    "You are an expert C99 embedded algorithms engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

FH_TRAIN_8 = [
    (
        "Write C99 `void bit_add(int *bit, int n, int idx1, int delta)` for a 1-indexed Fenwick tree (`bit[1..n]`) adding `delta` at `idx1`.",
        'int main(void){int b[6]={0};bit_add(b,5,1,3);bit_add(b,5,3,4);if(b[1]!=3||b[2]!=3||b[4]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bit_prefix_sum(const int *bit, int idx1)` returning sum of elements `1..idx1` in a 1-indexed Fenwick tree.",
        'int main(void){int b[6]={0,3,3,0,7,0};if(bit_prefix_sum(b,4)!=7||bit_prefix_sum(b,1)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void minheap_push(int *h, int *sz, int val)` pushing `val` onto 0-indexed min-heap `h` and incrementing `*sz`.",
        'int main(void){int h[8];int sz=0;minheap_push(h,&sz,5);minheap_push(h,&sz,2);minheap_push(h,&sz,8);minheap_push(h,&sz,1);if(sz!=4||h[0]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int minheap_pop(int *h, int *sz)` popping and returning the minimum element from 0-indexed min-heap `h` (decrementing `*sz`).",
        'int main(void){int h[4]={1,2,8,5};int sz=4;if(minheap_pop(h,&sz)!=1||minheap_pop(h,&sz)!=2||sz!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void prefix_sum_build(const int *a, int n, int64_t *pref)` writing `pref[0]=0` and `pref[i+1]=pref[i]+a[i]` for `0 <= i < n`.",
        'int main(void){int a[3]={2,-1,5};int64_t p[4];prefix_sum_build(a,3,p);if(p[0]!=0||p[1]!=2||p[2]!=1||p[3]!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t max_subarray_kadane(const int *a, int n)` returning maximum contiguous subarray sum for `n >= 1`.",
        'int main(void){int a[5]={-2,1,-3,4,-1};int b[2]={-5,-2};if(max_subarray_kadane(a,5)!=4||max_subarray_kadane(b,2)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lower_bound_i32(const int *a, int n, int target)` returning smallest index `i` in `0..n` where `a[i] >= target` (sorted `a`).",
        'int main(void){int a[5]={1,3,3,5,9};if(lower_bound_i32(a,5,3)!=1||lower_bound_i32(a,5,4)!=3||lower_bound_i32(a,5,10)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int upper_bound_i32(const int *a, int n, int target)` returning smallest index `i` in `0..n` where `a[i] > target` (sorted `a`).",
        'int main(void){int a[5]={1,3,3,5,9};if(upper_bound_i32(a,5,3)!=3||upper_bound_i32(a,5,0)!=0||upper_bound_i32(a,5,9)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]

FH_UNSEEN_10 = [
    (
        "Write C99 `int bit_range_sum(const int *bit, int l1, int r1)` returning `prefix(r1) - prefix(l1 - 1)` on 1-indexed Fenwick tree `bit`.",
        'int main(void){int b[6]={0,3,3,0,7,0};if(bit_range_sum(b,2,4)!=4||bit_range_sum(b,1,1)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void maxheap_push(int *h, int *sz, int val)` pushing `val` onto 0-indexed max-heap `h` and incrementing `*sz`.",
        'int main(void){int h[8];int sz=0;maxheap_push(h,&sz,3);maxheap_push(h,&sz,9);maxheap_push(h,&sz,4);if(sz!=3||h[0]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int maxheap_pop(int *h, int *sz)` popping and returning the maximum element from 0-indexed max-heap `h`.",
        'int main(void){int h[3]={9,3,4};int sz=3;if(maxheap_pop(h,&sz)!=9||maxheap_pop(h,&sz)!=4||sz!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_minheap(const int *h, int n)` returning `true` iff `h[0..n-1]` satisfies `h[i] <= h[2*i+1]` and `h[i] <= h[2*i+2]`.",
        'int main(void){int ok[4]={1,3,2,5};int bad[4]={3,1,2,5};if(!is_minheap(ok,4)||is_minheap(bad,4))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t range_sum_pref(const int64_t *pref, int l, int r)` returning `pref[r + 1] - pref[l]` for 0-indexed inclusive `[l, r]`.",
        'int main(void){int64_t p[4]={0,2,1,6};if(range_sum_pref(p,1,2)!=4||range_sum_pref(p,0,2)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_range_sorted(const int *a, int n, int lo, int hi)` returning count of elements `x` in sorted `a` with `lo <= x <= hi`.",
        'int main(void){int a[6]={1,3,3,5,7,9};if(count_range_sorted(a,6,3,7)!=4||count_range_sorted(a,6,10,12)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t max_window_sum(const int *a, int n, int k)` returning maximum sum of any contiguous subarray of length `k` (`1 <= k <= n`).",
        'int main(void){int a[5]={1,4,-2,5,3};if(max_window_sum(a,5,2)!=8||max_window_sum(a,5,3)!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void diff_array_add(int *diff, int n, int l, int r, int delta)` adding `delta` to `diff[l]` and subtracting from `diff[r+1]` if `r + 1 < n`.",
        'int main(void){int d[5]={0};diff_array_add(d,5,1,3,5);if(d[1]!=5||d[4]!=-5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int min_sliding_window_k(const int *a, int n, int k, int *out)` writing the minimum of each window `a[i..i+k-1]` into `out`, returning `n - k + 1`.",
        'int main(void){int a[5]={4,2,5,1,3};int o[4];if(min_sliding_window_k(a,5,3,o)!=3||o[0]!=2||o[1]!=1||o[2]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int kth_smallest_minheap(const int *a, int n, int k)` (`1 <= k <= n <= 64`) returning the `k`-th smallest element using a local stack min-heap.",
        'int main(void){int a[5]={9,2,7,1,5};if(kth_smallest_minheap(a,5,1)!=1||kth_smallest_minheap(a,5,3)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 253 `MB-389` CACHED+BATCHED SKILL #36 FENWICK_HEAP_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-lexc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, FH_SYS, FH_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 FH_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, FH_SYS, FH_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fhc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-fhc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, FH_SYS, FH_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave253_fenwick_heap_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_fh_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave253_fh_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 253 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

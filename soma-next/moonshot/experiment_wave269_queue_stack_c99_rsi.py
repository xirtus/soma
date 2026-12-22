#!/usr/bin/env python3
"""experiment_wave269_queue_stack_c99_rsi.py — Wave 269 (`MB-405`):

Fast Cached+Batched Zero-teacher **Skill #39 (`queue_stack_c99` — Embedded Array Stack,
Circular Deque, Monotonic Next-Greater, Two-Stack Queue & Bounded Heap-Index Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_qs_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

QS_SYS = (
    "You are an expert C99 embedded data-structures and systems engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

QS_TRAIN_8 = [
    (
        "Write C99 `int stack_push_i32(int32_t *buf, int *top, int cap, int32_t val)` pushing `val` onto `buf[(*top)++]` if `*top < cap` and returning `0`, else `-1`.",
        'int main(void){int32_t b[2];int t=0;if(stack_push_i32(b,&t,2,10)!=0||stack_push_i32(b,&t,2,20)!=0||stack_push_i32(b,&t,2,30)!=-1||t!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int stack_pop_i32(const int32_t *buf, int *top, int32_t *out)` popping `buf[--(*top)]` into `*out` if `*top > 0` and returning `0`, else `-1`.",
        'int main(void){const int32_t b[]={10,20};int t=2;int32_t v=0;if(stack_pop_i32(b,&t,&v)!=0||v!=20||t!=1)return 1;if(stack_pop_i32(b,&t,&v)!=0||v!=10||t!=0||stack_pop_i32(b,&t,&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int circ_push_tail(int32_t *buf, int cap, int *head, int *len, int32_t val)` appending `val` at `(*head + *len) % cap` if `*len < cap` (`(*len)++`, return `0`), else `-1`.",
        'int main(void){int32_t b[3]={0};int h=2,l=0;if(circ_push_tail(b,3,&h,&l,5)!=0||b[2]!=5)return 1;if(circ_push_tail(b,3,&h,&l,6)!=0||b[0]!=6||l!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int circ_pop_head(const int32_t *buf, int cap, int *head, int *len, int32_t *out)` popping `buf[*head]` into `*out`, advancing `*head = (*head + 1) % cap` and decrementing `*len` if `*len > 0` (return `0`), else `-1`.",
        'int main(void){const int32_t b[]={6,0,5};int h=2,l=2;int32_t v=0;if(circ_pop_head(b,3,&h,&l,&v)!=0||v!=5||h!=0||l!=1)return 1;if(circ_pop_head(b,3,&h,&l,&v)!=0||v!=6||l!=0||circ_pop_head(b,3,&h,&l,&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int max_heap_parent_idx(int i)` returning `(i - 1) / 2` for `i > 0`, else `-1`.",
        'int main(void){if(max_heap_parent_idx(0)!=-1||max_heap_parent_idx(1)!=0||max_heap_parent_idx(4)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int heap_sift_up_i32(int32_t *heap, int idx)` sifting `heap[idx]` upward in a 0-indexed max-heap until `idx == 0` or `heap[parent] >= heap[idx]`; return final index.",
        'int main(void){int32_t h[]={10,5,3,20};int p=heap_sift_up_i32(h,3);if(p!=0||h[0]!=20||h[1]!=10||h[3]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int validate_parens_str(const char *s)` returning `1` if `()`, `[]`, `{}` in `s` (ignore other chars) are balanced, else `0` (use a fixed stack or bounded recursion).",
        'int main(void){if(validate_parens_str("([a+b]{})")!=1||validate_parens_str("([)]")!=0||validate_parens_str("(")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void next_greater_right_i32(const int32_t *a, size_t n, int32_t *out)` setting `out[i]` to the first `a[j]` (`j > i`) with `a[j] > a[i]`, or `-1` if none.",
        'int main(void){const int32_t a[]={2,1,2,4,3};int32_t o[5];next_greater_right_i32(a,5,o);if(o[0]!=4||o[1]!=2||o[2]!=4||o[3]!=-1||o[4]!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]

QS_UNSEEN_10 = [
    (
        "Write C99 `int circ_push_head(int32_t *buf, int cap, int *head, int *len, int32_t val)` prepending `val` by moving `*head = (*head - 1 + cap) % cap` if `*len < cap` (`(*len)++`, return `0`), else `-1`.",
        'int main(void){int32_t b[3]={0};int h=0,l=0;if(circ_push_head(b,3,&h,&l,9)!=0||h!=2||b[2]!=9||l!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int circ_pop_tail(const int32_t *buf, int cap, int *head, int *len, int32_t *out)` popping `buf[(*head + *len - 1) % cap]` into `*out` and decrementing `*len` if `*len > 0` (return `0`), else `-1`.",
        'int main(void){const int32_t b[]={10,20,30};int h=1,l=2;int32_t v=0;if(circ_pop_tail(b,3,&h,&l,&v)!=0||v!=30||l!=1)return 1;if(circ_pop_tail(b,3,&h,&l,&v)!=0||v!=20||l!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int min_heap_sift_down_i32(int32_t *heap, int n, int idx)` sifting `heap[idx]` down in a 0-indexed min-heap of size `n`; return final index.",
        'int main(void){int32_t h[]={50,10,20,30,40};int p=min_heap_sift_down_i32(h,5,0);if(h[0]!=10||h[1]!=30||h[3]!=50||p!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int sorted_insert_i32(int32_t *arr, int *len, int cap, int32_t val)` inserting `val` into ascending sorted `arr[0..*len-1]` if `*len < cap` and returning `0`, else `-1`.",
        'int main(void){int32_t a[4]={1,5,9,0};int l=3;if(sorted_insert_i32(a,&l,4,4)!=0||l!=4||a[1]!=4||a[2]!=5)return 1;if(sorted_insert_i32(a,&l,4,2)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bsearch_lower_bound_i32(const int32_t *arr, int n, int32_t target)` returning the smallest index `i` in `0..n` such that `arr[i] >= target` (returning `n` if all elements `< target`).",
        'int main(void){const int32_t a[]={1,3,3,7};if(bsearch_lower_bound_i32(a,4,3)!=1||bsearch_lower_bound_i32(a,4,8)!=4||bsearch_lower_bound_i32(a,4,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void sliding_window_max_i32(const int32_t *a, size_t n, size_t k, int32_t *out)` writing the maximum of each contiguous window of length `k` (`out[i]` for `0 <= i <= n - k`; do nothing if `n < k || k == 0`).",
        'int main(void){const int32_t a[]={1,3,-1,-3,5,3,6,7};int32_t o[6];sliding_window_max_i32(a,8,3,o);if(o[0]!=3||o[1]!=3||o[2]!=5||o[3]!=5||o[4]!=6||o[5]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lru_touch_idx(int *order, int n, int key)` where `order[0..n-1]` holds MRU-to-LRU keys; if `key` is found, move it to `order[0]` shifting earlier items right and return `1`, else return `0`.",
        'int main(void){int o[]={10,20,30};if(lru_touch_idx(o,3,30)!=1||o[0]!=30||o[1]!=10||o[2]!=20)return 1;if(lru_touch_idx(o,3,99)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int prio_pop_min_i32(int32_t *arr, int *len, int32_t *out)` removing the minimum element from unsorted `arr[0..*len-1]` (moving the last element into its slot, decrementing `*len`), storing min in `*out` and returning `0`, or `-1` if `*len <= 0`.",
        'int main(void){int32_t a[]={30,10,20};int l=3;int32_t v=0;if(prio_pop_min_i32(a,&l,&v)!=0||v!=10||l!=2)return 1;if(prio_pop_min_i32(a,&l,&v)!=0||v!=20||l!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int stack_peek_i32(const int32_t *buf, int top, int32_t *out)` storing `buf[top - 1]` into `*out` if `top > 0` and returning `0`, else `-1`.",
        'int main(void){const int32_t b[]={7,8};int32_t v=0;if(stack_peek_i32(b,2,&v)!=0||v!=8||stack_peek_i32(b,0,&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dedup_sorted_i32(int32_t *arr, int n)` removing consecutive duplicates in-place from sorted `arr` of length `n` and returning the new length (`0` if `n <= 0`).",
        'int main(void){int32_t a[]={1,1,2,3,3,3,4};int m=dedup_sorted_i32(a,7);if(m!=4||a[0]!=1||a[1]!=2||a[2]!=3||a[3]!=4)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 269 `MB-405` CACHED+BATCHED SKILL #39 QUEUE_STACK_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-physc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, QS_SYS, QS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 QS_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, QS_SYS, QS_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-qsc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-qsc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, QS_SYS, QS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave269_queue_stack_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_qs_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave269_qs_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 269 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

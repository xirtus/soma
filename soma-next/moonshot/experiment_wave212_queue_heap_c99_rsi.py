#!/usr/bin/env python3
"""experiment_wave212_queue_heap_c99_rsi.py — Wave 212 (`MB-372`):

Fast Cached+Batched Zero-teacher **Skill #31 (`queue_heap_c99` — Embedded Binary
Min/Max-Heap Sift-Up/Down, Push/Pop, Heapify & Bounded Stack C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_heap_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

HEAP_SYS = (
    "You are an expert C99 embedded data-structures engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

HEAP_TRAIN_8 = [
    (
        "Write C99 `void minheap_sift_up(int32_t *h, size_t idx)` sifting element at `idx` up in a 0-indexed min-heap.",
        'int main(void){int32_t h[4]={2,5,7,1};minheap_sift_up(h,3);if(h[0]!=1||h[1]!=2||h[3]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void minheap_sift_down(int32_t *h, size_t n, size_t idx)` sifting element at `idx` down in a 0-indexed min-heap of size `n`.",
        'int main(void){int32_t h[4]={9,2,3,5};minheap_sift_down(h,4,0);if(h[0]!=2||h[1]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool minheap_push(int32_t *h, size_t *n, size_t cap, int32_t val)` pushing `val` into 0-indexed min-heap (return false if `*n >= cap`).",
        'int main(void){int32_t h[4];size_t n=0;minheap_push(h,&n,4,5);minheap_push(h,&n,4,2);minheap_push(h,&n,4,8);if(n!=3||h[0]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool minheap_pop(int32_t *h, size_t *n, int32_t *out)` popping minimum into `*out` and restoring min-heap (`false` if `*n == 0`).",
        'int main(void){int32_t h[4]={2,5,8,9},v=0;size_t n=4;if(!minheap_pop(h,&n,&v)||v!=2||n!=3||h[0]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_minheap_i32(const int32_t *h, size_t n)` returning true iff `h[0..n-1]` satisfies the 0-indexed min-heap property.",
        'int main(void){int32_t a[4]={1,3,2,5},b[4]={4,2,5,6};if(!is_minheap_i32(a,4)||is_minheap_i32(b,4))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool stack_push_i32(int32_t *st, size_t *sp, size_t cap, int32_t val)` pushing onto stack (`false` if full).",
        'int main(void){int32_t s[2];size_t sp=0;if(!stack_push_i32(s,&sp,2,10)||!stack_push_i32(s,&sp,2,20)||stack_push_i32(s,&sp,2,30)||sp!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool stack_pop_i32(const int32_t *st, size_t *sp, int32_t *out)` popping top element (`false` if `*sp == 0`).",
        'int main(void){int32_t s[2]={10,20},v=0;size_t sp=2;if(!stack_pop_i32(s,&sp,&v)||v!=20||sp!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void minheap_build(int32_t *h, size_t n)` building a 0-indexed min-heap in-place in `O(n)`.",
        'int main(void){int32_t h[5]={9,4,7,1,3};minheap_build(h,5);if(h[0]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]

HEAP_UNSEEN_10 = [
    (
        "Write C99 `void maxheap_sift_up(int32_t *h, size_t idx)` sifting element at `idx` up in a 0-indexed max-heap.",
        'int main(void){int32_t h[4]={9,5,3,12};maxheap_sift_up(h,3);if(h[0]!=12||h[1]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void maxheap_sift_down(int32_t *h, size_t n, size_t idx)` sifting element at `idx` down in a 0-indexed max-heap of size `n`.",
        'int main(void){int32_t h[4]={1,9,7,5};maxheap_sift_down(h,4,0);if(h[0]!=9||h[1]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool maxheap_push(int32_t *h, size_t *n, size_t cap, int32_t val)` pushing `val` into 0-indexed max-heap (`false` if full).",
        'int main(void){int32_t h[4];size_t n=0;maxheap_push(h,&n,4,3);maxheap_push(h,&n,4,10);maxheap_push(h,&n,4,5);if(n!=3||h[0]!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool maxheap_pop(int32_t *h, size_t *n, int32_t *out)` popping maximum into `*out` and restoring max-heap (`false` if empty).",
        'int main(void){int32_t h[4]={10,5,3,1},v=0;size_t n=4;if(!maxheap_pop(h,&n,&v)||v!=10||n!=3||h[0]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_maxheap_i32(const int32_t *h, size_t n)` returning true iff `h[0..n-1]` satisfies the 0-indexed max-heap property.",
        'int main(void){int32_t a[4]={9,5,7,2},b[4]={5,9,2,1};if(!is_maxheap_i32(a,4)||is_maxheap_i32(b,4))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void maxheap_build(int32_t *h, size_t n)` building a 0-indexed max-heap in-place.",
        'int main(void){int32_t h[5]={1,4,2,9,3};maxheap_build(h,5);if(h[0]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool minheap_replace_top(int32_t *h, size_t n, int32_t new_val, int32_t *old_top)` replacing `h[0]` with `new_val` and sifting down (`false` if `n == 0`).",
        'int main(void){int32_t h[4]={1,3,5,8},old=0;if(!minheap_replace_top(h,4,4,&old)||old!=1||h[0]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t heap_parent(size_t idx)` returning `(idx - 1) / 2` for `idx > 0` (`0` for `idx == 0`).",
        'int main(void){if(heap_parent(0)!=0||heap_parent(1)!=0||heap_parent(4)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool deque_push_front_i32(int32_t *buf, size_t cap, size_t *head, size_t *count, int32_t val)` pushing to circular deque front (`*head = (*head + cap - 1) % cap`, `false` if full).",
        'int main(void){int32_t b[4]={0};size_t h=0,c=0;if(!deque_push_front_i32(b,4,&h,&c,42)||h!=3||c!=1||b[3]!=42)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool stack_peek_i32(const int32_t *st, size_t sp, int32_t *out)` reading `st[sp - 1]` without modifying `sp` (`false` if `sp == 0`).",
        'int main(void){int32_t s[2]={10,20},v=0;if(!stack_peek_i32(s,2,&v)||v!=20||stack_peek_i32(s,0,&v))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 212 `MB-372` CACHED+BATCHED SKILL #31 QUEUE_HEAP_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, HEAP_SYS, HEAP_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 HEAP_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, HEAP_SYS, HEAP_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-heapc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-heapc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, HEAP_SYS, HEAP_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave212_queue_heap_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_heap_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave212_heap_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 212 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

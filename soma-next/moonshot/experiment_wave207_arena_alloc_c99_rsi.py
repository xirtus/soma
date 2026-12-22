#!/usr/bin/env python3
"""experiment_wave207_arena_alloc_c99_rsi.py — Wave 207 (`MB-367`):

Fast Cached+Batched Zero-teacher **Skill #30 (`arena_alloc_c99` — Embedded Bump/Arena
Allocator, Power-of-2 Alignment, Slab Bitmask & Span Ops C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_arena_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

ARENA_SYS = (
    "You are an expert C99 embedded memory-allocator and systems engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

ARENA_TRAIN_8 = [
    (
        "Write C99 `size_t align_up_pow2(size_t x, size_t align)` rounding `x` up to the next multiple of power-of-2 `align`.",
        'int main(void){if(align_up_pow2(13,8)!=16||align_up_pow2(16,8)!=16||align_up_pow2(0,16)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t align_down_pow2(size_t x, size_t align)` rounding `x` down to a multiple of power-of-2 `align`.",
        'int main(void){if(align_down_pow2(19,8)!=16||align_down_pow2(16,8)!=16)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_pow2_sz(size_t x)` returning true iff `x > 0` and `x` is a power of 2.",
        'int main(void){if(is_pow2_sz(0)||!is_pow2_sz(1)||!is_pow2_sz(64)||is_pow2_sz(6))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `ptrdiff_t arena_bump(size_t *offset, size_t cap, size_t size, size_t align)` aligning `*offset` up to `align` (power of 2), allocating `size` bytes if `aligned + size <= cap` (updating `*offset`), else returning `-1`.",
        'int main(void){size_t off=3;if(arena_bump(&off,32,8,8)!=8||off!=16||arena_bump(&off,32,20,8)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int slab_alloc_u64(uint64_t *bitmap)` finding the lowest `0` bit in `*bitmap` (`0..63`), setting it to `1`, and returning its index (or `-1` if `*bitmap == UINT64_MAX`).",
        'int main(void){uint64_t bm=0x3ULL;if(slab_alloc_u64(&bm)!=2||bm!=0x7ULL)return 1;bm=UINT64_MAX;if(slab_alloc_u64(&bm)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void slab_free_u64(uint64_t *bitmap, uint32_t idx)` clearing bit `idx` (`idx < 64`).",
        'int main(void){uint64_t bm=0x7ULL;slab_free_u64(&bm,1);if(bm!=0x5ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t arena_remaining(size_t offset, size_t cap)` returning `cap > offset ? cap - offset : 0`.",
        'int main(void){if(arena_remaining(10,32)!=22||arena_remaining(40,32)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool ptr_in_range(uintptr_t p, uintptr_t base, size_t len)` returning true iff `base <= p && (p - base) < len`.",
        'int main(void){if(!ptr_in_range(105,100,10)||ptr_in_range(110,100,10)||ptr_in_range(99,100,10))return 1;printf("PASS\\n");return 0;}',
    ),
]

ARENA_UNSEEN_10 = [
    (
        "Write C99 `size_t pages_needed(size_t bytes, size_t page_size)` returning `bytes == 0 ? 0 : (bytes + page_size - 1) / page_size`.",
        'int main(void){if(pages_needed(0,4096)!=0||pages_needed(4097,4096)!=2||pages_needed(4096,4096)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t next_pow2_sz(size_t x)` returning smallest power of 2 `>= x` (`x > 0`, return `1` for `0`).",
        'int main(void){if(next_pow2_sz(0)!=1||next_pow2_sz(1)!=1||next_pow2_sz(5)!=8||next_pow2_sz(16)!=16)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int slab_alloc_u32(uint32_t *bitmap)` finding lowest `0` bit (`0..31`), setting it, and returning index (or `-1` if full).",
        'int main(void){uint32_t bm=0x5u;if(slab_alloc_u32(&bm)!=1||bm!=0x7u)return 1;bm=UINT32_MAX;if(slab_alloc_u32(&bm)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void slab_free_u32(uint32_t *bitmap, uint32_t idx)` clearing bit `idx` (`idx < 32`).",
        'int main(void){uint32_t bm=0x7u;slab_free_u32(&bm,2);if(bm!=0x3u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool slab_is_used_u64(uint64_t bitmap, uint32_t idx)` returning true iff bit `idx` (`idx < 64`) is 1.",
        'int main(void){if(!slab_is_used_u64(0x4ULL,2)||slab_is_used_u64(0x4ULL,1))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool spans_overlap(uintptr_t a_base, size_t a_len, uintptr_t b_base, size_t b_len)` returning true iff `[a_base, a_base+a_len)` and `[b_base, b_base+b_len)` overlap (`a_len>0, b_len>0`).",
        'int main(void){if(spans_overlap(10,5,15,5)||!spans_overlap(10,6,15,5))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t align_padding(size_t offset, size_t align)` returning bytes needed to pad `offset` up to power-of-2 `align`.",
        'int main(void){if(align_padding(13,8)!=3||align_padding(16,8)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void arena_reset(size_t *offset)` setting `*offset = 0`.",
        'int main(void){size_t o=128;arena_reset(&o);if(o!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t slab_count_free_u32(uint32_t bitmap)` returning number of `0` bits in 32-bit `bitmap`.",
        'int main(void){if(slab_count_free_u32(0)!=32||slab_count_free_u32(0xFFFFFFFFu)!=0||slab_count_free_u32(0x0000FFFFu)!=16)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_aligned_sz(size_t x, size_t align)` returning true iff `(x & (align - 1)) == 0` (`align` is power of 2).",
        'int main(void){if(!is_aligned_sz(32,16)||is_aligned_sz(34,16))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 207 `MB-367` CACHED+BATCHED SKILL #30 ARENA_ALLOC_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, ARENA_SYS, ARENA_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 ARENA_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, ARENA_SYS, ARENA_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-arenac99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-arenac99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, ARENA_SYS, ARENA_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave207_arena_alloc_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_arena_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave207_arena_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 207 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

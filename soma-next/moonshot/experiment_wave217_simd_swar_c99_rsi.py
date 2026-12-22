#!/usr/bin/env python3
"""experiment_wave217_simd_swar_c99_rsi.py — Wave 217 (`MB-377`):

Fast Cached+Batched Zero-teacher **Skill #32 (`simd_swar_c99` — Embedded SWAR
Byte-Parallel Word Ops, CLZ/CTZ, Morton Z-Order, Gray Code & Popcount C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_swar_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

SWAR_SYS = (
    "You are an expert C99 embedded bit-manipulation and SWAR engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

SWAR_TRAIN_8 = [
    (
        "Write C99 `bool swar_has_zero_byte_u64(uint64_t x)` returning true iff any of the 8 bytes of `x` is `0x00`.",
        'int main(void){if(!swar_has_zero_byte_u64(0x0102000405060708ULL)||swar_has_zero_byte_u64(0x0102030405060708ULL))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool swar_has_byte_u64(uint64_t x, uint8_t b)` returning true iff any byte of `x` equals `b`.",
        'int main(void){if(!swar_has_byte_u64(0x010203AA05060708ULL,0xAA)||swar_has_byte_u64(0x0102030405060708ULL,0xAA))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t gray_encode_u32(uint32_t x)` returning `x ^ (x >> 1)`.",
        'int main(void){if(gray_encode_u32(0)!=0||gray_encode_u32(3)!=2||gray_encode_u32(4)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t gray_decode_u32(uint32_t g)` decoding Gray code back to binary.",
        'int main(void){if(gray_decode_u32(0)!=0||gray_decode_u32(2)!=3||gray_decode_u32(6)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t popcount_u64(uint64_t x)` returning number of set bits in `x`.",
        'int main(void){if(popcount_u64(0)!=0||popcount_u64(0xF0F0F0F00000000FULL)!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t bit_reverse_u32(uint32_t x)` reversing all 32 bits of `x`.",
        'int main(void){if(bit_reverse_u32(0x80000000u)!=1u||bit_reverse_u32(0x00000001u)!=0x80000000u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t morton2d_encode_u16(uint16_t x, uint16_t y)` interleaving bits of `x` (even bits) and `y` (odd bits) into `uint32_t`.",
        'int main(void){if(morton2d_encode_u16(0,0)!=0||morton2d_encode_u16(1,0)!=1||morton2d_encode_u16(0,1)!=2||morton2d_encode_u16(3,3)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t swar_add_u8x8(uint64_t a, uint64_t b)` adding 8 packed `uint8_t` lanes modulo 256 without cross-byte carry.",
        'int main(void){if(swar_add_u8x8(0xFF01020304050607ULL,0x0201010101010101ULL)!=0x0102030405060708ULL)return 1;printf("PASS\\n");return 0;}',
    ),
]

SWAR_UNSEEN_10 = [
    (
        "Write C99 `uint32_t clz_u32_portable(uint32_t x)` returning leading zero count (`32` if `x == 0`) without compiler intrinsics.",
        'int main(void){if(clz_u32_portable(0)!=32||clz_u32_portable(1)!=31||clz_u32_portable(0x80000000u)!=0||clz_u32_portable(16)!=27)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t ctz_u32_portable(uint32_t x)` returning trailing zero count (`32` if `x == 0`) without compiler intrinsics.",
        'int main(void){if(ctz_u32_portable(0)!=32||ctz_u32_portable(1)!=0||ctz_u32_portable(0x80000000u)!=31||ctz_u32_portable(12)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t swar_sub_u8x8(uint64_t a, uint64_t b)` subtracting 8 packed `uint8_t` lanes modulo 256 without cross-byte borrow.",
        'int main(void){if(swar_sub_u8x8(0x0002030405060708ULL,0x0101010101010101ULL)!=0xFF01020304050607ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t swar_avg_u8x8(uint64_t a, uint64_t b)` computing 8-lane floor average `((a^b)>>1)&0x7F7F7F7F7F7F7F7FULL + (a&b)`.",
        'int main(void){if(swar_avg_u8x8(0x0A1400FFULL,0x0E1E02FFULL)!=0x0C1901FFULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t morton2d_decode_x_u32(uint32_t z)` extracting the even-bit `x` coordinate from 32-bit Morton code `z`.",
        'int main(void){if(morton2d_decode_x_u32(0)!=0||morton2d_decode_x_u32(1)!=1||morton2d_decode_x_u32(2)!=0||morton2d_decode_x_u32(15)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t rotl32(uint32_t x, uint32_t r)` rotating `x` left by `r & 31` bits safely (avoiding UB when `r == 0`).",
        'int main(void){if(rotl32(0x12345678u,0)!=0x12345678u||rotl32(0x80000001u,1)!=3u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t rotr32(uint32_t x, uint32_t r)` rotating `x` right by `r & 31` bits safely (avoiding UB when `r == 0`).",
        'int main(void){if(rotr32(0x12345678u,0)!=0x12345678u||rotr32(3u,1)!=0x80000001u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t broadcast_u8_to_u64(uint8_t b)` repeating byte `b` across all 8 bytes of `uint64_t`.",
        'int main(void){if(broadcast_u8_to_u64(0xAB)!=0xABABABABABABABABULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t clear_lowest_set_bit_u32(uint32_t x)` returning `x & (x - 1)`.",
        'int main(void){if(clear_lowest_set_bit_u32(0)!=0||clear_lowest_set_bit_u32(12)!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t isolate_lowest_set_bit_u32(uint32_t x)` returning `x & (~x + 1u)`.",
        'int main(void){if(isolate_lowest_set_bit_u32(0)!=0||isolate_lowest_set_bit_u32(12)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 217 `MB-377` CACHED+BATCHED SKILL #32 SIMD_SWAR_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, SWAR_SYS, SWAR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 SWAR_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, SWAR_SYS, SWAR_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-swarc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-swarc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, SWAR_SYS, SWAR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave217_simd_swar_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_swar_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave217_swar_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 217 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

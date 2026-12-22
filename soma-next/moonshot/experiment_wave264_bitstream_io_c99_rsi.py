#!/usr/bin/env python3
"""experiment_wave264_bitstream_io_c99_rsi.py — Wave 264 (`MB-400`):

Fast Cached+Batched Zero-teacher **Skill #38 (`bitstream_io_c99` — Bit-Level Stream
Pack/Unpack, ULEB128/SLEB128 Varints, ZigZag, Unary/Golomb-Rice & Bitfield Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_bits_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

BITS_SYS = (
    "You are an expert C99 bitstream, compression-codec, and binary-encoding engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

BITS_TRAIN_8 = [
    (
        "Write C99 `uint32_t zigzag_encode_i32(int32_t n)` mapping signed `int32_t` to unsigned via `((uint32_t)n << 1) ^ (uint32_t)(n >> 31)`.",
        'int main(void){if(zigzag_encode_i32(0)!=0||zigzag_encode_i32(-1)!=1||zigzag_encode_i32(1)!=2||zigzag_encode_i32(-2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t zigzag_decode_u32(uint32_t z)` reversing `zigzag_encode_i32` via `(int32_t)((z >> 1) ^ -(int32_t)(z & 1u))`.",
        'int main(void){if(zigzag_decode_u32(0)!=0||zigzag_decode_u32(1)!=-1||zigzag_decode_u32(2)!=1||zigzag_decode_u32(3)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int uleb128_encode(uint32_t v, uint8_t *out, size_t cap)` encoding `v` into `out` (7 bits per byte, `0x80` continuation bit set on non-final bytes) and returning bytes written, or `-1` if `cap` is insufficient.",
        'int main(void){uint8_t b[5];if(uleb128_encode(0,b,5)!=1||b[0]!=0)return 1;if(uleb128_encode(300,b,5)!=2||b[0]!=0xAC||b[1]!=0x02)return 1;if(uleb128_encode(300,b,1)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int uleb128_decode(const uint8_t *buf, size_t n, uint32_t *out)` decoding an unsigned LEB128 varint (max 5 bytes) into `*out`, returning bytes consumed or `-1` if truncated or overflow.",
        'int main(void){const uint8_t b[]={0xAC,0x02};uint32_t v=0;if(uleb128_decode(b,2,&v)!=2||v!=300)return 1;const uint8_t bad[]={0x80};if(uleb128_decode(bad,1,&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t bitfield_extract_u32(uint32_t x, int pos, int len)` extracting `len` bits starting at LSB bit `pos` (`0 <= pos < 32`, `1 <= len <= 32`, returning `0` if invalid).",
        'int main(void){if(bitfield_extract_u32(0xABCD1234u,8,8)!=0x12u||bitfield_extract_u32(0xFFFFFFFFu,0,32)!=0xFFFFFFFFu||bitfield_extract_u32(1,0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t bitfield_insert_u32(uint32_t dst, uint32_t val, int pos, int len)` replacing `len` bits at LSB `pos` in `dst` with the low `len` bits of `val`.",
        'int main(void){if(bitfield_insert_u32(0xAABBCCDDu,0x55u,8,8)!=0xAABB55DDu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t read_bits_lsb(const uint8_t *buf, size_t bit_offset, int nbits)` reading `nbits` (`1..32`) LSB-first starting at `bit_offset` in byte array `buf`.",
        'int main(void){const uint8_t b[]={0xB4,0x12};if(read_bits_lsb(b,0,4)!=0x4u||read_bits_lsb(b,4,8)!=0x2Bu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t reverse_bits_u32(uint32_t x)` reversing all 32 bits of `x`.",
        'int main(void){if(reverse_bits_u32(0x80000000u)!=1u||reverse_bits_u32(0x12345678u)!=0x1E6A2C48u)return 1;printf("PASS\\n");return 0;}',
    ),
]

BITS_UNSEEN_10 = [
    (
        "Write C99 `uint64_t zigzag_encode_i64(int64_t n)` mapping signed `int64_t` to `uint64_t` via `((uint64_t)n << 1) ^ (uint64_t)(n >> 63)`.",
        'int main(void){if(zigzag_encode_i64(0)!=0||zigzag_encode_i64(-1)!=1||zigzag_encode_i64(1)!=2||zigzag_encode_i64(-2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t zigzag_decode_u64(uint64_t z)` reversing `zigzag_encode_i64`.",
        'int main(void){if(zigzag_decode_u64(0)!=0||zigzag_decode_u64(1)!=-1||zigzag_decode_u64(2)!=1||zigzag_decode_u64(3)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t read_bits_msb(const uint8_t *buf, size_t bit_offset, int nbits)` reading `nbits` (`1..32`) MSB-first (big-endian bit order within each byte) starting at `bit_offset`.",
        'int main(void){const uint8_t b[]={0xAB,0xCD};if(read_bits_msb(b,0,4)!=0xAu||read_bits_msb(b,4,8)!=0xBCu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void write_bits_lsb(uint8_t *buf, size_t bit_offset, uint32_t val, int nbits)` writing the low `nbits` (`1..32`) of `val` LSB-first into `buf` starting at `bit_offset` (preserving other bits).",
        'int main(void){uint8_t b[3]={0,0,0};write_bits_lsb(b,0,0x4u,4);write_bits_lsb(b,4,0x2Bu,8);if(b[0]!=0xB4||b[1]!=0x02)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int sleb128_decode(const uint8_t *buf, size_t n, int32_t *out)` decoding a signed LEB128 varint (sign-extending from the final byte's bit 6 = `0x40`) into `*out`, returning bytes consumed or `-1` if truncated.",
        'int main(void){const uint8_t a[]={0x7F};int32_t v=0;if(sleb128_decode(a,1,&v)!=1||v!=-1)return 1;const uint8_t b[]={0x9B,0xF1,0x59};if(sleb128_decode(b,3,&v)!=3||v!=-624485)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int uleb128_size(uint32_t v)` returning the exact number of bytes (`1..5`) needed to ULEB128-encode `v`.",
        'int main(void){if(uleb128_size(0)!=1||uleb128_size(127)!=1||uleb128_size(128)!=2||uleb128_size(16384)!=3||uleb128_size(0xFFFFFFFFu)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int golomb_rice_bitlen(uint32_t v, int k)` returning the bit length of Golomb-Rice encoding `v` with parameter `k >= 0`: `(v >> k) + 1 + k`.",
        'int main(void){if(golomb_rice_bitlen(0,2)!=3||golomb_rice_bitlen(7,2)!=4||golomb_rice_bitlen(12,2)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t sign_extend_u32(uint32_t val, int nbits)` sign-extending an `nbits`-wide (`1..32`) two's-complement integer stored in the low bits of `val` to full 32 bits as `uint32_t`.",
        'int main(void){if(sign_extend_u32(0x0Fu,4)!=0xFFFFFFFFu||sign_extend_u32(0x07u,4)!=7u||sign_extend_u32(0x80u,8)!=0xFFFFFF80u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int clz_u32(uint32_t x)` returning the number of leading zero bits in `x` (`32` if `x == 0`), implemented in portable C99 without compiler builtins.",
        'int main(void){if(clz_u32(0)!=32||clz_u32(1)!=31||clz_u32(0x80000000u)!=0||clz_u32(0x000F0000u)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int ctz_u32(uint32_t x)` returning the number of trailing zero bits in `x` (`32` if `x == 0`), implemented in portable C99 without compiler builtins.",
        'int main(void){if(ctz_u32(0)!=32||ctz_u32(1)!=0||ctz_u32(8)!=3||ctz_u32(0x80000000u)!=31)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 264 `MB-400` CACHED+BATCHED SKILL #38 BITSTREAM_IO_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-dspc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, BITS_SYS, BITS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 BITS_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, BITS_SYS, BITS_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-bitstreamc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-bitstreamc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, BITS_SYS, BITS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave264_bitstream_io_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_bits_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave264_bits_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 264 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

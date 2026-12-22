#!/usr/bin/env python3
"""experiment_wave199_endian_pack_c99_rsi.py — Wave 199 (`MB-359`):

Fast Cached+Batched Zero-teacher **Skill #28 (`endian_pack_c99` — Embedded Endianness Swap,
Unaligned LE/BE Load/Store, ZigZag & ULEB128 Varint Codec C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_end_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

END_SYS = (
    "You are an expert C99 embedded serialization and wire-codec engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

END_TRAIN_8 = [
    (
        "Write C99 `uint32_t load_le32(const uint8_t p[4])` reading 4 little-endian bytes into a `uint32_t` without unaligned pointer casts.",
        'int main(void){uint8_t b[4]={0x78,0x56,0x34,0x12};if(load_le32(b)!=0x12345678u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void store_be32(uint8_t p[4], uint32_t v)` writing `v` in big-endian byte order.",
        'int main(void){uint8_t b[4];store_be32(b,0x12345678u);if(b[0]!=0x12||b[1]!=0x34||b[2]!=0x56||b[3]!=0x78)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t bswap16(uint16_t x)` swapping the two bytes of `x`.",
        'int main(void){if(bswap16(0x1234u)!=0x3412u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t zigzag_enc32(int32_t x)` computing `((uint32_t)x << 1) ^ (uint32_t)(x >> 31)`.",
        'int main(void){if(zigzag_enc32(0)!=0||zigzag_enc32(-1)!=1||zigzag_enc32(1)!=2||zigzag_enc32(-2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t zigzag_dec32(uint32_t u)` decoding ZigZag back to `int32_t`: `(int32_t)((u >> 1) ^ -(int32_t)(u & 1u))`.",
        'int main(void){if(zigzag_dec32(0)!=0||zigzag_dec32(1)!=-1||zigzag_dec32(2)!=1||zigzag_dec32(3)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t uleb128_encode(uint32_t v, uint8_t *out)` encoding `v` in ULEB128 into `out` and returning bytes written.",
        'int main(void){uint8_t o[8];if(uleb128_encode(0,o)!=1||o[0]!=0||uleb128_encode(300,o)!=2||o[0]!=0xAC||o[1]!=0x02)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t load_le64(const uint8_t p[8])` reading 8 little-endian bytes into `uint64_t`.",
        'int main(void){uint8_t b[8]={1,0,0,0,0,0,0,0x80};if(load_le64(b)!=0x8000000000000001ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void store_le16(uint8_t p[2], uint16_t v)` writing `v` in little-endian byte order.",
        'int main(void){uint8_t b[2];store_le16(b,0xABCDu);if(b[0]!=0xCD||b[1]!=0xAB)return 1;printf("PASS\\n");return 0;}',
    ),
]

END_UNSEEN_10 = [
    (
        "Write C99 `uint32_t load_be32(const uint8_t p[4])` reading 4 big-endian bytes into `uint32_t`.",
        'int main(void){uint8_t b[4]={0x12,0x34,0x56,0x78};if(load_be32(b)!=0x12345678u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void store_le32(uint8_t p[4], uint32_t v)` writing `v` in little-endian byte order.",
        'int main(void){uint8_t b[4];store_le32(b,0x12345678u);if(b[0]!=0x78||b[1]!=0x56||b[2]!=0x34||b[3]!=0x12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t bswap32(uint32_t x)` reversing the 4 bytes of `x`.",
        'int main(void){if(bswap32(0x12345678u)!=0x78563412u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t load_be16(const uint8_t p[2])` reading 2 big-endian bytes into `uint16_t`.",
        'int main(void){uint8_t b[2]={0xAB,0xCD};if(load_be16(b)!=0xABCDu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void store_be16(uint8_t p[2], uint16_t v)` writing `v` in big-endian byte order.",
        'int main(void){uint8_t b[2];store_be16(b,0xABCDu);if(b[0]!=0xAB||b[1]!=0xCD)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t load_be64(const uint8_t p[8])` reading 8 big-endian bytes into `uint64_t`.",
        'int main(void){uint8_t b[8]={0x80,0,0,0,0,0,0,1};if(load_be64(b)!=0x8000000000000001ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void store_le64(uint8_t p[8], uint64_t v)` writing `v` in little-endian byte order.",
        'int main(void){uint8_t b[8];store_le64(b,0x0102030405060708ULL);if(b[0]!=8||b[7]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t uleb128_decode(const uint8_t *in, size_t n, uint32_t *out)` decoding one ULEB128 varint (up to 5 bytes); return bytes consumed or 0 if truncated/overflow.",
        'int main(void){uint8_t b[2]={0xAC,0x02};uint32_t v=0;if(uleb128_decode(b,2,&v)!=2||v!=300||uleb128_decode(b,1,&v)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t zigzag_enc64(int64_t x)` computing `((uint64_t)x << 1) ^ (uint64_t)(x >> 63)`.",
        'int main(void){if(zigzag_enc64(-1)!=1||zigzag_enc64(1)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t pack_rgb565(uint8_t r, uint8_t g, uint8_t b)` packing 8-bit RGB into 16-bit `((r>>3)<<11) | ((g>>2)<<5) | (b>>3)`.",
        'int main(void){if(pack_rgb565(255,255,255)!=0xFFFFu||pack_rgb565(255,0,0)!=0xF800u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 199 `MB-359` CACHED+BATCHED SKILL #28 ENDIAN_PACK_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, END_SYS, END_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 END_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, END_SYS, END_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-endc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-endc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, END_SYS, END_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave199_endian_pack_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_end_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave199_end_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 199 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

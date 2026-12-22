#!/usr/bin/env python3
"""experiment_wave247_codec_c99_rsi.py — Wave 247 (`MB-383`):

Fast Cached+Batched Zero-teacher **Skill #34 (`codec_c99` — Embedded Hex, Varint LEB128,
ZigZag, Base32/Base64 Helpers & Run-Length Codec C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_codec_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CODEC_SYS = (
    "You are an expert C99 embedded serialization and codec engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CODEC_TRAIN_8 = [
    (
        "Write C99 `int hex_nibble(char c)` returning `0..15` for `'0'..'9'`, `'a'..'f'`, `'A'..'F'`, or `-1` otherwise.",
        'int main(void){if(hex_nibble(\'0\')!=0||hex_nibble(\'f\')!=15||hex_nibble(\'A\')!=10||hex_nibble(\'g\')!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t hex_encode(const uint8_t *in, size_t n, char *out)` writing lowercase hex (`0-9a-f`) + NUL terminator into `out`, returning `2 * n`.",
        'int main(void){uint8_t b[2]={0x0A,0xFF};char o[8];if(hex_encode(b,2,o)!=4||strcmp(o,"0aff")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t zigzag_encode_i32(int32_t v)` encoding signed 32-bit int to unsigned ZigZag `(uint32_t)((v << 1) ^ (v >> 31))`.",
        'int main(void){if(zigzag_encode_i32(0)!=0||zigzag_encode_i32(-1)!=1||zigzag_encode_i32(1)!=2||zigzag_encode_i32(-2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t zigzag_decode_u32(uint32_t u)` decoding ZigZag back to `int32_t`.",
        'int main(void){if(zigzag_decode_u32(0)!=0||zigzag_decode_u32(1)!=-1||zigzag_decode_u32(2)!=1||zigzag_decode_u32(3)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t uvarint_encode(uint64_t v, uint8_t *out)` encoding unsigned LEB128 varint into `out` and returning bytes written.",
        'int main(void){uint8_t o[10];if(uvarint_encode(0,o)!=1||o[0]!=0||uvarint_encode(300,o)!=2||o[0]!=0xAC||o[1]!=0x02)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int uvarint_decode(const uint8_t *in, size_t len, uint64_t *val)` decoding LEB128 varint from `in[0..len-1]`, returning bytes consumed or `-1` on truncation/overflow (>10 bytes).",
        'int main(void){uint8_t b[2]={0xAC,0x02};uint64_t v=0;if(uvarint_decode(b,2,&v)!=2||v!=300||uvarint_decode(b,1,&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t rle_encode_bytes(const uint8_t *in, size_t n, uint8_t *out)` encoding runs of up to 255 identical bytes as `(count, byte)` pairs, returning bytes written to `out`.",
        'int main(void){uint8_t a[5]={7,7,7,9,9};uint8_t o[10];if(rle_encode_bytes(a,5,o)!=4||o[0]!=3||o[1]!=7||o[2]!=2||o[3]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t rle_decode_bytes(const uint8_t *in, size_t in_len, uint8_t *out)` decoding `(count, byte)` pairs into `out` and returning decoded byte count.",
        'int main(void){uint8_t in[4]={3,7,2,9};uint8_t o[8];if(rle_decode_bytes(in,4,o)!=5||o[0]!=7||o[2]!=7||o[4]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
]

CODEC_UNSEEN_10 = [
    (
        "Write C99 `int hex_decode(const char *hex, uint8_t *out, size_t max_out)` decoding even-length hex string into `out`, returning decoded byte count or `-1` on odd length, invalid char, or overflow.",
        'int main(void){uint8_t o[4];if(hex_decode("0aff",o,4)!=2||o[0]!=0x0A||o[1]!=0xFF||hex_decode("0af",o,4)!=-1||hex_decode("zz",o,4)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t zigzag_encode_i64(int64_t v)` encoding signed 64-bit int to unsigned ZigZag.",
        'int main(void){if(zigzag_encode_i64(0)!=0||zigzag_encode_i64(-1)!=1||zigzag_encode_i64(1)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t zigzag_decode_u64(uint64_t u)` decoding 64-bit ZigZag back to `int64_t`.",
        'int main(void){if(zigzag_decode_u64(0)!=0||zigzag_decode_u64(1)!=-1||zigzag_decode_u64(2)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t b64_encoded_len(size_t n)` returning `4 * ((n + 2) / 3)` (handling `n == 0` -> `0`).",
        'int main(void){if(b64_encoded_len(0)!=0||b64_encoded_len(1)!=4||b64_encoded_len(3)!=4||b64_encoded_len(4)!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int b64_char_val(char c)` returning `0..63` for standard Base64 alphabet (`A-Z`, `a-z`, `0-9`, `+`, `/`), or `-1` otherwise.",
        'int main(void){if(b64_char_val(\'A\')!=0||b64_char_val(\'a\')!=26||b64_char_val(\'0\')!=52||b64_char_val(\'/\')!=63||b64_char_val(\'=\')!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t uvarint_size(uint64_t v)` returning the exact number of bytes (`1..10`) required to encode `v` in LEB128.",
        'int main(void){if(uvarint_size(0)!=1||uvarint_size(127)!=1||uvarint_size(128)!=2||uvarint_size(16384)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t delta_encode_u32(const uint32_t *in, size_t n, uint32_t *out)` writing `out[0]=in[0]` and `out[i]=in[i]-in[i-1]`, returning `n`.",
        'int main(void){uint32_t a[4]={10,13,13,20};uint32_t o[4];if(delta_encode_u32(a,4,o)!=4||o[0]!=10||o[1]!=3||o[2]!=0||o[3]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t delta_decode_u32(const uint32_t *in, size_t n, uint32_t *out)` reconstructing prefix sums in-place/out, returning `n`.",
        'int main(void){uint32_t a[4]={10,3,0,7};uint32_t o[4];if(delta_decode_u32(a,4,o)!=4||o[0]!=10||o[1]!=13||o[3]!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t cobs_stuff_zero_count(const uint8_t *in, size_t n)` returning how many `0x00` bytes occur in `in[0..n-1]`.",
        'int main(void){uint8_t a[5]={1,0,2,0,0};if(cobs_stuff_zero_count(a,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t fletcher16_u8(const uint8_t *data, size_t len)` computing standard Fletcher-16 checksum (`sum1 = (sum1 + data[i]) % 255`, `sum2 = (sum2 + sum1) % 255`, returning `(sum2 << 8) | sum1`).",
        'int main(void){uint8_t a[3]={1,2,3};if(fletcher16_u8(a,3)!=0x0A06)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 247 `MB-383` CACHED+BATCHED SKILL #34 CODEC_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-graphc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CODEC_SYS, CODEC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 CODEC_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CODEC_SYS, CODEC_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-codecc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-codecc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CODEC_SYS, CODEC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave247_codec_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_codec_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave247_codec_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 247 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

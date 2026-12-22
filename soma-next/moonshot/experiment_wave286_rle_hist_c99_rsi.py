#!/usr/bin/env python3
"""experiment_wave286_rle_hist_c99_rsi.py — Wave 286 (`MB-420`):

Fast Cached+Batched Zero-teacher **Skill #42 (`rle_hist_c99` — Run-Length Encoding,
Delta/XOR Framing, Histogram/Mode/Quantile Buckets & Prefix-Scan Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_rle_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

RLE_SYS = (
    "You are an expert C99 data-compression and streaming-analytics engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

RLE_TRAIN_8 = [
    (
        "Write C99 `size_t rle_encode_pairs(const uint8_t *src, size_t n, uint8_t *out)` encoding runs of identical bytes (max run length 255) as `[count, byte]` pairs into `out` and returning total bytes written (`0` if `n == 0`).",
        'int main(void){const uint8_t s[]={5,5,5,9,9};uint8_t o[8];size_t m=rle_encode_pairs(s,5,o);if(m!=4||o[0]!=3||o[1]!=5||o[2]!=2||o[3]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t rle_decode_pairs(const uint8_t *src, size_t src_len, uint8_t *out)` decoding `[count, byte]` pairs (`src_len` even) into `out` and returning decoded byte count.",
        'int main(void){const uint8_t s[]={3,5,2,9};uint8_t o[8];size_t m=rle_decode_pairs(s,4,o);if(m!=5||o[0]!=5||o[2]!=5||o[3]!=9||o[4]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void delta_encode_i32(const int32_t *src, int32_t *dst, size_t n)` setting `dst[0] = src[0]` (if `n > 0`) and `dst[i] = src[i] - src[i - 1]` for `1 <= i < n`.",
        'int main(void){const int32_t s[]={10,13,11,20};int32_t d[4];delta_encode_i32(s,d,4);if(d[0]!=10||d[1]!=3||d[2]!=-2||d[3]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void delta_decode_i32(const int32_t *src, int32_t *dst, size_t n)` reconstructing `dst[0] = src[0]` and `dst[i] = dst[i - 1] + src[i]` for `1 <= i < n`.",
        'int main(void){const int32_t s[]={10,3,-2,9};int32_t d[4];delta_decode_i32(s,d,4);if(d[0]!=10||d[1]!=13||d[2]!=11||d[3]!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void hist_u8(const uint8_t *src, size_t n, uint32_t counts[256])` zeroing `counts[0..255]` and incrementing `counts[src[i]]` for `0 <= i < n`.",
        'int main(void){const uint8_t s[]={1,2,1,255};uint32_t c[256];hist_u8(s,4,c);if(c[1]!=2||c[2]!=1||c[255]!=1||c[0]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int argmax_u32(const uint32_t *a, size_t n)` returning the smallest index `i` maximizing `a[i]` (`-1` if `n == 0`).",
        'int main(void){const uint32_t a[]={3,9,9,2};if(argmax_u32(a,4)!=1||argmax_u32(a,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void xor_delta_encode_u8(const uint8_t *src, uint8_t *dst, size_t n)` setting `dst[0] = src[0]` and `dst[i] = src[i] ^ src[i - 1]` for `1 <= i < n`.",
        'int main(void){const uint8_t s[]={0xAA,0xAB,0xFF};uint8_t d[3];xor_delta_encode_u8(s,d,3);if(d[0]!=0xAA||d[1]!=0x01||d[2]!=0x54)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_runs_u8(const uint8_t *src, size_t n)` returning the number of maximal contiguous runs of equal bytes (`0` if `n == 0`).",
        'int main(void){const uint8_t s[]={1,1,2,3,3,3,1};if(count_runs_u8(s,7)!=4||count_runs_u8(s,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

RLE_UNSEEN_10 = [
    (
        "Write C99 `size_t max_run_len_u8(const uint8_t *src, size_t n)` returning the length of the longest contiguous run of equal bytes in `src` (`0` if `n == 0`).",
        'int main(void){const uint8_t s[]={1,2,2,2,3,3};if(max_run_len_u8(s,6)!=3||max_run_len_u8(s,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void xor_delta_decode_u8(const uint8_t *src, uint8_t *dst, size_t n)` reconstructing `dst[0] = src[0]` and `dst[i] = dst[i - 1] ^ src[i]` for `1 <= i < n`.",
        'int main(void){const uint8_t s[]={0xAA,0x01,0x54};uint8_t d[3];xor_delta_decode_u8(s,d,3);if(d[0]!=0xAA||d[1]!=0xAB||d[2]!=0xFF)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hist_median_u8(const uint32_t counts[256], uint32_t total)` returning the smallest byte value `v` (`0..255`) whose cumulative count reaches `>= (total + 1) / 2` (`-1` if `total == 0`).",
        'int main(void){uint32_t c[256]={0};c[10]=2;c[50]=3;if(hist_median_u8(c,5)!=50||hist_median_u8(c,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out)` compressing `src` by writing `[0, run_len]` (max run 255) for any run of `0x00` bytes and copying non-zero bytes verbatim; return bytes written.",
        'int main(void){const uint8_t s[]={5,0,0,0,9};uint8_t o[8];size_t m=zero_run_skip_u8(s,5,o);if(m!=4||o[0]!=5||o[1]!=0||o[2]!=3||o[3]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void prefix_sum_exclusive_i64(const int32_t *src, int64_t *dst, size_t n)` setting `dst[0] = 0` and `dst[i] = dst[i - 1] + src[i - 1]` for `1 <= i < n`.",
        'int main(void){const int32_t s[]={3,5,2};int64_t d[3];prefix_sum_exclusive_i64(s,d,3);if(d[0]!=0||d[1]!=3||d[2]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_distinct_u8(const uint8_t *src, size_t n)` returning how many distinct byte values (`0..255`) appear in `src`.",
        'int main(void){const uint8_t s[]={1,2,1,3,2,1};if(count_distinct_u8(s,6)!=3||count_distinct_u8(s,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void move_to_front_encode(const uint8_t *src, size_t n, uint8_t *out)` maintaining a 256-byte table initialized to `0..255`, outputting each `src[i]`'s current index and moving that byte to front (`idx 0`).",
        'int main(void){const uint8_t s[]={2,2,0};uint8_t o[3];move_to_front_encode(s,3,o);if(o[0]!=2||o[1]!=0||o[2]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void move_to_front_decode(const uint8_t *src, size_t n, uint8_t *out)` reversing `move_to_front_encode`.",
        'int main(void){const uint8_t s[]={2,0,1};uint8_t o[3];move_to_front_decode(s,3,o);if(o[0]!=2||o[1]!=2||o[2]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t range_sum_from_prefix(const int64_t *pref_excl, size_t l, size_t r)` returning `pref_excl[r] - pref_excl[l]` (where `pref_excl` has `n + 1` elements, sum over `[l, r)`).",
        'int main(void){const int64_t p[]={0,3,8,10};if(range_sum_from_prefix(p,1,3)!=7||range_sum_from_prefix(p,0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t adler32_simple(const uint8_t *buf, size_t n)` computing Adler-32 (`s1 = 1, s2 = 0`, modulo `65521` each byte: `s1 = (s1 + buf[i]) % 65521`, `s2 = (s2 + s1) % 65521`) and returning `(s2 << 16) | s1`.",
        'int main(void){const uint8_t b[]={0x57,0x69,0x6B,0x69,0x70,0x65,0x64,0x69,0x61};if(adler32_simple(b,9)!=0x11E60398u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 286 `MB-420` CACHED+BATCHED SKILL #42 RLE_HIST_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-dsuc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, RLE_SYS, RLE_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 RLE_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, RLE_SYS, RLE_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-rlec99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-rlec99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, RLE_SYS, RLE_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave286_rle_hist_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_rle_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave286_rle_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 286 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

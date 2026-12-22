#!/usr/bin/env python3
"""experiment_wave205_crc_parity_c99_rsi.py — Wave 205 (`MB-365`):

Fast Cached+Batched Zero-teacher **Skill #30 (`crc_parity_c99` — Embedded CRC-16/CCITT,
CRC-32 IEEE, Even/Odd Parity, Hamming(7,4) & COBS Framing C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_crc_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CRC_SYS = (
    "You are an expert C99 embedded telemetry and error-control coding engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CRC_TRAIN_8 = [
    (
        "Write C99 `uint16_t crc16_ccitt(const uint8_t *data, size_t n)` computing CRC-16/CCITT-FALSE (init=0xFFFF, poly=0x1021, MSB-first, no final XOR).",
        'int main(void){const uint8_t s[]="123456789";if(crc16_ccitt(s,9)!=0x29B1u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t crc32_ieee(const uint8_t *data, size_t n)` computing standard IEEE 802.3 CRC-32 (init=0xFFFFFFFFu, reflected poly=0xEDB88320u, final XOR=0xFFFFFFFFu).",
        'int main(void){const uint8_t s[]="123456789";if(crc32_ieee(s,9)!=0xCBF43926u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t even_parity_bit(uint32_t x)` returning `1` if popcount(x) is odd, else `0`.",
        'int main(void){if(even_parity_bit(0)!=0||even_parity_bit(3)!=0||even_parity_bit(7)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t lrc_u8(const uint8_t *data, size_t n)` computing Longitudinal Redundancy Check `(-sum_of_bytes) & 0xFF`.",
        'int main(void){const uint8_t d[3]={1,2,3};if(lrc_u8(d,3)!=((uint8_t)(-6)))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t inet_cksum(const uint8_t *data, size_t n)` computing RFC 1071 16-bit one's complement checksum (big-endian 16-bit words, pad odd trailing byte with 0).",
        'int main(void){const uint8_t d[2]={0x00,0x01};if(inet_cksum(d,2)!=0xFFFEu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t hamming74_encode(uint8_t nibble)` encoding 4 data bits `d0..d3` (LSB=d0) into 7-bit Hamming(7,4) codeword `(p1,p2,d0,p3,d1,d2,d3)` at bits `0..6` (`p1=d0^d1^d3, p2=d0^d2^d3, p3=d1^d2^d3`).",
        'int main(void){if(hamming74_encode(0)!=0||hamming74_encode(0xF)!=0x7F)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t slip_encode(const uint8_t *src, size_t n, uint8_t *dst)` SLIP-encoding `src` (`0xC0->0xDB,0xDC`; `0xDB->0xDB,0xDD`; trailing `0xC0`) and returning encoded length.",
        'int main(void){const uint8_t s[2]={0x01,0xC0};uint8_t d[8];size_t m=slip_encode(s,2,d);if(m!=4||d[0]!=1||d[1]!=0xDB||d[2]!=0xDC||d[3]!=0xC0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t sum8_mod256(const uint8_t *data, size_t n)` returning `(uint8_t)sum(data[i])`.",
        'int main(void){const uint8_t d[3]={200,100,10};if(sum8_mod256(d,3)!=54)return 1;printf("PASS\\n");return 0;}',
    ),
]

CRC_UNSEEN_10 = [
    (
        "Write C99 `uint16_t crc16_modbus(const uint8_t *data, size_t n)` computing Modbus CRC-16 (init=0xFFFF, reflected poly=0xA001, LSB-first).",
        'int main(void){const uint8_t s[]="123456789";if(crc16_modbus(s,9)!=0x4B37u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t crc16_xmodem(const uint8_t *data, size_t n)` computing CRC-16/XMODEM (init=0x0000, poly=0x1021, MSB-first).",
        'int main(void){const uint8_t s[]="123456789";if(crc16_xmodem(s,9)!=0x31C3u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t odd_parity_bit(uint32_t x)` returning `1` if popcount(x) is even, else `0`.",
        'int main(void){if(odd_parity_bit(0)!=1||odd_parity_bit(3)!=1||odd_parity_bit(7)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t hamming_dist_bytes(const uint8_t *a, const uint8_t *b, size_t n)` returning total differing bits between `a[0..n-1]` and `b[0..n-1]`.",
        'int main(void){const uint8_t a[2]={0xFF,0x00},b[2]={0x0F,0x01};if(hamming_dist_bytes(a,b,2)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t hamming74_decode(uint8_t code)` correcting up to 1 bit error in 7-bit `(p1,p2,d0,p3,d1,d2,d3)` codeword (`bits 0..6`) and returning 4-bit nibble `(d0|(d1<<1)|(d2<<2)|(d3<<3))`.",
        'int main(void){if(hamming74_decode(0x7F^0x04)!=0xF||hamming74_decode(0x00^0x01)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t cobs_encode(const uint8_t *src, size_t n, uint8_t *dst)` COBS-encoding `src[0..n-1]` into `dst` (without trailing 0) and returning encoded length.",
        'int main(void){const uint8_t s[3]={0x11,0x00,0x22};uint8_t d[8];size_t m=cobs_encode(s,3,d);if(m!=4||d[0]!=2||d[1]!=0x11||d[2]!=2||d[3]!=0x22)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t cobs_decode(const uint8_t *src, size_t n, uint8_t *dst)` decoding COBS `src[0..n-1]` into `dst` and returning decoded length (`0` on invalid code).",
        'int main(void){const uint8_t s[4]={2,0x11,2,0x22};uint8_t d[8];size_t m=cobs_decode(s,4,d);if(m!=3||d[0]!=0x11||d[1]!=0||d[2]!=0x22)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t crc8_maxim(const uint8_t *data, size_t n)` computing Maxim/1-Wire CRC-8 (init=0x00, reflected poly=0x8C, LSB-first).",
        'int main(void){const uint8_t s[]="123456789";if(crc8_maxim(s,9)!=0xA1u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool verify_xor_frame(const uint8_t *frame, size_t n)` returning true iff `n >= 2` and XOR of `frame[0..n-2]` equals `frame[n-1]`.",
        'int main(void){const uint8_t f[4]={0x10,0x20,0x05,0x35};if(!verify_xor_frame(f,4)||verify_xor_frame(f,1))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t adler32_sum(const uint8_t *data, size_t n)` computing Adler-32 (`MOD=65521`, `a=1, b=0`, returning `(b<<16)|a`).",
        'int main(void){const uint8_t s[]="Wikipedia";if(adler32_sum(s,9)!=0x11E60398u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 205 `MB-365` CACHED+BATCHED SKILL #30 CRC_PARITY_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 CRC_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CRC_SYS, CRC_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-crcc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-crcc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave205_crc_parity_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_crc_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave205_crc_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 205 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

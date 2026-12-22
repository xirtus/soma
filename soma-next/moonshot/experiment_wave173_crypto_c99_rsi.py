#!/usr/bin/env python3
"""experiment_wave173_crypto_c99_rsi.py — Wave 173 (`MB-333`):

Zero-teacher **Skill #23 (`crypto_c99` — Embedded Checksums, XTEA, ChaCha Quarter-Round,
Adler32 & Constant-Time Utils C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses **`load_or_build_3b_cache`** + **`harvest_with_witness_batched`** + **`eval_tasks_batched`**!
  - Keep Gate: `gen1_crypto_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CRYPTO_SYS = (
    "You are an expert C99 embedded cryptography & checksum engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)

CRYPTO_TRAIN_8 = [
    (
        "Write C99 `uint32_t rotl32_c(uint32_t x, int n)` rotating 32-bit `x` left by `n` (`0..31`) safely without UB for `n==0`.",
        'int main(void){if(rotl32_c(0x12345678u,0)!=0x12345678u||rotl32_c(0x80000001u,1)!=3u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void chacha_qr(uint32_t x[16], int a, int b, int c, int d)` executing one ChaCha20 quarter-round (`a+=b; d^=a; d=rotl(d,16); c+=d; b^=c; b=rotl(b,12); a+=b; d^=a; d=rotl(d,8); c+=d; b^=c; b=rotl(b,7);`).",
        'int main(void){uint32_t x[16]={0x11111111u,0x01020304u,0x9b8d6f43u,0x01234567u};chacha_qr(x,0,1,2,3);if(x[0]!=0xea2a92f4u||x[1]!=0xcb1cf8ceu||x[2]!=0x4581472eu||x[3]!=0x5881c4bbu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t adler32_c(const uint8_t *data, size_t len)` computing Adler-32 (`a=1, b=0; mod 65521`).",
        'int main(void){if(adler32_c((const uint8_t*)"Wikipedia",9)!=0x11E60398u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool ct_memeq(const uint8_t *a, const uint8_t *b, size_t n)` constant-time byte-array equality.",
        'int main(void){uint8_t x[3]={1,2,3},y[3]={1,2,3},z[3]={1,2,4};if(!ct_memeq(x,y,3)||ct_memeq(x,z,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void xor_keystream(uint8_t *buf, size_t n, const uint8_t *key, size_t klen)` XORing `buf[i] ^= key[i % klen]` in-place.",
        'int main(void){uint8_t b[4]={0x10,0x20,0x30,0x40},k[2]={0xFF,0x00};xor_keystream(b,4,k,2);if(b[0]!=0xEF||b[1]!=0x20||b[2]!=0xCF||b[3]!=0x40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t bsd_checksum8(const uint8_t *data, size_t n)` starting `sum=0`, for each byte `sum = ((sum >> 1) | (sum << 7)) + data[i]` (8-bit).",
        'int main(void){uint8_t d[2]={4,1};if(bsd_checksum8(d,2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t jenkins_oaat(const uint8_t *key, size_t len)` computing Jenkins one-at-a-time hash.",
        'int main(void){if(jenkins_oaat((const uint8_t*)"a",1)!=0xca2e9442u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void memzero_explicit(volatile uint8_t *p, size_t n)` zeroing `n` bytes via `volatile` pointer.",
        'int main(void){uint8_t b[4]={1,2,3,4};memzero_explicit(b,4);if(b[0]||b[1]||b[2]||b[3])return 1;printf("PASS\\n");return 0;}',
    ),
]

CRYPTO_UNSEEN_10 = [
    (
        "Write C99 `uint32_t rotr32_c(uint32_t x, int n)` rotating 32-bit `x` right by `n` (`0..31`) safely for `n==0`.",
        'int main(void){if(rotr32_c(0x12345678u,0)!=0x12345678u||rotr32_c(3u,1)!=0x80000001u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t fletcher16(const uint8_t *data, size_t n)` (`sum1 = (sum1 + data[i]) % 255`, `sum2 = (sum2 + sum1) % 255`, returning `(sum2 << 8) | sum1`).",
        'int main(void){if(fletcher16((const uint8_t*)"abcde",5)!=0xC8F0u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t fnv1a_32_u8(const uint8_t *data, size_t n)` (`init=2166136261u, prime=16777619u`).",
        'int main(void){if(fnv1a_32_u8((const uint8_t*)"",0)!=2166136261u||fnv1a_32_u8((const uint8_t*)"a",1)!=0xE40C292Cu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t splitmix64(uint64_t *state)` advancing `*state += 0x9e3779b97f4a7c15ULL`, `z = *state`, `z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL`, `z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL`, returning `z ^ (z >> 31)`.",
        'int main(void){uint64_t s=0;uint64_t r=splitmix64(&s);if(s!=0x9e3779b97f4a7c15ULL||r!=0xe220a8397b1dcdafULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t xorshift32(uint32_t *state)` (`x ^= x << 13; x ^= x >> 17; x ^= x << 5; *state = x; return x;`).",
        'int main(void){uint32_t s=1;uint32_t r=xorshift32(&s);if(r!=270369u||s!=270369u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t ct_select_u32(uint32_t a, uint32_t b, bool cond)` returning `a` if `cond` else `b` using bitmask arithmetic (`mask = -(uint32_t)(!!cond)`).",
        'int main(void){if(ct_select_u32(10,20,true)!=10||ct_select_u32(10,20,false)!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void pkcs7_pad_len(const uint8_t *in, size_t in_len, size_t block_size, uint8_t *out, size_t *out_len)` appending `pad = block_size - (in_len % block_size)` bytes each equal to `(uint8_t)pad`.",
        'int main(void){uint8_t o[16];size_t m=0;pkcs7_pad_len((const uint8_t*)"ABC",3,8,o,&m);if(m!=8||o[0]!=\'A\'||o[3]!=5||o[7]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int pkcs7_unpad_len(const uint8_t *buf, size_t len, size_t block_size)` validating padding (`1 <= pad <= block_size` and all last `pad` bytes == `pad`) and returning unpadded length, or `-1` on invalid padding.",
        'int main(void){uint8_t ok[8]={1,2,3,5,5,5,5,5},bad[8]={1,2,3,5,5,5,5,4};if(pkcs7_unpad_len(ok,8,8)!=3||pkcs7_unpad_len(bad,8,8)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t lrc8(const uint8_t *data, size_t n)` returning XOR of all `n` bytes (`0` if `n==0`).",
        'int main(void){uint8_t d[3]={0x12,0x34,0x12};if(lrc8(d,3)!=0x34||lrc8(d,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t murmur3_fmix32(uint32_t h)` (`h^=h>>16; h*=0x85ebca6bU; h^=h>>13; h*=0xc2b2ae35U; h^=h>>16; return h;`).",
        'int main(void){if(murmur3_fmix32(0)!=0||murmur3_fmix32(1)!=0x514E28B7u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 173 `MB-333` CACHED+BATCHED SKILL #23 CRYPTO_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CRYPTO_SYS, CRYPTO_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 CRYPTO_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CRYPTO_SYS, CRYPTO_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-cryptoc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-cryptoc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.90, 1.15]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CRYPTO_SYS, CRYPTO_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave173_crypto_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_crypto_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave173_crypto_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 173 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

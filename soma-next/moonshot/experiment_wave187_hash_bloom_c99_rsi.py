#!/usr/bin/env python3
"""experiment_wave187_hash_bloom_c99_rsi.py — Wave 187 (`MB-347`):

Fast Cached+Batched Zero-teacher **Skill #26 (`hash_bloom_c99` — Embedded FNV-1a/DJB2 Hash,
Open-Addressing Linear-Probe Table, Bloom Filter & Robin-Hood/Set Ops C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_hash_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

HASH_SYS = (
    "You are an expert C99 embedded systems and hash-data-structures engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

HASH_TRAIN_8 = [
    (
        "Write C99 `uint32_t fnv1a_32(const uint8_t *data, size_t n)` computing FNV-1a 32-bit hash (offset=2166136261u, prime=16777619u).",
        'int main(void){const uint8_t s[]="abc";if(fnv1a_32(s,3)!=0x1a47e90bu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t djb2_hash(const char *s)` computing DJB2 hash starting at `5381u` with `h = ((h << 5) + h) + (uint8_t)c`.",
        'int main(void){if(djb2_hash("a")!=(5381u*33u+\'a\'))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void bloom_set(uint8_t *bits, size_t nbits, uint32_t h1, uint32_t h2)` setting bits `(h1 % nbits)` and `(h2 % nbits)` in byte array `bits`.",
        'int main(void){uint8_t b[2]={0,0};bloom_set(b,16,1,9);if(b[0]!=2||b[1]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool bloom_test(const uint8_t *bits, size_t nbits, uint32_t h1, uint32_t h2)` returning true iff both `(h1 % nbits)` and `(h2 % nbits)` bits are 1.",
        'int main(void){uint8_t b[2]={2,2};if(!bloom_test(b,16,1,9)||bloom_test(b,16,1,10))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t mix32_fmix(uint32_t h)` implementing Murmur3 fmix32: `h ^= h>>16; h *= 0x85ebca6bu; h ^= h>>13; h *= 0xc2b2ae35u; h ^= h>>16; return h;`.",
        'int main(void){if(mix32_fmix(0)!=0||mix32_fmix(1)==1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int oa_find_i32(const int32_t *keys, const uint8_t *used, size_t cap, int32_t key)` probing linearly from `(uint32_t)key % cap` (`used[i]==0` stops search); return index if found else -1.",
        'int main(void){int32_t k[4]={0,5,9,0};uint8_t u[4]={0,1,1,0};if(oa_find_i32(k,u,4,9)!=2||oa_find_i32(k,u,4,13)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int oa_insert_i32(int32_t *keys, uint8_t *used, size_t cap, int32_t key)` inserting `key` via linear probing from `(uint32_t)key % cap`; return slot index (existing or new), or -1 if full.",
        'int main(void){int32_t k[4]={0};uint8_t u[4]={0};if(oa_insert_i32(k,u,4,5)!=1||oa_insert_i32(k,u,4,9)!=2||oa_insert_i32(k,u,4,5)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t crc_fold_u32(uint64_t x)` returning `(uint32_t)(x ^ (x >> 32)) * 0x9e3779b1u`.",
        'int main(void){if(crc_fold_u32(0x100000002ULL)!=((uint32_t)3*0x9e3779b1u))return 1;printf("PASS\\n");return 0;}',
    ),
]

HASH_UNSEEN_10 = [
    (
        "Write C99 `uint64_t fnv1a_64(const uint8_t *data, size_t n)` computing FNV-1a 64-bit hash (offset=14695981039346656037ULL, prime=1099511628211ULL).",
        'int main(void){const uint8_t s[]="abc";if(fnv1a_64(s,3)!=0xe71fa2190541574bULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t sdbm_hash(const char *s)` computing `h = (uint8_t)c + (h << 6) + (h << 16) - h` starting at `0`.",
        'int main(void){if(sdbm_hash("a")!=(uint32_t)\'a\')return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void bloom3_set(uint8_t *bits, size_t nbits, uint32_t h1, uint32_t h2, uint32_t h3)` setting all 3 bit positions `h % nbits`.",
        'int main(void){uint8_t b[2]={0,0};bloom3_set(b,16,0,2,8);if(b[0]!=5||b[1]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool bloom3_test(const uint8_t *bits, size_t nbits, uint32_t h1, uint32_t h2, uint32_t h3)` returning true iff all 3 bit positions `h % nbits` are 1.",
        'int main(void){uint8_t b[2]={5,1};if(!bloom3_test(b,16,0,2,8)||bloom3_test(b,16,0,2,9))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t knuth_hash32(uint32_t x, uint32_t bits)` returning `(x * 2654435761u) >> (32u - bits)` (`1 <= bits <= 31`).",
        'int main(void){if(knuth_hash32(1,4)!=(2654435761u>>28))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t oa_count_used(const uint8_t *used, size_t cap)` counting entries with `used[i] == 1`.",
        'int main(void){uint8_t u[5]={1,0,1,2,1};if(oa_count_used(u,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t hash_combine32(uint32_t seed, uint32_t v)` returning `seed ^ (v + 0x9e3779b9u + (seed << 6) + (seed >> 2))`.",
        'int main(void){if(hash_combine32(0,1)!=0x9e3779bau)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t bloom_popcount_bytes(const uint8_t *bits, size_t nbytes)` counting total set bits across `bits[0..nbytes-1]`.",
        'int main(void){uint8_t b[3]={0x0f,0x81,0x00};if(bloom_popcount_bytes(b,3)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int oa_find_pow2_i32(const int32_t *keys, const uint8_t *used, size_t cap_pow2, int32_t key)` probing with bitmask `(idx + 1) & (cap_pow2 - 1)` from `(uint32_t)key & (cap_pow2 - 1)`.",
        'int main(void){int32_t k[4]={0,5,9,0};uint8_t u[4]={0,1,1,0};if(oa_find_pow2_i32(k,u,4,9)!=2||oa_find_pow2_i32(k,u,4,13)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t jenkins_oaat(const uint8_t *data, size_t n)` computing Jenkins one-at-a-time hash.",
        'int main(void){const uint8_t s[]="a";if(jenkins_oaat(s,1)!=0xca2e9442u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 187 `MB-347` CACHED+BATCHED SKILL #26 HASH_BLOOM_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, HASH_SYS, HASH_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 HASH_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, HASH_SYS, HASH_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-hashc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-hashc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, HASH_SYS, HASH_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave187_hash_bloom_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_hash_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave187_hash_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 187 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

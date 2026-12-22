#!/usr/bin/env python3
"""experiment_wave213_math_int_c99_rsi.py — Wave 213 (`MB-373`):

Fast Cached+Batched Zero-teacher **Skill #31 (`math_int_c99` — Embedded 64-Bit Integer
Math & Number Theory: `isqrt`, `gcd`, `lcm`, `pow_mod`, `is_prime`, `ilog2`, `ceil_div` C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_mi_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

MI_SYS = (
    "You are an expert C99 embedded systems and integer-math engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

MI_TRAIN_8 = [
    (
        "Write C99 `uint64_t gcd_u64(uint64_t a, uint64_t b)` computing greatest common divisor via Euclidean algorithm.",
        'int main(void){if(gcd_u64(48,18)!=6||gcd_u64(0,7)!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t isqrt_u64(uint64_t x)` returning `floor(sqrt(x))` using integer binary search (no float/math.h).",
        'int main(void){if(isqrt_u64(0)!=0||isqrt_u64(15)!=3||isqrt_u64(16)!=4||isqrt_u64(10000000000ULL)!=100000u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t ceil_div_u64(uint64_t a, uint64_t b)` returning `a == 0 ? 0 : (a - 1) / b + 1` (`b > 0`).",
        'int main(void){if(ceil_div_u64(0,5)!=0||ceil_div_u64(10,5)!=2||ceil_div_u64(11,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t ilog2_floor_u64(uint64_t x)` returning `floor(log2(x))` (`x > 0`, returning `0` for `x == 1`).",
        'int main(void){if(ilog2_floor_u64(1)!=0||ilog2_floor_u64(8)!=3||ilog2_floor_u64(15)!=3||ilog2_floor_u64(1ULL<<40)!=40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t ipow_u64(uint64_t base, uint32_t exp)` computing `base^exp` via binary exponentiation.",
        'int main(void){if(ipow_u64(2,10)!=1024||ipow_u64(3,0)!=1||ipow_u64(5,3)!=125)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_prime_u64(uint64_t n)` checking primality using `6k +/- 1` trial division.",
        'int main(void){if(is_prime_u64(0)||is_prime_u64(1)||!is_prime_u64(2)||!is_prime_u64(97)||is_prime_u64(99))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t lcm_u64(uint64_t a, uint64_t b)` returning `(a == 0 || b == 0) ? 0 : (a / gcd) * b`.",
        'int main(void){if(lcm_u64(12,18)!=36||lcm_u64(0,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t mod_pos_i64(int64_t a, int64_t m)` returning Euclidean remainder in `[0, m - 1]` (`m > 0`).",
        'int main(void){if(mod_pos_i64(-1,5)!=4||mod_pos_i64(-10,5)!=0||mod_pos_i64(7,5)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
]

MI_UNSEEN_10 = [
    (
        "Write C99 `uint32_t isqrt_u32(uint32_t x)` returning `floor(sqrt(x))` without float/math.h.",
        'int main(void){if(isqrt_u32(0)!=0||isqrt_u32(24)!=4||isqrt_u32(25)!=5||isqrt_u32(0xFFFFFFFFu)!=65535u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t ilog2_ceil_u64(uint64_t x)` returning `ceil(log2(x))` (`x > 0`, `0` for `x == 1`).",
        'int main(void){if(ilog2_ceil_u64(1)!=0||ilog2_ceil_u64(8)!=3||ilog2_ceil_u64(9)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m)` computing `(a * b) % m` safely without 64-bit overflow (using `__uint128_t` or Russian peasant).",
        'int main(void){if(mul_mod_u64((1ULL<<60),16ULL,1000000007ULL)!=(((__uint128_t)(1ULL<<60)*16ULL)%1000000007ULL))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod)` computing `(base^exp) % mod` (`mod > 0`, avoiding 64-bit overflow).",
        'int main(void){if(pow_mod_u64(2,10,1000)!=24||pow_mod_u64(3,5,13)!=9||pow_mod_u64(5,0,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t fib_u64(uint32_t n)` returning the `n`-th Fibonacci number iteratively (`fib(0)=0, fib(1)=1`).",
        'int main(void){if(fib_u64(0)!=0||fib_u64(1)!=1||fib_u64(10)!=55||fib_u64(50)!=12586269025ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t ncr_u64(uint32_t n, uint32_t r)` computing binomial coefficient `C(n, r)` (`0` if `r > n`).",
        'int main(void){if(ncr_u64(5,2)!=10||ncr_u64(10,0)!=1||ncr_u64(20,10)!=184756ULL||ncr_u64(3,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t digital_root_u64(uint64_t x)` returning `0` if `x == 0`, else `1 + (x - 1) % 9`.",
        'int main(void){if(digital_root_u64(0)!=0||digital_root_u64(9)!=9||digital_root_u64(9875)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t count_divisors_u32(uint32_t n)` counting positive divisors of `n` (`n > 0`).",
        'int main(void){if(count_divisors_u32(1)!=1||count_divisors_u32(12)!=6||count_divisors_u32(36)!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_perfect_square_u64(uint64_t x)` returning true iff `x` is a perfect square without float/math.h.",
        'int main(void){if(!is_perfect_square_u64(0)||!is_perfect_square_u64(10000000000ULL)||is_perfect_square_u64(9999999999ULL))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t euler_totient_u64(uint64_t n)` computing Euler's totient `phi(n)` (`n >= 1`).",
        'int main(void){if(euler_totient_u64(1)!=1||euler_totient_u64(9)!=6||euler_totient_u64(13)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 213 `MB-373` CACHED+BATCHED SKILL #31 MATH_INT_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, MI_SYS, MI_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 MI_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, MI_SYS, MI_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-mic99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-mic99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, MI_SYS, MI_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave213_math_int_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_mi_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave213_mi_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 213 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

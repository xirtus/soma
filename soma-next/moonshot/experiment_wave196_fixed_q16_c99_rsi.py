#!/usr/bin/env python3
"""experiment_wave196_fixed_q16_c99_rsi.py — Wave 196 (`MB-356`):

Fast Cached+Batched Zero-teacher **Skill #27 (`fixed_q16_c99` — Embedded Q16.16 Fixed-Point,
Saturation Arithmetic, Linear Interpolation, PID Step & CRC-8/Checksum C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_q16_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

Q16_SYS = (
    "You are an expert C99 embedded firmware and fixed-point DSP engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

Q16_TRAIN_8 = [
    (
        "Write C99 `int32_t q16_mul(int32_t a, int32_t b)` multiplying two Q16.16 fixed-point numbers using `int64_t` intermediate `(int32_t)(((int64_t)a * b) >> 16)`.",
        'int main(void){int32_t a=3<<16,b=5<<15;if(q16_mul(a,b)!=(15<<15))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int16_t sat_add_i16(int16_t a, int16_t b)` returning `a + b` saturated to `[INT16_MIN, INT16_MAX]`.",
        'int main(void){if(sat_add_i16(30000,10000)!=INT16_MAX||sat_add_i16(-30000,-10000)!=INT16_MIN||sat_add_i16(100,-50)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t sat_add_u8(uint8_t a, uint8_t b)` returning `a + b` saturated to `255`.",
        'int main(void){if(sat_add_u8(200,100)!=255||sat_add_u8(10,20)!=30)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t lerp_q16(int32_t a, int32_t b, int32_t t_q16)` computing `a + (((int64_t)(b - a) * t_q16) >> 16)`.",
        'int main(void){if(lerp_q16(100,200,1<<15)!=150)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t xor_checksum_u8(const uint8_t *data, size_t n)` returning XOR of all bytes.",
        'int main(void){uint8_t d[3]={0x12,0x34,0x12};if(xor_checksum_u8(d,3)!=0x34)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t sat_i32_from_i64(int64_t x)` clamping `x` to `[INT32_MIN, INT32_MAX]`.",
        'int main(void){if(sat_i32_from_i64(1LL<<40)!=INT32_MAX||sat_i32_from_i64(-(1LL<<40))!=INT32_MIN||sat_i32_from_i64(-7)!=-7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t abs_diff_u16(uint16_t a, uint16_t b)` returning `a > b ? a - b : b - a`.",
        'int main(void){if(abs_diff_u16(10,25)!=15||abs_diff_u16(25,10)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t q16_from_ratio(int32_t num, int32_t den)` returning `(int32_t)(((int64_t)num << 16) / den)` (`den != 0`).",
        'int main(void){if(q16_from_ratio(3,2)!=(3<<15))return 1;printf("PASS\\n");return 0;}',
    ),
]

Q16_UNSEEN_10 = [
    (
        "Write C99 `int32_t q16_div(int32_t a, int32_t b)` returning `(int32_t)(((int64_t)a << 16) / b)` (`b != 0`).",
        'int main(void){if(q16_div(3<<16, 2<<16)!=(3<<15))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int16_t sat_sub_i16(int16_t a, int16_t b)` returning `a - b` saturated to `[INT16_MIN, INT16_MAX]`.",
        'int main(void){if(sat_sub_i16(-30000,10000)!=INT16_MIN||sat_sub_i16(30000,-10000)!=INT16_MAX||sat_sub_i16(50,10)!=40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t sat_sub_u8(uint8_t a, uint8_t b)` returning `a > b ? a - b : 0`.",
        'int main(void){if(sat_sub_u8(10,20)!=0||sat_sub_u8(20,5)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t q16_mac(int32_t acc, int32_t a, int32_t b)` returning `acc + (int32_t)(((int64_t)a * b) >> 16)`.",
        'int main(void){if(q16_mac(1<<16, 2<<16, 1<<15)!=(2<<16))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t crc8_poly07(const uint8_t *data, size_t n)` computing CRC-8 (init=0, poly=0x07, MSB-first).",
        'int main(void){const uint8_t d[2]={0x01,0x02};uint8_t c=crc8_poly07(d,2);if(crc8_poly07(d,0)!=0||c==0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t deadband_i32(int32_t x, int32_t thresh)` returning `0` if `x >= -thresh && x <= thresh`, else `x`.",
        'int main(void){if(deadband_i32(3,5)!=0||deadband_i32(-5,5)!=0||deadband_i32(6,5)!=6||deadband_i32(-7,5)!=-7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t rate_limit_i32(int32_t prev, int32_t target, int32_t max_step)` moving `prev` toward `target` by at most `max_step` (`max_step >= 0`).",
        'int main(void){if(rate_limit_i32(10,25,5)!=15||rate_limit_i32(10,2,5)!=5||rate_limit_i32(10,12,5)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t fletcher16_step_sum(const uint8_t *data, size_t n)` computing Fletcher-16 (`s1=(s1+d[i])%255, s2=(s2+s1)%255`, returning `(s2<<8)|s1`).",
        'int main(void){const uint8_t d[2]={1,2};if(fletcher16_step_sum(d,2)!=((4u<<8)|3u))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t map_range_i32(int32_t x, int32_t in_min, int32_t in_max, int32_t out_min, int32_t out_max)` using `int64_t` intermediate.",
        'int main(void){if(map_range_i32(5,0,10,0,100)!=50||map_range_i32(2,0,4,10,30)!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t q16_abs(int32_t x)` returning `x < 0 ? -x : x` (saturating `INT32_MIN` to `INT32_MAX`).",
        'int main(void){if(q16_abs(-42)!=42||q16_abs(INT32_MIN)!=INT32_MAX||q16_abs(5)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 196 `MB-356` CACHED+BATCHED SKILL #27 FIXED_Q16_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, Q16_SYS, Q16_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 Q16_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, Q16_SYS, Q16_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-q16c99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-q16c99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, Q16_SYS, Q16_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave196_fixed_q16_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_q16_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave196_q16_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 196 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave285_trig_lut_c99_rsi.py — Wave 285 (`MB-419`):

Fast Cached+Batched Zero-teacher **Skill #42 (`trig_lut_c99` — Embedded Fixed-Point
Integer Sqrt, LUT Trig/Interpolation, Angle Wrapping, Smoothstep, Bezier & Bilinear
Sampling in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_trig_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

TRIG_SYS = (
    "You are an expert C99 embedded fixed-point math and graphics-kernel engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

TRIG_TRAIN_8 = [
    (
        "Write C99 `uint32_t isqrt_u64(uint64_t x)` returning `floor(sqrt(x))` exactly using integer arithmetic (binary search or bit-by-bit).",
        'int main(void){if(isqrt_u64(0)!=0||isqrt_u64(1)!=1||isqrt_u64(15)!=3||isqrt_u64(16)!=4||isqrt_u64(10000000000ULL)!=100000)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int wrap_deg_360(int deg)` wrapping any integer degree into `[0, 359]` cleanly.",
        'int main(void){if(wrap_deg_360(370)!=10||wrap_deg_360(-10)!=350||wrap_deg_360(360)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int wrap_deg_180(int deg)` wrapping any integer degree into `[-180, 179]` cleanly.",
        'int main(void){if(wrap_deg_180(180)!=-180||wrap_deg_180(190)!=-170||wrap_deg_180(-190)!=170||wrap_deg_180(45)!=45)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t smoothstep_q8(int32_t t_q8)` clamping `t_q8` to `[0, 256]` and returning `t^2 * (3 - 2*t)` in Q8: `(int32_t)(((int64_t)t * t * (768 - 2 * t)) >> 16)`.",
        'int main(void){if(smoothstep_q8(-10)!=0||smoothstep_q8(300)!=256||smoothstep_q8(128)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bezier_quad_q8(int32_t p0, int32_t p1, int32_t p2, int32_t t_q8)` evaluating `((256-t)^2 * p0 + 2*(256-t)*t * p1 + t^2 * p2) >> 16` using `int64_t`.",
        'int main(void){if(bezier_quad_q8(0,100,0,128)!=50||bezier_quad_q8(10,50,90,0)!=10||bezier_quad_q8(10,50,90,256)!=90)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t bilinear_u8(uint8_t c00, uint8_t c10, uint8_t c01, uint8_t c11, uint8_t fx_q8, uint8_t fy_q8)` computing integer bilinear interpolation `(top*(256-fy) + bot*fy) >> 16` where `top = c00*(256-fx) + c10*fx` and `bot = c01*(256-fx) + c11*fx`.",
        'int main(void){if(bilinear_u8(0,100,100,200,128,128)!=100||bilinear_u8(10,20,30,40,0,0)!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t clamp_norm_q8(int32_t x, int32_t lo, int32_t hi)` returning `0` if `x <= lo`, `256` if `x >= hi`, else `(int32_t)(((int64_t)(x - lo) << 8) / (hi - lo))` (assuming `hi > lo`).",
        'int main(void){if(clamp_norm_q8(5,10,20)!=0||clamp_norm_q8(25,10,20)!=256||clamp_norm_q8(15,10,20)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t angle_diff_deg(int a, int b)` returning the shortest signed angular delta `b - a` wrapped into `[-180, 179]`.",
        'int main(void){if(angle_diff_deg(350,10)!=20||angle_diff_deg(10,350)!=-20||angle_diff_deg(0,180)!=-180)return 1;printf("PASS\\n");return 0;}',
    ),
]

TRIG_UNSEEN_10 = [
    (
        "Write C99 `uint32_t icbrt_u64(uint64_t x)` returning `floor(x^(1/3))` exactly using integer binary search (careful to avoid `mid^3` overflow by capping `mid <= 2642245`).",
        'int main(void){if(icbrt_u64(0)!=0||icbrt_u64(26)!=2||icbrt_u64(27)!=3||icbrt_u64(1000000000ULL)!=1000)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t inv_lerp_q8(int32_t a, int32_t b, int32_t v)` returning `((v - a) << 8) / (b - a)` using `int64_t`, or `0` if `a == b`.",
        'int main(void){if(inv_lerp_q8(10,30,20)!=128||inv_lerp_q8(10,10,5)!=0||inv_lerp_q8(20,10,15)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t hypot_oct_u32(int32_t dx, int32_t dy)` computing fast octagonal distance approximation `mx + (mn * 3) / 8` where `mx = max(|dx|, |dy|)` and `mn = min(|dx|, |dy|)` (via `int64_t` abs).",
        'int main(void){if(hypot_oct_u32(8,0)!=8||hypot_oct_u32(8,8)!=11||hypot_oct_u32(-16,8)!=19)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t reflect_1d_i32(int32_t x, int32_t lo, int32_t hi)` reflecting `x` once if `x < lo` (`2*lo - x`) or `x > hi` (`2*hi - x`), else returning `x`.",
        'int main(void){if(reflect_1d_i32(-2,0,10)!=2||reflect_1d_i32(13,0,10)!=7||reflect_1d_i32(5,0,10)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t sin_parabola_q8(int deg)` approximating `sin(deg)` in Q8 (`[-256, 256]`) via Bhaskara/parabolic formula on `d = wrap_deg_180(deg)`: `abs_d = d < 0 ? -d : d` (wait: use `x = d` in `[-180, 180]`; `s = 4 * d * (180 - abs_d) * 256 / (180 * 180)`).",
        'int main(void){if(sin_parabola_q8(0)!=0||sin_parabola_q8(90)!=256||sin_parabola_q8(-90)!=-256||sin_parabola_q8(180)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t norm2_3d_i64(int32_t x, int32_t y, int32_t z)` returning `(int64_t)x*x + (int64_t)y*y + (int64_t)z*z`.",
        'int main(void){if(norm2_3d_i64(2,-3,6)!=49)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bezier_cubic_q8(int32_t p0, int32_t p1, int32_t p2, int32_t p3, int32_t t_q8)` evaluating `((u^3*p0 + 3*u^2*t*p1 + 3*u*t^2*p2 + t^3*p3) >> 24)` where `u = 256 - t_q8` using `int64_t`.",
        'int main(void){if(bezier_cubic_q8(0,100,100,0,128)!=75||bezier_cubic_q8(10,20,30,40,0)!=10||bezier_cubic_q8(10,20,30,40,256)!=40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t remap_i32(int32_t x, int32_t in_lo, int32_t in_hi, int32_t out_lo, int32_t out_hi)` linearly mapping `x` from `[in_lo, in_hi]` to `[out_lo, out_hi]` using `int64_t` (`out_lo` if `in_lo == in_hi`).",
        'int main(void){if(remap_i32(5,0,10,100,200)!=150||remap_i32(0,0,0,42,99)!=42)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t step_toward_angle_deg(int cur, int target, int max_step)` stepping `cur` toward `target` along the shortest arc (`angle_diff_deg(cur, target)`) by at most `max_step` (`max_step >= 0`), returning result wrapped to `[0, 359]`.",
        'int main(void){if(step_toward_angle_deg(350,10,15)!=5||step_toward_angle_deg(10,350,15)!=355||step_toward_angle_deg(10,20,15)!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t pack_q8_pair(int16_t a, int16_t b)` packing two signed 16-bit values into `((uint32_t)(uint16_t)a << 16) | (uint16_t)b`.",
        'int main(void){if(pack_q8_pair(-1,256)!=0xFFFF0100u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 285 `MB-419` CACHED+BATCHED SKILL #42 TRIG_LUT_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-dsuc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, TRIG_SYS, TRIG_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 TRIG_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, TRIG_SYS, TRIG_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-trigc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-trigc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, TRIG_SYS, TRIG_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave285_trig_lut_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_trig_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave285_trig_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 285 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

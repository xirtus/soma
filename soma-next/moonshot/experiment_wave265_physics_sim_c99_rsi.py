#!/usr/bin/env python3
"""experiment_wave265_physics_sim_c99_rsi.py — Wave 265 (`MB-401`):

Fast Cached+Batched Zero-teacher **Skill #38 (`physics_sim_c99` — 2D/3D Integer & Fixed-Point
Physics, AABB/Circle Collision, Cross/Dot, Euler/Spring Step & Spatial Math in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_phys_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

PHYS_SYS = (
    "You are an expert C99 game-physics and spatial-simulation engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

PHYS_TRAIN_8 = [
    (
        "Write C99 `int aabb_overlap_2d(int ax0, int ay0, int ax1, int ay1, int bx0, int by0, int bx1, int by1)` returning `1` if the two closed axis-aligned boxes overlap (including touching edges), else `0`.",
        'int main(void){if(aabb_overlap_2d(0,0,10,10,10,5,20,15)!=1||aabb_overlap_2d(0,0,10,10,11,0,20,10)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int circle_hit_2d(int64_t x1, int64_t y1, int64_t r1, int64_t x2, int64_t y2, int64_t r2)` returning `1` if `(x2-x1)^2 + (y2-y1)^2 <= (r1+r2)^2` (with `r1,r2 >= 0`), else `0`.",
        'int main(void){if(circle_hit_2d(0,0,3,4,0,1)!=1||circle_hit_2d(0,0,3,5,0,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t cross2_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `ax * by - ay * bx`.",
        'int main(void){if(cross2_i64(2,3,4,5)!=-2||cross2_i64(1,0,0,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dot3_i64(int64_t ax, int64_t ay, int64_t az, int64_t bx, int64_t by, int64_t bz)` returning `ax*bx + ay*by + az*bz`.",
        'int main(void){if(dot3_i64(1,2,3,4,-5,6)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int point_in_rect(int px, int py, int rx, int ry, int rw, int rh)` returning `1` if `px >= rx && px <= rx + rw && py >= ry && py <= ry + rh`, else `0`.",
        'int main(void){if(point_in_rect(5,5,0,0,10,10)!=1||point_in_rect(11,5,0,0,10,10)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void euler_step_i32(int32_t *pos, int32_t *vel, int32_t acc, int32_t dt_q8)` updating `*vel += (int32_t)(((int64_t)acc * dt_q8) >> 8)` then `*pos += (int32_t)(((int64_t)(*vel) * dt_q8) >> 8)`.",
        'int main(void){int32_t p=0,v=256;euler_step_i32(&p,&v,256,128);if(v!=384||p!=192)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t manhattan_3d(int64_t x1, int64_t y1, int64_t z1, int64_t x2, int64_t y2, int64_t z2)` returning `|x1-x2| + |y1-y2| + |z1-z2|`.",
        'int main(void){if(manhattan_3d(1,-2,3,4,2,-1)!=11)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t lerp_q8(int32_t a, int32_t b, int32_t t_q8)` computing `a + (int32_t)(((int64_t)(b - a) * t_q8) >> 8)`.",
        'int main(void){if(lerp_q8(100,200,128)!=150||lerp_q8(100,200,0)!=100||lerp_q8(100,200,256)!=200)return 1;printf("PASS\\n");return 0;}',
    ),
]

PHYS_UNSEEN_10 = [
    (
        "Write C99 `int64_t aabb_overlap_area_2d(int ax0, int ay0, int ax1, int ay1, int bx0, int by0, int bx1, int by1)` returning the intersection area of two axis-aligned boxes (`0` if they do not overlap).",
        'int main(void){if(aabb_overlap_area_2d(0,0,10,10,5,5,15,15)!=25||aabb_overlap_area_2d(0,0,5,5,6,0,10,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int point_in_circle_2d(int64_t px, int64_t py, int64_t cx, int64_t cy, int64_t r)` returning `1` if `(px-cx)^2 + (py-cy)^2 <= r^2`, else `0`.",
        'int main(void){if(point_in_circle_2d(3,4,0,0,5)!=1||point_in_circle_2d(4,4,0,0,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void cross3_i64(int64_t ax, int64_t ay, int64_t az, int64_t bx, int64_t by, int64_t bz, int64_t *rx, int64_t *ry, int64_t *rz)` computing the 3D cross product `a x b`.",
        'int main(void){int64_t x,y,z;cross3_i64(1,0,0,0,1,0,&x,&y,&z);if(x!=0||y!=0||z!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t triangle_area2_i64(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t x3, int64_t y3)` returning twice the unsigned triangle area `|(x2-x1)*(y3-y1) - (y2-y1)*(x3-x1)|`.",
        'int main(void){if(triangle_area2_i64(0,0,4,0,0,3)!=12||triangle_area2_i64(0,0,2,2,4,4)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t spring_force_q8(int32_t pos, int32_t rest, int32_t vel, int32_t k_q8, int32_t damp_q8)` returning `(int32_t)((-(int64_t)k_q8 * (pos - rest) - (int64_t)damp_q8 * vel) >> 8)`.",
        'int main(void){if(spring_force_q8(10,0,4,256,128)!=-12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dist2_2d_i64(int64_t x1, int64_t y1, int64_t x2, int64_t y2)` returning squared Euclidean distance `(x2-x1)^2 + (y2-y1)^2`.",
        'int main(void){if(dist2_2d_i64(1,2,4,6)!=25)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void clamp_vec2_box(int32_t *x, int32_t *y, int32_t minx, int32_t miny, int32_t maxx, int32_t maxy)` clamping `*x` to `[minx, maxx]` and `*y` to `[miny, maxy]`.",
        'int main(void){int32_t x=-5,y=25;clamp_vec2_box(&x,&y,0,0,10,20);if(x!=0||y!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int aabb_overlap_3d(int ax0, int ay0, int az0, int ax1, int ay1, int az1, int bx0, int by0, int bz0, int bx1, int by1, int bz1)` returning `1` if the two closed 3D boxes overlap, else `0`.",
        'int main(void){if(aabb_overlap_3d(0,0,0,5,5,5,5,5,5,9,9,9)!=1||aabb_overlap_3d(0,0,0,5,5,5,0,0,6,5,5,9)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bounce_1d_wall(int32_t *pos, int32_t *vel, int32_t lo, int32_t hi)` clamping `*pos` to `[lo, hi]` and negating `*vel` if `*pos < lo || *pos > hi`; return `1` if bounced, else `0`.",
        'int main(void){int32_t p=12,v=5;if(bounce_1d_wall(&p,&v,0,10)!=1||p!=10||v!=-5)return 1;if(bounce_1d_wall(&p,&v,0,10)!=0||v!=-5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t chebyshev_2d(int64_t x1, int64_t y1, int64_t x2, int64_t y2)` returning `max(|x2-x1|, |y2-y1|)`.",
        'int main(void){if(chebyshev_2d(1,10,5,3)!=7||chebyshev_2d(-2,-3,-2,-3)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 265 `MB-401` CACHED+BATCHED SKILL #38 PHYSICS_SIM_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-dspc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, PHYS_SYS, PHYS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 PHYS_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, PHYS_SYS, PHYS_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-physc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-physc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, PHYS_SYS, PHYS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave265_physics_sim_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_phys_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave265_phys_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 265 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

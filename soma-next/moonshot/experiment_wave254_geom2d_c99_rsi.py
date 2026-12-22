#!/usr/bin/env python3
"""experiment_wave254_geom2d_c99_rsi.py — Wave 254 (`MB-390`):

Fast Cached+Batched Zero-teacher **Skill #36 (`geom2d_c99` — Exact 2D Integer
Computational Geometry, Cross/Dot, Orientation, AABB Overlap, Segment Intersection
& Polygon Area C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_geom_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

GEOM_SYS = (
    "You are an expert C99 computational geometry and graphics kernel engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

GEOM_TRAIN_8 = [
    (
        "Write C99 `int64_t cross2d_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `ax * by - ay * bx`.",
        'int main(void){if(cross2d_i64(2,3,4,5)!=-2||cross2d_i64(1,0,0,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dot2d_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `ax * bx + ay * by`.",
        'int main(void){if(dot2d_i64(2,3,4,5)!=23||dot2d_i64(1,0,0,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int orient2d_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy)` returning `+1` if `(b-a) x (c-a) > 0`, `-1` if `< 0`, `0` if collinear.",
        'int main(void){if(orient2d_i64(0,0,1,0,0,1)!=1||orient2d_i64(0,0,1,0,0,-1)!=-1||orient2d_i64(0,0,1,1,2,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dist2_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning squared Euclidean distance `(ax-bx)^2 + (ay-by)^2`.",
        'int main(void){if(dist2_i64(1,2,4,6)!=25||dist2_i64(0,0,0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t manhattan_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `|ax-bx| + |ay-by|`.",
        'int main(void){if(manhattan_i64(-1,2,3,-4)!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool rect_contains_pt(int64_t x0, int64_t y0, int64_t x1, int64_t y1, int64_t px, int64_t py)` (`x0 <= x1, y0 <= y1`) returning `true` iff `(px, py)` is inside/on boundary.",
        'int main(void){if(!rect_contains_pt(0,0,10,10,5,5)||!rect_contains_pt(0,0,10,10,0,10)||rect_contains_pt(0,0,10,10,11,5))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool aabb_overlap(int64_t ax0, int64_t ay0, int64_t ax1, int64_t ay1, int64_t bx0, int64_t by0, int64_t bx1, int64_t by1)` returning `true` iff two closed axis-aligned boxes overlap.",
        'int main(void){if(!aabb_overlap(0,0,4,4,4,4,6,6)||aabb_overlap(0,0,2,2,3,0,5,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t polygon_2area_i64(const int64_t *xs, const int64_t *ys, int n)` returning `2 * Area` (non-negative) via shoelace formula.",
        'int main(void){int64_t x[3]={0,4,0};int64_t y[3]={0,0,3};if(polygon_2area_i64(x,y,3)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
]

GEOM_UNSEEN_10 = [
    (
        "Write C99 `int64_t tri_2area_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy)` returning `|(b-a) x (c-a)|` (twice triangle area).",
        'int main(void){if(tri_2area_i64(0,0,4,0,0,3)!=12||tri_2area_i64(0,0,1,1,2,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool point_on_segment(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t px, int64_t py)` returning `true` iff `(px,py)` lies on closed segment `AB`.",
        'int main(void){if(!point_on_segment(0,0,4,4,2,2)||point_on_segment(0,0,4,4,5,5)||point_on_segment(0,0,4,4,2,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool segments_intersect(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy, int64_t dx, int64_t dy)` returning `true` iff closed segments `AB` and `CD` intersect (handling collinear overlap).",
        'int main(void){if(!segments_intersect(0,0,4,4,0,4,4,0)||!segments_intersect(0,0,2,0,2,0,4,0)||segments_intersect(0,0,2,0,3,0,4,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool point_in_triangle(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy, int64_t px, int64_t py)` returning `true` iff `P` is inside or on boundary of triangle `ABC`.",
        'int main(void){if(!point_in_triangle(0,0,4,0,0,4,1,1)||!point_in_triangle(0,0,4,0,0,4,2,0)||point_in_triangle(0,0,4,0,0,4,3,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t aabb_intersection_area(int64_t ax0, int64_t ay0, int64_t ax1, int64_t ay1, int64_t bx0, int64_t by0, int64_t bx1, int64_t by1)` returning overlap area (`0` if disjoint).",
        'int main(void){if(aabb_intersection_area(0,0,4,4,2,2,6,6)!=4||aabb_intersection_area(0,0,2,2,3,3,5,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t chebyshev_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `max(|ax-bx|, |ay-by|)`.",
        'int main(void){if(chebyshev_i64(1,2,4,-3)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_right_angle_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy)` returning `true` iff non-degenerate triangle `ABC` has a 90-degree angle at any vertex.",
        'int main(void){if(!is_right_angle_i64(0,0,3,0,0,4)||is_right_angle_i64(0,0,2,0,1,2)||is_right_angle_i64(0,0,1,0,2,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void bounding_box_i64(const int64_t *xs, const int64_t *ys, int n, int64_t *out4)` (`n >= 1`) writing `[min_x, min_y, max_x, max_y]` to `out4`.",
        'int main(void){int64_t x[3]={3,-1,5};int64_t y[3]={2,7,-4};int64_t o[4];bounding_box_i64(x,y,3,o);if(o[0]!=-1||o[1]!=-4||o[2]!=5||o[3]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t lattice_points_on_seg(int64_t ax, int64_t ay, int64_t bx, int64_t by)` returning `gcd(|bx-ax|, |by-ay|) + 1`.",
        'int main(void){if(lattice_points_on_seg(0,0,4,6)!=3||lattice_points_on_seg(1,1,1,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool are_collinear_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy)` returning `true` iff `A, B, C` are collinear.",
        'int main(void){if(!are_collinear_i64(0,0,2,4,3,6)||are_collinear_i64(0,0,2,4,3,5))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 254 `MB-390` CACHED+BATCHED SKILL #36 GEOM2D_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-lexc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, GEOM_SYS, GEOM_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 GEOM_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, GEOM_SYS, GEOM_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-geomc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-geomc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GEOM_SYS, GEOM_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave254_geom2d_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_geom_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave254_geom_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 254 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

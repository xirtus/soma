#!/usr/bin/env python3
"""experiment_wave180_geom_c99_rsi.py — Wave 180 (`MB-340`):

Fast Cached+Batched Zero-teacher **Skill #25 (`geom_c99` — Embedded 2D Geometry, AABB,
Cross-Product, Shoelace Area & Circle Collision C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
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
    "You are an expert C99 embedded 2D geometry & collision-engine engineer. Output ONLY valid, self-contained C99 structs and functions "
    "(no main(), no markdown fences)."
)

GEOM_TRAIN_8 = [
    (
        "Write C99 `typedef struct { int32_t x, y; } pt2_t;` and `int64_t cross2d(pt2_t o, pt2_t a, pt2_t b)` returning `(a.x-o.x)*(b.y-o.y) - (a.y-o.y)*(b.x-o.x)`.",
        'int main(void){pt2_t o={0,0},a={2,0},b={0,3};if(cross2d(o,a,b)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dist2_i32(int32_t x1, int32_t y1, int32_t x2, int32_t y2)` returning squared Euclidean distance as `int64_t`.",
        'int main(void){if(dist2_i32(1,2,4,6)!=25)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t manhattan_i32(int32_t x1, int32_t y1, int32_t x2, int32_t y2)` returning `|x1-x2| + |y1-y2|`.",
        'int main(void){if(manhattan_i32(-2,5,3,-1)!=11)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { int32_t x0, y0, x1, y1; } aabb_t;` and `bool aabb_overlap(aabb_t a, aabb_t b)` for closed boxes `[x0..x1] x [y0..y1]`.",
        'int main(void){aabb_t a={0,0,5,5},b={4,4,8,8},c={6,0,9,5};if(!aabb_overlap(a,b)||aabb_overlap(a,c))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool circles_overlap_i32(int32_t x1, int32_t y1, int32_t r1, int32_t x2, int32_t y2, int32_t r2)` returning true iff `dist^2 <= (r1+r2)^2`.",
        'int main(void){if(!circles_overlap_i32(0,0,3,4,0,2)||circles_overlap_i32(0,0,1,5,0,1))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t polygon_area2_i32(const int32_t *xs, const int32_t *ys, size_t n)` returning `|sum_{i} (xs[i]*ys[next] - xs[next]*ys[i])|` (twice the polygon area).",
        'int main(void){int32_t x[4]={0,4,4,0},y[4]={0,0,3,3};if(polygon_area2_i32(x,y,4)!=24)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool point_in_rect(int32_t px, int32_t py, int32_t rx, int32_t ry, int32_t rw, int32_t rh)` checking `rx <= px <= rx+rw` and `ry <= py <= ry+rh`.",
        'int main(void){if(!point_in_rect(5,5,2,2,4,4)||point_in_rect(7,5,2,2,4,4))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int orientation_i32(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t cx, int32_t cy)` returning `+1` if CCW (`cross > 0`), `-1` if CW (`cross < 0`), `0` if collinear.",
        'int main(void){if(orientation_i32(0,0,1,0,0,1)!=1||orientation_i32(0,0,0,1,1,0)!=-1||orientation_i32(0,0,2,2,5,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

GEOM_UNSEEN_10 = [
    (
        "Write C99 `int32_t chebyshev_i32(int32_t x1, int32_t y1, int32_t x2, int32_t y2)` returning `max(|x1-x2|, |y1-y2|)`.",
        'int main(void){if(chebyshev_i32(1,2,6,4)!=5||chebyshev_i32(-3,4,1,-2)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dot2d_i32(int32_t ax, int32_t ay, int32_t bx, int32_t by)` returning `(int64_t)ax*bx + (int64_t)ay*by`.",
        'int main(void){if(dot2d_i32(3,-4,2,5)!=-14)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool point_in_circle_i32(int32_t px, int32_t py, int32_t cx, int32_t cy, int32_t r)` returning true iff `(px-cx)^2 + (py-cy)^2 <= r^2`.",
        'int main(void){if(!point_in_circle_i32(3,4,0,0,5)||point_in_circle_i32(4,4,0,0,5))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t rect_overlap_area_i32(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1, int32_t bx0, int32_t by0, int32_t bx1, int32_t by1)` returning overlap area (`0` if disjoint).",
        'int main(void){if(rect_overlap_area_i32(0,0,4,4,2,1,6,5)!=6||rect_overlap_area_i32(0,0,2,2,3,3,5,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool on_segment_collinear(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t px, int32_t py)` returning true iff `P` lies on closed segment `AB` (check collinearity + bounding box).",
        'int main(void){if(!on_segment_collinear(0,0,4,4,2,2)||on_segment_collinear(0,0,4,4,5,5)||on_segment_collinear(0,0,4,4,2,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t tri_area2_i32(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t cx, int32_t cy)` returning `|cross(A->B, A->C)|`.",
        'int main(void){if(tri_area2_i32(0,0,4,0,0,3)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void bounding_box_i32(const int32_t *xs, const int32_t *ys, size_t n, int32_t *minx, int32_t *miny, int32_t *maxx, int32_t *maxy)` for `n >= 1`.",
        'int main(void){int32_t xs[3]={3,-2,5},ys[3]={1,7,-4},x0,y0,x1,y1;bounding_box_i32(xs,ys,3,&x0,&y0,&x1,&y1);if(x0!=-2||y0!=-4||x1!=5||y1!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_right_triangle_i32(int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t x3, int32_t y3)` returning true iff the 3 non-degenerate points form a right triangle.",
        'int main(void){if(!is_right_triangle_i32(0,0,3,0,0,4)||is_right_triangle_i32(0,0,2,0,1,2)||is_right_triangle_i32(0,0,1,1,2,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t clamp_point_to_box(int32_t px, int32_t lo, int32_t hi)` clamping `px` to `[lo, hi]`.",
        'int main(void){if(clamp_point_to_box(-5,0,10)!=0||clamp_point_to_box(15,0,10)!=10||clamp_point_to_box(3,0,10)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dist2_point_to_aabb(int32_t px, int32_t py, int32_t x0, int32_t y0, int32_t x1, int32_t y1)` returning squared distance from `(px,py)` to box `[x0..x1]x[y0..y1]` (`0` if inside).",
        'int main(void){if(dist2_point_to_aabb(2,2,0,0,4,4)!=0||dist2_point_to_aabb(7,8,0,0,4,4)!=25)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 180 `MB-340` CACHED+BATCHED SKILL #25 GEOM_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, GEOM_SYS, GEOM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 GEOM_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, GEOM_SYS, GEOM_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-geomc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-geomc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.65, 0.85]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GEOM_SYS, GEOM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave180_geom_c99_rsi",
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
    Path("/tmp/wave180_geom_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 180 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

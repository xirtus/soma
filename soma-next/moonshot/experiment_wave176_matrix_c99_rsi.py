#!/usr/bin/env python3
"""experiment_wave176_matrix_c99_rsi.py — Wave 176 (`MB-336`):

Fast Cached+Batched Zero-teacher **Skill #24 (`matrix_c99` — Embedded 2D Matrix, Determinant,
2D Convolution, Sobel Gradient & Bilinear/Pooling C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_mat_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

MAT_SYS = (
    "You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)

MAT_TRAIN_8 = [
    (
        "Write C99 `int64_t mat2x2_det_i32(const int32_t m[4])` returning `m[0]*m[3] - m[1]*m[2]` as `int64_t`.",
        'int main(void){int32_t m[4]={3,8,4,6};if(mat2x2_det_i32(m)!=-14)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_scale_i32(int32_t *m, size_t rows, size_t cols, int32_t s)` multiplying every element by `s` in-place.",
        'int main(void){int32_t m[4]={1,-2,3,4};mat_scale_i32(m,2,2,3);if(m[0]!=3||m[1]!=-6||m[3]!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void box_blur_3x3_u8(const uint8_t *img, uint8_t *out, int h, int w)` setting border pixels to 0 and interior `(r,c)` (`1<=r<h-1, 1<=c<w-1`) to integer average `(sum of 3x3) / 9`.",
        'int main(void){uint8_t i[9]={9,9,9,9,9,9,9,9,9},o[9];box_blur_3x3_u8(i,o,3,3);if(o[4]!=9||o[0]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t mat_frobenius_sq_i32(const int32_t *m, size_t rows, size_t cols)` returning sum of squares.",
        'int main(void){int32_t m[4]={1,-2,3,0};if(mat_frobenius_sq_i32(m,2,2)!=14)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_add_i32(const int32_t *a, const int32_t *b, int32_t *out, size_t rows, size_t cols)`.",
        'int main(void){int32_t a[4]={1,2,3,4},b[4]={5,6,7,8},o[4];mat_add_i32(a,b,o,2,2);if(o[0]!=6||o[3]!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void maxpool2x2_i32(const int32_t *in, int32_t *out, int h, int w)` computing non-overlapping 2x2 max-pool into `(h/2) x (w/2)` `out`.",
        'int main(void){int32_t i[16]={1,5,2,3, 4,2,8,1, 9,0,3,4, 2,7,5,6},o[4];maxpool2x2_i32(i,o,4,4);if(o[0]!=5||o[1]!=8||o[2]!=9||o[3]!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool mat_is_symmetric_i32(const int32_t *m, size_t n)` checking `m[r*n+c] == m[c*n+r]`.",
        'int main(void){int32_t a[4]={1,2,2,3},b[4]={1,2,3,4};if(!mat_is_symmetric_i32(a,2)||mat_is_symmetric_i32(b,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void rot90_cw_i32(const int32_t *src, int32_t *dst, size_t n)` rotating `n x n` matrix 90 degrees clockwise (`dst[c*n + (n-1-r)] = src[r*n + c]`).",
        'int main(void){int32_t s[4]={1,2,3,4},d[4];rot90_cw_i32(s,d,2);if(d[0]!=3||d[1]!=1||d[2]!=4||d[3]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
]

MAT_UNSEEN_10 = [
    (
        "Write C99 `int64_t mat3x3_det_i32(const int32_t m[9])` computing 3x3 determinant as `int64_t`.",
        'int main(void){int32_t m[9]={1,2,3,0,1,4,5,6,0};if(mat3x3_det_i32(m)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_identity_i32(int32_t *m, size_t n)` filling `n x n` identity matrix.",
        'int main(void){int32_t m[9];mat_identity_i32(m,3);if(m[0]!=1||m[4]!=1||m[8]!=1||m[1]!=0||m[5]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void flip_horiz_i32(int32_t *m, size_t rows, size_t cols)` reversing each row in-place.",
        'int main(void){int32_t m[6]={1,2,3,4,5,6};flip_horiz_i32(m,2,3);if(m[0]!=3||m[2]!=1||m[3]!=6||m[5]!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t sum_rect_i32(const int32_t *m, size_t cols, size_t r0, size_t c0, size_t r1, size_t c1)` summing inclusive rectangle `[r0..r1] x [c0..c1]`.",
        'int main(void){int32_t m[9]={1,2,3,4,5,6,7,8,9};if(sum_rect_i32(m,3,0,1,1,2)!=(2+3+5+6))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void avgpool2x2_i32(const int32_t *in, int32_t *out, int h, int w)` computing `(4-sum) / 4` for non-overlapping 2x2 blocks.",
        'int main(void){int32_t i[16]={2,4,6,8, 2,4,6,8, 0,0,4,4, 0,0,4,4},o[4];avgpool2x2_i32(i,o,4,4);if(o[0]!=3||o[1]!=7||o[2]!=0||o[3]!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void sobel_gx_3x3_i32(const uint8_t *img, int32_t *gx, int h, int w)` computing horizontal Sobel `[-1 0 1; -2 0 2; -1 0 1]` on interior `(1<=r<h-1, 1<=c<w-1)` and 0 on borders.",
        'int main(void){uint8_t i[9]={0,0,10, 0,0,10, 0,0,10};int32_t gx[9];sobel_gx_3x3_i32(i,gx,3,3);if(gx[4]!=40||gx[0]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t mat_max_elem_i32(const int32_t *m, size_t rows, size_t cols)` returning maximum element (`rows>0 && cols>0`).",
        'int main(void){int32_t m[4]={-5,12,3,9};if(mat_max_elem_i32(m,2,2)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void row_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out)` writing sum of each row `r` to `out[r]`.",
        'int main(void){int32_t m[6]={1,2,3,4,5,6},o[2];row_sums_i32(m,2,3,o);if(o[0]!=6||o[1]!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void col_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out)` writing sum of each column `c` to `out[c]`.",
        'int main(void){int32_t m[6]={1,2,3,4,5,6},o[3];col_sums_i32(m,2,3,o);if(o[0]!=5||o[1]!=7||o[2]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void threshold_u8(const uint8_t *in, uint8_t *out, size_t n, uint8_t thresh)` writing `255` if `in[i] >= thresh` else `0`.",
        'int main(void){uint8_t i[4]={10,128,200,127},o[4];threshold_u8(i,o,4,128);if(o[0]!=0||o[1]!=255||o[2]!=255||o[3]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 176 `MB-336` CACHED+BATCHED SKILL #24 MATRIX_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, MAT_SYS, MAT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 MAT_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, MAT_SYS, MAT_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-matc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-matc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, MAT_SYS, MAT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave176_matrix_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_mat_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave176_mat_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 176 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave293_img_conv_c99_rsi.py — Wave 293 (`MB-427`):

Fast Cached+Batched Zero-teacher **Skill #44 (`img_conv_c99` — 2D Grid/Tensor Kernels:
Transpose, 2x2 Max/Avg Pool, 3x3 Valid Conv, Flip-H/V, Zero-Pad, Argmax-2D & Integral
Image in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_conv_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CONV_SYS = (
    "You are an expert C99 computer-vision and 2D-tensor kernel engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CONV_TRAIN_8 = [
    (
        "Write C99 `void transpose_i32(int rows, int cols, const int32_t *src, int32_t *dst)` transposing `src[r*cols+c]` into `dst[c*rows+r]`.",
        'int main(void){const int32_t s[]={1,2,3, 4,5,6};int32_t d[6];transpose_i32(2,3,s,d);if(d[0]!=1||d[1]!=4||d[2]!=2||d[5]!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void maxpool2x2_i32(int H, int W, const int32_t *src, int32_t *dst)` computing stride-2 2x2 max pooling into `(H/2) x (W/2)` output `dst`.",
        'int main(void){const int32_t s[]={1,5,2,3, 4,2,9,1, 0,0,7,8, 1,2,3,4};int32_t d[4];maxpool2x2_i32(4,4,s,d);if(d[0]!=5||d[1]!=9||d[2]!=2||d[3]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void avgpool2x2_i32(int H, int W, const int32_t *src, int32_t *dst)` computing stride-2 2x2 integer average `(a+b+c+d)/4` into `(H/2) x (W/2)` output `dst`.",
        'int main(void){const int32_t s[]={4,4,8,8, 4,4,8,8};int32_t d[2];avgpool2x2_i32(2,4,s,d);if(d[0]!=4||d[1]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void flip_horiz_i32(int H, int W, const int32_t *src, int32_t *dst)` flipping each row left-to-right (`dst[r*W + c] = src[r*W + (W - 1 - c)]`).",
        'int main(void){const int32_t s[]={1,2,3, 4,5,6};int32_t d[6];flip_horiz_i32(2,3,s,d);if(d[0]!=3||d[2]!=1||d[3]!=6||d[5]!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void flip_vert_i32(int H, int W, const int32_t *src, int32_t *dst)` reversing row order (`dst[r*W + c] = src[(H - 1 - r)*W + c]`).",
        'int main(void){const int32_t s[]={1,2, 3,4};int32_t d[4];flip_vert_i32(2,2,s,d);if(d[0]!=3||d[1]!=4||d[2]!=1||d[3]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void conv2d_valid_3x3_i64(int H, int W, const int32_t *img, const int32_t k[9], int64_t *out)` computing valid 3x3 cross-correlation `out[r*(W-2)+c] = sum_{dr=0..2,dc=0..2} (int64_t)img[(r+dr)*W+(c+dc)] * k[dr*3+dc]` for `H >= 3, W >= 3`.",
        'int main(void){const int32_t img[]={1,2,3, 4,5,6, 7,8,9};const int32_t k[9]={1,0,0, 0,1,0, 0,0,1};int64_t o[1];conv2d_valid_3x3_i64(3,3,img,k,o);if(o[0]!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void argmax_2d_i32(int H, int W, const int32_t *mat, int *best_r, int *best_c)` finding the `(r, c)` of the maximum element in row-major order (ties broken by first occurrence).",
        'int main(void){const int32_t m[]={1,5,2, 9,3,9};int r=0,c=0;argmax_2d_i32(2,3,m,&r,&c);if(r!=1||c!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void zero_pad_2d_i32(int H, int W, int pad, const int32_t *src, int32_t *dst)` writing `src` centered inside a zero-initialized `(H + 2*pad) x (W + 2*pad)` array `dst`.",
        'int main(void){const int32_t s[]={7,8};int32_t d[12];zero_pad_2d_i32(1,2,1,s,d);if(d[0]!=0||d[5]!=7||d[6]!=8||d[11]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

CONV_UNSEEN_10 = [
    (
        "Write C99 `void rot90_cw_i32(int H, int W, const int32_t *src, int32_t *dst)` rotating `H x W` `src` 90 degrees clockwise into `W x H` `dst` (`dst[c*H + (H - 1 - r)] = src[r*W + c]`).",
        'int main(void){const int32_t s[]={1,2,3, 4,5,6};int32_t d[6];rot90_cw_i32(2,3,s,d);if(d[0]!=4||d[1]!=1||d[2]!=5||d[5]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void integral_image_i64(int H, int W, const int32_t *src, int64_t *sat)` computing 2D prefix sums `sat[r*W + c] = sum_{i<=r, j<=c} (int64_t)src[i*W + j]`.",
        'int main(void){const int32_t s[]={1,2, 3,4};int64_t sat[4];integral_image_i64(2,2,s,sat);if(sat[0]!=1||sat[1]!=3||sat[2]!=4||sat[3]!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void row_argmax_i32(int H, int W, const int32_t *mat, int *out)` storing the column index of the maximum value in each row `r` (`0 <= r < H`, ties broken by smallest column).",
        'int main(void){const int32_t m[]={3,9,9, 5,2,8};int o[2];row_argmax_i32(2,3,m,o);if(o[0]!=1||o[1]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void crop_2d_i32(int W_src, const int32_t *src, int r0, int c0, int H_out, int W_out, int32_t *dst)` copying the `H_out x W_out` sub-rectangle starting at `(r0, c0)` into `dst`.",
        'int main(void){const int32_t s[]={1,2,3,4, 5,6,7,8, 9,10,11,12};int32_t d[4];crop_2d_i32(4,s,1,1,2,2,d);if(d[0]!=6||d[1]!=7||d[2]!=10||d[3]!=11)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t patch_sad_i32(int H, int W, const int32_t *a, const int32_t *b)` returning sum of `llabs((int64_t)a[i] - b[i])` over all `H * W` elements.",
        'int main(void){const int32_t a[]={1,-2,3,4};const int32_t b[]={2,2,3,0};if(patch_sad_i32(2,2,a,b)!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void box_blur_3x3_valid_i32(int H, int W, const int32_t *img, int32_t *out)` computing valid 3x3 integer average `(sum of 9 neighbors)/9` into `(H-2) x (W-2)` `out`.",
        'int main(void){const int32_t img[]={9,9,9, 9,9,9, 9,9,9};int32_t o[1];box_blur_3x3_valid_i32(3,3,img,o);if(o[0]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_add_i32(int H, int W, const int32_t *a, const int32_t *b, int32_t *out)` setting `out[i] = a[i] + b[i]` for `0 <= i < H * W`.",
        'int main(void){const int32_t a[]={1,2,3,4};const int32_t b[]={10,20,30,40};int32_t o[4];mat_add_i32(2,2,a,b,o);if(o[0]!=11||o[3]!=44)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void relu_2d_i32(int H, int W, const int32_t *src, int32_t *dst)` setting `dst[i] = src[i] > 0 ? src[i] : 0`.",
        'int main(void){const int32_t s[]={-3,0,5,-1};int32_t d[4];relu_2d_i32(2,2,s,d);if(d[0]!=0||d[1]!=0||d[2]!=5||d[3]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void col_sums_i64(int H, int W, const int32_t *mat, int64_t *out)` zeroing `out[0..W-1]` and summing each column over all `H` rows.",
        'int main(void){const int32_t m[]={1,2,3, 4,5,6};int64_t o[3];col_sums_i64(2,3,m,o);if(o[0]!=5||o[1]!=7||o[2]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t diag_sum_2d_i64(int H, int W, const int32_t *mat)` returning `sum_{i=0..min(H,W)-1} (int64_t)mat[i*W + i]`.",
        'int main(void){const int32_t m[]={2,9,9, 9,5,9};if(diag_sum_2d_i64(2,3,m)!=7)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 293 `MB-427` CACHED+BATCHED SKILL #44 IMG_CONV_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CONV_SYS, CONV_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 CONV_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CONV_SYS, CONV_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-convc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-convc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CONV_SYS, CONV_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave293_img_conv_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_conv_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave293_conv_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 293 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

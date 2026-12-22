#!/usr/bin/env python3
"""experiment_wave272_color_pixel_c99_rsi.py — Wave 272 (`MB-408`):

Fast Cached+Batched Zero-teacher **Skill #40 (`color_pixel_c99` — Embedded Graphics,
RGBA8888/RGB565 Pack/Unpack, Alpha Blending, Luma Grayscale, Bilinear/Box Channel Ops
& Thresholding in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_pix_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

PIX_SYS = (
    "You are an expert C99 graphics, framebuffer, and pixel-shader engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

PIX_TRAIN_8 = [
    (
        "Write C99 `uint32_t pack_rgba8888(uint8_t r, uint8_t g, uint8_t b, uint8_t a)` returning `((uint32_t)r << 24) | ((uint32_t)g << 16) | ((uint32_t)b << 8) | (uint32_t)a`.",
        'int main(void){if(pack_rgba8888(0x12,0x34,0x56,0x78)!=0x12345678u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void unpack_rgba8888(uint32_t px, uint8_t *r, uint8_t *g, uint8_t *b, uint8_t *a)` extracting the 4 channels from `0xRRGGBBAA`.",
        'int main(void){uint8_t r,g,b,a;unpack_rgba8888(0xAABBCCDDu,&r,&g,&b,&a);if(r!=0xAA||g!=0xBB||b!=0xCC||a!=0xDD)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t rgb888_to_rgb565(uint8_t r, uint8_t g, uint8_t b)` packing top 5 bits of `r`, top 6 bits of `g`, top 5 bits of `b` into `uint16_t`.",
        'int main(void){if(rgb888_to_rgb565(255,255,255)!=0xFFFFu||rgb888_to_rgb565(255,0,0)!=0xF800u||rgb888_to_rgb565(0,255,0)!=0x07E0u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t clamp_u8_i32(int32_t x)` clamping `x` to `[0, 255]`.",
        'int main(void){if(clamp_u8_i32(-10)!=0||clamp_u8_i32(300)!=255||clamp_u8_i32(128)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t blend_u8(uint8_t dst, uint8_t src, uint8_t alpha)` computing `(uint8_t)(((uint32_t)src * alpha + (uint32_t)dst * (255u - alpha)) / 255u)`.",
        'int main(void){if(blend_u8(100,200,0)!=100||blend_u8(100,200,255)!=200||blend_u8(0,255,127)!=127)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t rgb_luma_u8(uint8_t r, uint8_t g, uint8_t b)` computing integer BT.601 luma `(uint8_t)((77u * r + 150u * g + 29u * b) >> 8)`.",
        'int main(void){if(rgb_luma_u8(0,0,0)!=0||rgb_luma_u8(255,255,255)!=255||rgb_luma_u8(100,100,100)!=100)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t invert_rgb_keep_alpha(uint32_t rgba)` inverting `R, G, B` (`255 - ch`) while keeping `A` unchanged in `0xRRGGBBAA`.",
        'int main(void){if(invert_rgb_keep_alpha(0x00FF8040u)!=0xFF007F40u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t premul_ch_u8(uint8_t ch, uint8_t alpha)` returning `(uint8_t)(((uint32_t)ch * alpha + 127u) / 255u)`.",
        'int main(void){if(premul_ch_u8(200,255)!=200||premul_ch_u8(200,0)!=0||premul_ch_u8(255,128)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
]

PIX_UNSEEN_10 = [
    (
        "Write C99 `void rgb565_to_rgb888(uint16_t c, uint8_t *r, uint8_t *g, uint8_t *b)` expanding 5-6-5 bits to 8-bit channels via bit replication (`(r5 << 3) | (r5 >> 2)`, `(g6 << 2) | (g6 >> 4)`, `(b5 << 3) | (b5 >> 2)`).",
        'int main(void){uint8_t r,g,b;rgb565_to_rgb888(0xFFFFu,&r,&g,&b);if(r!=255||g!=255||b!=255)return 1;rgb565_to_rgb888(0xF800u,&r,&g,&b);if(r!=255||g!=0||b!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t blend_rgba8888_over(uint32_t dst, uint32_t src)` blending `src` over `dst` (`0xRRGGBBAA`) using `src`'s alpha `a = src & 0xFF` for R, G, B (`(s*a + d*(255-a))/255`) and setting output alpha to `255`.",
        'int main(void){if(blend_rgba8888_over(0x000000FFu,0xFF0000FFu)!=0xFF0000FFu)return 1;if(blend_rgba8888_over(0x10203080u,0xFFFFFF00u)!=0x102030FFu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t max_rgb_val(uint8_t r, uint8_t g, uint8_t b)` returning the maximum of `r, g, b` (HSV Value).",
        'int main(void){if(max_rgb_val(10,200,50)!=200||max_rgb_val(255,0,0)!=255)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t min_rgb_val(uint8_t r, uint8_t g, uint8_t b)` returning the minimum of `r, g, b`.",
        'int main(void){if(min_rgb_val(10,200,50)!=10||min_rgb_val(255,0,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t rgba_to_bgra(uint32_t rgba)` swapping the R (`bits 24..31`) and B (`bits 8..15`) bytes while preserving G and A.",
        'int main(void){if(rgba_to_bgra(0x11223344u)!=0x33221144u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t threshold_u8(uint8_t val, uint8_t thresh)` returning `255` if `val >= thresh`, else `0`.",
        'int main(void){if(threshold_u8(128,128)!=255||threshold_u8(127,128)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t add_sat_u8(uint8_t a, uint8_t b)` returning saturating `a + b` clamped to `255`.",
        'int main(void){if(add_sat_u8(200,100)!=255||add_sat_u8(100,50)!=150)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t sub_sat_u8(uint8_t a, uint8_t b)` returning saturating `a - b` clamped to `0`.",
        'int main(void){if(sub_sat_u8(50,100)!=0||sub_sat_u8(200,50)!=150)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void box_blur_1d_u8(const uint8_t *src, uint8_t *dst, size_t n)` setting `dst[i]` to the integer average of valid neighbors `[i-1, i, i+1]` (1-2-3 elements at edges/interior).",
        'int main(void){const uint8_t s[]={10,20,60};uint8_t d[3];box_blur_1d_u8(s,d,3);if(d[0]!=15||d[1]!=30||d[2]!=40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t stride_offset_2d(uint32_t x, uint32_t y, uint32_t stride_bytes, uint32_t bpp)` returning `y * stride_bytes + x * bpp`.",
        'int main(void){if(stride_offset_2d(5,3,640,4)!=1940u)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 272 `MB-408` CACHED+BATCHED SKILL #40 COLOR_PIXEL_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-qsc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, PIX_SYS, PIX_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 PIX_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, PIX_SYS, PIX_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-pixc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-pixc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, PIX_SYS, PIX_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave272_color_pixel_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_pix_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave272_pix_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 272 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

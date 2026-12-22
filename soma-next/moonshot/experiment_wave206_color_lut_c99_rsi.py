#!/usr/bin/env python3
"""experiment_wave206_color_lut_c99_rsi.py — Wave 206 (`MB-366`):

Fast Cached+Batched Zero-teacher **Skill #30 (`color_lut_c99` — Embedded RGBA8888,
Alpha Blending, Luma/Grayscale, Gamma LUT & 1D Row/Box Filter C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_color_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CLR_SYS = (
    "You are an expert C99 embedded graphics and pixel-pipeline engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CLR_TRAIN_8 = [
    (
        "Write C99 `uint32_t pack_rgba8888(uint8_t r, uint8_t g, uint8_t b, uint8_t a)` returning `((uint32_t)r<<24)|((uint32_t)g<<16)|((uint32_t)b<<8)|a`.",
        'int main(void){if(pack_rgba8888(0x11,0x22,0x33,0x44)!=0x11223344u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t rgb_luma_bt601(uint8_t r, uint8_t g, uint8_t b)` returning `(uint8_t)((77u*r + 150u*g + 29u*b) >> 8)`.",
        'int main(void){if(rgb_luma_bt601(255,255,255)!=255||rgb_luma_bt601(0,0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t alpha_blend_ch(uint8_t fg, uint8_t bg, uint8_t alpha)` returning `(uint8_t)((alpha * (uint32_t)fg + (255u - alpha) * (uint32_t)bg) / 255u)`.",
        'int main(void){if(alpha_blend_ch(200,100,255)!=200||alpha_blend_ch(200,100,0)!=100)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void apply_lut_u8(const uint8_t *in, uint8_t *out, size_t n, const uint8_t lut[256])` setting `out[i] = lut[in[i]]`.",
        'int main(void){uint8_t lut[256];for(int i=0;i<256;i++)lut[i]=(uint8_t)(255-i);uint8_t a[2]={0,255},o[2];apply_lut_u8(a,o,2,lut);if(o[0]!=255||o[1]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void invert_u8(uint8_t *buf, size_t n)` replacing each byte `buf[i]` with `255 - buf[i]`.",
        'int main(void){uint8_t b[3]={0,100,255};invert_u8(b,3);if(b[0]!=255||b[1]!=155||b[2]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t premult_ch(uint8_t c, uint8_t a)` returning `(uint8_t)(((uint32_t)c * a + 127u) / 255u)`.",
        'int main(void){if(premult_ch(255,128)!=128||premult_ch(200,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void rgb565_to_rgb888(uint16_t p, uint8_t *r, uint8_t *g, uint8_t *b)` expanding 5/6/5 bits to 8-bit (`(x<<3)|(x>>2)` for R/B, `(g6<<2)|(g6>>4)` for G).",
        'int main(void){uint8_t r,g,b;rgb565_to_rgb888(0xFFFFu,&r,&g,&b);if(r!=255||g!=255||b!=255)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t clamp_u8_i32(int32_t x)` clamping `x` to `[0, 255]`.",
        'int main(void){if(clamp_u8_i32(-5)!=0||clamp_u8_i32(300)!=255||clamp_u8_i32(42)!=42)return 1;printf("PASS\\n");return 0;}',
    ),
]

CLR_UNSEEN_10 = [
    (
        "Write C99 `void unpack_rgba8888(uint32_t px, uint8_t *r, uint8_t *g, uint8_t *b, uint8_t *a)` extracting R,G,B,A from `(r<<24)|(g<<16)|(b<<8)|a`.",
        'int main(void){uint8_t r,g,b,a;unpack_rgba8888(0x11223344u,&r,&g,&b,&a);if(r!=0x11||g!=0x22||b!=0x33||a!=0x44)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t rgb_luma_bt709(uint8_t r, uint8_t g, uint8_t b)` returning `(uint8_t)((54u*r + 183u*g + 19u*b) >> 8)`.",
        'int main(void){if(rgb_luma_bt709(255,255,255)!=255||rgb_luma_bt709(0,0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t blend_rgba_over(uint32_t fg, uint32_t bg)` blending `fg` over `bg` channels R,G,B using `fg`'s alpha `(fg & 0xFF)` and setting output alpha to `255` (`0xRRGGBBAA`).",
        'int main(void){if(blend_rgba_over(0xFF0000FFu,0x00FF00FFu)!=0xFF0000FFu||blend_rgba_over(0xFF000000u,0x00FF00FFu)!=0x00FF00FFu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t lerp_u8(uint8_t a, uint8_t b, uint8_t t)` returning `(uint8_t)(a + (((int32_t)(b - a) * t) / 255))`.",
        'int main(void){if(lerp_u8(0,255,255)!=255||lerp_u8(10,20,0)!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void swap_rb_rgba_inplace(uint32_t *pixels, size_t n)` swapping the R (`bits 24..31`) and B (`bits 8..15`) bytes in each `0xRRGGBBAA` pixel.",
        'int main(void){uint32_t p[1]={0x11223344u};swap_rb_rgba_inplace(p,1);if(p[0]!=0x33221144u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void add_brightness_u8(uint8_t *buf, size_t n, int32_t delta)` adding `delta` to each byte and clamping to `[0, 255]`.",
        'int main(void){uint8_t b[3]={10,250,100};add_brightness_u8(b,3,20);if(b[0]!=30||b[1]!=255||b[2]!=120)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void row_diff_abs_u8(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n)` setting `out[i] = |a[i] - b[i]|`.",
        'int main(void){const uint8_t a[3]={10,200,50},b[3]={40,100,50};uint8_t o[3];row_diff_abs_u8(a,b,o,3);if(o[0]!=30||o[1]!=100||o[2]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void box1d_3_u8(const uint8_t *in, uint8_t *out, size_t n)` setting `out[0]=in[0]`, `out[n-1]=in[n-1]`, and interior `out[i]=(in[i-1]+in[i]+in[i+1])/3` (`n>=2`).",
        'int main(void){const uint8_t a[4]={3,6,9,12};uint8_t o[4];box1d_3_u8(a,o,4);if(o[0]!=3||o[1]!=6||o[2]!=9||o[3]!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t pack_argb4444(uint8_t a, uint8_t r, uint8_t g, uint8_t b)` packing upper 4 bits of each channel into `((a>>4)<<12)|((r>>4)<<8)|((g>>4)<<4)|(b>>4)`.",
        'int main(void){if(pack_argb4444(0xF0,0xA0,0x50,0x10)!=0xFA51u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t max_channel_rgb(uint8_t r, uint8_t g, uint8_t b)` returning `max(r, g, b)`.",
        'int main(void){if(max_channel_rgb(10,220,50)!=220||max_channel_rgb(99,10,5)!=99)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 206 `MB-366` CACHED+BATCHED SKILL #30 COLOR_LUT_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CLR_SYS, CLR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 CLR_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CLR_SYS, CLR_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-colorc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-colorc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CLR_SYS, CLR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave206_color_lut_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_color_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave206_color_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 206 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

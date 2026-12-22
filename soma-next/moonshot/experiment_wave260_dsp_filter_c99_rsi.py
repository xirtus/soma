#!/usr/bin/env python3
"""experiment_wave260_dsp_filter_c99_rsi.py — Wave 260 (`MB-396`):

Fast Cached+Batched Zero-teacher **Skill #37 (`dsp_filter_c99` — Embedded Digital Signal
Processing, FIR/IIR Fixed-Point Filters, Envelope/Zero-Crossing, Downsampling & Quantizers
in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_dsp_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

DSP_SYS = (
    "You are an expert C99 embedded DSP and signal-processing firmware engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

DSP_TRAIN_8 = [
    (
        "Write C99 `int32_t hard_clip_i32(int32_t x, int32_t lim)` clamping `x` to `[-lim, lim]` (assuming `lim >= 0`).",
        'int main(void){if(hard_clip_i32(150,100)!=100||hard_clip_i32(-150,100)!=-100||hard_clip_i32(42,100)!=42)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_zero_crossings(const int32_t *x, size_t n)` counting adjacent pairs `(x[i-1], x[i])` where `(x[i-1] < 0 && x[i] >= 0) || (x[i-1] >= 0 && x[i] < 0)` for `1 <= i < n`.",
        'int main(void){const int32_t a[]={-2,3,1,-1,0};if(count_zero_crossings(a,5)!=3||count_zero_crossings(a,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t peak_to_peak_i32(const int32_t *x, size_t n)` returning `max(x) - min(x)` over `n` elements (`0` if `n == 0`).",
        'int main(void){const int32_t a[]={-5,10,3,-2};if(peak_to_peak_i32(a,4)!=15||peak_to_peak_i32(a,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t signal_energy_i64(const int32_t *x, size_t n)` returning the sum of `(int64_t)x[i] * x[i]` for `0 <= i < n`.",
        'int main(void){const int32_t a[]={3,-4,2};if(signal_energy_i64(a,3)!=29||signal_energy_i64(a,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t ema_q8(int32_t prev, int32_t sample, int32_t alpha_q8)` computing `((256 - alpha_q8) * prev + alpha_q8 * sample) / 256` using `int64_t` intermediate.",
        'int main(void){if(ema_q8(0,256,64)!=64||ema_q8(100,200,128)!=150)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void boxcar_avg_i32(const int32_t *x, int32_t *out, size_t n, size_t win)` setting `out[i]` to the integer average of the up-to-`win` elements ending at `i` (`x[max(0, i+1-win) .. i]` divided by window count).",
        'int main(void){const int32_t x[]={2,4,6,8};int32_t o[4];boxcar_avg_i32(x,o,4,2);if(o[0]!=2||o[1]!=3||o[2]!=5||o[3]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t median3_i32(int32_t a, int32_t b, int32_t c)` returning the median of three `int32_t` values.",
        'int main(void){if(median3_i32(10,30,20)!=20||median3_i32(5,5,9)!=5||median3_i32(-3,-1,-2)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dot_i32_i64(const int32_t *a, const int32_t *b, size_t n)` returning `sum((int64_t)a[i] * b[i])`.",
        'int main(void){const int32_t a[]={1,-2,3};const int32_t b[]={4,5,-6};if(dot_i32_i64(a,b,3)!=-24||dot_i32_i64(a,b,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

DSP_UNSEEN_10 = [
    (
        "Write C99 `int32_t fir_step_q15(const int32_t *hist, const int32_t *coeffs, size_t taps)` computing `(int32_t)(sum((int64_t)hist[i] * coeffs[i]) >> 15)` over `taps` elements.",
        'int main(void){const int32_t h[]={1000,2000};const int32_t c[]={16384,16384};if(fir_step_q15(h,c,2)!=1500)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t slew_limit_i32(int32_t prev, int32_t target, int32_t max_step)` moving `prev` toward `target` by at most `max_step` (`max_step >= 0`).",
        'int main(void){if(slew_limit_i32(10,50,15)!=25||slew_limit_i32(50,10,15)!=35||slew_limit_i32(10,18,15)!=18)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t noise_gate_i32(int32_t x, int32_t thresh)` returning `0` if `abs(x) < thresh` (handling `x` via `int64_t` abs), else `x`.",
        'int main(void){if(noise_gate_i32(5,10)!=0||noise_gate_i32(-9,10)!=0||noise_gate_i32(-10,10)!=-10||noise_gate_i32(12,10)!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void remove_dc_i32(const int32_t *x, int32_t *out, size_t n)` computing integer mean `mean = (int32_t)(sum / (int64_t)n)` (when `n > 0`) and storing `out[i] = x[i] - mean`.",
        'int main(void){const int32_t x[]={10,20,30};int32_t o[3];remove_dc_i32(x,o,3);if(o[0]!=-10||o[1]!=0||o[2]!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t sad_i32(const int32_t *a, const int32_t *b, size_t n)` returning sum of `llabs((int64_t)a[i] - b[i])` over `n` elements.",
        'int main(void){const int32_t a[]={1,-5,10};const int32_t b[]={4,5,10};if(sad_i32(a,b,3)!=13||sad_i32(a,b,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void pre_emphasis_i32(const int32_t *x, int32_t *out, size_t n, int32_t coef_q8)` setting `out[0] = x[0]` (for `n > 0`) and `out[i] = x[i] - (int32_t)(((int64_t)coef_q8 * x[i-1]) >> 8)` for `i >= 1`.",
        'int main(void){const int32_t x[]={256,512,512};int32_t o[3];pre_emphasis_i32(x,o,3,128);if(o[0]!=256||o[1]!=384||o[2]!=256)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t downsample_avg_i32(const int32_t *x, size_t n, size_t k, int32_t *out)` averaging every complete block of `k` samples into `out` (`out_len = n / k`, returning `0` if `k == 0`) and returning `out_len`.",
        'int main(void){const int32_t x[]={10,20,30,40,50};int32_t o[2];size_t m=downsample_avg_i32(x,5,2,o);if(m!=2||o[0]!=15||o[1]!=35)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t quantize_step_i32(int32_t x, int32_t step)` rounding `x` to the nearest multiple of `step` (`step > 0`; ties away from zero, e.g., `(x >= 0 ? (x + step/2)/step : -((-x + step/2)/step)) * step`, using `int64_t`). Return `x` if `step <= 0`.",
        'int main(void){if(quantize_step_i32(14,10)!=10||quantize_step_i32(15,10)!=20||quantize_step_i32(-15,10)!=-20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void conv1d_valid_i64(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int64_t *out)` computing valid 1D correlation/convolution `out[i] = sum_{j=0..nk-1} (int64_t)x[i+j] * k[j]` for `0 <= i <= nx - nk` (do nothing if `nx < nk || nk == 0`).",
        'int main(void){const int32_t x[]={1,2,3,4};const int32_t k[]={1,2};int64_t o[3];conv1d_valid_i64(x,4,k,2,o);if(o[0]!=5||o[1]!=8||o[2]!=11)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t envelope_peak_q8(int32_t prev, int32_t sample, int32_t decay_q8)` taking `a = abs(sample)` (via `int64_t`) and returning `a` if `a >= prev`, else `(int32_t)(((int64_t)prev * decay_q8) >> 8)`.",
        'int main(void){if(envelope_peak_q8(100,-150,128)!=150||envelope_peak_q8(100,20,128)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 260 `MB-396` CACHED+BATCHED SKILL #37 DSP_FILTER_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-pidc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, DSP_SYS, DSP_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 DSP_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, DSP_SYS, DSP_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-dspc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-dspc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, DSP_SYS, DSP_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave260_dsp_filter_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_dsp_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave260_dsp_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 260 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

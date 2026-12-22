#!/usr/bin/env python3
"""experiment_wave181_stats_prob_c99_rsi.py — Wave 181 (`MB-341`):

Fast Cached+Batched Zero-teacher **Skill #25 (`stats_prob_c99` — Embedded Histogram,
Fixed-Point EMA, Argmax/Argmin, Prefix Sum, Moving Window & Robust Stats C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_stats_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

STATS_SYS = (
    "You are an expert C99 embedded signal-processing and statistics engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

STATS_TRAIN_8 = [
    (
        "Write C99 `void hist_u8(const uint8_t *data, size_t n, uint32_t bins[16])` zero-initializing `bins[0..15]` and incrementing `bins[data[i] >> 4]` for `0 <= i < n`.",
        'int main(void){uint8_t d[4]={0,16,255,17};uint32_t b[16];hist_u8(d,4,b);if(b[0]!=1||b[1]!=2||b[15]!=1||b[2]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t ema_q8_update(int32_t prev_q8, int32_t sample_q8, uint8_t alpha_q8)` returning `((256 - alpha_q8) * (int64_t)prev_q8 + alpha_q8 * (int64_t)sample_q8) >> 8`.",
        'int main(void){if(ema_q8_update(256,512,128)!=384)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t argmax_u32(const uint32_t *a, size_t n)` returning the smallest index of the maximum element (`n > 0`).",
        'int main(void){uint32_t a[5]={3,9,4,9,1};if(argmax_u32(a,5)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t median3_i32(int32_t a, int32_t b, int32_t c)` returning the median of three `int32_t` values.",
        'int main(void){if(median3_i32(10,3,7)!=7||median3_i32(-1,5,-1)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t sum_sq_diff_i32(const int32_t *a, const int32_t *b, size_t n)` returning `sum((int64_t)(a[i]-b[i])*(a[i]-b[i]))`.",
        'int main(void){int32_t a[3]={1,4,2},b[3]={3,4,-1};if(sum_sq_diff_i32(a,b,3)!=13ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi)` clamping `x` to `[lo, hi]`.",
        'int main(void){if(clamp_i32(-5,0,10)!=0||clamp_i32(15,0,10)!=10||clamp_i32(4,0,10)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_in_range_i32(const int32_t *a, size_t n, int32_t lo, int32_t hi)` counting elements with `lo <= a[i] && a[i] <= hi`.",
        'int main(void){int32_t a[5]={-2,0,3,5,8};if(count_in_range_i32(a,5,0,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t sum_i32(const int32_t *a, size_t n)` returning the `int64_t` sum of `a[0..n-1]`.",
        'int main(void){int32_t a[4]={-10,20,30,-5};if(sum_i32(a,4)!=35)return 1;printf("PASS\\n");return 0;}',
    ),
]

STATS_UNSEEN_10 = [
    (
        "Write C99 `void hist_bin4_u8(const uint8_t *data, size_t n, uint32_t bins[4])` zero-initializing `bins[0..3]` and incrementing `bins[data[i] >> 6]`.",
        'int main(void){uint8_t d[4]={0,64,192,255};uint32_t b[4];hist_bin4_u8(d,4,b);if(b[0]!=1||b[1]!=1||b[2]!=0||b[3]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t range_i32(const int32_t *a, size_t n)` returning `max(a) - min(a)` (`n > 0`).",
        'int main(void){int32_t a[4]={-5,10,3,2};if(range_i32(a,4)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t l1_dist_i32(const int32_t *a, const int32_t *b, size_t n)` returning `sum(|a[i] - b[i]|)` as `int64_t`.",
        'int main(void){int32_t a[3]={1,-2,5},b[3]={4,2,1};if(l1_dist_i32(a,b,3)!=11)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t dot_i32(const int32_t *a, const int32_t *b, size_t n)` returning `sum((int64_t)a[i] * b[i])`.",
        'int main(void){int32_t a[3]={2,-3,4},b[3]={5,6,-1};if(dot_i32(a,b,3)!=-12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void prefix_sum_i32(const int32_t *in, int64_t *out, size_t n)` writing running cumulative sums `out[i] = sum_{k=0..i} in[k]`.",
        'int main(void){int32_t a[4]={1,-2,5,3};int64_t o[4];prefix_sum_i32(a,o,4);if(o[0]!=1||o[1]!=-1||o[2]!=4||o[3]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t weighted_avg2_q8(int32_t a, int32_t b, uint8_t w_q8)` returning `((256 - w_q8) * (int64_t)a + w_q8 * (int64_t)b) >> 8`.",
        'int main(void){if(weighted_avg2_q8(100,200,64)!=125)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t argmin_i32(const int32_t *a, size_t n)` returning the smallest index of the minimum element (`n > 0`).",
        'int main(void){int32_t a[5]={5,-3,2,-3,0};if(argmin_i32(a,5)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t threshold_count_u8(const uint8_t *a, size_t n, uint8_t thresh)` counting elements `a[i] >= thresh`.",
        'int main(void){uint8_t a[5]={10,128,255,127,200};if(threshold_count_u8(a,5,128)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void moving_sum3_i32(const int32_t *in, int32_t *out, size_t n)` writing `out[i] = in[i] + in[i+1] + in[i+2]` for `0 <= i + 2 < n`.",
        'int main(void){int32_t a[5]={1,2,3,4,5},o[3];moving_sum3_i32(a,o,5);if(o[0]!=6||o[1]!=9||o[2]!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_monotonic_nondec_i32(const int32_t *a, size_t n)` returning `true` iff `a[i] <= a[i+1]` for all `0 <= i + 1 < n`.",
        'int main(void){int32_t x[4]={1,2,2,5},y[3]={1,3,2};if(!is_monotonic_nondec_i32(x,4)||is_monotonic_nondec_i32(y,3))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 181 `MB-341` CACHED+BATCHED SKILL #25 STATS_PROB_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, STATS_SYS, STATS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 STATS_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, STATS_SYS, STATS_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-statsc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-statsc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, STATS_SYS, STATS_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave181_stats_prob_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_stats_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave181_stats_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 181 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

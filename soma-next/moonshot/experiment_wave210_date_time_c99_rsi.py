#!/usr/bin/env python3
"""experiment_wave210_date_time_c99_rsi.py — Wave 210 (`MB-370`):

Fast Cached+Batched Zero-teacher **Skill #31 (`date_time_c99` — Embedded Leap-Year,
Days-in-Month, Epoch/Day-of-Week, HH:MM:SS & Duration Math C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_dt_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

DT_SYS = (
    "You are an expert C99 embedded RTC and calendar-math engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

DT_TRAIN_8 = [
    (
        "Write C99 `bool is_leap_year(int year)` returning true iff `year` is a Gregorian leap year.",
        'int main(void){if(!is_leap_year(2000)||is_leap_year(1900)||!is_leap_year(2024)||is_leap_year(2023))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int days_in_month(int year, int month)` returning days in `month` (`1..12`), or `0` if invalid.",
        'int main(void){if(days_in_month(2024,2)!=29||days_in_month(2023,2)!=28||days_in_month(2023,4)!=30||days_in_month(2023,13)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t hms_to_secs(int h, int m, int s)` returning `h*3600 + m*60 + s`.",
        'int main(void){if(hms_to_secs(1,2,3)!=3723)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void secs_to_hms(uint32_t total_secs, int *h, int *m, int *s)` decomposing `total_secs % 86400` into hours, minutes, seconds.",
        'int main(void){int h,m,s;secs_to_hms(3723,&h,&m,&s);if(h!=1||m!=2||s!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_valid_date(int year, int month, int day)` checking `year >= 1`, `1 <= month <= 12`, and `1 <= day <= days_in_month(year, month)`.",
        'int main(void){if(!is_valid_date(2024,2,29)||is_valid_date(2023,2,29)||is_valid_date(2023,0,1))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t ms_to_us(uint64_t ms)` and `uint64_t us_to_ms_round(uint64_t us)` — actually write ONLY `uint64_t us_to_ms_round(uint64_t us)` returning `(us + 500ULL) / 1000ULL`.",
        'int main(void){if(us_to_ms_round(1499)!=1||us_to_ms_round(1500)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int days_in_year(int year)` returning `366` for leap years and `365` otherwise.",
        'int main(void){if(days_in_year(2024)!=366||days_in_year(2100)!=365)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t wrap_ticks_diff(uint32_t now, uint32_t prev)` returning `(uint32_t)(now - prev)` handling 32-bit wrap-around.",
        'int main(void){if(wrap_ticks_diff(5u, 0xFFFFFFFCu)!=9u)return 1;printf("PASS\\n");return 0;}',
    ),
]

DT_UNSEEN_10 = [
    (
        "Write C99 `int day_of_year(int year, int month, int day)` returning 1-based ordinal day (`Jan 1 -> 1`, `Mar 1, 2024 -> 61`, `Mar 1, 2023 -> 60`).",
        'int main(void){if(day_of_year(2024,1,1)!=1||day_of_year(2024,3,1)!=61||day_of_year(2023,3,1)!=60)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int weekday_sakamoto(int y, int m, int d)` returning `0=Sunday, 1=Monday, ..., 6=Saturday` (e.g. `1970-01-01 -> 4=Thursday`, `2024-02-29 -> 4=Thursday`).",
        'int main(void){if(weekday_sakamoto(1970,1,1)!=4||weekday_sakamoto(2024,2,29)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t days_from_civil(int y, int m, int d)` returning days since `1970-01-01` (`1970-01-01 -> 0`, `1970-01-02 -> 1`, `1969-12-31 -> -1`).",
        'int main(void){if(days_from_civil(1970,1,1)!=0||days_from_civil(1970,1,2)!=1||days_from_civil(1969,12,31)!=-1||days_from_civil(2000,1,1)!=10957)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int cmp_dates(int y1, int m1, int d1, int y2, int m2, int d2)` returning `-1`, `0`, or `1`.",
        'int main(void){if(cmp_dates(2023,12,31,2024,1,1)!=-1||cmp_dates(2024,5,5,2024,5,5)!=0||cmp_dates(2024,6,1,2024,5,30)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_valid_hms(int h, int m, int s)` checking `0<=h<=23`, `0<=m<=59`, `0<=s<=59`.",
        'int main(void){if(!is_valid_hms(23,59,59)||is_valid_hms(24,0,0)||is_valid_hms(0,-1,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t add_secs_mod_day(uint32_t secs_since_midnight, int32_t delta)` returning `(secs_since_midnight + delta) mod 86400` in `[0, 86399]`.",
        'int main(void){if(add_secs_mod_day(10,-20)!=86390u||add_secs_mod_day(86395,10)!=5u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int quarter_of_year(int month)` returning `1..4` for `month` `1..12`, else `0`.",
        'int main(void){if(quarter_of_year(1)!=1||quarter_of_year(4)!=2||quarter_of_year(12)!=4||quarter_of_year(0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t ns_to_hz(uint64_t period_ns)` returning rounded frequency `1000000000ULL / period_ns` (`0` if `period_ns == 0`).",
        'int main(void){if(ns_to_hz(0)!=0||ns_to_hz(1000000ULL)!=1000ULL)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_weekend(int weekday_0_sun)` returning true iff `weekday_0_sun == 0 || weekday_0_sun == 6`.",
        'int main(void){if(!is_weekend(0)||!is_weekend(6)||is_weekend(3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t unix_ts_from_ymdhms(int y, int m, int d, int hh, int mm, int ss)` returning UTC Unix seconds since `1970-01-01 00:00:00`.",
        'int main(void){if(unix_ts_from_ymdhms(1970,1,1,0,0,0)!=0||unix_ts_from_ymdhms(1970,1,2,1,0,5)!=90005)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 210 `MB-370` CACHED+BATCHED SKILL #31 DATE_TIME_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, DT_SYS, DT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 DT_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, DT_SYS, DT_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-dtc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-dtc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, DT_SYS, DT_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave210_date_time_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_dt_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave210_dt_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 210 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

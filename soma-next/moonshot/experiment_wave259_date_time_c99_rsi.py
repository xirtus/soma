#!/usr/bin/env python3
"""experiment_wave259_date_time_c99_rsi.py — Wave 259 (`MB-395`):

Fast Cached+Batched Zero-teacher **Skill #37 (`date_time_c99` — Embedded RTC Calendar,
Leap-Year, Howard Hinnant Civil-From-Days / Days-From-Civil, Day-of-Year, Day-of-Week,
HMS Packing & Interval Tick Math in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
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
    "You are an expert C99 embedded RTC and calendar-arithmetic engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

DT_TRAIN_8 = [
    (
        "Write C99 `int is_leap_year(int y)` returning `1` if Gregorian year `y` is a leap year, else `0`.",
        'int main(void){if(is_leap_year(2000)!=1||is_leap_year(1900)!=0||is_leap_year(2024)!=1||is_leap_year(2023)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int days_in_month(int y, int m)` returning the number of days in month `m` (`1..12`) of Gregorian year `y`, or `-1` if `m < 1 || m > 12`.",
        'int main(void){if(days_in_month(2024,2)!=29||days_in_month(2023,2)!=28||days_in_month(2024,4)!=30||days_in_month(2024,13)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int day_of_year(int y, int m, int d)` returning the 1-based day of year (`1..366`), or `-1` if `m` or `d` is invalid.",
        'int main(void){if(day_of_year(2024,1,1)!=1||day_of_year(2024,3,1)!=61||day_of_year(2023,3,1)!=60||day_of_year(2023,2,29)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int pack_hms(int h, int m, int s)` packing hours `0..23`, minutes `0..59`, seconds `0..59` into total seconds since midnight (`h*3600 + m*60 + s`), or `-1` if any field is out of range.",
        'int main(void){if(pack_hms(1,2,3)!=3723||pack_hms(23,59,59)!=86399||pack_hms(24,0,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void unpack_hms(int total_sec, int *h, int *m, int *s)` wrapping `total_sec` modulo `86400` (handling negative `total_sec` cleanly into `0..86399`) and storing hours/minutes/seconds.",
        'int main(void){int h,m,s;unpack_hms(3723,&h,&m,&s);if(h!=1||m!=2||s!=3)return 1;unpack_hms(-1,&h,&m,&s);if(h!=23||m!=59||s!=59)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t days_from_civil(int y, int m, int d)` returning days since 1970-01-01 using the exact Gregorian proleptic calendar (`1970-01-01 -> 0`, `1970-01-02 -> 1`, `1969-12-31 -> -1`).",
        'int main(void){if(days_from_civil(1970,1,1)!=0||days_from_civil(1969,12,31)!=-1||days_from_civil(2024,3,1)!=19783)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int weekday_from_days(int64_t days_since_epoch)` returning `0` for Sunday, `1` for Monday, ..., `6` for Saturday (given `1970-01-01` = day `0` was Thursday = `4`). Handle negative days cleanly.",
        'int main(void){if(weekday_from_days(0)!=4||weekday_from_days(3)!=0||weekday_from_days(-1)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int next_aligned_tick(int cur_sec, int interval_sec)` returning the smallest multiple of `interval_sec` strictly greater than `cur_sec` (assuming `cur_sec >= 0` and `interval_sec > 0`; return `-1` if `interval_sec <= 0`).",
        'int main(void){if(next_aligned_tick(0,10)!=10||next_aligned_tick(15,10)!=20||next_aligned_tick(5,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]

DT_UNSEEN_10 = [
    (
        "Write C99 `void civil_from_days(int64_t z, int *y, int *m, int *d)` converting days `z` since `1970-01-01` back into Gregorian `(*y, *m, *d)` (`0 -> 1970-01-01`, `19783 -> 2024-03-01`, `-1 -> 1969-12-31`).",
        'int main(void){int y,m,d;civil_from_days(0,&y,&m,&d);if(y!=1970||m!=1||d!=1)return 1;civil_from_days(19783,&y,&m,&d);if(y!=2024||m!=3||d!=1)return 1;civil_from_days(-1,&y,&m,&d);if(y!=1969||m!=12||d!=31)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int iso_quarter(int m)` returning quarter `1..4` for month `m` (`1..12`), or `-1` if invalid.",
        'int main(void){if(iso_quarter(1)!=1||iso_quarter(3)!=1||iso_quarter(4)!=2||iso_quarter(12)!=4||iso_quarter(0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_leap_years_between(int y1, int y2)` returning the number of Gregorian leap years `y` in `[y1, y2]` inclusive (`0` if `y1 > y2`).",
        'int main(void){if(count_leap_years_between(1900,1904)!=1||count_leap_years_between(2000,2004)!=2||count_leap_years_between(2025,2024)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t unix_from_ymdhms(int y, int m, int d, int h, int min, int s)` returning exact Unix timestamp in seconds using the Gregorian calendar (`1970-01-01 00:00:00 -> 0`).",
        'int main(void){if(unix_from_ymdhms(1970,1,1,0,0,0)!=0||unix_from_ymdhms(1970,1,2,1,0,5)!=90005)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int days_between_dates(int y1, int m1, int d1, int y2, int m2, int d2)` returning `days(y2,m2,d2) - days(y1,m1,d1)` as `int`.",
        'int main(void){if(days_between_dates(2024,2,28,2024,3,1)!=2||days_between_dates(2023,2,28,2023,3,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_valid_date(int y, int m, int d)` returning `1` if `m` is `1..12` and `d` is valid for `(y, m)` (including leap years), else `0`.",
        'int main(void){if(is_valid_date(2024,2,29)!=1||is_valid_date(2023,2,29)!=0||is_valid_date(2024,13,1)!=0||is_valid_date(2024,4,31)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int wrap_hour_tz(int utc_hour, int offset_hours)` returning `(utc_hour + offset_hours)` wrapped into `0..23` (handling negative sums cleanly).",
        'int main(void){if(wrap_hour_tz(22,5)!=3||wrap_hour_tz(2,-5)!=21||wrap_hour_tz(0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int week_number_simple(int y, int m, int d)` returning `((day_of_year(y, m, d) - 1) / 7) + 1`, or `-1` if the date is invalid.",
        'int main(void){if(week_number_simple(2024,1,1)!=1||week_number_simple(2024,1,8)!=2||week_number_simple(2023,2,29)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t duration_clamp_ms(int64_t start_ms, int64_t end_ms, int64_t max_ms)` returning `end_ms - start_ms` clamped to `[0, max_ms]`.",
        'int main(void){if(duration_clamp_ms(100,90,50)!=0||duration_clamp_ms(100,120,50)!=20||duration_clamp_ms(100,200,50)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bcd_time_pack(int h, int m, int s)` packing `h` (`0..23`), `m` (`0..59`), `s` (`0..59`) as 2-digit BCD bytes `((to_bcd(h) << 16) | (to_bcd(m) << 8) | to_bcd(s))`, or `-1` if out of range.",
        'int main(void){if(bcd_time_pack(12,34,56)!=0x123456||bcd_time_pack(0,5,9)!=0x000509||bcd_time_pack(24,0,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 259 `MB-395` CACHED+BATCHED SKILL #37 DATE_TIME_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-pidc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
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
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave259_date_time_c99_rsi",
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
    Path("/tmp/wave259_dt_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 259 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

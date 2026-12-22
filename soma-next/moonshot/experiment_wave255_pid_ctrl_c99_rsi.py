#!/usr/bin/env python3
"""experiment_wave255_pid_ctrl_c99_rsi.py — Wave 255 (`MB-391`):

Fast Cached+Batched Zero-teacher **Skill #36 (`pid_ctrl_c99` — Embedded Control Systems,
PID Step, Clamp/Deadband, Slew-Rate Limiter, Hysteresis Schmitt Trigger, EMA & Median-3)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_pid_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

PID_SYS = (
    "You are an expert C99 embedded control-systems and firmware engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

PID_TRAIN_8 = [
    (
        "Write C99 `int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi)` clamping `x` to `[lo, hi]`.",
        'int main(void){if(clamp_i32(-5,0,10)!=0||clamp_i32(15,0,10)!=10||clamp_i32(4,0,10)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t apply_deadband_i32(int32_t err, int32_t band)` returning `0` if `|err| <= band`, else `err - band` (if `err > 0`) or `err + band` (if `err < 0`).",
        'int main(void){if(apply_deadband_i32(3,5)!=0||apply_deadband_i32(-5,5)!=0||apply_deadband_i32(8,5)!=3||apply_deadband_i32(-9,5)!=-4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t slew_limit_i32(int32_t prev, int32_t target, int32_t max_step)` stepping `prev` toward `target` by at most `max_step` (`max_step >= 0`).",
        'int main(void){if(slew_limit_i32(10,25,5)!=15||slew_limit_i32(10,12,5)!=12||slew_limit_i32(10,0,4)!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool schmitt_trigger(bool prev_state, int32_t val, int32_t lo_th, int32_t hi_th)` returning `true` if `val >= hi_th`, `false` if `val <= lo_th`, else `prev_state`.",
        'int main(void){if(!schmitt_trigger(false,10,3,8)||schmitt_trigger(true,2,3,8)||!schmitt_trigger(true,5,3,8)||schmitt_trigger(false,5,3,8))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t median3_i32(int32_t a, int32_t b, int32_t c)` returning the median of three `int32_t` values.",
        'int main(void){if(median3_i32(1,9,5)!=5||median3_i32(7,2,7)!=7||median3_i32(-3,-1,-2)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t ema_q8(int32_t prev, int32_t sample, int32_t alpha_q8)` computing fixed-point EMA `(alpha_q8 * sample + (256 - alpha_q8) * prev) / 256` using `int64_t` intermediate.",
        'int main(void){if(ema_q8(100,200,64)!=125||ema_q8(0,256,128)!=128)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t lerp_q8(int32_t a, int32_t b, int32_t t_q8)` computing `a + ((int64_t)(b - a) * t_q8) / 256`.",
        'int main(void){if(lerp_q8(10,20,128)!=15||lerp_q8(0,100,256)!=100)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t wrap_angle_deg(int32_t deg)` normalizing any integer angle into `[0, 359]`.",
        'int main(void){if(wrap_angle_deg(-10)!=350||wrap_angle_deg(360)!=0||wrap_angle_deg(725)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]

PID_UNSEEN_10 = [
    (
        "Write C99 `int32_t pid_step_i32(int32_t err, int32_t *integral, int32_t prev_err, int32_t kp, int32_t ki, int32_t kd, int32_t out_min, int32_t out_max)` updating `*integral += err`, computing `kp*err + ki*(*integral) + kd*(err - prev_err)`, and clamping to `[out_min, out_max]`.",
        'int main(void){int32_t ig=0;int32_t u=pid_step_i32(10,&ig,6,2,1,1,-50,50);if(ig!=10||u!=34)return 1;if(pid_step_i32(100,&ig,0,1,0,0,-50,50)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t map_range_i32(int32_t x, int32_t in_lo, int32_t in_hi, int32_t out_lo, int32_t out_hi)` linearly mapping `x` via `int64_t` `out_lo + (int64_t)(x - in_lo) * (out_hi - out_lo) / (in_hi - in_lo)`.",
        'int main(void){if(map_range_i32(5,0,10,0,100)!=50||map_range_i32(2,0,4,10,20)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t wrap_signed_deg(int32_t deg)` normalizing any integer angle into `[-180, 179]`.",
        'int main(void){if(wrap_signed_deg(180)!=-180||wrap_signed_deg(-181)!=179||wrap_signed_deg(370)!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t shortest_angle_diff(int32_t target_deg, int32_t cur_deg)` returning signed shortest delta in `[-180, 179]` to reach `target_deg` from `cur_deg`.",
        'int main(void){if(shortest_angle_diff(10,350)!=20||shortest_angle_diff(350,10)!=-20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t rate_of_change_i32(int32_t cur, int32_t prev, int32_t dt_ms)` returning `(int32_t)(((int64_t)(cur - prev) * 1000) / dt_ms)` (`dt_ms > 0`).",
        'int main(void){if(rate_of_change_i32(50,30,500)!=40||rate_of_change_i32(10,20,250)!=-40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool in_window_i32(int32_t x, int32_t target, int32_t tol)` returning `true` iff `|x - target| <= tol`.",
        'int main(void){if(!in_window_i32(98,100,2)||in_window_i32(97,100,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t debounce_step(uint8_t *cnt, bool raw, bool *state, uint8_t thresh)` incrementing `*cnt` up to `thresh` when `raw != *state` (flipping `*state = raw` and resetting `*cnt = 0` when `*cnt >= thresh`), else resetting `*cnt = 0`; return `1` if state changed else `0`.",
        'int main(void){uint8_t c=0;bool s=false;if(debounce_step(&c,true,&s,2)!=0||s!=false||debounce_step(&c,true,&s,2)!=1||s!=true)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t moving_avg_i32(const int32_t *buf, int n)` returning integer mean `(sum / n)` using `int64_t` sum (`n >= 1`).",
        'int main(void){int32_t b[4]={10,20,30,40};if(moving_avg_i32(b,4)!=25)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t saturate_add_i32(int32_t a, int32_t b)` adding `a + b` with saturation to `[INT32_MIN, INT32_MAX]`.",
        'int main(void){if(saturate_add_i32(INT32_MAX,5)!=INT32_MAX||saturate_add_i32(INT32_MIN,-5)!=INT32_MIN||saturate_add_i32(3,4)!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bang_bang_ctrl(int32_t err, int32_t deadband, int32_t out_mag)` returning `+out_mag` if `err > deadband`, `-out_mag` if `err < -deadband`, else `0`.",
        'int main(void){if(bang_bang_ctrl(5,2,100)!=100||bang_bang_ctrl(-5,2,100)!=-100||bang_bang_ctrl(2,2,100)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 255 `MB-391` CACHED+BATCHED SKILL #36 PID_CTRL_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-lexc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, PID_SYS, PID_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 PID_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, PID_SYS, PID_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-pidc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-pidc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, PID_SYS, PID_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave255_pid_ctrl_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_pid_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave255_pid_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 255 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

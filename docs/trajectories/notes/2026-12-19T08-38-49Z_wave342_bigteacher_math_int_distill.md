# 2026-12-19T08-38-49Z_wave342_bigteacher_math_int_distill

- **Timestamp:** `2026-12-19T08:38:49Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave342_bigteach_math_int_results.json: gen1_mi_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 342: 14B-teacher (NF4) to 1.5B math_int_c99 distillation. Compare against the v4.7 math_int_c99 cartridge at DoRA alpha 1.25, harvest MI_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA null-space cartridge at 220 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 is champion (355/427); v4.7 math_int stage1 7 total 8. v4.7 effective math_int alpha 1.25.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Continue the 14B-teacher sweep after the SQL KEEP and v4.13 tie. Choose math_int_c99 (7/8) and use its v4.7 alpha 1.25 and 220 tokens.
**Action:**
```
Generated experiment_wave342_bigteacher_math_int_distill.py from the rle template with MI constants and /tmp/rsi-mic99-14bteacher-1p5b-gen1-r4.soma_cart; fixed copied metadata labels; clear a prelaunch stall and relaunched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher MI_UNSEEN_10 greedy=7/10 Bo4=8/10; harvested 8/8 MI_TRAIN_8 winners. v4.7 math_int baseline greedy=6/10 Bo4=7/10 at alpha 1.25, drift=-0.4366%. Sweep: 0.35 4/6 (-0.2153%); 0.45 5/7 (-0.0509%); 0.65 5/7 (-0.0430%); 0.85 5/6 (-0.0900%); 1.25 4/6 (-0.0670%). Best new arm 7/10 Bo4 (alpha 0.45), no gain over baseline, below 8/10 gate: KILL. elapsed 245.71s; CRC32 0x06A68FBC.
```

## Verifier Notes
KILL: teacher 7/8, harvest 8/8, but the best student is 5 greedy / 7 Bo4 at alpha0.45, tying baseline Bo4 (7/10) with worse greedy. No promotion; v4.12 remains champion.

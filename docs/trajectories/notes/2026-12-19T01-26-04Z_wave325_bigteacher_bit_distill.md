# 2026-12-19T01-26-04Z_wave325_bigteacher_bit_distill

- **Timestamp:** `2026-12-19T01:26:04Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave325_bigteach_bit_results.json: gen1_bit_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=True)

## Task
Wave 325: 14B-teacher (NF4) to 1.5B bit_c99 distillation. Compare the v4.7 bit_c99 1.5B cartridge baseline at alpha 0.92, harvest BIT_TRAIN_8 with the robust C fenced verifier, distill a rank-4 QERA null-space cartridge, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB. v4.7 bit_c99 is weak: stage1 5/10, total 8/10. Previous 1.5B attempts (Wave 148/264/284) topped out at 7/10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Target bit_c99: it remains weak after multiple prior 1.5B attempts and a 14B teacher should be strong. Use the working Wave 320 big-teacher recipe, bit-specific task constants, and the inherited v4.7 DoRA alpha 0.92.
**Action:**
```
Generated experiment_wave325_bigteacher_bit_distill.py and launched it. First run failed in harvest_with_witness_batched due a missing verifier argument introduced by generated-code cleanup; the 14B teacher also scored 0/10 under run_c_test, whose source explicitly rejects any markdown fence in raw output. Fixed the argument and switched the whole wave to verify_c99_fenced, which extracts fenced code and supplies standard headers; relaunched.
```
**Observation:**
```
Robust-verifier 14B teacher BIT_UNSEEN_10 greedy=9/10 Bo4=9/10; harvested 8/8 BIT_TRAIN_8 winners. v4.7 bit_c99 baseline greedy=4/10 Bo4=5/10 at alpha 0.92, drift=-0.1538%. Sweep: 0.35 5/6 (-0.0053%); 0.45 5/6 (-0.1017%); 0.65 5/5 (+0.0858%); 0.85 5/6 (-0.0332%); 1.25 5/5 (-0.1454%). Best new arm 5/6 (greedy 5) at 0.45, KILL below 8/10 gate. Cart 94.42 KB CRC32=0xE29A0B9C, elapsed 225.45s.
```

## Verifier Notes
KILL: robust verifier gives teacher 9/9, harvested 8/8, but the best student is 6/10 Bo4 at DoRA 0.45 vs 5/10 baseline. A run_c_test formatting artifact produced a misleading 0/10 teacher initial eval; switching to verify_c99_fenced fixed it. Do not ship this cartridge; v4.7 remains champion. Also corrected a copied wave320 metadata label to wave325 after run.

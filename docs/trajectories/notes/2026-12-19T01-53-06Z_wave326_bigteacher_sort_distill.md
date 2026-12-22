# 2026-12-19T01-53-06Z_wave326_bigteacher_sort_distill

- **Timestamp:** `2026-12-19T01:53:06Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave326_bigteach_sort_results.json: gen1_sort_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=True)

## Task
Wave 326: 14B-teacher (NF4) to 1.5B sort_c99 distillation on the fresh reallocated L4. Compare the v4.7 sort_c99 1.5B cartridge at its default DoRA alpha 1.0, harvest SORT_TRAIN_8 with run_str_c_test, distill a rank-4 QERA null-space cartridge, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi was reset after an A100 HTTP 503 attempt and re-seeded from bigmodel_seed_v1.tgz. v4.7 sort_c99: stage1 6/10, total 8/10; earlier 1.5B attempts reached only 6-7/10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After confirming the seeded L4 and finding sort_c99 uses the default alpha 1.0, run the 14B-teacher recipe on this weak arm. Avoid the bit verifier's fence issue by using sort's own fence-tolerant run_str_c_test.
**Action:**
```
Generated experiment_wave326_bigteacher_sort_distill.py; first launch failed in harvest_with_witness_batched due a generated-code cleanup deleting the verifier argument. Teacher had already loaded and scored 7/10 greedy, 7/10 Bo4. Restored run_str_c_test to the harvest call and relaunched on the warm cache.
```
**Observation:**
```
Teacher SORT_UNSEEN_10 greedy=7/10 Bo4=7/10; harvest=8/8 SORT_TRAIN_8 winners. v4.7 sort_c99 baseline greedy=6/10 Bo4=6/10 at alpha 1.0, drift=+0.0297%. Sweep: 0.35 6/6 (+0.0247%); 0.45 6/8 (-0.0506%); 0.65 6/6 (+0.0893%); 0.85 6/7 (-0.0583%); 1.25 7/7 (+0.2206%). KEEP at alpha 0.45 with 8/10 Bo4 and -0.0506% drift. Cart 94.42 KB CRC32=0x104B9A24; elapsed 262.99s.
```

## Verifier Notes
KEEP: 8/10 Bo4 at DoRA alpha 0.45, drift -0.0506%, up from the v4.7 sort_c99 baseline at 6/10. This is the first new big-teacher KEEP since DSU (Wave 320). Candidate for v4.9 cascade integration.

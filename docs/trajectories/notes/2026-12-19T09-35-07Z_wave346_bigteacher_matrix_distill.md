# 2026-12-19T09-35-07Z_wave346_bigteacher_matrix_distill

- **Timestamp:** `2026-12-19T09:35:07Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave346_bigteach_matrix_results.json: gen1_mat_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 346: 14B-teacher (NF4) to 1.5B matrix_c99 distillation. Compare against the v4.7 matrix_c99 cartridge at alpha 1.05, harvest MAT_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA cartridge at 220 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 champion 355/427. v4.7/v4.12 matrix_c99 stage1 7, total 8; prior 1.5B KEEP wave177 reached 8/10 and 3B wave176 was 8/10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Try matrix_c99 next: v4.12 is 7/8 and matrix was a prior 1.5B KEEP plateau at 8. Confirm its effective alpha (1.05) and use the restored ternary-derived full baseline cart, then run the 14B-teacher recipe.
**Action:**
```
Generated experiment_wave346_bigteacher_matrix_distill.py from the rle teacher template with MAT constants, baseline /tmp/rsi-matc99-1p5b-gen1-r4.soma_cart (restored from ternary), new /tmp/rsi-matc99-14bteacher-1p5b-gen1-r4.soma_cart, alpha 1.05; fixed copied labels and launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher MAT_UNSEEN_10 greedy=8/10 Bo4=8/10; harvested 8/8 MAT_TRAIN_8 winners. v4.7 matrix baseline greedy=7/10 Bo4=7/10 at alpha1.05, drift=+0.1241%. Sweep: 0.35 8/8 (-0.0265%); 0.45 7/8 (-0.1734%); 0.65 7/7 (-0.2442%); 0.85 7/8 (-0.2683%); 1.25 9/9 (-0.3750%). KEEP at alpha1.25: 9/10 Bo4, drift -0.3750%. Cart 94.42 KB CRC32=0xF9EED09F; elapsed 280.97s.
```

## Verifier Notes
KEEP: 9/10 Bo4 at DoRA alpha 1.25, drift -0.3750%, vs baseline 7/10. Strong 14B-teacher skill KEEP, candidate for cascade integration.

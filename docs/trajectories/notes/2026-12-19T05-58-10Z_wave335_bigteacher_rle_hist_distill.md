# 2026-12-19T05-58-10Z_wave335_bigteacher_rle_hist_distill

- **Timestamp:** `2026-12-19T05:58:10Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave335_bigteach_rle_hist_results.json: gen1_rle_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 335: 14B-teacher (NF4) to 1.5B rle_hist_c99 distillation. Compare against the v4.7 rle_hist_c99 1.5B cartridge at DoRA alpha 0.75, harvest RLE_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA null-space cartridge at max_new_tokens=220, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4 (after A100 503). v4.7 rle_hist_c99 is 7/10 stage1 and 8/10 total; prior Wave 287 1.5B distill reached 8/10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** With reproducibility still imperfect, continue the big-teacher line on another unresolved weak arm, rle_hist_c99 (7/8 in v4.7). Use the verified 14B graph template with rle constants, alpha 0.75, and 220-token budget.
**Action:**
```
Generated experiment_wave335_bigteacher_rle_hist_distill.py. First runner launch stalled pre-launch; cancelled, confirmed script uploaded/no lease, and relaunched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher RLE_UNSEEN_10 greedy=9/10 Bo4=10/10; harvested 8/8 RLE_TRAIN_8 winners. v4.7 rle_hist baseline greedy=7/10 Bo4=7/10 at alpha 0.75, drift=-0.309%. Sweep: 0.35 6/8 (-0.1454%); 0.45 6/7 (-0.0604%); 0.65 6/7 (-0.1298%); 0.85 6/7 (-0.2170%); 1.25 6/6 (-0.3165%). KEEP at alpha 0.35: 8/10 Bo4, drift -0.1454% (borderline below +0.15%). Cart 94.42 KB CRC32=0xEF172240; elapsed 243.4s.
```

## Verifier Notes
KEEP: 8/10 Bo4 at DoRA alpha 0.35, drift -0.1454%, a +1 gain over the v4.7 rle_hist_c99 baseline at 7/10. Drift is close to the +0.15% limit. Candidate for cascade integration.

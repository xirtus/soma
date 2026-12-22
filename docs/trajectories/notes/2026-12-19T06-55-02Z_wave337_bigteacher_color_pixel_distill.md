# 2026-12-19T06-55-02Z_wave337_bigteacher_color_pixel_distill

- **Timestamp:** `2026-12-19T06:55:02Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave337_bigteach_color_pixel_results.json: gen1_pix_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 337: 14B-teacher (NF4) to 1.5B color_pixel_c99 distillation. Compare against the v4.7 color_pixel_c99 1.5B cartridge at DoRA alpha 0.35, harvest PIX_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA null-space cartridge at 220 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi on fresh L4 after A100 503 retry. v4.7 color_pixel_c99 stage1=6, total=9; prior wave206 1.5B distill was 7/7 KILL.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After re-seeding the L4, continue the 14B-teacher search on color_pixel_c99, a remaining weak C99 arm with a prior 1.5B plateau of 7/10. Use the verified rle teacher template with PIX constants, alpha 0.35 baseline, and 220 tokens.
**Action:**
```
Generated experiment_wave337_bigteacher_color_pixel_distill.py; verified member exists in v4.7; launched via soma_colab_runner.py. Re-seeded L4 meant 14B weights had to be downloaded again before evaluation.
```
**Observation:**
```
14B teacher PIX_UNSEEN_10 greedy=8/10 Bo4=8/10; harvested 7/8 PIX_TRAIN_8 winners. v4.7 color_pixel baseline greedy=6/10 Bo4=8/10 at alpha 0.35, drift=-0.0072%. Sweep: 0.35 6/6 (-0.3118%); 0.45 6/6 (-0.2802%); 0.65 7/7 (-0.2489%); 0.85 7/7 (-0.1405%); 1.25 8/8 (-0.1876%). KEEP at alpha 1.25: 8/10 Bo4 with -0.1876% drift. Caveat: Bo4 merely ties the existing baseline 8/10; greedy improves 6->8. Cart 94.42 KB CRC32=0xA369E092; elapsed 405.92s.
```

## Verifier Notes
Threshold KEEP at alpha 1.25 (8/10 Bo4, drift -0.1876%) but Bo4 is a tie with the v4.7 baseline 8/10; greedy improves 6->8. Not a clear accuracy gain. Candidate is weaker evidence than Wave335 rle_hist.

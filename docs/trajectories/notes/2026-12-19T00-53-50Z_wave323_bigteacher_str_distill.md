# 2026-12-19T00-53-50Z_wave323_bigteacher_str_distill

- **Timestamp:** `2026-12-19T00:53:50Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave323_bigteach_str_results.json: gen1_str_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 323: 14B-teacher (NF4) to 1.5B str_c99 distillation. Verify teacher performance on STR_UNSEEN_10, harvest STR_TRAIN_8 winners with the C-string verifier, distill a rank-4 QERA null-space cartridge, compare against the v4.7 str_c99 1.5B cartridge, and sweep DoRA alpha for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB; v4.7 44-skill cascade supplied the 1.5B str_c99 basline.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Apply the same 14B-teacher recipe that produced the DSU KEEP to str_c99, whose v4.7 stage-1 arm is only 4/10 despite historical isolated 1.5B strength. Use the dedicated C-string verifier and baseline alpha 0.95 from the v4.7 map.
**Action:**
```
Generated soma-next/moonshot/experiment_wave323_bigteacher_str_distill.py from Wave 322 with STR_SYS, STR_TRAIN_8, STR_UNSEEN_10 and run_str_c_test; launched on the L4 with soma_colab_runner.py after one pre-launch runner stall was cleared.
```
**Observation:**
```
14B teacher STR_UNSEEN_10 greedy=9/10 Bo4=9/10; harvested 8/8 STR_TRAIN_8 winners. v4.7 str_c99 baseline greedy=6/10 Bo4=7/10 at alpha=0.95, drift=-0.1827%. Sweep: 0.35 4/6 (-0.0499%); 0.45 3/5 (+0.0223%); 0.65 3/5 (-0.1136%); 0.85 5/5 (-0.0966%); 1.25 4/6 (+0.0785%). Best new arm 4/6, KILL; there was no new-cartridge benefit over the existing v4.7 str_c99 cartridge.
```

## Verifier Notes
KILL: the 14B teacher was strong (9/9) and harvested 8/8, but the best student result was 6/10 Bo4 at alpha 0.35 (drift -0.0499%), versus 7/10 for the existing v4.7 str_c99 cartridge. Do not ship this cartridge; v4.7 remains champion.

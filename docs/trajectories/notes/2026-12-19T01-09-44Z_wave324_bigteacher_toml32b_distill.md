# 2026-12-19T01-09-44Z_wave324_bigteacher_toml32b_distill

- **Timestamp:** `2026-12-19T01:09:44Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave324_bigteach_toml32b_results.json: gen1_toml_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 324: Escalate TOML-py distillation from the 14B to the 32B teacher (NF4, batch-1 evaluation and sequential witness harvest on the 22GB L4), then compare against the v4.7 TOML 1.5B cartridge and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB. Parallel 14B teacher on TOML scored 7/10 greedy, 8/10 Bo4 and reached a 6/10 student best (Wave 322).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The 14B teacher harvested all 8 TOML winners but only reached 6/10 Bo4. Escalate to the 32B teacher while keeping inference memory-safe: batch-1 evaluation and sequential greedy -> repair -> 4 one-at-a-time samples to preserve DPO triple semantics.
**Action:**
```
Wrote soma-next/moonshot/experiment_wave324_bigteacher_toml_distill.py with eval_tasks_chunked and harvest_teacher_sequential, then launched on the L4 via soma_colab_runner.py after clearing one pre-launch stall.
```
**Observation:**
```
32B teacher CFG_UNSEEN_10 greedy=7/10 Bo4=7/10; harvested 8/8 CFG_TRAIN_8 winners. v4.7 TOML baseline greedy=2/10 Bo4=6/10 at alpha 0.85, drift=-0.0321%. Sweep: 0.35 2/5 (-0.1345%); 0.45 3/6 (-0.0266%); 0.65 3/6 (-0.1559%); 0.85 4/6 (-0.0475%); 1.25 5/6 (-0.0358%). KILL: best student 6/10 Bo4 at 1.25, below the 8/10 gate. 32B did not beat 14B's 8/10 teacher Bo4 (nor the 6/10 student best).
```

## Verifier Notes
KILL. TOML student best remained 6/10 Bo4 (alpha 1.25, drift -0.0358%), same as the 14B teacher trial; 32B teacher was 7/10 Bo4 vs 14B's 8/10. No shipping; v4.7 remains champion.

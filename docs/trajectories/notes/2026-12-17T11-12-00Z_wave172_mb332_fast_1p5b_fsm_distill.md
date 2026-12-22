# 2026-12-17T11-12-00Z_wave172_mb332_fast_1p5b_fsm_distill

- **Timestamp:** `2026-12-17T11-12-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `rsi_fsm_c99_1p5b`
- **Verifier:** `FAIL` via `gen1_fsm_bo4_10 >= 8 and core_drift_pct <= 0.15` (repaired=False)

## Task
Wave 172 (MB-332): Fast batched 3B->1.5B distillation of fsm_c99 onto QERA-healed 0.80 GB 1.5B.

## Context
Colab Tesla T4 (soma-gpu-rsi) via soma_colab_runner.py

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Ran batched harvest + QERA + Nullspace-DPO + DoRA distillation of fsm_c99 onto 0.80 GB 1.5B in 191.5s.
**Action:**
```
python3 -u soma_colab_runner.py experiment_wave172_fast_1p5b_fsm_distill.py /tmp/wave172_fsm_1p5b_results.json wave172_fsm_1p5b_results.json
```
**Observation:**
```
DONE in 191.5s: harvested 5/8, Gen0=4/4 -> Gen1-Greedy=5/10, Gen1-Bo4=7/10 (94.42 KB, 0x51C7E49A, DoRA=0.85) at +0.1153% Core drift. Verdict: KILL (<8/10 gate).
```

## Verifier Notes
Full 3B->1.5B distillation completed in 191.5s (vs 15+ min serial); lifted 1.5B 4/10 -> 7/10 Bo4 at +0.1153% drift.

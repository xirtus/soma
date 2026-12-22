# 2026-12-18T15-11-00Z_wave304_holographic_superposition

- **Timestamp:** `2026-12-18T15:11:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave304_holographic_superposition.py` (repaired=True)

## Task
Wave 304 (SYNTH-2): Test Holographic Rademacher-Keyed Rank-4 Ternary Superposition vs Naive Rank-4 Ternary Merge on 8 colliding heterogeneous skills (80 tasks) on 1.5B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Repaired pack_ternary_bytes signature, SVD A @ B factor order, and eval_arm_tasks tuple handling, then ran 80-task comparison between Naive Rank-4 Ternary Merge and Holographic Rademacher-Keyed Rank-4 Superposition.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave304_holographic_superposition.py /tmp/wave304_holo_results.json soma-next/moonshot/wave304_holo_results.json
```
**Observation:**
```
KILL in 226.09s: Naive Rank-4 Ternary Merge (61.48 KB) achieved 62/80 (77.5%) Bo4 (45 greedy, +0.0335% drift), whereas Holographic Rademacher Superposition (60.04 KB) dropped to 29/80 (36.25%) Bo4 (23 greedy). Root cause: Rademacher row/col scrambling turns the coherent low-rank sum into an isotropic full-rank matrix before rank-4 SVD truncation, discarding ~7/8 of each skill's energy.
```

## Verifier Notes
Clean falsification of Rademacher rank-4 scrambling before SVD; Naive Rank-4 Merge held 62/80 (77.5%) in 61.48 KB at +0.0335% drift.

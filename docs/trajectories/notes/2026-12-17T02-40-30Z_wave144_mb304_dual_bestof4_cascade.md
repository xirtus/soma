# 2026-12-17T02-40-30Z_wave144_mb304_dual_bestof4_cascade

- **Timestamp:** `2026-12-17T02-40-30Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `hybrid_dual_cascade_16skill`
- **Verifier:** `FAIL` via `python3 -u soma_colab_runner.py experiment_wave144_dual_bestof4_cascade.py ...` (repaired=False)

## Task
MB-304: Dual-Stage Parallel Best-of-4 (1.5B Best-of-4 -> 3B Best-of-4) across 16 Skills / 168 Tasks.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run parallel num_return_sequences=3 repair on both Stage 1 (1.5B) and Stage 2 (3B Turns 2-3) across 168 tasks.
**Action:**
```
python3 -u soma_colab_runner.py experiment_wave144_dual_bestof4_cascade.py /tmp/wave144_dual_bestof4_results.json wave144_dual_bestof4_results.json
```
**Observation:**
```
KILL by 1 task vs 160 gate — ALL-TIME RECORD 81.55% BYPASS (137/168 on 0.80 GB 1.5B alone!): Survived mid-run Colab 503 via soma_colab_runner, Stage1=137/168 (146.38s), Stage2=22/31 (134.46s), Total=159/168 (94.64%, 11/16 domains at 100% including repo_edit 10/10!), elapsed_s=323.34.
```

## Verifier Notes
Wave 144 KILL by 1 task (159/168 vs 160): Shattered 80% Stage-1 bypass (81.55%) in 323.34s; adding Turn-4 Best-of-3 to Stage 2 in Wave 145.

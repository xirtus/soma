# wave270-mb406-queue-stack-c99-1p5b-keep

- **Timestamp:** `2026-12-18T01:59:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-distill`
- **Verifier:** `PASS` via `gen1_qs_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 270 (MB-406): Fast batched 3B->1.5B distillation of Skill #39 queue_stack_c99 onto QERA-healed 0.80 GB 1.5B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 winners from 3B+cartridge and distilled into 1.5B rank-4 cartridge with 64-step null-space DPO at DoRA 0.75.
**Action:**
```
soma_colab_runner.py experiment_wave270_fast_1p5b_qs_distill.py /tmp/wave270_qs_1p5b_results.json wave270_qs_1p5b_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 5/8 -> Gen1 7/10 greedy / 8/10 Bo4 @ DoRA 0.75, core_drift=-0.4517% (Core healing), 94.42 KB (0xA5994120), verdict KEEP, 224.01s.
```

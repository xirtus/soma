# wave276-mb412-dsu-graph-c99-1p5b-keep

- **Timestamp:** `2026-12-18T03:13:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-distill`
- **Verifier:** `PASS` via `gen1_dsu_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 276 (MB-412): Fast batched 3B->1.5B distillation of Skill #41 dsu_graph_c99 onto QERA-healed 0.80 GB 1.5B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 winners from 3B+cartridge and distilled into 1.5B rank-4 cartridge with 64-step null-space DPO at DoRA 0.35.
**Action:**
```
soma_colab_runner.py experiment_wave276_fast_1p5b_dsu_distill.py /tmp/wave276_dsu_1p5b_results.json wave276_dsu_1p5b_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 4/6 -> Gen1 5/10 greedy / 9/10 Bo4 (+30pp) @ DoRA 0.35, core_drift=-0.0133% (Core healing), 94.42 KB (0xBE22ACC4), verdict KEEP, 201.53s.
```

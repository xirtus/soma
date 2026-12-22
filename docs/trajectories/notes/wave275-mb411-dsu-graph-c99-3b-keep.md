# wave275-mb411-dsu-graph-c99-3b-keep

- **Timestamp:** `2026-12-18T03:09:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-c99`
- **Verifier:** `PASS` via `gen1_dsu_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 275 (MB-411): Zero-teacher RSI for Skill #41 dsu_graph_c99 on 1.55 GB Q4_1 3B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 8/8 DSU_TRAIN_8 winners and ran 64-step null-space DPO on 3B with DoRA 0.45.
**Action:**
```
soma_colab_runner.py experiment_wave275_dsu_graph_c99_rsi.py /tmp/wave275_dsu_results.json wave275_dsu_results.json
```
**Observation:**
```
Harvest 8/8, Gen0 2/7 -> Gen1 6/10 greedy (+40pp) / 8/10 Bo4 @ DoRA 0.45, core_drift=+0.0025%, 124.42 KB (0xD09A1A29), verdict KEEP, 318.78s.
```

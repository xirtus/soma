# wave261-mb397-dsp-filter-c99-1p5b-keep

- **Timestamp:** `2026-12-18T00:27:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-distill`
- **Verifier:** `PASS` via `gen1_dsp_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 261 (MB-397): Fast batched 3B->1.5B distillation of Skill #37 dsp_filter_c99 onto QERA-healed 0.80 GB 1.5B + DoRA.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 7/8 winners from 3B+cartridge and distilled into 1.5B rank-4 cartridge with 64-step null-space DPO.
**Action:**
```
soma_colab_runner.py experiment_wave261_fast_1p5b_dsp_distill.py /tmp/wave261_dsp_1p5b_results.json wave261_dsp_1p5b_results.json
```
**Observation:**
```
Harvest 7/8, Gen0 6/9 -> Gen1 6/8 @ DoRA 0.45, core_drift=-0.1553% (Core healing), 94.42 KB (0x857B16A1), verdict KEEP, 236.48s.
```

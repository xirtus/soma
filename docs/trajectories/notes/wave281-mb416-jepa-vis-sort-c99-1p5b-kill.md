# wave281-mb416-jepa-vis-sort-c99-1p5b-kill

- **Timestamp:** `2026-12-18T04:04:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-rsi`
- **Verifier:** `FAIL` via `gen1_sort_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 281 (MB-416): Apply 360-JEPA-C visible-token 3B->1.5B transport + surprisal quadrature to sort_c99 on 1.5B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvested 7/8 winners from 3B+sort_c99 and ran 64-step Null-Space DPO + 360-JEPA-C visible-token transport on 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave281_jepa_vis_sort_c99_1p5b.py /tmp/wave281_jepa_sort_results.json wave281_jepa_sort_results.json
```
**Observation:**
```
Harvest 7/8, Gen0 5/6 -> Gen1 7/10 greedy (+20pp) / 7/10 Bo4 (+10pp) @ DoRA 0.95, core_drift=-0.1710% (Core healing), 94.42 KB, verdict KILL (1 shy of 8/10 Bo4 gate), 259.88s.
```

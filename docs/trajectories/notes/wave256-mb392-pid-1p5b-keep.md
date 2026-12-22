# wave256-mb392-pid-1p5b-keep

- **Timestamp:** `2026-12-18T05:35:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `pid_ctrl_c99`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave256_pid_1p5b_results.json` (repaired=False)

## Task
MB-392 Wave 256: Distill 3B pid_ctrl_c99 into 0.80 GB Q4 1.5B with DoRA SVD-guarded merge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 7/8 winners from 3B+cart, distill rank=4 1.5B cartridge (94.42 KB), and sweep DoRA alpha [0.45, 0.65, 0.85].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave256_fast_1p5b_pid_distill.py /tmp/wave256_pid_1p5b_results.json soma-next/moonshot/wave256_pid_1p5b_results.json
```
**Observation:**
```
KEEP: harvested_8=7, cart_kb=94.42 (0x24123B61), gen1_pid_bo4_10=9/10 @ DoRA=0.65 with core_drift_pct=+0.0711%, elapsed_s=207.93s.
```

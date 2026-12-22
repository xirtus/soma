# 2026-12-19T13-43-06Z_wave352_headroom_48_result

- **Timestamp:** `2026-12-19T13:43:06Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `FAIL` via `soma-next/moonshot/wave352_headroom_48_results.json: total_after_extra >= 440` (repaired=False)

## Task
Collect and log Wave 352: 48 extra samples per Stage-1 failure and per Stage-2 residual on v4.12; pre-registered stretch gate total>=440.

## Context
Colab L4 deepseek-gpu-rsi; v4.12 bundle 5.479MB sha256 verified. Previous: wave350 391/435 (12 extra, baseline 347); wave351 390/434 (baseline 358); standard champion 355/427.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Let the running wave finish; when the runner wrote the result locally, read the pre-registered gate fields and the exact surviving fail-id arrays, then add wave352 to the Tier-1 failure-set ledger and README.
**Action:**
```
Read soma-next/moonshot/wave352_headroom_48_results.json; reran tier1_dump_failure_sets.py to include wave352 arrays and 3-way intersections.
```
**Observation:**
```
Stage1 baseline 363/448 (81.0%) in 649.8s; 48 extra Stage1 solved +40 -> 403/448; after baseline Stage2 the total was 389; extra Stage2 +6 -> stage2_3b_rescued 32, total 435/448. elapsed 2659.23s. verdict HEADROOM_FAIL (gate >=440). final_fail_ids_after_extra3b = [7,12,47,175,176,182,242,243,308,309,336,399,425]. Common final misses across wave350/351/352 = [12,47,176,182,243,336,399] (7); 3-way baseline Stage1 miss intersection = 70.
```

## Verifier Notes
HEADROOM_FAIL at 435 despite Stage1 403. Same total as wave350: more same-weights sampling plateaus at 435; no weight experiment. Failure sets ledger now includes wave352 exact arrays.

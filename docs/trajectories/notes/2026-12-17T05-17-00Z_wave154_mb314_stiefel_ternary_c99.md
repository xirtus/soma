# 2026-12-17T05-17-00Z_wave154_mb314_stiefel_ternary_c99

- **Timestamp:** `2026-12-17T05-17-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `stiefel_osrm_6c99_merge`
- **Verifier:** `FAIL` via `best_stiefel_60 >= naive_total_60 + 3 and core_drift_pct <= 0.15` (repaired=False)

## Task
Wave 154 (MB-314): Wall #4 Stiefel-OSRM + 1.58-Bit Ternary + DoRA zero-swap merge across 6 C99 skills (60 tasks).

## Context
Colab Tesla T4 (soma-gpu-rsi) via soma_colab_runner.py

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compared Naive-Avg vs Stiefel-OSRM FP16 + DoRA vs Stiefel-OSRM 1.58-bit Ternary + DoRA across 6 C99 systems skills (c99, proto, num_c, dsc, bit_c99, ringbuf_c99) with zero hot-swapping.
**Action:**
```
python3 -u soma_colab_runner.py experiment_wave154_stiefel_ternary_c99.py /tmp/wave154_stiefel_c99_results.json wave154_stiefel_c99_results.json
```
**Observation:**
```
DONE in 589.9s: Naive-Avg=41/60 (-0.262% healing), Stiefel-FP16=42/60 (-0.2284% healing), Stiefel-1.58b=39/60 (-0.121% healing). Verdict: KILL (< +3 over Naive).
```

## Verifier Notes
Stiefel-FP16 beat Naive-Avg (+1, 42/60) and Ternary (-3, 39/60) with -0.2284% Core healing.

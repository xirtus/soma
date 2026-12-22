# wave221-moonshot1-spectral-ridge-compile-kill

- **Timestamp:** `2026-12-17T12:44:30Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `spectral_ridge_compile`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave221_spectral_results.json` (repaired=False)

## Task
Moonshot #1 Wave 221: Test 1-step closed-form Ridge weight compilation (zero backprop) on stats_prob_c99 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run closed-form Ridge projection into wide_basis null-space + rank-4 SVD factorization on harvested stats_prob_c99 winners.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave221_spectral_ridge_compile.py /tmp/wave221_spectral_results.json soma-next/moonshot/wave221_spectral_results.json
```
**Observation:**
```
KILL: compile_s=33.61s (missed <15s gate), gen0_greedy_10=9 -> gen1_greedy_10=9, gen0_bo4_10=10 -> gen1_bo4_10=10, core_drift_pct=+0.0147%, elapsed_s=145.67s. Note: 3B Gen-0 was already 10/10 on stats_prob_c99 so follow-up test should target a weak skill (Gen-0 <= 5/10).
```

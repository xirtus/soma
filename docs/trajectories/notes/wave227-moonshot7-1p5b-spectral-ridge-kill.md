# wave227-moonshot7-1p5b-spectral-ridge-kill

- **Timestamp:** `2026-12-17T16:15:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `spectral_ridge_compile_1p5b`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave227_spectral_1p5b_results.json` (repaired=False)

## Task
Moonshot #7 Wave 227: Test 1-step zero-backprop Spectral Ridge weight compilation directly on weak 0.80 GB Q4 1.5B simd_swar_c99 (Gen-0 = 4/10 greedy, 6/10 Bo4).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 7/8 simd_swar_c99 winners from 3B+cart, compile 1.5B rank-4 cartridge via 1-step closed-form Ridge in core null-space, and sweep DoRA alpha [0.45, 0.75, 1.05].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave227_1p5b_spectral_ridge_compile.py /tmp/wave227_spectral_1p5b_results.json soma-next/moonshot/wave227_spectral_1p5b_results.json
```
**Observation:**
```
KILL: compile_s=13.28s (<15s speed achieved!), cart_kb=94.42 (0x325A17B9), core_drift_pct=+0.021%, gen0_bo4_10=6 -> gen1_bo4_10=6 (lift_bo4=0), elapsed_s=218.54s. Proves 1-step linear tangent Ridge cannot match 64-step null-space DPO (Wave 218's 8/10) for multi-token generation lifting.
```

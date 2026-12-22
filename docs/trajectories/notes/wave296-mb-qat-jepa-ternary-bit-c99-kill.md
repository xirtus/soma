# wave296-mb-qat-jepa-ternary-bit-c99-kill

- **Timestamp:** `2026-12-18T07:10:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-ternary-compression`
- **Verifier:** `FAIL` via `gen1_bit_bo4_10 >= 8/10 in 1.58-bit ternary AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 296 (MB_QAT_JEPA_TERNARY): Test 1.58-bit STE (tau=0.55) inside 360-JEPA-C + Null-Space DPO on bit_c99 (1.5B).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Applied ste_ternary(tau=0.55) inside the 64-step 360-JEPA-C + DPO forward hook and evaluated packed 63.29 KB .tcart on Q4_1 O(1) KV 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave296_qat_jepa_ternary_bit_c99.py /tmp/wave296_qat_jepa_results.json wave296_qat_jepa_results.json
```
**Observation:**
```
Harvest 8/8, Ternary 63.29 KB, Gen1 5/10 greedy / 6/10 Bo4 @ DoRA 0.35, core_drift=+0.0160%, verdict KILL, 262.47s. Confirms bit_c99 belongs in fp16.
```

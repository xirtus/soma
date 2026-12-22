# wave231-moonshot11-ternary-batch3-partial

- **Timestamp:** `2026-12-18T00:09:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `ternary_1p58_compression`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave231_ternary_batch3_results.json` (repaired=False)

## Task
Moonshot #11 Wave 231: Compress 4 more fp16 1.5B cartridges (vec_c99, str_c99, sort_c99, interval_sched_c99) to 1.58-bit ternary (tau=0.9) and sweep DoRA alpha.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Quantize 4 fp16 1.5B cartridges via pack_ternary_bytes(tau=0.9) and sweep DoRA alpha [0.35, 0.45, 0.65, 0.85, 1.05] on 0.80 GB Q4 1.5B.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave231_ternary_batch3.py /tmp/wave231_ternary_batch3_results.json soma-next/moonshot/wave231_ternary_batch3_results.json
```
**Observation:**
```
PARTIAL (2/4 KEEP): vec_c99=10/10 greedy & 10/10 Bo4 (-0.0479% healing @ 1.05), interval_sched_c99=9/10 Bo4 (+0.0504% @ 0.35); str_c99=7/10, sort_c99=6/10 stay fp16. elapsed_s=356.38s.
```

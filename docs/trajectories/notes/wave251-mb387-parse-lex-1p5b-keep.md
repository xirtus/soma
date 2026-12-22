# wave251-mb387-parse-lex-1p5b-keep

- **Timestamp:** `2026-12-18T04:47:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `parse_lex_c99`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave251_lex_1p5b_results.json` (repaired=False)

## Task
MB-387 Wave 251: Distill 3B parse_lex_c99 into 0.80 GB Q4 1.5B with DoRA SVD-guarded merge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 5/8 winners from 3B+cart, distill rank=4 1.5B cartridge (94.42 KB), and sweep DoRA alpha [0.45, 0.65, 0.85].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave251_fast_1p5b_lex_distill.py /tmp/wave251_lex_1p5b_results.json soma-next/moonshot/wave251_lex_1p5b_results.json
```
**Observation:**
```
KEEP: harvested_8=5, cart_kb=94.42 (0x131F3CFC), gen1_lex_bo4_10=8/10 @ DoRA=0.85 with core_drift_pct=+0.0433%, elapsed_s=246.71s.
```

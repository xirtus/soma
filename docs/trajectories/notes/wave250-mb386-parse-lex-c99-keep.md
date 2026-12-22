# wave250-mb386-parse-lex-c99-keep

- **Timestamp:** `2026-12-18T04:42:30Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `parse_lex_c99`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave250_lex_results.json` (repaired=False)

## Task
MB-386 Wave 250: Zero-teacher RSI for Skill #35 parse_lex_c99 on 1.55 GB Q4_1 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest LEX_TRAIN_8 winners, distill rank=4 cartridge (124.42 KB), and apply DoRA alpha=0.75.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave250_parse_lex_c99_rsi.py /tmp/wave250_lex_results.json soma-next/moonshot/wave250_lex_results.json
```
**Observation:**
```
KEEP: harvested_8=4, cart_kb=124.42 (0x968EFE90), gen1_lex_bo4_10=9/10 @ DoRA=0.75 with -0.0338% Core healing, elapsed_s=273.67s.
```

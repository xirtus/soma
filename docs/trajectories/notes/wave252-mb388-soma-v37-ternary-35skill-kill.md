# wave252-mb388-soma-v37-ternary-35skill-kill

- **Timestamp:** `2026-12-18T05:12:30Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma_v37_ternary_cascade`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave252_v37_ternary_results.json` (repaired=False)

## Task
MB-388 Wave 252: Pack and evaluate SOMA v3.7-Ternary 35-skill / 358-task (71 cartridges) hybrid cascade.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Add Skill #35 parse_lex_c99 (DoRA=0.85) to SOMA v3.6-Ternary, pack soma_v37_ternary_35skill.soma_cascade, and run Dual-Bo4 cascade on Colab T4.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave252_soma_v37_ternary_35skill.py /tmp/wave252_v37_ternary_results.json soma-next/moonshot/wave252_v37_ternary_results.json
```
**Observation:**
```
KILL by 0.01pp bypass only: bundle_mb=4.022 (SHA256 verified), stage1_1p5b_ok=281/358 (78.49% vs 78.50% gate!), stage2_3b_rescued=56, cascade_total=337/358 (94.13% > 335 gate, 23/35 domains at 100%), elapsed_s=1443.24s.
```

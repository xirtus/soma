# 2026-12-17T07-00-00Z_wave184_25skill_microgate_dora

- **Timestamp:** `2026-12-17T07:00:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave184_25skill_microgate_dora.py /tmp/wave184_microgate_results.json soma-next/moonshot/wave184_microgate_results.json` (repaired=False)

## Task
MB-344: 2-layer GELU Micro-Gate + per-arm optimal DoRA alpha on 25-Skill / 258-Task SOMA v2.4 cascade

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave184_25skill_microgate_dora.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Replaced linear Ridge router with a 2-layer GELU Micro-Gate and applied per-arm optimal DoRA alphas on Stage 1 (1.5B) and Stage 2 (3B).
**Action:**
```
soma_colab_runner.py experiment_wave184_25skill_microgate_dora.py /tmp/wave184_microgate_results.json soma-next/moonshot/wave184_microgate_results.json
```
**Observation:**
```
Router1.5B=93.02%, Router3B=92.25%, Stage1=201/258 (77.91% bypass, +2 over W183), Total=237/258 (91.86%), repo_edit & str_c99 hit 10/10 (15/25 domains at 100%), elapsed=806.33s, verdict=KILL
```

## Verifier Notes
Improved Stage 1 bypass to 201/258 (77.91%) and 15/25 domains to 100%, but router accuracy (93.02% / 92.25%) left ~18-20 tasks misrouted; launching fast 30s router moonshot Wave 185.

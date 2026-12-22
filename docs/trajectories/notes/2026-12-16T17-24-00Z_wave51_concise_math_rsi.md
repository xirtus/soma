# 2026-12-16T17-24-00Z_wave51_concise_math_rsi

- **Timestamp:** `2026-12-16T17-24-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-math`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave51_concise_math_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Evaluate zero-teacher concise mathematical reasoning RSI on 1.55 GB Q4_1 3B (Wave 51 / MB-211).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Self-played MATH_TRAIN_8 with exact integer ANSWER verification and distilled into 124 KB cartridge via k=160 null-space DPO.
**Action:**
```
Run experiment_wave51_concise_math_rsi.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
MATH_UNSEEN_10 improved 6/10 -> 7/10 (70%) at +0.0330% Core drift (110.3s). Verdict: KILL by 1 task against >=8/10 gate, motivating Program-Aided Math (PAL) execution.
```

## Verifier Notes
Execution and JSON download succeeded; 6/10 -> 7/10 at +0.0330% drift (KILL).

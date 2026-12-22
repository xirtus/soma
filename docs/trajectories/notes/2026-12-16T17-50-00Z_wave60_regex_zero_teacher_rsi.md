# 2026-12-16T17-50-00Z_wave60_regex_zero_teacher_rsi

- **Timestamp:** `2026-12-16T17-50-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-regex`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave60_regex_zero_teacher_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Verify zero-teacher Python regex synthesis RSI on 1.55 GB Q4_1 3B (Wave 60 / MB-220).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Self-played REGEX_TRAIN_8 using deterministic re.compile + positive/negative fullmatch verification (0 human labels) and distilled into 124.42 KB cartridge via k=160 null-space DPO.
**Action:**
```
Run experiment_wave60_regex_zero_teacher_rsi.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
REGEX_UNSEEN_10 jumped 0/10 -> 7/10 (70%) at -0.0460% Core PPL healing (124.91s). Verdict: KILL by 1 task against >=8/10 gate.
```

## Verifier Notes
Execution and JSON download succeeded; 0/10 -> 7/10 at -0.0460% Core healing (KILL).

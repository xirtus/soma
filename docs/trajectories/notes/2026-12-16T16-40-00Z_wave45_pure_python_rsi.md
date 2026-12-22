# 2026-12-16T16-40-00Z_wave45_pure_python_rsi

- **Timestamp:** `2026-12-16T16-40-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-python`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave45_pure_python_rsi.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Evaluate 2-gen pure Python specialist zero-teacher RSI on 1.55 GB Q4_1 3B and diagnose Gen2 Canary=0/4 rollback pattern (Wave 45 / MB-205).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Gen1 hit 7/10 (70%) unseen Python at +0.1603% drift (Canary 4/4). Gen2 hit Canary=0/4 and rolled back. Root-cause diagnosis: Gen2 distilled a residual delta while Gen1 remained mounted on host, then replaced Gen1 on base_weights instead of resetting host to base_weights before distilling.
**Action:**
```
Run experiment_wave45_pure_python_rsi.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Py=0->7/10 (70%), Drift=+0.1603% (492.32s). Verdict: KILL against >=8/10 & <=+0.15% gate, exposing the Gen2 base-reset bug.
```

## Verifier Notes
Execution and JSON download succeeded; diagnosed Gen2 distillation-without-base-reset root cause.

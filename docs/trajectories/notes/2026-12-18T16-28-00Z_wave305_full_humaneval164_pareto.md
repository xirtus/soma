# 2026-12-18T16-28-00Z_wave305_full_humaneval164_pareto

- **Timestamp:** `2026-12-18T16-28-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave305_full_humaneval164_pareto.py` (repaired=False)

## Task
Wave 305 (Gap 1 + W302 + W303): Full Public HumanEval-164 evaluation of Mid-Inference Bug Lobotomy + 1/f Pink-Noise Stochastic Resonance on 1.55 GB Q4_1 3B.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Evaluated all 164 public HumanEval tasks comparing Base 3B Q4_1 Greedy (Arm A), Standard Traceback-Prompt Retry (Arm B), and Mid-Inference Bug Lobotomy + Layer-8 1/f Pink-Noise SR at sigma=0.015 (Arm C).
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave305_full_humaneval164_pareto.py /tmp/wave305_humaneval164_results.json soma-next/moonshot/wave305_humaneval164_results.json
```
**Observation:**
```
Arm A Greedy = 85/164 (51.83%), Arm B Traceback Retry = 92/164 (56.10%, +7/79 rescued), Arm C Bug Lobotomy + Pink-Noise SR = 109/164 (66.46%, +24/79 rescued = 3.43x Traceback Retry, +14.63 pp over Greedy, +10.36 pp over Traceback Retry) in 4543.71s. Marked KILL only against the fixed 140/164 absolute ceiling, while smashing the +5 relative gate by +17 tasks.
```

## Verifier Notes
Huge relative breakthrough (+10.36 pp over Traceback Retry, 3.43x rescue rate on full HumanEval-164 in 1.55 GB); missed absolute 140/164 threshold without a Python cartridge or >260 max_new_tokens.

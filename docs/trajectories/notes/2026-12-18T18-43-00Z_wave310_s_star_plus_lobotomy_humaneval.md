# 2026-12-18T18-43-00Z_wave310_s_star_plus_lobotomy_humaneval

- **Timestamp:** `2026-12-18T18-43-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave310_s_star_plus_lobotomy_humaneval.py` (repaired=False)

## Task
Wave 310 (Gap 1 + W302 + W303): Matched-budget Bo4 (T=0.7) vs Mid-Inference Bug Lobotomy + 1/f Pink-Noise SR (Bo4) on HumanEval[60:120].

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Evaluated matched 4-rollout budget on HumanEval[60:120] comparing Base Greedy, standard Bo4 (T=0.7), and Lobotomy + Layer-8 Pink-Noise SR (Bo4).
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave310_s_star_plus_lobotomy_humaneval.py /tmp/wave310_lobotomy_bo4_results.json soma-next/moonshot/wave310_lobotomy_bo4_results.json
```
**Observation:**
```
KILL in 2990.93s: Arm A Greedy = 23/60 (38.3%), Arm B Bo4 (T=0.7) = 38/60 (63.3%), Arm C Lobotomy+PinkSR (Bo4) = 38/60 (63.3%). While Arm C led at 30/60 (22 vs 20), by 60/60 standard Bo4 (T=0.7) tied at 38/60 (+15/37 rescued). Confirms Bug Lobotomy is primarily a 1-2 shot mode-shifter (3.43x at Pass@2 in W305) rather than additive over Bo4 T=0.7.
```

## Verifier Notes
Matched-budget Bo4 (38/60) tied Lobotomy+PinkSR Bo4 (38/60) on HumanEval[60:120].

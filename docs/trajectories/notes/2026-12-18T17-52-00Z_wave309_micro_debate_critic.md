# 2026-12-18T17-52-00Z_wave309_micro_debate_critic

- **Timestamp:** `2026-12-18T17-52-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave309_micro_debate_critic.py` (repaired=False)

## Task
Wave 309 (V3-M7): Test Asymmetric Dialectical Micro-Debate (Proposer -> Adversarial Falsifier -> Refiner) vs Greedy and Bo2 (T=0.7) on HumanEval[60:120].

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Evaluated 60 hard HumanEval tasks [60:120] comparing Base 3B Greedy, Bo2 (T=0.7), and prompted Proposer->Falsifier->Refiner self-debate.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave309_micro_debate_critic.py /tmp/wave309_debate_results.json soma-next/moonshot/wave309_debate_results.json
```
**Observation:**
```
KILL in 1868.55s: Arm A Greedy = 23/60 (38.3%), Arm B Bo2 (T=0.7) = 34/60 (56.7%, +11/37 rescued), Arm C Prompted Self-Debate = 23/60 (38.3%, +0/37 rescued). Prompted self-critique without ground-truth execution anchors 3B on its own wrong draft, whereas temperature diversity (Bo2) and weight-space Bug Lobotomy (Wave 305) escape the wrong attractor.
```

## Verifier Notes
Clean falsification of prompted self-debate on 3B (0/37 rescued vs +11/37 for Bo2).

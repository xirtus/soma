# 2026-12-18T19-25-00Z_wave313_conformal_knightian_gate

- **Timestamp:** `2026-12-18T19-25-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `soma_colab_runner experiment_wave313_conformal_knightian_gate.py` (repaired=False)

## Task
Wave 313 (V3-M4 + V6-3): Evaluate Conformal Knightian-Abstention uncertainty signals (neg_mean_logp, mean_entropy, inv_min_margin, pink_flip_rate) on 100 tasks (HumanEval[0:60] + 40 C99) with 3B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Measured AUROC and Selective Accuracy at 70% coverage across 100 tasks comparing token-level logp, entropy, first-32-token min(p1-p2) margin, and Layer-8 Pink-Noise perturbation flip rate.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave313_conformal_knightian_gate.py /tmp/wave313_conformal_results.json soma-next/moonshot/wave313_conformal_results.json
```
**Observation:**
```
KEEP in 1151.62s! Base acc=69.0%. inv_min_margin (1 - min_{t<32}(p1-p2)) achieved AUROC=0.7307 and SelectiveAcc@70%=77.14% (+8.14 pp over baseline), beating neg_mean_logp (0.6737 / 71.43%), mean_entropy (0.6723 / 70.0%), and pink_flip_rate (0.5091 / 70.0%). Code failures are single-token fork cliffs in the first 32 tokens.
```

## Verifier Notes
Verified KEEP on T4: inv_min_margin reached AUROC=0.7307 and +8.14 pp selective accuracy at 70% coverage with zero extra forward passes.

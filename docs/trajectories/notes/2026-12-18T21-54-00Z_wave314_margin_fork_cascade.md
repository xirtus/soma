# 2026-12-18T21-54-00Z_wave314_margin_fork_cascade

- **Timestamp:** `2026-12-18T21-54-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave314_margin_fork_cascade.py` (repaired=False)

## Task
Wave 314 (W313 + W302 + W307): Benchmark ConU-Q4 Margin-Fork Selective Pink-Noise SR (triggered on bottom 40% min_margin_32) vs Blind Always-Bo4 on HumanEval[0:80] with nvidia-smi Joule metering.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Ran Greedy pass (50/80, 42842.8 J), Blind Always-Bo4 (65/80, 190548.2 J), and ConU-Q4 Margin-Fork Selective Pink-SR triggered on 33/80 tasks at tau=0.1883.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave314_margin_fork_cascade.py /tmp/wave314_margin_cascade_results.json soma-next/moonshot/wave314_margin_cascade_results.json
```
**Observation:**
```
4090.68s: Arm C hit 58/80 (72.5%, +10 pp over Greedy) in 115738.3 J (39.26% Joule savings vs Blind Always-Bo4 190548.2 J, 1.47x passes/100J). Marked KILL just shy of the dual 93% accuracy (89.2% = 58/65) and 40% savings (39.26%) thresholds.
```

## Verifier Notes
Recovered cleanly across watcher cancellation via detached lease; 39.26% Joule savings and 1.47x pass/100J vs Blind Always-Bo4, just below 93% accuracy retention (58/65 = 89.2%).

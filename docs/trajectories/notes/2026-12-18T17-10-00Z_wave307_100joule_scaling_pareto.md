# 2026-12-18T17-10-00Z_wave307_100joule_scaling_pareto

- **Timestamp:** `2026-12-18T17-10-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave307_100joule_scaling_pareto.py` (repaired=True)

## Task
Wave 307 (Gap 4 + Scaling): Benchmark 1.5B Q4_1, 3B Q4_1 + 1/f Pink-Noise SR, and 7B 4-bit on BIT+SORT+DSU (30 tasks) with real nvidia-smi Joule metering.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Repaired 7B OOM on T4 by using BitsAndBytes NF4 4-bit for <24 GB GPUs in Wave 307, then measured accuracy, VRAM, wall-time, and Joules across 1.5B, 3B+PinkSR, and 7B 4-bit.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave307_100joule_scaling_pareto.py /tmp/wave307_pareto_results.json soma-next/moonshot/wave307_pareto_results.json
```
**Observation:**
```
Clean run in 491.16s! 1.5B Q4_1 = 18/30 Bo4 (4439.8 J, 0.405 pass/100J); 3B Q4_1 + PinkSR = 22/30 Bo4 (5830.4 J, 0.377 pass/100J); 7B 4-bit = 26/30 Bo4 (11609.3 J, 0.224 pass/100J). Bare 3B+PinkSR delivered 1.68x more verified passes per 100 Joules than 7B (1.81x for 1.5B), while bare 3B without skill cartridges trailed 7B by 4 tasks (KILL on raw accuracy gap).
```

## Verifier Notes
7B 4-bit Pareto curve completed cleanly on T4: 1.68x passes/100J advantage for 3B+PinkSR vs 7B; bare 3B without Super-Cartridge trailed 7B by 4 tasks (22 vs 26/30).

# 2026-12-18T17-20-00Z_wave308_r002_somatic_early_abort_cascade

- **Timestamp:** `2026-12-18T17-20-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave308_r002_somatic_early_abort_cascade.py` (repaired=True)

## Task
Wave 308_r002 (EMO-M1 + EMO-M2): Test 1.5B Greedy Somatic Triage -> batched 3B+PinkSR escalation vs Always-3B+PinkSR on 40 unseen C99 tasks with nvidia-smi Joule metering.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Replaced 1.5B Bo4 triage with single-batch 1.5B greedy triage (841.4 J) + batched 3B+PinkSR escalation on the 16 failed tasks.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave308_r002_somatic_early_abort_cascade.py /tmp/wave308_r002_emo_bus_results.json soma-next/moonshot/wave308_r002_emo_bus_results.json
```
**Observation:**
```
EMO-M1+M2 hit 36/40 (90.0%) Bo4 (24/40 by 1.5B in 841.4 J + 12/16 by 3B+PinkSR) vs Always-3B+PinkSR 30/40 (75.0%, 2362.0 J) — a +15.0 pp accuracy jump at virtually identical Joules/pass (80.1 vs 78.7 J/pass), though total Joules (2884.4 J) exceeded 0.85 * 2362.0 J -> KILL on raw total-Joule gate.
```

## Verifier Notes
Energy dropped 11270 J -> 2884 J (-74.4%) and accuracy hit 36/40 (90.0%, +15 pp over Always-3B); missed raw total-Joule threshold because 3B+PinkSR ran Bo4 on 16 escalated tasks.

# 2026-12-18T15-01-00Z_wave303_wild_bug_lobotomy_humaneval60

- **Timestamp:** `2026-12-18T15-01-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `soma_colab_runner experiment_wave303_wild_bug_lobotomy_humaneval.py` (repaired=True)

## Task
Wave 303 (SYNTH-1: Gap 1 WILD-1 + Wave 301): Test Mid-Inference Holographic Bug Lobotomy (W' = W - alpha * Pi_core_perp(dW_fail)) on public HumanEval[0:60] with SOMA 3B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Repaired two shape/restore bugs: (1) wide_basis (in_f x k_null) projects A (rank x in_f) via A.sub_((A @ Q) @ Q.t()) rather than B (out_f x rank); (2) restore base weights via apply_dora_weights(..., neg_deltas, alpha=0.0) instead of empty dict {}. Ran 3-arm comparison on HumanEval[0:60].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave303_wild_bug_lobotomy_humaneval.py /tmp/wave303_bug_lobotomy_results.json soma-next/moonshot/wave303_bug_lobotomy_results.json
```
**Observation:**
```
KEEP in 833.41s! On public HumanEval[0:60]: Arm A Greedy = 46/60 (76.7%), Arm B Traceback-Prompt Retry = 48/60 (80.0%, +2 rescued), Arm C Mid-Inference Bug Lobotomy = 52/60 (86.7%, +6/14 rescued = 3x Traceback Retry) without even needing the traceback in the prompt!
```

## Verifier Notes
Verified KEEP on public HumanEval[0:60]: Bug Lobotomy hit 52/60 (86.7%) vs Traceback Retry 48/60 (80.0%) and Greedy 46/60 (76.7%).

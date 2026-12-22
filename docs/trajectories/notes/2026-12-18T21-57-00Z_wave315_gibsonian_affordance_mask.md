# 2026-12-18T21-57-00Z_wave315_gibsonian_affordance_mask

- **Timestamp:** `2026-12-18T21-57-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `soma_colab_runner experiment_wave315_gibsonian_affordance_mask.py` (repaired=False)

## Task
Wave 315 (V4-M3): Test BracketAffordanceProcessor (suppressing premature EOS while delimiters/fences are open) on json, vec_c99, and dsu_graph_c99 (30 tasks) on 1.5B Q4_1.

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compared unconstrained 1.5B Q4_1 vs BracketAffordanceProcessor across 30 tasks with Joule metering.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave315_gibsonian_affordance_mask.py /tmp/wave315_affordance_results.json soma-next/moonshot/wave315_affordance_results.json
```
**Observation:**
```
KILL in 102.77s: identical 12/30 greedy, 16/30 Bo4, and 3542 greedy_tokens on both arms (2687.5 J vs 2932.5 J). Qwen2.5-Coder-1.5B already closes delimiters cleanly before emitting EOS.
```

## Verifier Notes
Clean null result: Qwen2.5-Coder-1.5B does not suffer premature-EOS delimiter truncation on these tasks.

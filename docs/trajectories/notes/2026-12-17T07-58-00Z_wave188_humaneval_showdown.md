# 2026-12-17T07-58-00Z_wave188_humaneval_showdown

- **Timestamp:** `2026-12-17T07-58-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave188_humaneval_showdown.py /tmp/wave188_humaneval_results.json soma-next/moonshot/wave188_humaneval_results.json` (repaired=True)

## Task
MB-348: Public openai/openai_humaneval (164 tasks) showdown: Base Q4 1.5B vs SOMA v2.4 1.5B vs SOMA v2.4 Cascade (1.5B->3B)

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave188_humaneval_showdown.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Fixed extract_fenced_block lang_tags tuple ('python','py'), float32 SVD unpacking from .soma_cascade, and torch.no_grad() DoRA copy, then ran all 164 official HumanEval unit tests.
**Action:**
```
soma_colab_runner.py experiment_wave188_humaneval_showdown.py /tmp/wave188_humaneval_results.json soma-next/moonshot/wave188_humaneval_results.json
```
**Observation:**
```
Base Q4 1.5B Greedy=86/164 (52.44%), SOMA 1.5B Greedy=92/164, SOMA 1.5B Bo4=118/164 (71.95%), SOMA 3B rescued 32 -> SOMA Cascade=150/164 (91.46%, +64 tasks / +39.02pp), elapsed=549.0s, verdict=KEEP
```

## Verifier Notes
KEEP: 91.46% (150/164) on official HumanEval (+39.02pp over Base Q4 1.5B 52.44%) unpacking cartridges directly from soma_v24_25skill.soma_cascade.

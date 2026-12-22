# 2026-12-17T08-52-00Z_wave193_mbpp_showdown

- **Timestamp:** `2026-12-17T08-52-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave193_mbpp_showdown.py /tmp/wave193_mbpp_results.json soma-next/moonshot/wave193_mbpp_results.json` (repaired=False)

## Task
MB-353: Public google-research-datasets/mbpp (sanitized, 257 tasks) showdown: Base Q4 1.5B vs SOMA v2.5 1.5B vs SOMA v2.5 Cascade

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave193_mbpp_showdown.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Unpacked py_alg, graph_dp, and math directly from soma_v25_26skill.soma_cascade and evaluated all 257 official MBPP-sanitized test tasks.
**Action:**
```
soma_colab_runner.py experiment_wave193_mbpp_showdown.py /tmp/wave193_mbpp_results.json soma-next/moonshot/wave193_mbpp_results.json
```
**Observation:**
```
Base Q4 1.5B Greedy=144/257 (56.03%), SOMA 1.5B Greedy=144/257, SOMA 1.5B Bo4=171/257 (66.54%), SOMA 3B rescued 42 -> SOMA Cascade=213/257 (82.88%, +69 tasks / +26.85pp), elapsed=628.39s, verdict=KEEP
```

## Verifier Notes
KEEP: 82.88% (213/257) on official MBPP-sanitized (+26.85pp / +69 tasks over Base Q4 1.5B 56.03%) unpacking cartridges directly from soma_v25_26skill.soma_cascade.

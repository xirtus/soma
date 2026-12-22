# wave237-moonshot17-mbpp-frontier-eval-kill

- **Timestamp:** `2026-12-18T01:28:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `mbpp_sanitized_eval`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave237_mbpp_frontier_eval_results.json` (repaired=False)

## Task
Moonshot #17 Wave 237: Evaluate 7-triple mbpp-train frontier cartridge in-distribution on all 257 MBPP-sanitized test tasks (0.80 GB 1.5B).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Load /tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart at DoRA 0.45 onto 0.80 GB Q4 1.5B and run Greedy + Bo4 on 257 MBPP-sanitized test tasks.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave237_mbpp_frontier_eval.py /tmp/wave237_mbpp_frontier_eval_results.json soma-next/moonshot/wave237_mbpp_frontier_eval_results.json
```
**Observation:**
```
KILL by 1 task (vs >=176 gate): greedy_ok=148/257, bo4_rescued=27, bo4_ok=175/257 (68.09%), beating Wave 193 (171/257) by +4 and Wave 228 (174/257) by +1, elapsed_s=258.37s.
```

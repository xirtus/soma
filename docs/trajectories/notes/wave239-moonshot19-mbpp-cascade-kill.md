# wave239-moonshot19-mbpp-cascade-kill

- **Timestamp:** `2026-12-18T01:56:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `mbpp_sanitized_cascade`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave239_mbpp_cascade_results.json` (repaired=False)

## Task
Moonshot #19 Wave 239: Full SOMA Cascade (mbpp-frontier120 1.5B @ DoRA 0.35 -> 3B RLEF) on 257 MBPP-sanitized test tasks.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run Stage 1 mbpp-frontier120 @ DoRA 0.35 on 0.80 GB 1.5B, then escalate failures to 1.55 GB 3B (py_alg, graph_dp, math, cot) for 4-turn RLEF.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave239_mbpp_cascade_showdown.py /tmp/wave239_mbpp_cascade_results.json soma-next/moonshot/wave239_mbpp_cascade_results.json
```
**Observation:**
```
KILL vs 218 gate (new MBPP record 214/257 = 83.27%!): stage1_1p5b_ok=181/257 (70.43%), stage2_3b_rescued=33, cascade_total=214/257 (+1 over Wave 193's 213/257, +70 over Base Q4 1.5B), elapsed_s=660.93s.
```

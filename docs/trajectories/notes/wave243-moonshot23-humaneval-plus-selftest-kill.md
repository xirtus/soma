# wave243-moonshot23-humaneval-plus-selftest-kill

- **Timestamp:** `2026-12-18T02:45:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `evalplus_humanevalplus_selftest`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave243_humaneval_plus_selftest_results.json` (repaired=False)

## Task
Moonshot #23 Wave 243: Test-time adversarial self-test synthesis + 4-turn RLEF cascade on evalplus/humanevalplus (164 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run Stage 1 Chord-Greedy + Argmax-Bo4 on 0.80 GB 1.5B, synthesize 3 adversarial edge-case asserts per escalated docstring on 3B, and run 4-turn RLEF.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave243_humaneval_plus_selftest.py /tmp/wave243_humaneval_plus_selftest_results.json soma-next/moonshot/wave243_humaneval_plus_selftest_results.json
```
**Observation:**
```
KILL vs 130 gate (new HumanEval+ high 127/164 = 77.44%!): stage1_1p5b_ok=99/164 (60.37%), stage2_3b_rescued=28, cascade_total=127/164 (+1 over Wave 234, +55 tasks / +33.54pp over Base Q4 1.5B), elapsed_s=1517.59s.
```

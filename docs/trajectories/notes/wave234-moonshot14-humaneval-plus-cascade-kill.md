# wave234-moonshot14-humaneval-plus-cascade-kill

- **Timestamp:** `2026-12-18T01:10:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `evalplus_humanevalplus_cascade`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave234_humaneval_plus_cascade_results.json` (repaired=False)

## Task
Moonshot #14 Wave 234: Evaluate full SOMA v3.3-Ternary Cascade (0.80 GB 1.5B -> 1.55 GB 3B) on evalplus/humanevalplus (164 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run Stage 1 Chord-Greedy + Argmax-Bo4 on 0.80 GB 1.5B using soma_v33_ternary_32skill.soma_cascade, then escalate failures to 1.55 GB 3B (py_alg, graph_dp, math, cot) for 4-turn RLEF.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave234_humaneval_plus_cascade.py /tmp/wave234_humaneval_plus_cascade_results.json soma-next/moonshot/wave234_humaneval_plus_cascade_results.json
```
**Observation:**
```
KILL vs 132 gate (but +54 tasks / +32.93pp over Base Q4 1.5B 72/164!): stage1_1p5b_ok=98/164 (59.76%), stage2_3b_rescued=28, cascade_total=126/164 (76.83%), elapsed_s=1279.18s.
```

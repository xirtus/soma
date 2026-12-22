# wave228-moonshot8-chord-hybrid-mbpp-kill

- **Timestamp:** `2026-12-17T17:30:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `hybrid_chord_argmax_mbpp`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave228_mbpp_hybrid_results.json` (repaired=False)

## Task
Moonshot #8 Wave 228: Test Chord-Greedy (chord_top3) + Argmax-Bo4 Hybrid on 0.80 GB Q4 1.5B over MBPP-sanitized (257 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Run chord_top3 Turn-1 Greedy followed by argmax Top-1 3-retry Bo4 on all 257 MBPP-sanitized test tasks using soma_v32_32skill.soma_cascade.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave228_chord_hybrid_mbpp.py /tmp/wave228_mbpp_hybrid_results.json soma-next/moonshot/wave228_mbpp_hybrid_results.json
```
**Observation:**
```
KILL by 1 task: chord_top3_greedy_ok=148/257, argmax_retry_rescued=26, hybrid_bo4_ok=174/257 (67.70%), +3 tasks over Wave 193 1.5B Bo4 baseline (171/257), elapsed_s=424.36s.
```

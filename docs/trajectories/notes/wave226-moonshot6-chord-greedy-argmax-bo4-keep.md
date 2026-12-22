# wave226-moonshot6-chord-greedy-argmax-bo4-keep

- **Timestamp:** `2026-12-17T16:09:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `hybrid_chord_argmax_humaneval`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave226_hybrid_results.json` (repaired=False)

## Task
Moonshot #6 Wave 226: Test Chord-Greedy (chord_top3 Turn 1) + Argmax-Bo4 (Top-1 Turns 2-4) on 0.80 GB Q4 1.5B over openai/openai_humaneval (164 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Combine chord_top3 mode-sharpening for Turn-1 Greedy with argmax Top-1 sampling diversity for the 3 Bo4 feedback retries using soma_v32_32skill.soma_cascade.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave226_chord_greedy_argmax_bo4.py /tmp/wave226_hybrid_results.json soma-next/moonshot/wave226_hybrid_results.json
```
**Observation:**
```
KEEP: chord_top3_greedy_ok=86/164, argmax_retry_rescued=42, hybrid_bo4_ok=128/164 (78.05%), +4 tasks over argmax baseline (124/164) and +10 tasks over Wave 188 v2.4 (118/164) on 0.80 GB 1.5B alone! elapsed_s=774.44s.
```

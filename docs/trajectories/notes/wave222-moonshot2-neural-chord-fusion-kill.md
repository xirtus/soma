# wave222-moonshot2-neural-chord-fusion-kill

- **Timestamp:** `2026-12-17T13:59:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `neural_chord_fusion`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave222_chord_results.json` (repaired=False)

## Task
Moonshot #2 Wave 222: Compare Top-1 argmax vs Top-2 and Top-3 Softmax Orthogonal Neural Chord Fusion on 0.80 GB Q4 1.5B over openai/openai_humaneval (164 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Unpack 16 coding/math/systems arms from soma_v32_32skill.soma_cascade, train Dual-View TF-IDF Ridge router, and compare argmax vs chord_top2 vs chord_top3 Bo4 on HumanEval.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave222_neural_chord_fusion.py /tmp/wave222_chord_results.json soma-next/moonshot/wave222_chord_results.json
```
**Observation:**
```
KILL (delta=0 on Bo4): argmax=82/164 greedy, 124/164 (75.61%) Bo4 (+3.65pp over Wave 188 v2.4's 118/164); chord_top2=79/164 greedy, 124/164 (75.61%) Bo4; chord_top3=86/164 greedy (+4 tasks over argmax!), 122/164 (74.39%) Bo4. elapsed_s=1984.23.
```

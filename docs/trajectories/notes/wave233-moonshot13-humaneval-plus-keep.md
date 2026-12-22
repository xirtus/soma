# wave233-moonshot13-humaneval-plus-keep

- **Timestamp:** `2026-12-18T00:48:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `evalplus_humanevalplus`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave233_humaneval_plus_results.json` (repaired=False)

## Task
Moonshot #13 Wave 233: Evaluate Base Q4 1.5B vs SOMA v3.3-Ternary 1.5B (Chord-Greedy + Argmax-Bo4) on evalplus/humanevalplus (164 tasks).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Unpack 1.5B cartridges from soma_v33_ternary_32skill.soma_cascade (3.565 MB) and run Base Q4 1.5B Greedy vs SOMA Chord-Greedy + Argmax-Bo4 on evalplus/humanevalplus.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave233_humaneval_plus.py /tmp/wave233_humaneval_plus_results.json soma-next/moonshot/wave233_humaneval_plus_results.json
```
**Observation:**
```
KEEP: Base Q4 1.5B Greedy=72/164 (43.9%) -> SOMA Chord-Greedy=75/164 -> SOMA 1.5B Bo4=102/164 (62.2%, +30 tasks / +18.30pp over Base) on 0.80 GB 1.5B alone! elapsed_s=983.26s.
```

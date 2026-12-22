# 2026-12-16T16-12-00Z_wave41_4skill_speculative_speedup

- **Timestamp:** `2026-12-16T16-12-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-speculative-4skill`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave41_4skill_speculative_speedup.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Verify 0.80 GB 1.5B-RSI -> 1.55 GB 3B 4-Skill Router lossless speculative decoding across Rust bugs, Rust algos, Python algos, and SQL (Wave 41 / MB-201).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Evaluated K=6 speculative decoding from 0.80 GB 1.5B-RSI into the 4-Skill 3B Router on 16 stratified tasks (4 per domain). Observed that re-prefilling full context on every verify step kept wall time at 56.1s vs 52.6s AR despite cutting 3B forwards by 81.08%.
**Action:**
```
Run experiment_wave41_4skill_speculative_speedup.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
KEEP! BitExact=16/16 (100%), Accept=81.28%, 3B Forwards=1094->207 (-81.08%), Wall=52.6s->56.1s.
```

## Verifier Notes
Keep gates passed: 16/16 bit-exact, 81.28% accept (>=80%), -81.08% 3B forwards (>=70%).

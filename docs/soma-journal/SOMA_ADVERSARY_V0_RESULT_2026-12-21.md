# SomaAdversary v0 — result (2026-12-21 ~05:20Z, CPU)

**Pre-registered gate: KILL (no 2× lift over fixed random).**
203 accepted C answers from the SomaFuzz corpora (v0 72, v0.1 52, v0.2 79); equal cap 64
evaluations per candidate, 8 shared seeds; adaptive boundary/mutation search vs fixed-random
SomaFuzz baselines; reference false-rejection control 30/30 PASS.

| arm | value-wrong answers found |
|---|---:|
| adaptive | **27** |
| fixed-random SomaFuzz (randgen) | 24 |
| corpus-sample | 23 |
| boundary-first prefix | 29 |

- Lift adaptive/random **1.125×** (needed ≥2×; gate threshold 48). Shared seeds alone found 18;
  the extra 56 evaluations added adaptive +9 vs random +6.
- Adaptive covered 12/12 v0, 7/8 v0.1, 8/11 v0.2 published VALUE_WRONGs.
- `sf_randgen` also showed two old TIMEOUT answers wrong (SX2-03/base, /invariant) → value-wrong
  ≥33/203. Boundary-first prefix is slightly ahead but not a gate pass.
- Honest process: a discarded first pass found 8 false positives from out-of-domain mutations;
  validators were tightened (shape relations, declared C-type bounds, strict-sorted, rle cap)
  and the full pilot rerun; only fixed-run counts are used.
- **Verdict: KILL, close SomaAdversary adaptive fuzzing line at this cheap budget.** Design:
  `SOMA_ADVERSARY_V0_DESIGN_2026-12-21.md`; script/results/logs
  `experiment_soma_adversary_v0.py`, `soma_adversary_v0_results.json`, `soma_adversary_v0_pilot.log`.

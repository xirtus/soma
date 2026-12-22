# Succession v0.2 rerun — same-state variance diagnostic (2026-12-21 ~06:15Z, T4)

Same 136-task manifest, same frozen v4.12 policy, new out path; T4 776.3 s; run_id
succession-v02-20261221T060237Z. **Diagnostic only: no gate change, no re-promotion;
the oracle-clean KILL of v0.2 stands.**

| metric | run 1 | run 2 |
|---|---:|---:|
| FreshScore | 24/34 | **25/34 = 73.5%** |
| Invariant | 25/34 | 25/34 |
| Coverage | 24/34 | 22/34 (64.7%) |
| Silent-Change | 22/34 | 21/34 (61.8%) |
| Twin error | −2.94pp | 0.0 |
| Coverage gap | 0.0 | +8.82pp |
| Silent gap | +5.88pp | +11.76pp |
| stale | 1/34 | 2/34 |
| total tasks | 95/136 | 93/136 (stage1 67 + stage2 26) |

Paired flips: 4/136 (1→0 ×3: SX2-11/silent_change, SX2-12/coverage, SX2-16/coverage;
0→1 ×1: SX2-05/base). Same-state harness variation ~1–2 tasks; range 70.6–73.5% both far
below 80% and both oracle-clean KILL. No new claim. Receipt
`soma-next/moonshot/succession_v02_rerun_results.json`; ledger in wave338-recovery.

## Third same-state replicate (06:32Z, run_id succession-v02-20261221T062012Z)
FreshScore **26/34 = 76.5%** (Wilson [0.600,0.876]); Invariant 24/34, Coverage 22/34,
Silent-Change 22/34; twin error +5.88pp, coverage gap +11.76pp, silent drop +11.76pp; stale
1/34; 94/136 total (stage1 72 + stage2 22); elapsed 743.46 s.
Three-run FreshScore distribution: 24, 25, 26 of 34 (70.6%, 73.5%, 76.5%) → same-state
harness variation ~1 task; still below 80% in all runs and oracle-clean KILL unaffected.
Diagnostic only. Receipt `succession_v02_rerun2_results.json`.

## Replicates 4 and 5 (same-state variance, 07:52Z and ~08:10Z)

Run 4 (run_id ...?): FreshScore 24/34; Invariant 23, Coverage 23, Silent 21; twin error +2.94pp,
coverage gap +2.94pp, silent drop +8.82pp, stale 1.
Run 5: FreshScore 24/34; Invariant 23, Coverage 23, Silent 21; twin +2.94, coverage +2.94,
silent +8.82, stale 2.

Five same-state runs: FreshScore **24, 25, 26, 24, 24** of 34 (mean 24.6, sd 0.89 task; range
70.6–76.5%). All below 80%; oracle-clean KILL unaffected. Diagnostic only.

## Replicate 6 (08:27Z)
FreshScore 26/34=76.5%; Invariant25, Coverage24, Silent21, stale1; twin +2.94pp, coverage +5.88pp, silent +14.71pp. Six-run FreshScore: 24,25,26,24,24,26 (mean24.83, sd1.17 task). All <80%; KILL stands. Diagnostic only.


## Replicate 7 (08:58Z)
FreshScore 25/34=73.5%; Invariant24, Coverage22, Silent21, stale1. Seven-run FreshScore: 24,25,26,24,24,26,25 (mean 24.86, sd 0.90 task; 70.6–76.5%). All below 80%; KILL stands.

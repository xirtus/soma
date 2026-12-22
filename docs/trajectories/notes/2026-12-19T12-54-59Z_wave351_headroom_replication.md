# 2026-12-19T12-54-59Z_wave351_headroom_replication

- **Timestamp:** `2026-12-19T12:54:59Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `wave351_headroom_replication_results.json: total_after_extra >=432; v4.12 bundle SHA verified; replay Wave350 protocol` (repaired=False)

## Task
Wave 351: exact replication of Wave 350 test-time headroom protocol on the v4.12 bundle: 12 extra 1.5B samples for each Stage-1 failure, then 12 extra 3B samples for final residuals; gate total>=432.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 standard-budget 355/427. Wave 350 expanded budget gave Stage1 391, total 435 (13 misses), but its baseline Stage1 was an unusually low 347. Replication needed.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Repeat Wave 350 unchanged, changing only output path/labels, to see whether the post-extra Stage1 and final total reproduce.
**Action:**
```
Copied the Wave 350 script to experiment_wave351_headroom_replication_v412.py (only ids/paths changed); launched via soma_colab_runner.py on the same L4.
```
**Observation:**
```
Baseline Stage1=358/448 (79.9%, 674.09s), failures 90. Stage1 extra 12: +32 solved -> 390/448 (87.1%, 58 failures). Stage2 baseline rescued 39, extra 12 added +5 -> Stage2 total 44. FINAL=434/448 (96.9%), 14 misses. Bundle 5.479MB SHA=True. elapsed 1985.44s. verdict HEADROOM_PASS (gate total>=432). final fail ids: [3,12,45,47,176,182,209,211,243,309,336,338,399,425]. Common misses with Wave350: [12,45,47,176,182,211,243,336,399] (9).
```

## Verifier Notes
CONFIRMED: extra sampling yields Stage1 390 (Wave350 391) and total 434 (Wave350 435). Baseline Stage1 varied 347->358, post-extra converged 390/391. 9 common persistent misses; 14 vs 13 total. New best inference protocol with v4.12 weights; standard-budget bundle champion still v4.12 355/427.

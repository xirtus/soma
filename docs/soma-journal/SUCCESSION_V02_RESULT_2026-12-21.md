# Succession v0.2 — fresh 136-task sealed evaluation (2026-12-21 ~04:28Z, T4)

**FreshScore 24/34 = 70.6%** (Wilson 95% [0.538,0.832]); Invariant 25/34 (73.5%),
Coverage 24/34 (70.6%), Silent-Change 22/34 (64.7%); gaps Twin −2.94pp, Coverage 0.0pp,
Silent-Change Drop +5.88pp; stale-answer 1/34 (SX2-09). 136 tasks / 34 issues / 8 families,
new seed committed before mint (seed sha 138cadf4…, manifest sha e3280d39…), pre-registered
before first token; one frozen v4.12 pass (no SomaCross), T4, 894.1 s (stage1 238.0,
stage2 470.8; 67 Stage1 pass + 28 Stage2 rescues = 95/136 tasks). run_id from results.
Receipt `soma-next/moonshot/succession_v02_results.json` (193,324 B).

| family | issues | base | invariant | coverage | silent_change |
|---|---:|---:|---:|---:|---:|
| math_int_c99 | 5 | 4 | 4 | 3 | 3 |
| matrix_c99 | 5 | 4 | 4 | 4 | 5 |
| graph_bfs_c99 | 5 | **2** | 1 | 2 | 1 |
| color_pixel_c99 | 5 | 4 | 4 | 4 | 4 |
| sql | 2 | 2 | 2 | 2 | 2 |
| bug_rust | 2 | 2 | 2 | 2 | 2 |
| ringbuf_c99 (new) | 5 | **2** | 4 | 3 | 2 |
| rle_hist_c99 (new) | 5 | 4 | 4 | 4 | 3 |

Paired base vs invariant: 1 base→fail, 2 fail→pass, p=1.0. base vs coverage: 1→fail,1→pass,p=1.0.
base vs silent: 3 base→fail,1 fail→pass,p=.625. Path counts greedy 57, retry 10, stage2 28,
fail 41; 177,261 tokens.

**Gate reading:** the post-audit gate assumed n=30: capability claim requires ≥24/30=80%,
kill <20/30=66.7%. Applying those rates to 34 issues: 24/34=70.6% is **below 80%** → no
capability claim; **above the 66.7% kill floor** → do not close direction. Invariant/coverage
gaps are within ±10pp. **Verdict: NOT_PROMOTED; replication signal only.**
It nearly exactly reproduces v0.1 FreshScore 17/24=70.8% on fresh tasks; this is the strongest
consistent result so far (a robust ~70% on these residual families, not 95% dev-set).
**Oracle caution:** these are harness scores, not oracle-clean; SomaFuzz v0.1 audit found
8/13 math_int accepted answers value-wrong. A v0.2 oracle audit is still required before any
semantic claim; no selection on this consumed set.

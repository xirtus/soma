# Succession v0.1 — first residual-stratified sealed evaluation (2026-12-21 ~02:51Z)

**FreshScore 17/24 = 70.8%** (Wilson 95% [0.508,0.851]); Invariant **18/24**. Coverage **16/24**.
Silent-Change Detection **17/24**. Gaps: Twin Invariance Error **−4.17pp**, Coverage Gap **+4.17pp**,
Silent-Change Drop **0pp**. Stale-answer rate **0/24**. L4, one frozen v4.12 pass, no SomaCross.
96 tasks = 24 issues × 4 rungs; manifest sha 997c66b6…; seed committed before minting; prereg
written before first token.

| family | issues | base | invariant | coverage | silent_change |
|---|---:|---:|---:|---:|---:|
| math_int_c99 | 5 | 4 | 4 | 2 | 3 |
| matrix_c99 | 5 | 4 | 4 | 4 | 5 |
| graph_bfs_c99 | 5 | **1** | 2 | 2 | 1 |
| color_pixel_c99 | 5 | 4 | 4 | 4 | 4 |
| sql | 2 | 2 | 2 | 2 | 2 |
| bug_rust | 2 | 2 | 2 | 2 | 2 |

Stage diagnostics: Stage1 **50/96**, Stage2 rescues **18** → total **68/96**; paths greedy 43,
retry 7, stage2 18, fail 28; 112,737 tokens generated. Paired base vs invariant: 0 base-pass→fail,
1 base-fail→pass (two-sided p=1.0). base vs coverage: 2→fail, 1→pass (p=1.0). base vs
silent-change: 2→fail, 2→pass (p=1.0). No gap is statistically distinguishable at n=24.

**Meaning:** first fresh residual-stratified readout is 70.8% (not directly comparable to the
448 dev 95.3% because the family mix is deliberately harder). The main weak bucket is
graph_bfs_c99 (1/5 base); math_int coverage (2/5) is also weak. No twin/coverage gap evidence
beyond noise. v0.1 is now consumed for unbiased evaluation; do not select on its per-task
outcomes. Caveats: 96 < 120 target, 24 issues, no dev/sealed pockets, hand-authored templates,
seed shuffles symbols; only six residual buckets (missing ringbuf/rle etc). No SomaFuzz checks
on these accepted answers yet.

Receipts: `soma-next/moonshot/succession_v01_results.json` (139,356 B), stdout
`soma-next/moonshot/succession_v01_stdout.txt`, ledger/answers/prereg/checkpoints under
`.soma-colab-runtime/wave338-recovery/succession_v01_results.*`.

# N1-01 SomaCross — full-448 promotion validation result (2026-12-21 ~01:35Z)

**Verdict: `PROMOTE_FULL448_CANONICAL_VALIDATED`.** Same-run matched baseline + candidate,
current hardened engine `d89ac6e6…`, canonical task verifier throughout (`B.verify(ARMS[dataset], raw, target)`).
elapsed 4828.8 s (~80.5 min) L4. Result `soma-next/moonshot/n1_01_somacross_full448_results.json`
(1,604,717 B); stdout `…_full448_stdout.txt`; side files in `.soma-colab-runtime/wave338-recovery/`.

| arm | Stage1 | Stage2 rescues | total |
|---|---:|---:|---:|
| fresh matched baseline | 353 | 70 | **423** |
| SomaCross candidate | 375 | same baseline Stage2 | **427** |
| delta | +22 | 0 | **+4** |

- alt attempts 694 over 95 baseline Stage1 failures; **22 alt passes** (Stage-1.5). 18 of those
  tasks would have been baseline Stage-2 rescues; **net total wins = 4** → ids **[47, 185, 218, 308]**
  (outside residual13 = **[185, 218]**, count 2). **losses 0**; all 22 added passes canonical-verified.
- promotion gate checks: confirmation canonical PASS true; baseline/candidate complete; candidate total
  > baseline; losses 0; all added passes canonical; ≥1 net win outside residual13 → all true.
- comparison anchors (not used as baseline): 416 hardened earlier receipt, 427 matched old-engine
  receipt. Fresh baseline 423 vs 427 receipt differs by 4 due to run-level nondeterminism; the
  pre-registered decision uses only the fresh same-run paired baseline. Exact 448 McNemar p=0.0625
  on 4 net wins is **descriptive**, not a new independent significance claim; no fresh holdout exists.
- `confirmation_canonical_pass=true` and final receipt carries the canonical audit (8 valid wins;
  243 excluded as false legacy-verifier win).
- Errata: prior crashed run (staging temp dir died before Stage 2) was discarded; patched staging
  lifetime + checkpoints; this is the completed rerun. checkpoints stage1/fallback/stage2 kept.

**What this establishes:** the frozen 9-arm SomaCross fallback is canonical-verified on the
development 448 and preserves all baseline passes. **What it does not establish:** no sealed
fresh-holdout generalisation claim; no new model weights; this is a test-time policy, not a new
`.soma_cascade` archive.

**Next:** decide adoption/packaging of the Stage-1.5 fallback, build a sealed fresh holdout
(succession/CL-05), and continue N1 moonshots. A100 high-mem remained 503 through the boundaries.

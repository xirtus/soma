# SomaBoundary v0 — first baseline evaluation (2026-12-21 ~08:14Z, T4)

**Pre-registered panel-usability gate: NO_GO.** Policy `v412-stage1` (frozen v4.12 Stage-1
head; 44-arm router fit on 360 benchmark rows; 1.5B 4-bit/O1Mask/DoRA; greedy + one 3-sample
feedback retry; Stage-2 disabled), 120 tasks / 30 issues / 5 boundary axes; one pass T4.
T4 ~? (run 08:10–08:14).

| quantity | k / 30 | rate |
|---|---:|---:|
| FreshScore (base) | 17 | 56.7% (Wilson [0.392,0.726]) |
| InvariantScore | 15 | 50.0% |
| CoverageScore | 16 | 53.3% |
| Silent-Change Detection | 16 | 53.3% |
| Twin error | +6.67pp | |
| Coverage gap | +3.33pp (1 issue) | |
| Silent drop | +3.33pp | |
| stale | 1/30 | 3.3% |

- Gate conditions: fresh in usable band 6–24 ✅; invariant |diff|≤3 ✅; silent ≤base ✅;
  **boundary coverage gap ≥2 ❌ (1 issue, need 2)** → verdict **NO_GO**.
- Oracle-clean rung counts: base 17, invariant 15, coverage 17, silent 17; oracle-clean
  FreshScore 17/30=56.7% (same on base).
- Interpretation: this boundary-generated panel is in the usable difficulty band but did not
  show the expected boundary-coverage sensitivity profile; pre-registered gate says NO_GO.
  Not a capability claim. Check whether axes actually differentiate; rework/fresh axis if
  pursuing boundary-family idea.
- Receipt `soma-next/moonshot/somaboundary_v0_results.json`; design
  `SOMABOUNDARY_V0_DESIGN_2026-12-21.md`; runner protocol
  `SOMABOUNDARY_V0_RUNNER_2026-12-21.md`.

## Same-state rerun (08:37Z) — gate flips: panel gate is unstable

A pre-declared diagnostic repeat (same 120 tasks, same v412-stage1 policy, new outputs):
FreshScore **18/30 (60%)**, Invariant 18, Coverage 16, Silent 15; twin error 0? coverage gap
**+6.67pp (2 issues)**, stale 0. Gate conditions all pass → **GO_PANEL_USABLE**. Run 1 was
NO_GO (17/15/16/16, gap1). Same-state fluctuation of 1–2 tasks flips the panel-usability gate;
therefore the formal first-pass NO_GO stands and no usability claim should be made from this
panel until a stable (multi-run or larger) criterion exists. Diagnostic only.
Receipt `somaboundary_v0_rerun_results.json`.


## Third replicate (08:46Z): NO_GO again
Fresh 15/30, Invariant 16, Coverage 14, Silent 15, coverage gap 1. Gate verdicts across three same-state runs: **NO_GO, GO_PANEL_USABLE, NO_GO** (1/3 pass). The panel-usability gate is not stable; do not claim usability.

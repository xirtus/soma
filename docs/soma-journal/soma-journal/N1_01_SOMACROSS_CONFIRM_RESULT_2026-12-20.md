# N1-01 SomaCross confirmation — result + canonical-verifier audit (2026-12-20)

**Verdict after audit: PASS — independent (untouched72) confirmation met.** L4 session `soma-lead-l4`,
`elapsed_s=2997.4`; deterministic checksum match; current hardened engine `d89ac6e6…`; fresh same-run
paired baseline; Stage-1-only readout; no 3B calls. Receipt:
`soma-next/moonshot/n1_01_somacross_confirm_results.json` (592,600 B; SHA recorded in manifest).

## Raw confirmation result (alt-arm verifier, as pre-registered)

- full frontier85: **wins 9, losses 0, ties 76, p=0.001953125**, canary35 0 confirmed regressions.
- untouched `frontier85 \ residual13` (72): **7 wins, 0 losses, p=0.0078125**; in-sample wins=2.
- `card_gate_met=true`, `independent_requirement_met=true`.
- Fresh baseline vs old T1-02R champion `champion_pass`: 7 task differences (old baseline was NOT
  used; only diff report). All 85 frontier + 35 canary evaluated; no early abort.

## Lead canonical-verifier audit (post-run)

The candidate policy calls `B.verify(arm, raw, target)`, which dispatches by the alternative arm.
Re-running the 9 winning raw outputs in the Colab environment against the **task's canonical verifier**
(`B.verify(ARMS[eval_items[tid][0]], raw, target)`) gives 8/9 agreement:

- **185** proto→ringbuf ✓ · **234** proto→crypto ✓ · **300** simd_swar→arena ✓ · **308** vec→math_int ✓
- **332** crypto→graph_bfs ✓ · **346** proto→codec ✓ · **353** proto→parse_lex ✓ · **406** dsc→color_pixel ✓
- **243** bit_c99→matrix_c99 **invalid**: legacy single-TU verifier accepted a candidate that
  only fills interior Sobel values, leaving border `gx[0]` uninitialized (harness checks `gx[0]==0`;
  prompt says 0 on borders). Canonical isolated `verify_c99_fenced` returns
  `missing_accept_nonce_or_nonzero_exit`. **Exclude 243.**

**After excluding 243:** full85 **wins 8, losses 0, ties 77, one-sided exact p=1/256=0.00390625**;
untouched72 **wins 7, losses 0, p=1/128=0.0078125**; in-sample residual13 wins 1 (308).
Both thresholds still met; verdict remains PASS_independent. Audit data:
`soma-next/moonshot/n1_01_somacross_confirm_canonical_verify_audit.json` (Colab environment,
CPU only); raw outputs are inside the confirm receipt's `frontier_records[].alt_attempts`.

**Independent review caveats (see N1_01_SOMACROSS_CONFIRM_REVIEW.md):** candidate pass is
`baseline_pass OR fallback_pass` → losses are structurally 0; the pre-registered McNemar p is a
gate statistic on those discordant pairs, not a calibrated 5% test against all alternatives.
full85 contains residual13 (in-sample), so the untouched72 is the clean confirmatory readout.
The pilot-derived arm list is post-pilot frozen (no clean a-priori timestamp), but no
frontier/canary labels were used to choose it. Do not call this a generalisation claim beyond
the roster; a sealed fresh holdout is still absent.

**Next:** gate is met (conditional on review exclusions); do not stop at the point estimate.
Promote only with the audited canonical verifier and record 9→8 erratum; a full-448 promotion run
and a fresh holdout remain separate steps.

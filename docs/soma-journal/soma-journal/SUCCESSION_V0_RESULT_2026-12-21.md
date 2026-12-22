# Succession v0 — first sealed evaluation result (2026-12-21 ~02:13Z)

**FreshScore 12/12 (100%), all four rungs 12/12, gaps 0, stale-answer 0/8; elapsed 195.5 s L4.**
One pass, frozen v4.12 protocol (44-arm TF-IDF+embedding ridge fit only on the 360 benchmark
train rows; Stage-1 1.5B DoRA greedy + 3-sample retry; Stage-2 3B 4 turns; per-task harness via
current hardened `verify_c99_fenced` d89ac6e6); task manifest sha e7f29917…; seed reveal sha;
pre-registration written before first token. Receipt `soma-next/moonshot/succession_v0_results.json`
(58,976 B); stdout `.soma-colab-runtime/wave338-recovery/succession_v0_stdout.txt`.

| quantity | numerator | Wilson 95% | gap |
|---|---:|---|---:|
| FreshScore (base) | 12/12 = 1.0 | [0.7575, 1.0] | — |
| InvariantScore | 12/12 = 1.0 | [0.7575, 1.0] | Twin Invariance Error **0** |
| CoverageScore | 12/12 = 1.0 | [0.7575, 1.0] | Coverage Gap **0** |
| Silent-Change Detection | 12/12 = 1.0 | [0.7575, 1.0] | Silent-Change Drop **0** |

- 48/48 task passes; paths: greedy 35, feedback retry 7, Stage-2 3B 6. paired discordant cells all 0
  (12 both-pass per rung). stale-answer rate 0/8 (no silent answer passed the base harness).
- **This is a saturated ceiling on a small, deliberately easy v0** (12 issues; 4 already-saturated
  C99 families bit/vec/sort/str; fixed templates; 12 seeded issues only; not the nine residual
  areas). It says these tasks are too easy to discriminate v4.12: no gap detected, not evidence
  of good generalisation. Wilson interval is wide (lower .758).
- v0 has now been evaluated once; its per-task outcomes are consumed and must not be used to pick
  models/prompts. No re-roll or selection. Next: v0.1 120–200 residual-stratified tasks, a dev
  pocket + permanently sealed pocket, genuinely sampled templates and independent oracles.
- Related: harness hardening V1 (42/42 CPU checks; all 7 weak cases rejectable, 4 by pure value
  assertions; frozen 448 harnesses untouched) `docs/soma-journal/HARNESS_HARDENING_V1_2026-12-21.md`.

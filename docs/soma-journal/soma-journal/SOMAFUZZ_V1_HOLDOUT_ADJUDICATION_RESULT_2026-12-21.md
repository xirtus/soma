# SomaFuzz v1 fresh-holdout adjudication — **FAIL** (v1 does not generalize; gate not reinstated)

Frozen v1 was run label-free on 79 v0.2 accepted-C units (63 distinct texts) outside the
72-text dev frame: v1 CLEAN 63 / V1_DEFECT 16 (12 distinct texts). Two blind adjudicators
read prompt+code+claimed witness only (no detector/prior labels); two separate blind
reviewers audited a pre-registered seeded sample of 16 v1-CLEAN text clusters.

## Results

| item | n |
|---|---:|
| flags adjudicated (both reviewers agreed) | 16 units / 12 texts |
| **confirmed false CLEAN** | **6 units / 4 texts** (SX2-17, SX2-24; alias cases) |
| invalid flag claims | 10 units |
| **v1-CLEAN seeded sample** (16 distinct texts, both reviewers agree) | **9 WRONG / 7 CLEAN** |

- Flag precision only **6/16 = 37.5%** (units). Many U1 claims (sentinel/out-of-domain values)
  did not reproduce; both adjudicators agreed exactly.
- **False negatives are large:** in the blind v1-CLEAN sample, **9 of 16 texts are actually
  WRONG** (56.25%; both reviewers returned the identical set). So v1's CLEAN labels are not
  trustworthy; the v0.2 accepted frame contains far more false CLEANs than the 23 prior.
- **Verdict: v1 holdout FAIL.** It was a dev-label fit and failed to generalize. **No gate
  reinstatement; SomaFuzz remains without CLEAN authority.** Only 6 new confirmed false-CLEAN
  units added; the 9 sampled misses show the gate must not be used. Adjudication data: blind
  packets `/tmp/sfhold_flags_ADJ-{A,B}`, `/tmp/sfhold_clean_{A,B}` (result.json); sample
  registration `SOMAFUZZ_V1_HOLDOUT_CLEAN_SAMPLE_2026-12-21.json`.
- Next: if SomaFuzz is to continue, rebuild from prompt-general test strategies and use larger
  fresh frames; do not tune on this holdout again.

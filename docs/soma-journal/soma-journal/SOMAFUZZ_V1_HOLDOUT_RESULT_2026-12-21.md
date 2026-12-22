# SomaFuzz v1 fresh holdout — label-free run result (2026-12-21, CPU)

**UNADJUDICATED FLAGS ONLY — NOT TRUTH. NO NEW CLEAN AUTHORITY, NO GATE CLAIM.**
Blind adjudication is left to the lead. The frame is the 79-unit v0.2 accepted-C
census outside the 72-text dev frame (hash-disjoint; 63 distinct texts, 16
base≡coverage duplicate pairs). Frozen protocol, dataset, preflight and
manifest hashes were written before the single run.

| quantity | result |
|---|---:|
| units | 79 (63 distinct candidate texts) |
| v1 verdicts | **63 CLEAN / 16 V1_DEFECT (U1 flags)** |
| prior v0.2 oracle-audit labels (auxiliary only) | 66 CLEAN / 11 VALUE_WRONG / 2 TIMEOUT |
| v1 flags among prior-CLEAN 66 | **16** (50 CLEAN) |
| v1 flags among prior-VALUE_WRONG 11 | 0 (11 v1-CLEAN) |
| v1 flags among prior-TIMEOUT 2 | 0 (2 v1-CLEAN) |
| distinct text clusters flagged | 12 of 63 |
| probe errors | 0 |
| elapsed | 124.4 s |

- Flagged units: H020–H023 (SX2-17 all rungs), H028–H031 (SX2-24 all rungs),
  H038–H041 (SX2-10 all rungs), H076–H079 (SX2-13 all rungs). U1-001..U1-016.
- Detector summary: `alias_same_buffer` eligible 16, witnesses 20, units 16;
  `evp_extreme_values` eligible 19, witnesses 1, unit 1 (H021, also alias;
  UBSan signed int64 overflow); `zero_length_null_argument` eligible 57,
  witnesses 0; `evp_scalar_negation`, `locale_ctype_ascii_class`,
  `literal_spec_search_oracle`, `large_index_width` eligible 0.
- **These flags are unadjudicated v1 witnesses, not proven defects.** The old
  v0.2 oracle-audit verdicts are auxiliary opinions, not ground truth; "16
  prior-CLEAN flagged" is not a claim of 16 confirmed false CLEANs. Several
  alias witnesses occur on zero-length calls (e.g. H038 input `([],0)`), which
  blind reviewers must judge. No precision/recall/CI or gate decision is
  computed.
- Ordering evidence: manifest created 2026-12-21T12:35:50Z, run started
  12:35:52Z, finished 12:37:57Z; manifest bytes unchanged by the run
  (results `manifest_unmodified_by_run=true`).
- Frozen v1 sha256 `acecc058…295e`; runner sha256 `170050bf…29a3`; dataset
  sha256 `cb37ff42…81d5`; preflight 43/43 PASS.
- Next: lead builds blind adjudication packets from `aggregate.u1_flags` /
  `per_case[].v1_witnesses` (strip `v1_verdict`, detector names and the prior
  label from reviewer copies) and adjudicates U1 flags plus a pre-registered
  sample of v1-CLEAN. Do not rerun this frozen holdout.

Files: `SOMAFUZZ_V1_HOLDOUT_PROTOCOL_2026-12-21.md`,
`somafuzz_v1_holdout_dataset.json`, `somafuzz_v1_holdout_manifest.json`,
`somafuzz_v1_holdout_preflight.json`, `somafuzz_v1_holdout_runner.py`,
`somafuzz_v1_holdout_results.json` (all under soma-next/moonshot except the
protocol and this note).

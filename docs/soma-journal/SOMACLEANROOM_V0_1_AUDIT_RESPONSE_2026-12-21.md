# SomaCleanroom v0.1 — response to the independent v0 seed audit

**Status:** revision response to `SEED_AUDIT_FAIL` in
[`SOMACLEANROOM_V0_AUDIT_2026-12-21.md`](SOMACLEANROOM_V0_AUDIT_2026-12-21.md).
This is not a re-audit verdict and not G0/G1. **G0 remains STOP. No candidate,
model, or GPU run was made.** v0 remains frozen and untouched; all v0.1 files
are new under `soma-next/moonshot/somac_cleanroom_v0_1/`.

## Blocking findings

| finding | v0.1 disposition | evidence |
|---|---|---|
| **F-01** wrong rotate expected | The literal is corrected to **`efabcd`** (`abcdef`, k=100, 100 mod 6=4). Because the rotator was also a near-variant, its problem identity is retired from the active 16; the corrected literal is kept in `audit_resolutions.F-01.legacy_corrected_vector`. The validator now asserts the declared `expected` field for **all 93 declared boundary vectors** (and independently derives it); no active boundary loop skips this assertion. | task JSON `audit_resolutions.F-01`; validator `schema_check` F-01 regression + each `check_*` boundary loop; validation results. |
| **F-02** subarray target signed overflow | Prompt now states `-2^62 <= target <= 2^62`, so every prefix-converted subtraction is representable. Added boundary vectors for ±2^62 and 512-element extreme arrays. The old `INT64_MIN` witness is outside the new precondition; legal extreme targets pass strict C99+UBSan. | task JSON `scr_count_subarray_sum.prompt`/`boundary_vectors`; validator `check_05`, `CC_FLAGS`. |
| **F-03** schedule profit overflow / unrepresentable answer | Prompt now requires the mathematical sum of all profits ≤ `INT64_MAX`, making every subset sum representable. Added vectors with total exactly `INT64_MAX` (single job and two compatible jobs). All implementations run under UBSan on the contract. The task remains a cheap-kill screen item and is now contract-valid. | task JSON `scr_schedule_max_profit.prompt`/`boundary_vectors`; validation results `uses_ubsan=true`. |

## Oracle independence (§3)

- `scr_merge_intervals` oracle A was replaced: it now forms DSU overlap/touch
  components over all pairs and emits components by minimum start. It no longer
  contains the reference's sort-then-sweep logic. Oracle B remains the separate
  repeated-selection derivation.
- `scr_schedule_max_profit` oracle B was replaced: it insertion-sorts by
  ascending start and runs a memoized suffix recurrence, using a linear scan
  to the first job starting at or after the chosen end. It no longer copies
  the reference's end-time sort/DP/binary search. Oracle A remains exhaustive
  subset enumeration (declared n ≤ 18 limit).
- `scr_edit_distance` oracle B was replaced: it is a memo-free exhaustive
  alignment recursion (brute force), not the prior full-matrix layout. It is
  invoked only for n,m ≤ 8; reference/oracle A/Python cover the full domain.
- Limits are declared in each task's `oracle_limits` and enforced by validator
  call-site conditionals. The Python checker still shares the author; it is
  not claimed as independent human review.

## Freshness / near-overlap (§4)

The two exact duplicates and all three near-variants flagged by the audit were
removed from the active seed; they are not merely reworded.

| retired v0 identity | class | v0.1 replacement |
|---|---|---|
| `scr_longest_valid_parentheses` | exact duplicate | `scr_zero_matrix` |
| `scr_select_kth_smallest` | exact duplicate | `scr_histogram_max_rectangle` |
| `scr_rotate_left_bytes` | near-variant | `scr_max_product_subarray` |
| `scr_digit_sum_base` | near-variant | `scr_count_bits_upto` |
| `scr_next_greater_index` | near-variant | `scr_min_swaps_perm` |

Adjacent only, retained and explicitly declared: `scr_count_primes_leq`
(count vs primality predicate) and `scr_lps_length` (subsequence vs
whole-string palindrome). The clean-room author did not read old task banks;
therefore these overlap removals are based on the audit's own findings and a
fresh audit must re-run the bank comparison on the new five tasks. No claim of
“16 fully new vs old banks” is made here.

## Protocol findings (§5)

1. **Anchor vs correctness conflict:** v0.1's fixed screen references are now
   validated under full-domain contracts and UBSan. The protocol says anchor
   labels never override evidence: a valid counterexample/UB against a supposed
   positive anchor is logged as `ANCHOR_DEFECT`, stops the run, invalidates the
   seed, and does not penalise the reviewer. Only a confirmed-correct anchor
   missed by a reviewer counts against 8/8 accuracy.
2. **Shallow anchors / unbounded retry:** actual [`somac_v01_anchor_set.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_anchor_set.json)
   now has four positive references and four near-reference negative mutants
   (floor-mod boundary correction, touching-interval merge, touching-job
   schedule compatibility, equal-byte edit substitution) with explicit
   counterexamples. All four mutants were compiled under strict C99+UBSan and
   observed to produce their declared wrong outputs. The anchor audit is 8/8,
   one locked round per run; any miss ends that run, and every round is
   recorded (no replacement-reviewer shopping).
3. **G4 split and identity evidence:** G4a (no prior exposure) and G4b
   (sealed/leak control) are separate signed gates. G1 requires provider-run/
   signed exact model evidence, not only self-report; author model
   `deepseek-flash` is barred regardless of agent label. A model-independent
   reviewer panel is required for a reopened claim.
4. **Operational detail:** v0.1 protocol defines exact one-file-per-task C99
   submission format, allowed contents, prohibition on retries/edits, compile
   command with UBSan, and single wall-clock accounting from first prompt
   delivery (reading, thinking, tools, compile, waits count). It also defines
   G0's one-shot ledger-hash window: a changed ledger hash permits a new
   pre-registered check before any candidate output, and old checks remain logged.
5. **Cheap kill easy:** threshold stays ≥3/4 of the fixed four, 20 minutes,
   one attempt; discrimination against real candidates is untested because no
   candidate was run. This remains a limitation, not a resolved claim.

## Validation-infrastructure gaps

- Every declared boundary `expected` is now checked, in addition to independent
  Python derivation, in all 16 active checks.
- Strict validation now enables UBSan (`-fsanitize=undefined
  -fno-sanitize-recover=all`) for every compile unit and tests the legal
  extreme-target and total-profit boundary cases.
- The validator defaults to read-only `--check-only`; writing the results JSON
  requires explicit `--write-results`.
- `scr_count_primes_leq.property_family` now says 15 seeded draws, matching the
  actual validator count.

## Not closed by this response

No new independent seed audit has happened; no model-independent reviewer or
blind adjudication has happened; the v0.1 seed is not declared passing. The
ledger still contains no positive claim passing its original gate, so **G0 is
STOP**. This revision is ready for fresh re-audit, not for a candidate call.

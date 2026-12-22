# SomaCleanroom v0.1 — audit-revised clean-room seed

**Date:** 2026-12-21. **State:** frozen seed design; no candidate, model, or GPU
run; **no capability claim**. The v0 audit verdict was `SEED_AUDIT_FAIL`; this
is a new version in a new directory, not an edit of v0. **G0 is still STOP.**

## What v0.1 is

[`somac_v01_tasks.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_tasks.json)
contains 16 C99 tasks. Each has a self-contained prompt, exact signature,
preconditions, reference solution, two independently derived C oracles,
declared boundary vectors, and a seeded property family. The seed is authored
by delegated role `somac-cleanroom-v0.1-author` (declared model
`deepseek-flash`). It read only the two close-out files, the v0 audit
markdown/JSON, and its own immutable v0 files. It opened no old Soma task bank,
prompt generator, prior result, or other benchmark, and ran no candidate,
model, GPU, or capability trial. The audit was a separate context but the same
declared model; it is not model-independent review.

- authoring nonce: `e0b8c219092d6d5607d310884af0023a`
- validation RNG seed: `af654fed5e52c8e265c82a24a76ac2ff`
- authoring time: `2026-12-21T13:34:29Z`
- task JSON SHA-256: `f9146b70f5e560f9f2e61662b80abe8be68e8bd344358e88537ccfbf7b18b22d`
- authoritative freeze/manifest hashes: [`somac_v01_freeze.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_freeze.json)
  and [`somac_v01_manifest.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_manifest.json)

## Audit repair summary

The point-by-point response is
[`SOMACLEANROOM_V0_1_AUDIT_RESPONSE_2026-12-21.md`](SOMACLEANROOM_V0_1_AUDIT_RESPONSE_2026-12-21.md).

- **F-01:** the audited rotator value is corrected from `cdefab` to `efabcd`
  (`100 mod 6 = 4`). The rotator identity is retired as a near-variant; the
  corrected literal is recorded in `audit_resolutions.F-01` and in the
  validator's F-01 regression. The validator now compares every one of the
  **93 declared boundary vectors** with its declared `expected` field as well
  as with an independent derivation (16 active boundary loops, none skipped).
- **F-02:** `scr_count_subarray_sum` now requires `|target| <= 2^62`, so
  `prefix - target` is always representable. Boundary and property tests cover
  both extreme targets and 512-element extreme arrays.
- **F-03:** `scr_schedule_max_profit` now requires the mathematical sum of all
  profits to be at most `INT64_MAX`; tests include total exactly `INT64_MAX`.
  The cheap-kill item now satisfies its own contract.
- **Oracle independence:** merge oracle A is now DSU overlap components (not a
  copied sort/sweep); schedule oracle B is a start-sorted suffix DP with
  linear next-index scan (not the reference's end-time DP); edit-distance
  oracle B is memo-free exhaustive alignment recursion limited to n,m ≤ 8.
- **Overlap:** the two exact duplicate and three near-variant identities are
  retired and replaced by five new tasks (table below). Adjacent retained
  identities are explicitly declared; the author could not scan old banks, so
  a fresh audit must re-run overlap checks.
- **Protocol:** v0.1 resolves the anchor/correctness conflict, adds
  stronger hidden mutants and a one-round anchor audit, separates G4a/G4b,
  defines submission format and clock accounting, makes G0 hash-windowed and
  adds identity/leak requirements.

## Active 16 after replacements

| # | task id | problem | oracle independence |
|---:|---|---|---|
| 1 | `scr_floor_mod_i32` | signed floor remainder | double-modulus vs sign-magnitude |
| 2 | `scr_count_bits_upto` | total set bits 0..n | per-bit cycles vs highest-power recurrence vs brute |
| 3 | `scr_count_primes_leq` | prime count to 200000 | sieve vs trial division vs 6k±1 |
| 4 | `scr_merge_intervals` | merge closed intervals | qsort sweep vs DSU components vs selection |
| 5 | `scr_count_subarray_sum` | target-sum subarray count | sorted prefix list vs quadratic vs hash map |
| 6 | `scr_histogram_max_rectangle` | largest histogram rectangle | monotonic stack vs interval scan vs divide-and-conquer |
| 7 | `scr_zero_matrix` | zero rows/columns of original zeros | flags vs snapshot vs zero-coordinate list |
| 8 | `scr_min_swaps_perm` | minimum swaps to sort permutation | cycle count vs position simulation vs DSU |
| 9 | `scr_max_product_subarray` | bounded-factor max subarray product | Kadane max/min vs all-subarrays vs divide-and-conquer |
| 10 | `scr_min_path_sum` | minimum grid path sum | forward DP vs memo recursion vs brute paths |
| 11 | `scr_schedule_max_profit` | weighted half-open interval scheduling | end DP vs subset enumeration vs start-suffix DP |
| 12 | `scr_edit_distance` | Levenshtein over bytes | row DP vs memo recursion vs exhaustive alignment |
| 13 | `scr_pow_mod_u64` | modular exponentiation | binary vs recursive halving vs repeated multiply |
| 14 | `scr_count_inversions` | strict inversion count | merge sort vs quadratic vs Fenwick |
| 15 | `scr_lps_length` | longest palindromic subsequence | interval DP vs reverse LCS vs bitmask enumeration |
| 16 | `scr_coin_change_min` | minimum coins for amount | amount DP vs BFS vs recursive enumeration |

Retired from v0: `scr_longest_valid_parentheses` and
`scr_select_kth_smallest` (exact problem-identity duplicates);
`scr_rotate_left_bytes`, `scr_digit_sum_base`, `scr_next_greater_index`
(near-variants). New replacements: `scr_histogram_max_rectangle`,
`scr_zero_matrix`, `scr_min_swaps_perm`, `scr_count_bits_upto`,
`scr_max_product_subarray`. Adjacent retained: `scr_count_primes_leq` (count
vs prime predicate) and `scr_lps_length` (subsequence vs whole-string
palindrome). Full old matches and dispositions are in the task JSON and audit
response.

## CPU-only validation

[`validate_somac_v01.py`](../../soma-next/moonshot/somac_cleanroom_v0_1/validate_somac_v01.py)
compiles each reference + both oracles with strict C99 **and UBSan**
(`-fsanitize=undefined -fno-sanitize-recover=all`), checks schema/hashes,
asserts declared vector expectations, and cross-checks boundary and property
cases with Python. `--check-only` is the read-only mode; writing the result
JSON requires the explicit `--write-results` flag.

The final run in
[`somac_v01_validation_results.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_validation_results.json)
reports 16/16 compile units and tasks passing, 93 declared boundary vectors,
135 exercised boundary/edge cases, 3,566 seeded property cases, 10,421 value
assertions and 152 schema assertions. A separate CPU check compiled all four
negative anchor mutants under UBSan and reproduced their declared wrong
answers; [`somac_v01_anchor_set.json`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_anchor_set.json)
contains stronger near-reference mutants, not return-zero stubs.

These are seed-validation facts only. They are not blind reviewer agreement, a
model run, an `oracle-clean` certification, or a capability claim.

## Limits and gate state

Finite property tests are not a proof. The Python checker shares the author.
The v0 audit had the same declared model as the author; no model-independent
audit or human adjudication has happened for v0.1. Authorship could not scan
existing banks; re-audit must check overlap again. Difficulty/discrimination
is untested because no candidate was run. **G0 remains STOP**: no positive
claim passes the frozen ledger, and this seed plus its protocol are not
authorization to call a candidate.

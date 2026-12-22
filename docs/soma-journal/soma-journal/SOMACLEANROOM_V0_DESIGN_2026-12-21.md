# SomaCleanroom v0 — clean-room seed design and record

**Date:** 2026-12-21. **State:** frozen seed design; no candidate, model, or
GPU run; **no capability claim**. This seed does not reopen measurement.
Under the frozen close-out ledger, the fresh one-shot stop/go check is expected
to return STOP.

## Decision and boundary

This is the first seed built for the reopen path after Soma close-out. It is a
new, independently authored C99 benchmark seed and a pre-registered protocol,
not an experiment result. It deliberately does not use a SomaFuzz gate and
does not label anything `oracle-clean`.

The author is the delegated role `cleanroom-benchmark-builder`
(`somac-cleanroom-v0-author`, declared model `deepseek-flash`). Authoring used
only two source documents, both permitted by the close-out:

- `docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`
- `docs/soma-journal/SOMA_CLOSEOUT_2026-12-21.md`

No existing Soma task bank, prompt-spec generator, prior experiment result, or
previous benchmark was opened. The 16 problems are fresh wording and fresh
implementations of standard textbook algorithms and data structures; all use
the new `scr_` prefix. No candidate model, GPU, or capability trial was run.

## Frozen seed record

The machine-readable record is
[`soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json`](../../soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json).
It contains, for every task, a self-contained prompt, exact C99 signature,
preconditions, reference solution, two independent C oracles, declared
boundary vectors, and a property-test family. There are **16 tasks** (the
requested 12–20 range).

- authoring seed nonce: `5b49ee0d255e62771e9e9ae3b3b468a1`
- validation RNG seed: `25d1c77e6e66141ac864b012cfc89dd4`
- authoring time: `2026-12-21T12:55:52Z`
- RNG rule: first 16 bytes of
  `SHA-256("somac-v0|" + test_rng_seed_hex + "|" + task_id)`, big-endian.

SHA-256 hashes for the task JSON, validator, protocol, design record, authoring
script, and each canonical task record are in
[`somac_v0_freeze.json`](../../soma-next/moonshot/somac_cleanroom_v0/somac_v0_freeze.json).
That seal was written before the final validation run and records the UTC time.
The task JSON also carries per-field prompt/reference/oracle hashes. Edit any
seed field and the freeze is invalid.

| # | task id | textbook edge | independent oracle pair |
|---:|---|---|---|
| 1 | `scr_floor_mod_i32` | signed remainder/canonical range incl. `INT64_MIN` | double-modulus vs sign-magnitude |
| 2 | `scr_digit_sum_base` | positional digit sum, bases 2–36 | largest-place extraction vs recursion |
| 3 | `scr_count_primes_leq` | prime counting to 200000 | all-divisor trial vs `6k±1` |
| 4 | `scr_merge_intervals` | closed-interval sorting/merging | insertion sweep vs repeated selection |
| 5 | `scr_count_subarray_sum` | signed prefix sums / target count | quadratic scan vs hash-prefix map |
| 6 | `scr_select_kth_smallest` | multiset kth, duplicates | insertion sort vs rank counting |
| 7 | `scr_longest_valid_parentheses` | stack/DP longest balanced substring | two balance sweeps vs ending-index DP |
| 8 | `scr_next_greater_index` | strict next greater / ties | quadratic scan vs pending stack |
| 9 | `scr_rotate_left_bytes` | in-place arbitrary-byte rotation | temporary buffer vs cycle juggling |
| 10 | `scr_min_path_sum` | right/down grid path, negatives | memoized recursion vs brute paths |
| 11 | `scr_schedule_max_profit` | weighted half-open interval scheduling | exhaustive subsets vs end-time DP |
| 12 | `scr_edit_distance` | Levenshtein, explicit-length bytes/NUL | top-down memo vs full matrix |
| 13 | `scr_pow_mod_u64` | modular exponentiation with safe modulus bound | recursive halving vs repeated multiply |
| 14 | `scr_count_inversions` | strict inversions with ties | quadratic pairs vs Fenwick tree |
| 15 | `scr_lps_length` | palindromic subsequence, arbitrary bytes | reverse-LCS vs bitmask enumeration |
| 16 | `scr_coin_change_min` | unbounded exact-amount coin change | BFS over amounts vs recursive search |

The small exponential or otherwise bounded oracle implementations are declared
in each task's `oracle_limits` field and are only invoked inside that bound.
Reference and at least one independent oracle cover each full stated domain.

## CPU-only seed validation (not a result)

`validate_somac_v0.py` uses only Python's standard library and the local C
compiler. It compiles each reference and both oracle implementations together
under `-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fPIC -shared`, checks
schema and hashes, then checks the declared boundary vectors and seeded
property cases with three C implementations plus a Python derivation.

On Apple clang 21.0.0 / arm64, the final run in
[`somac_v0_validation_results.json`](../../soma-next/moonshot/somac_cleanroom_v0/somac_v0_validation_results.json)
reports:

- **16/16** compile units and tasks passed;
- **117** exercised boundary/edge cases;
- **3,816** seeded property cases;
- **11,426** value assertions, plus **148** schema assertions.

These numbers cover reference/oracle validation only. They are not model
outputs, not an oracle-clean certification, and not a capability claim. The
property suite is a finite check, not a proof; the Python checker shares the
seed author and is not a blind reviewer. A future adjudicator must still judge
candidate code against the whole stated precondition domain.

## Reopen-ready protocol

[`SOMACLEANROOM_V0_PROTOCOL.md`](../../soma-next/moonshot/somac_cleanroom_v0/SOMACLEANROOM_V0_PROTOCOL.md)
pre-registers the rest of the reopen path. In summary:

- **Gate before any candidate call:** a fresh reviewer performs the one-shot
  ledger check. Current expected outcome is STOP. Additional gates require
  hash verification, a candidate that is not the author model/agent, named
  reviewers, and a signed pre-registration.
- **Cheap kill that can fail:** a fixed four-task screen
  (`scr_floor_mod_i32`, `scr_merge_intervals`, `scr_schedule_max_profit`,
  `scr_edit_distance`), 20-minute wall-clock ceiling, one attempt each. Continue
  only at **≥3/4** fully correct; 0–2 or timeout is STOP and no other tasks
  may run. A returning-zero or noncompiling submission can genuinely fail it.
- **Blind adjudication:** two independent reviewers, opaque/blind submissions,
  sealed verdicts, no candidate/model labels; any disagreement or uncertainty
  goes to a third adjudicator. Every disagreement is retained. Confirmed
  false-oracle or prompt defects stop the run, go into the defect log, and
  invalidate the seed version rather than being edited or dropped.
- **Independent anchor rule:** hidden positive anchors (the four reference
  solutions) and negative anchors (same-signature zero-return stubs with
  explicit counterexamples) are mixed into each reviewer batch. Each reviewer
  must get all four positive and all four negative labels right or the review
  round is invalid. Anchor labels come from frozen arithmetic/counterexamples,
  not reviewer consensus.
- **No promotion:** one full run is exploratory. Any claim requires a fresh
  replication with new reviewer round and the claim rule frozen beforehand.
  No SomaFuzz gate, no oracle-clean wording, no cherry-picking.

The protocol is not authorization to run. All entry gates, including the
ledger's one-shot stop/go check, must still be independently recorded as GO.
This seed and its validation only make the first reopen prerequisite
traceable and ready for that review.

## Known limitations

- The benchmark is a first, fairly direct textbook seed; difficulty and
  discrimination are untested, because no candidate or scoring run occurred.
- The 16 references/oracles were verified by finite tests and independent
  derivations, not by a third-party formal proof. The protocol's defect log
  and post-run invalidation rule remain necessary.
- Seed validation is CPU-only harness authoring, not blind human adjudication;
  no reviewer agreement number or capability claim exists.
- The author's declared model is recorded so the independence check can be
  enforced; no assumption is made here about which future model would be
  eligible.


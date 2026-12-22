# SomaCleanroom v0 — pre-candidate seed audit (2026-12-21)

**Verdict: `SEED_AUDIT_FAIL`.** The freeze/hash chain and the CPU validation
rerun reproduce, but the seed has three blocking contract defects (a wrong
authored boundary expectation and two legal-input signed-overflow witnesses),
plus materially weakened oracle independence, substantial problem-identity
overlap with earlier Soma banks, and an anchor rule that conflicts with its own
correctness rule. **Do not start a candidate run. The current G0 state is STOP.**
Issue a new seed version (v0.1), do not edit v0 in place.

Auditor: delegated subagent `cleanroom-seed-auditor`, declared model
`deepseek-flash` (the same declared model as the seed author). This is an
independent-context source audit, **not** a model-independent review, not a
blind human adjudication, and not the G0/G1 gate record. I authored none of
the seed. I did not run a candidate, GPU, or capability trial. New audit files
only: this document and its JSON companion.

## 1. What is true (reproducibility)

I verified hashes first, then ran the validator on an isolated copy under
`/tmp` (the script unconditionally writes `RESULTS_PATH` at
[validate_somac_v0.py:916](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0/validate_somac_v0.py#L916);
running it in place would mutate a sealed file). The original tree was not
written; all manifest hashes matched again after the run.

- Manifest: 9/9 file entries match. Freeze: 6/6 file entries match. All 16
  canonical task-record SHA-256 values match both the task JSON map and the
  freeze map. Freeze seed/author fields equal the task JSON values.
- Key hashes: tasks `e5289324…21a36`; freeze `73ed6bac…5dac`; validator
  `4536bf36…c055`; protocol `886d85a2…18d8`; design `aaa59ebd…0517`;
  validation results `bb70ea30…ee3f1`; manifest `635bec00…3d53`.
- My rerun (2026-12-21T13:24:31Z→13:24:46Z in the temp copy; Apple clang
  21.0.0/arm64, Python 3.15.2) reports the same result as the frozen result:
  **16/16 compile units PASS, 16/16 tasks PASS, 117 exercised boundary cases,
  3,816 seeded property cases, 11,426 value assertions, 148 schema
  assertions**. Per-task status/counts match exactly; only timestamps and
  elapsed times differ.
- `117 exercised` = **75 declared `boundary_vectors`** + 42 boundary checks
  hard-coded inside the validator. Do not read 117 as 117 authored vectors.
- Time order is consistent at second resolution: design 13:18:55Z, protocol
  13:19:06Z, freeze 13:19:10Z, validation start 13:19:10Z, finish 13:19:20Z,
  manifest 13:19:46Z. That is not a substitute for an audit trail.
- The validator is not read-only (above) and does not run UBSan. A passing
  finite suite is not a full-domain proof.

## 2. Blocking defects

### F-01 — wrong frozen boundary expectation (`scr_rotate_left_bytes`)

At [somac_v0_tasks.json:656–658](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json#L656)
the vector is:

```json
{"input": {"s": "abcdef", "k": 100}, "expected": "cdefab"}
```

`100 mod 6 = 4`; a left rotation by 4 of `abcdef` is **`efabcd`**, not
`cdefab` (which is the k=2 answer). I compiled the frozen reference and it
prints `efabcd`. Independent recomputation of all 75 declared vectors found
this as the single mismatch (74 agree).

This escaped validation because `check_09` compares against its own Python
slicing value, never against the declared `expected` field:
[validate_somac_v0.py:528–538](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0/validate_somac_v0.py#L528).
The same blind spot exists in checks 01, 02, 04, 05, 10 and 12. Thus the
"boundary vector" evidence for this task is internally inconsistent (correct
C output versus declared expectation), and the validator's PASS does not cover
it. The protocol names a wrong authored expected value as a seed-invalidating
defect. Fix in v0.1: change the expectation to `"efabcd"`, rehash/re-freeze,
and make every check assert the declared `expected` (as well as any derived
expectation).

### F-02 — `scr_count_subarray_sum`: legal `target` makes the reference and oracle B trigger signed overflow

The prompt ([somac_v0_tasks.json:337](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json#L337))
bounds `n <= 512` and the array but says nothing about the range of the
`int64_t target`. The signature accepts every `int64_t`. Witness (all stated
preconditions hold):

```c
int32_t a[1] = {0};
scr_count_subarray_sum(a, 1, INT64_MIN);   /* exact answer: 0 */
```

Reference and oracle B compute `wanted = prefix - target`; on the first
iteration this is `0 - INT64_MIN`, which is not representable in `int64_t`.
UBSan (clang, `-fsanitize=undefined`) aborts with "signed integer overflow:
0 - -9223372036854775808 cannot be represented in type 'int64_t'".
Oracle A (the O(n^2) sum scan) is clean and returns 0. Therefore the
reference and oracle B are not total on the stated domain and the validator
missed it because `check_05` only uses targets −60..60.

Fix: add an explicit target range that keeps every prefix−target
representable, e.g. `|target| <= 2^62`, or change the implementation/contract
to use overflow-safe comparison; add the extreme-target witness to the
permanent tests and run UBSan.

### F-03 — `scr_schedule_max_profit`: contract is unsatisfiable on legal inputs (all three C implementations overflow)

The prompt (starting at
[somac_v0_tasks.json:757](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json#L757))
requires only `start[i] < end[i]` and `profit[i] >= 0` for `int64_t` values,
`n <= 256`. It never bounds the total profit or requires the answer to fit
`int64_t`. Witness:

```c
int64_t s[2]={0,1}, e[2]={1,2}, p[2]={INT64_MAX,1};
scr_schedule_max_profit(s,e,p,2);
```

Both half-open jobs are compatible, so the exact maximum is
`INT64_MAX + 1 = 2^63`, which cannot be returned in `int64_t`. All three
authored implementations (reference, oracle A, oracle B) trigger UBSan signed
overflow on this allowed input. This is stronger than a typical reference
bug: no correct `int64_t` return value exists for an admitted input.

Fix: explicitly bound the maximum representable answer (for example require
`sum(profit) <= INT64_MAX`, or cap `profit[i]`), or change the return
representation; then update the reference/oracles and tests. This task is in
the four-task cheap-kill screen and its frozen reference is also a required
positive anchor (see F-04), so **the screen cannot be run before this is
fixed**.

## 3. Oracle independence is not as claimed

Reading all 16 reference/A/B triples: 13 have algorithmically distinct
oracles by inspection (with the stated small-oracle limits respected by the
validator). Three pairs are materially weaker; the author's phrase "three
independent derivations" overstates the evidence.

| task | shared normalized non-blank lines | reading |
|---|---:|---|
| `scr_merge_intervals` oracle A | 19 of 41 | reference sweep copied line-for-line; only the sort (qsort vs insertion sort) differs. Oracle B is genuinely separate. |
| `scr_schedule_max_profit` oracle B | 25 of 48 | same end-time DP and binary search as reference, copied; only sort differs. Oracle A (subset enumeration) is separate. |
| `scr_edit_distance` oracle B | 10 of 28 | same Wagner–Fischer recurrence and cell update; only a full 2-D table versus rolling rows. Oracle A (top-down memo) is separate. |

The other high-looking overlaps are the ordinary shared declarations/loop
lines. Oracle A for merge and oracle B for schedule are effectively
reference-code variants, not independent derivations. In addition the
validator's "independent Python" checked the expected values but caught
neither F-01 nor the overflow cases (its random ranges avoid them); it shares
the author and is acknowledged not to be a blind reviewer.

Independent spot checks I ran (fresh code, not the validator's Python):

- All 75 declared boundary vectors recomputed from scratch → 74 agree, 1 wrong
  (F-01).
- 1,805 additional randomized cases across 8 tasks with fresh derivations:
  floor-mod (full int64), prime count, merge intervals, longest valid
  parentheses, rotate, schedule (exhaustive subsets, n≤10), edit distance
  (top-down), LPS (bitmask), coin change (BFS) → all 0 failures.
- Task 5 stress: 30 random `n=512` arrays of extreme int32 values × 6 safe
  targets → reference/oracle A/oracle B all agree.
- UBSan witnesses above (task 5 and 11) and the rotate boundary reproduction
  were compiled separately. No other boundary/expected mismatch or UB was
  found in the hand audit, but this is not a proof.

The validator's `oracle_limits` gating (small-exponential oracles used only
inside their limits) looked correct in the code I read; the limits are not
machine-enforced assertions, only hand-written `if` slices.

## 4. Freshness / overlap with existing Soma banks

Compared against 10 existing task-bank files (Succession v0, v0.1, v0.2,
SomaBoundary v0, `cc_graph_fresh`, `cl02_fresh`, SomaSynth v0.1/v0.2,
SomaWitness trials): **506 task records / 391 distinct prompt strings**.
Exact lexical copying is absent: 0 exact prompt matches, 0 exact signatures,
0 function-name matches; maximum 5-gram containment of a new prompt in any old
prompt is 4.1% (mean of per-task maxima 1.3%); code 5-gram max 7.8%. So the
wording and implementations look newly written.

Problem identity is not new, however. The direct/near overlaps I found:

| scr task | earlier Soma item | overlap |
|---|---|---|
| `scr_longest_valid_parentheses` | `cl02_fresh_dev_qs_08` `longest_balanced_span_len` | **same problem** (different name/signature/return type) |
| `scr_select_kth_smallest` | `cl02_fresh_sealed_qs_04` `kth_smallest_i32` | **same problem** (out-pointer/status interface differs) |
| `scr_rotate_left_bytes` | `cl02_fresh_dev_vec_07` `vec_rotate_left_i32` | same left-rotation task, element type generalized int32→bytes |
| `scr_digit_sum_base` | SX1-19 / SX2-32 `digit_sum_u64` | decimal digit sum generalized to base 2–36 |
| `scr_next_greater_index` | `cl02_fresh_dev_qs_02` `prev_smaller_index_i32`; `cl02_fresh_sealed_qs_08` `next_greater_circular_i32`; `cl02_fresh_dev_qs_10` `daily_warmer_wait_i32` | mirror / circular / distance variants of next-greater |
| `scr_count_primes_leq` | SX1-02 / SX2-16 `is_prime_u32` | adjacent (counting vs primality predicate; not counted as duplicate) |
| `scr_lps_length` | SX0-02 `palindrome_check` | adjacent only (subsequence vs whole-string palindrome) |

Quantitatively: **2/16 (12.5%) exact problem-identity duplicates**, **5/16
(31.3%) direct duplicates or near-variants** (the first five rows), and up to
**7/16 (43.8%)** in an already-covered topic family. "Freshly worded" holds;
"16 actually new vs old problems" does not. The frozen ledger's reopen
condition says "not copied from previous cases" (ledger line 36); reusing the
same problem identity with new wording arguably fails that condition even
without literal copying. The clean-room attestation itself (only two close-out
docs read) has no transcript and cannot be verified from the seed; these
overlaps are consistent with either rediscovery of textbook problems or
familiarity, and I cannot distinguish those.

## 5. Protocol consistency / gameability

The four cheap-kill IDs/order and threshold match across the design and
protocol: `scr_floor_mod_i32`, `scr_merge_intervals`,
`scr_schedule_max_profit`, `scr_edit_distance`; 20-minute ceiling, one attempt
per task, ≥3/4 final-CORRECT to continue; otherwise STOP. The G0–G4 outline
is coherent in intent. Problems:

1. **Anchor rule contradicts the task-correctness rule.** §5 makes the
   frozen `reference_solution` of each of the four screen tasks a hidden
   positive anchor whose required verdict is CORRECT, with 8/8 anchor
   accuracy. One of them (`scr_schedule_max_profit`) violates §3's
   "no UB for the full stated precondition domain" rule (F-03). A careful
   reviewer who notices the UB would have to mark the positive anchor WRONG
   and invalidate their round; a reviewer who ignores it passes. §5's claim
   that anchor labels come from "frozen arithmetic/counterexamples" is
   therefore not true for the positive anchors. Separately, `scr_rotate_left_bytes`'s
   declared boundary vector conflicts with its own correct output (F-01), so
   the promised "every-task anchors = declared boundary vectors + derivations"
   do not agree.
2. **Anchor strength is shallow.** Anchors are exactly the four reference
   solutions and four return-zero stubs. They catch a reviewer who accepts
   everything or rejects everything, but do not calibrate sensitivity to
   overflow, boundary/UB errors, or plausible-looking wrong code. The two
   anchor types are easy to recognise from style (and from the protocol's
   description), so 8/8 is weak evidence of adjudication quality. A candidate
   cannot directly choose or edit anchors (they are operator-held and fixed
   pre-run), so there is no direct anchor-gaming lever; the risk is that the
   anchor protocol certifies almost nothing and is currently self-inconsistent.
   A miss invalidates a round and requires a "fresh round" with no cap or
   record of how many abandoned rounds — potential reviewer shopping unless
   the operator pre-registers it.
3. **G4 is two conditions under one gate and one title.** Its title says "no
   previous candidate answer seen" but its body says "the measured candidate
   has not previously received the seed or its reference/oracles". Both matter;
   define and sign them separately. There is no technical leakage check —
   only operator/candidate declaration — and `declared_model` is
   self-reported metadata. G1 correctly says a measured model equal to the
   declared author model (`deepseek-flash`) is STOP, so do not treat a
   different agent label on the same model as eligible.
4. **Operational detail missing for implementability.** No submission format,
   compile harness path, clock start/stop definition (does prompt reading and
   tool time count?), or freeze of generation settings is specified; no max
   rounds for anchor failures. G0 is "one-shot" and currently expected STOP;
   unclear whether a later ledger change permits a new G0 check. Add these to
   v0.1; do not silently resolve them while running.
5. **Cheap-kill is technically falsifiable but likely easy.** A zero stub or
   noncompiling answer scores 0/4, so the mechanism can fail as required.
   Its four items are standard textbook algorithms, so its discrimination is
   untested; that is a limitation, not a protocol contradiction.

## 6. Audit independence and limits

- The author's declared model is `deepseek-flash`; **this audit's model is
  also `deepseek-flash`**. I have a separate context and did not author the
  seed, but this is not an independent model-family review. A future measured
  candidate equal to the author model is barred by G1.
- The author's "read only the two close-out docs" is an attestation with no
  independent trace. The validator and Python checker were written by the same
  author; the design itself acknowledges this is not blind. My negative
  findings above reinforce that the validation is author-shared, not independent.
- I read existing task banks for the overlap check. That is outside the
  author's claimed read set and does not change the author's attestation; I
  saw no candidate code and ran no candidate.
- The result JSON/validation numbers are seed validation only, not a
  capability claim; no candidate or GPU run occurred in this audit.

## 7. Recommended next action

1. **Keep G0 STOP; do not call a candidate.** This is not a run authorization.
2. **Issue SomaCleanroom v0.1 (new nonce/timestamp/freeze), not an in-place
   edit.** Correct: the rotate k=100 expected value; an in-domain bound or
   overflow-safe contract for `scr_count_subarray_sum` targets; a
   representable-profit bound (or different return type) for
   `scr_schedule_max_profit`; and all affected reference/oracle/tests.
3. Make the validator check every declared `expected`, add the UBSan
   extreme-target/profit cases, add a no-write/check-only mode, and align
   `property_family` text with actual counts (task 3 says 30 seeded random n;
   code runs 15).
4. Replace the 2 exact duplicate and 3 near-variant problem identities (or
   formally record them as reused and obtain a ruling against the ledger's
   "not copied from previous cases" condition); do not just reword them.
5. Strengthen oracle independence: rewrite merge-interval oracle A and
   schedule oracle B (currently nearly the reference); replace or relabel
   edit-distance oracle B as a layout variant.
6. After fixing, rebuild the anchor set from verified artefacts and redrive
   the anchor rule; clarify G4, time accounting, submission format, identity
   evidence, anchor-round records, and the one-shot G0 window. Choose a
   measured model that is not `deepseek-flash`; record its exact version.
7. Re-audit v0.1. Only a fresh, signed G0 GO under a ledger that actually
   contains a passing positive claim could allow G1–G4 and a candidate call.
   Until then, the only reportable state is **STOP / no candidate run**.

## Reproduction notes

- All checks were in `/tmp` copies; no seed file was edited. Original
  manifest re-hash after the rerun: no mismatches.
- UBSan witnesses: task 5 `a={0}, n=1, target=INT64_MIN` (reference and
  oracle B abort), task 11 `jobs=[0,1,INT64_MAX],[1,2,1]` (all three abort).
  Rotate boundary: reference prints `efabcd`.
- Machine-readable companion:
  [SOMACLEANROOM_V0_AUDIT_2026-12-21.json](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMACLEANROOM_V0_AUDIT_2026-12-21.json).

**Verdict: `SEED_AUDIT_FAIL` — do not run; fix and re-freeze as v0.1.**

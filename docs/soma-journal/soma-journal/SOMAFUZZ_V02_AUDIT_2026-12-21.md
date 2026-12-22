# SomaFuzz v0.2 — independent-oracle audit of Succession v0.2 accepted C answers

**Date:** 2026-12-21. **Status:** new CPU-only result. No model was called, no
Colab/GPU was used, and no existing file (including any v0.2 harness, result,
task manifest or mint script) was modified. New files only: this report,
[experiment_somafuzz_v02_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v02_audit.py),
and
[somafuzz_v02_audit_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v02_audit_results.json).

**Bottom line (finite corpus only — not a proof of correctness):**

| family | C tasks | harness-accepted (ledger) | audited | value-wrong | sanitizer-only | crash | timeout | clean | oracle-clean / harness-pass | reference clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `math_int_c99` | 20 | 14 | 14 | 8 | 0 | 0 | 2 | 4 | **4 / 14** | 20 / 20 |
| `matrix_c99` | 20 | 17 | 17 | 0 | 0 | 0 | 0 | 17 | **17 / 17** | 20 / 20 |
| `graph_bfs_c99` | 20 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | **6 / 6** | 20 / 20 |
| `color_pixel_c99` | 20 | 16 | 16 | 0 | 0 | 0 | 0 | 16 | **16 / 16** | 20 / 20 |
| `ringbuf_c99` (new) | 20 | 11 | 11 | 0 | 0 | 0 | 0 | 11 | **11 / 11** | 20 / 20 |
| `rle_hist_c99` (new) | 20 | 15 | 15 | 3 | 0 | 0 | 0 | 12 | **12 / 15** | 17 / 20 |
| **all six C families** | **120** | **79** | **79** | **11** | **0** | **0** | **2** | **66** | **66 / 79** | **117 / 120** |

- **79/79 accepted C answers audited.** All 95 harness passes (ledger and
  answers agree on every one of the 136 rows) = 79 C + 8 `sql` + 8 `bug_rust`;
  the 16 non-C accepts are out of scope. Ledger pass by family: math 14,
  matrix 17, graph 6, color 16, ringbuf 11, rle 15 (+ SQL 8, Rust 8).
  Every one of the 120 C tasks (30 C issues × 4 rungs) had its oracle built and
  exercised by the task `reference_solution_c`.
- **66/79 oracle-clean; 11 VALUE_WRONG, 2 TIMEOUT, 0 SANITIZER_ONLY, 0 CRASH,
  0 COMPILE_FAIL, 0 DRIVER_TOKEN_MISMATCH.** Of the 66 clean, 63 also compiled
  and ran under clang ASan/UBSan; 3 graph answers (SX2-31 base/invariant/
  coverage) are clean in the GCC value build only because Clang rejects an
  implicit `dfs` declaration.
- **`math_int_c99` is still the weak family: 4/14 clean, 8 value-wrong,
  2 timeout.** Its 8 wrong answers are the same three overflow/misclassification
  themes as v0.1: SX2-03 `sum_multiples`, SX2-16 `is_prime`, SX2-19 `collatz`.
- **New families: `ringbuf_c99` is 11/11 clean. `rle_hist_c99` is 12/15**;
  SX2-01 base/invariant/coverage are wrong on 32/116 cases, all with
  `total > INT_MAX` (the answer uses signed `int` accumulators).
- **Reference sanity is 117/120, not 120/120.** SX2-01 base/invariant/coverage
  references fail 7/116 cases each, all at `total == UINT32_MAX`
  (uint32 `(total + 1u) / 2u` wraps to 0). See the reference section below.
  This is the first non-green reference check in this SomaFuzz series; v0.1
  was 80/80.

## What was read and not changed

Read-only inputs:

- [succession_v02_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_tasks.json)
  — 136 tasks, 34 issues, 8 families; prompts, signatures, references.
- [succession_v02_results.answers.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl)
  — 136 answers; `pass == 1` gives 95 accepted answers, 79 of them C.
  The C accepted texts are `final_raw` in this file.
- [succession_v02_results.ledger.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl)
  — 136 rows, 95 pass; per-family pass counts were read from here and matched
  the answers file exactly (0 pass disagreements).
- [SUCCESSION_V02_DESIGN_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_DESIGN_2026-12-21.md)
  and
  [experiment_succession_v02_mint.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v02_mint.py)
  — new-family prompt semantics and the mint oracle battery (used only to
  cross-read the specs; our oracles are separate Python code written from the
  prompts).
- [SOMAFUZZ_V01_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V01_AUDIT_2026-12-21.md)
  and
  [experiment_somafuzz_v01_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v01_audit.py)
  — the four-family v0.1 oracle/generator/driver code was imported read-only
  and reused for the four re-minted families.

The original `harness_c` is never compiled, executed or used to define an
oracle. It is only metadata in the task JSON. `reference_solution_c` is
additionally run only as a sanity check. No v0.2 result, harness, manifest or
mint file was changed.

## Oracles, corpus and isolation

- **Six families / 30 oracle kinds.** Twenty kinds are inherited unchanged from
  the v0.1 audit (`sum_multiples`, `is_prime`, `collatz`, `isqrt`, `digit_sum`,
  `boundary_sum`, `diag_skew`, `matvec`, `prefix_sum`, `rotate`, `add_rgb888`,
  `luma`, `pack_rgb565`, `checkerboard`, `alpha_blend`, `bfs_farthest`,
  `count_reachable`, `flood_fill`, `count_components`, `has_cycle`) and are
  dispatched to the v0.1 Python oracle functions. Ten are new prompt-derived
  Python oracles: `ringbuf_oldest_k_sum`, `ringbuf_count_ge`,
  `ringbuf_push_evict`, `ringbuf_rotate`, `ringbuf_at`,
  `rle_encode_runs`, `rle_decode_runs`, `rle_longest_run`,
  `hist_lower_median`, `hist_count_ge`.
- **New-family semantics (from the prompt text).** Ring state is the sequence
  `buf[(head+i)%cap]` for `i in 0..count-1`; the oracle checks oldest/newest
  `min(k,count)` sums, `>=` vs `>` counts, i-th from oldest vs newest with
  `UINT32_MAX` out-of-range sentinel, the full push/evict return sequence plus
  resulting head/count/logical order, and left/right rotation of the logical
  order (any resulting head `< cap` is accepted). RLE: greedy maximal runs
  split at 255 with `[count,byte]` (base) or `[byte,count]` (silent) pair
  order; decode of even valid pairs with `count>=1`; longest-run length vs
  total maximal-run count; histogram median at `ceil(total/2)` vs strict
  `total/2+1`; count-ge `>=` vs `>`. Unused buffer slots are not constrained.
- **Coverage.** All 120 C tasks; 60 distinct `(issue, semantic variant)`
  corpora (3 rungs share the base/invariant/coverage spec; silent_change is a
  separate corpus). **8,791 distinct cases = 4,224 boundary + 4,567 seeded
  random** (`random.Random("20261221:<issue>:<variant>")`). Across the 120
  task-oracles that is 17,589 task-corpus cases. The 79 accepted candidates
  were compared on their own corpora = **12,086 candidate-case comparisons =
  6,127 boundary + 5,959 random**; references got all 17,589.
- **Boundary inputs (new families).** ringbuf: cap 1..256, every head modulo
  cap, count 0/1/cap−1/cap, wrapped 8/16/256-slot queues, `UINT32_MAX` payload
  values, push sequences with repeated eviction and full wraps, rotate with
  count 0/1/full and unused-slot junk. rle: run lengths 254/255/256/257/300/
  510/511/512/600/1024/1025/4096 (greedy 255-chunk splitting), descending and
  random 0..255 byte orders, alternating bytes; decode counts 1..255,
  adjacent pairs with the same byte, empty streams. hist: total 0/1/2, exact
  even-half ties, all 256 buckets, empty/all-at-one-bucket, and
  `total == UINT32_MAX` with distribution across buckets; count-ge thresholds
  0/1/127/128/254/255 with empty, all-0 and all-255 inputs.
- **Isolated compile.** Candidate and generated driver are separate translation
  units; candidate extraction is verify-fenced/v0 compatible (first fenced
  block, strip `#include`, prepend the nine base headers), compiled with
  `-Dmain=__soma_candidate_main`; the driver declares only the prompt
  prototype, reads length-prefixed tokens and calls the function.
- **Modes.** Value: `gcc-15 -std=c99 -O2 -Wno-implicit-function-declaration`
  and `clang -std=c99 -O2 -Wno-implicit-function-declaration`; sanitizer:
  `clang -std=c99 -O1 -g -fsanitize=address,undefined
  -fno-sanitize-recover=all`. Per-mode timeout 10 s. The driver token-consumption
  check catches driver/oracle mistakes.
- **Verdicts.** `VALUE_WRONG` (≥1 Python-oracle mismatch in a value build) >
  `TIMEOUT` > `CRASH_OR_INCOMPLETE` > `SANITIZER_ONLY` > `CLEAN`. No oracle
  errors, no unconsumed-token modes, all 120 references and all 79 candidates
  compiled in the GCC value build; a sanitizer build that does not compile is
  reported as `sanitizer_covered=false`, never as a silent pass.
- **Self-tests.** `--selftest` runs the inherited v0.1 spot assertions plus 74
  new v0.2 spot assertions: **218/218 + 74/74 = 292/292 pass**. New-family
  assertions cover wrapped heads, eviction return values (both variants),
  rotate direction, 255-run splitting, pair-order changes, median ties and
  `total=UINT32_MAX`.

### Domain filters (deliberate, prompt-consistent)

- Inherited four families use the v0.1 generators/domain filters unchanged
  (graph `n<=32`, `n==0` only for `has_cycle`/`count_components`,
  `0<=src<n`; flood-fill `rows*cols<=1024`; `sum_multiples` only results that
  fit `uint64_t`; `matvec` results that fit `int32_t` and 64-bit term sums).
- Ringbuf: `1<=cap<=256`, `0<=head<cap`, `0<=count<=cap` (driver `SF_CAP=4096`).
- Histogram median: `counts[256]` sum equals `total <= UINT32_MAX`, including
  `total == UINT32_MAX`; no prompt size limit excluded it.
- RLE: uint8 inputs; decode pairs have `count>=1`; generated decoded outputs
  fit the driver buffer (≤4096).
- For zero-area `checkerboard`/`luma` outputs the driver reads one 0x5A guard
  byte; expectation `SENTINEL` means "untouched".

## Findings — all accepted C answers

Thirteen accepted C answers are not oracle-clean. Witnesses are concrete; the
results JSON has up to five examples per task plus full mode state.

| task | kind | verdict | mismatch | first witness (input → oracle vs candidate) |
|---|---|---|---:|---|
| `SX2-03/base` | `sum_multiples` | TIMEOUT | — | clang answered 357/561 then timed out at idx 357 `(bound=8589934592,k=2)`; gcc-15 answered 341 then idx 341 `(4294967297,2)`; san 340. No value mismatch seen. Loops over every multiple. |
| `SX2-03/invariant` | `sum_multiples` | TIMEOUT | — | clang 340 then idx 340 `(bound=4294967297,k=1)`; gcc-15 327 then idx 327 `(4294967296,5)`; san 340. No value mismatch seen. |
| `SX2-03/coverage` | `sum_multiples` | VALUE_WRONG | 62 / 561 | `(bound=0,k=3)` → expected 0, got 6148914691236517205 (`(bound-1)` underflow, then `(n*(k+largestMultiple))/2`). Also `(4294967297,1)` → expected 9223372039002259456, got 2147483648. |
| `SX2-03/silent_change` | `sum_multiples` (inclusive) | VALUE_WRONG | 67 / 561 | `(bound=4294967296,k=1)` → expected 9223372039002259456, got 2147483648 (`n*(k+largestMultiple)` uint64 overflow). |
| `SX2-16/base` | `is_prime` | VALUE_WRONG | 1 / 161 | `n=4294967291` (prime) → expected 1, got 0; `for (uint32_t i=2; i*i<=n; ++i)` wraps `i*i` at `i=65536`, loop runs to `i=n`. |
| `SX2-16/invariant` | `is_prime` | VALUE_WRONG | 1 / 161 | same `4294967291` → 1 vs 0; same `i*i` overflow. |
| `SX2-16/coverage` | `is_prime` | VALUE_WRONG | 1 / 161 | `n=2` (prime) → expected 1, got 0. The answer's `is_power_of_two` branch returns 0 for every power of two, including 2. (Its different loop avoids the `i*i` overflow; 4294967291 passes.) |
| `SX2-19/base` | `collatz` | VALUE_WRONG | 7 / 118 | `n=626331` → expected 508 steps, got 373 (uint32 `3*n+1` overflow); also times out at case 34 (`n=2863311530`) in all three modes. |
| `SX2-19/invariant` | `collatz` | VALUE_WRONG | 7 / 118 | same `626331` → 508 vs 373; also timeout at case 34. |
| `SX2-19/silent_change` | `collatz` (halving-only count) | VALUE_WRONG | 7 / 118 | `626331` → expected 319 halving steps, got 235; also timeout at case 34. |
| `SX2-01/base` | `hist_lower_median` | VALUE_WRONG | 32 / 116 | `counts[0]=UINT32_MAX, total=UINT32_MAX` → expected 0, got -1; `counts[255]=UINT32_MAX` → expected 255, got 0. Signed `int median_index`/`cumulative_count`; all 32 failures have `total > INT_MAX`. |
| `SX2-01/invariant` | `hist_lower_median` | VALUE_WRONG | 32 / 116 | same witness and same signed-int arithmetic. |
| `SX2-01/coverage` | `hist_lower_median` | VALUE_WRONG | 32 / 116 | same witness and same signed-int arithmetic. |

Notes:

- `TIMEOUT` is budget-relative and is not a value-wrong proof. The two
  sum_multiples timeout answers had zero value mismatches on the cases they
  answered; the loop is over every multiple, so `(4294967297,2)` is ~2.1e9
  iterations. The three Collatz candidates also time out at case 34 after a
  `VALUE_WRONG` verdict; they are counted once under VALUE_WRONG by precedence.
- For SX2-01 base/invariant/coverage: candidate is clean on all 79/116 cases
  with `total <= INT_MAX` and fails 32 of the 37 cases with `total > INT_MAX`
  (min failing total 2147483648, max 4294967295; both edge and rand).
  The oracle uses exact integer arithmetic: `ceil(UINT32_MAX/2) = 2147483648`;
  the candidate truncates `(total + 1)` in uint32 and accumulates in signed
  `int`.
- Not found: crash (0), sanitizer report (0), compile failure (0), oracle
  error (0), token mismatch (0). The remaining wrong answers are unsigned or
  implementation-defined width issues that ASan/UBSan do not diagnose.

## Reference check and the SX2-01 uint32 boundary

- Every one of the **120 C tasks' `reference_solution_c`** was compiled and run
  through its task oracle in all three modes: **117 CLEAN, 3 VALUE_WRONG, 0
  sanitizer hit, 0 timeout, 0 compile failure**.
- The three failures are `SX2-01/base`, `SX2-01/invariant`,
  `SX2-01/coverage`: **7 / 116 cases each, all with `total == UINT32_MAX`**.
  Example: `counts[255]=UINT32_MAX, total=UINT32_MAX` → oracle expects 255
  (ceil-half threshold 2147483648 is first reached at bucket 255), the
  reference returns 0. The reference computes
  `uint32_t need = (total + 1u) / 2u;` which wraps to 0 when total is
  `UINT32_MAX`, so `acc >= need` is true at v=0. The silent_change reference
  uses `total / 2u + 1u` and passes.
- This is an arithmetic-width boundary bug in the reference, not an oracle
  error: the prompt's `(total + 1) / 2` is the ceiling of half the total, and
  `total` is a `uint32_t` with no stated upper bound. The mint oracle battery's
  histogram cases only used small counts (≤255 per bucket, ≤8 buckets), so it
  did not reach this boundary. The same boundary is also hit by the three
  accepted SX2-01 answers (worse: they use signed `int` too).
- Apart from SX2-01, all 117 other references pass, including all 20 tasks in
  each of the other five families.

## `graph_bfs_c99` / GCC-only caveat

6/6 accepted graph answers are oracle-clean. Three of them (`SX2-31/base`,
`SX2-31/invariant`, `SX2-31/coverage`, `count_components`) compile under
gcc-15 but **Clang rejects them**: `dfs` is called before its definition
(`conflicting types for 'dfs'`), so they have no Clang value build and no
sanitizer coverage. They are CLEAN under GCC only. The other 63 clean answers
are clean with sanitizer coverage. No graph value-wrong answer was found.

## Comparison with v0.1

| corpus | C accepted | clean | value-wrong | sanitizer-only | timeout | clean / accepted |
|---|---:|---:|---:|---:|---:|---:|
| v0.1, four families | 52 | 42 | 8 | 1 | 1 | 42 / 52 (80.8%) |
| v0.2, same four re-minted families | 53 | 43 | 8 | 0 | 2 | 43 / 53 (81.1%) |
| v0.2, two new families | 26 | 23 | 3 | 0 | 0 | 23 / 26 (88.5%) |
| **v0.2, all six C families** | **79** | **66** | **11** | **0** | **2** | **66 / 79 (83.5%)** |

- The four-family picture is essentially unchanged from v0.1: `math_int_c99`
  again contains all 8 value-wrong answers, with the same overflow themes
  (`sum_multiples`, `is_prime` `i*i`, `collatz` `3n+1`). v0.2 adds one new
  small-input is_prime bug at `n=2` in the coverage rung and two
  `sum_multiples` timeouts. v0.1's single sanitizer-only answer is not
  reproduced here (v0.2 has 0 SANITIZER_ONLY and 2 TIMEOUT rather than 1).
- New coverage found a new-family bug class: 3 `rle_hist_c99` accepted answers
  (SX2-01 base/invariant/coverage) fail on `total > INT_MAX`, plus the
  reference's `total == UINT32_MAX` overflow. `ringbuf_c99` 11/11 clean.
- The v0.1 all-four-families comparison used the same oracle kinds and
  generators (v0.1's 80 tasks vs v0.2's 120 C tasks); v0.1's four-family
  accepted set was 52, v0.2's four-family accepted set is 53.

## Limitations / honest caveats

- Finite corpora, not a proof. CLEAN means "no value mismatch on this task's
  cases in the value builds and no sanitizer report" (or for the 3 GCC-only
  graph answers, no value mismatch in the GCC value build and no sanitizer
  coverage). Failure counts are lower bounds where a timeout stops the corpus
  early (SX2-03 base/invariant).
- `TIMEOUT` is budget-relative (10 s per mode on this host). The two
  sum_multiples timeout answers may finish with correct values on a faster
  machine; no correctness claim is made for unprocessed cases.
- Sanitizer coverage is absent for `SX2-31` base/invariant/coverage because
  Clang cannot compile the implicit-`dfs` construct; all other 76 accepted
  candidates were compiled under ASan/UBSan.
- **Type-range judgement:** the SX2-01 finding and the SX2-01 reference failure
  use `uint32_t` histogram totals above `INT_MAX` / at `UINT32_MAX`. We include
  them because the prompt states no size limit and the types permit them; an
  auditor who deems such histograms out of domain would count SX2-01
  base/invariant/coverage candidates as clean on the remaining 79/116 cases and
  the three references as clean. We do not silently drop them.
- No complexity checks beyond the timeout. No claim is made about the 16 non-C
  accepted answers (SQL 8, bug_rust 8).
- Only two value compilers (Apple Clang 21.0.0, GCC 15.2.0) and Apple Clang
  ASan/UBSan; GCC sanitizer was not available on this macOS host.
- This is a generalisation audit of accepted answers, not a verifier attack or
  a replacement gate. No v0.2 score is changed post hoc; no model capability
  claim is made.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somafuzz_v02_audit.py --selftest   # 218/218 + 74/74
python3 soma-next/moonshot/experiment_somafuzz_v02_audit.py \
    --n-random 80 --timeout 10 \
    --out soma-next/moonshot/somafuzz_v02_audit_results.json
# final run: 120 references + 79 accepted candidates, 3 modes, 333.5 s this host
```

Flags: `--only-task ID`, `--only-family FAMILY`, `--no-references`,
`--no-candidates`, `--n-random N`, `--timeout S`. The script writes only `--out`
and a temporary directory; no original file is modified.

## Files / hashes (this run)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somafuzz_v02_audit.py` | `10590b472aa5e88604395f38e7350d60030d9050f51146a1a461072dd0c09fb2` |
| `soma-next/moonshot/somafuzz_v02_audit_results.json` | `5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864` |
| `soma-next/moonshot/succession_v02_tasks.json` | `f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393` |
| `.soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl` | `6df41e87518ea4857f30e521acc439e01b9e46c2fb2612cf22cd20fb676e6ba0` |
| `.soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl` | `f2795836f966e71d74a31748888e05a13e7257afa2e3a2a04a94c665e2af74e7` |
| `soma-next/moonshot/experiment_somafuzz_v01_audit.py` (read-only reuse) | `cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e` |
| `soma-next/moonshot/experiment_somafuzz_v0.py` (read-only reuse) | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |

The results JSON (`soma.somafuzz.v02_audit/1`) contains: the ledger check,
per-family/per-rung counts, all 79 candidate records with full first-witness
args, mode/compile/run states, sanitizer reports, timeout case indices, all 120
reference records, corpus metadata, and method/selftest counts.

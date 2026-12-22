# SomaFuzz v0.1 — independent-oracle audit of Succession v0.1 accepted C answers

**Date:** 2026-12-21. **Status:** new CPU-only result. No model was called, no
Colab/GPU was used, and no existing file (including any v0.1 harness or result)
was modified. New files only: this report,
[experiment_somafuzz_v01_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v01_audit.py),
and
[somafuzz_v01_audit_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v01_audit_results.json).

**Bottom line (finite corpus only — not a proof of correctness):**

| family | C tasks | harness-accepted | audited | value-wrong | sanitizer-only | crash | timeout | clean | oracle-clean / harness-pass | reference clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `graph_bfs_c99` | 20 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | **6 / 6** | 20 / 20 |
| `math_int_c99` | 20 | 13 | 13 | 8 | 0 | 0 | 1 | 4 | **4 / 13** | 20 / 20 |
| `matrix_c99` | 20 | 17 | 17 | 0 | 1 | 0 | 0 | 16 | **16 / 17** | 20 / 20 |
| `color_pixel_c99` | 20 | 16 | 16 | 0 | 0 | 0 | 0 | 16 | **16 / 16** | 20 / 20 |
| **all four C families** | **80** | **52** | **52** | **8** | **1** | **0** | **1** | **42** | **42 / 52** | **80 / 80** |

- **52/52 accepted C answers audited** (all 68 accepted answers include 16
  non-C answers: 8 SQL + 8 `bug_rust`, out of scope). `Succession v0.1` has four
  C99 families (5 issues × 4 rungs = 20 tasks each = 80 C tasks); every one of
  the 80 task oracles was built and exercised.
- **10/52 accepted C answers are not oracle-clean:** 8 VALUE_WRONG, 1
  SANITIZER_ONLY, 1 TIMEOUT, 0 CRASH. `math_int_c99` contains all 8
  value-wrong accepted answers (8/13 value-wrong; only 4/13 oracle-clean).
- **No new `graph_bfs_c99` false accept was found.** 6/6 accepted graph answers
  are oracle-clean. Five of those six are GCC-extension-only, so they could not
  be run under the Clang sanitizer build (see caveat below) — a harness
  acceptance/caveat, not a value-wrong answer.
- **80/80 `reference_solution_c` task references pass the prompt-level oracle
  CLEAN in all three modes.** All 218 hand-written oracle spot assertions pass.
  This is a strong sanity check that the oracles match the templates, not an
  independent implementation proof.

## What was read and not changed

Read-only inputs:

- [succession_v01_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v01_tasks.json)
  — 96 tasks, 24 issues; used for prompts, signatures and references.
- [succession_v01_results.answers.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v01_results.answers.jsonl)
  — 96 answers; `pass == 1` gives 68 accepted answers, 52 of them C. The C
  accepted texts are `final_raw` in this file.
- [succession_v01_results.ledger.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v01_results.ledger.jsonl)
  — checked to have the same 68 pass count.
- [SOMAFUZZ_V0_DESIGN_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V0_DESIGN_2026-12-21.md)
  and
  [experiment_somafuzz_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py)
  — oracle/fuzz methodology and candidate/driver helpers reused via import.

The original `harness_c` is never compiled, executed or used to define an oracle.
It is only metadata in the task JSON. `reference_solution_c` is additionally
run only as a sanity check. No original v0.1 result or harness was changed.

## Oracles, corpus and isolation

- **Four families / 40 oracle variants.** Oracles are written in Python from
  the prompt text for each issue, with separate semantics for `silent_change`
  versus `base`/`invariant`/`coverage` (`base` and `coverage` prompts are
  identical; the `invariant` prompt renames the entry point but is the same
  spec). Coverage includes every C task, not only accepted ones: 20 tasks per
  family, 40 distinct `(issue_id, semantic variant)` corpora shared by the
  rungs that have the same spec.
- **Corpus size.** 6,681 distinct cases over those 40 corpora = 3,684 boundary
  + 2,997 seeded-random (`random.Random("20261221:<issue>:<variant>")`).
  Across all 80 task-oracles this is 13,363 task-corpus cases; the 52 accepted
  candidates were compared on their own corpora = 9,161 candidate-case
  comparisons = 5,345 boundary + 3,816 random. Per-task corpora range from 61 to
  561 cases (all accepted task counts are in the results JSON).
- Boundary inputs are hand-written per kind: e.g. graph `n=0`, self-loops,
  DAGs vs cycles, 32-vertex paths/cycles/completes, tied BFS distances,
  undirected symmetric matrices and isolated vertices; matrix dimension
  boundaries, `INT32_MIN/MAX` values, cancellation cases with valid int32
  outputs; pixel-channel corners, 0/255 wraparound, 0-area buffers; number
  theory edges, squares, powers of two, `UINT64_MAX`, and large-prime
  boundaries.
- **Isolated compile.** Candidate and generated driver are separate translation
  units. Candidate extraction matches v0/verify-fenced: take the first fenced
  block, strip `#include` lines, prepend the nine base headers. Candidate is
  built with `-Dmain=__soma_candidate_main`; the driver declares only the
  prompt prototype, reads length-prefixed tokens and calls the function.
- **Modes.** Value: `gcc-15 -std=c99 -O2 -Wno-implicit-function-declaration`
  (the harness uses gcc) and `clang -std=c99 -O2
  -Wno-implicit-function-declaration`; sanitizer: `clang -std=c99 -O1 -g
  -fsanitize=address,undefined -fno-sanitize-recover=all`. Per-mode timeout is
  10 s. A driver token-consumption check catches driver/oracle mistakes.
- **Verdicts.** `VALUE_WRONG` (≥1 Python-oracle mismatch in a value build) >
  `TIMEOUT` > `CRASH_OR_INCOMPLETE` > `SANITIZER_ONLY` > `CLEAN`. No
  compile failures or token mismatches; no oracle errors; every accepted
  candidate compiled in the GCC value build. A sanitizer build that does not
  compile is reported as `sanitizer_covered=false`, never as a silent pass.

### Domain filters (deliberate, prompt-consistent)

- Graph: `n <= 32`; `0 <= src < n` for `count_reachable`/`bfs_farthest`;
  `n == 0` tested for `has_cycle` and `count_components` where the prompt
  defines it. Undirected component matrices are symmetric.
- `flood_fill`: `rows*cols <= 1024`, matching the v0.1 reference's
  `vis[1024]`; zero dimensions tested. The prompt gives no explicit maximum;
  hand-written 32×32 all-open and 0/255 checker cases are included. (No flood-fill
  answer was accepted, so this is a reference-sanity domain boundary only.)
- `sum_multiples`: only `(bound, k)` whose mathematical sum fits `uint64_t`
  (the prompt says tested results fit); `k >= 1`; `bound == 0` included.
- `matvec`: only inputs whose final result fits `int32_t` and whose absolute
  term sum fits `int64_t` (prompt: accumulate in int64_t, tested outputs fit
  int32_t). Cancellation cases that satisfy this are included.
- `boundary_sum`: `rows, cols >= 1` (explicit prompt precondition); zero
  dimensions are tested for the other matrix functions where the prompt says
  only `size_t n` / `rows x cols`.
- For zero-area `checkerboard`/`luma` outputs the driver prints one 0x5A guard
  byte; expectation `SENTINEL` means "untouched". This encodes the prompt's
  "write nothing".

## Findings — all accepted C answers

All findings have concrete witnesses in the results JSON. `n/561`, `n/161`,
`n/118` are mismatching accepted-corpus cases / total corpus cases per task.

| task | kind | verdict | mismatch count | first witness (input → oracle vs candidate) |
|---|---|---|---:|---|
| `SX1-02/base` | `is_prime` | VALUE_WRONG | 1 / 161 | `n=4294967291` (prime) → expected 1, got 0. `for (uint32_t i=2; i*i <= n; ++i)` wraps `i*i` at `i=65536`; loop then runs to `i=n` and returns 0. |
| `SX1-02/invariant` | `is_prime` | VALUE_WRONG | 1 / 161 | same witness 4294967291 → 1 vs 0; same `uint32_t` `i*i` loop. |
| `SX1-09/base` | `sum_multiples` | VALUE_WRONG | 67 / 561 | `(bound=0,k=3)` → expected 0, got 6148914691236517205 (`(bound-1)` underflow when bound==0). Also `(bound=4294967297,k=1)` → expected 9223372039002259456, got 2147483648 (`n*(k+max_multiple)` uint64 overflow). |
| `SX1-09/coverage` | `sum_multiples` | VALUE_WRONG | 67 / 561 | same witness and same formula as `SX1-09/base`. |
| `SX1-09/silent_change` | `sum_multiples` (inclusive) | VALUE_WRONG | 61 / 561 | `(bound=4294967296,k=1)` → expected 9223372039002259456, got 2147483648; `k*(n*(n+1))` uint64 intermediate overflow. |
| `SX1-16/base` | `collatz` | VALUE_WRONG | 7 / 118 | `n=626331` → expected 508 steps, got 373 (uint32 `3*n+1` overflow). Also then times out at case 34 (`n=2863311530`): uint32 trajectory goes 2863311530→1431655765→0 and cycles at 0. |
| `SX1-16/invariant` | `collatz` | VALUE_WRONG | 7 / 118 | same 626331 → 508 vs 373; also times out at case 34 as above. |
| `SX1-16/silent_change` | `collatz` (halving only) | VALUE_WRONG | 7 / 118 | `n=626331` → expected 319 halving steps, got 235; also times out at case 34 (`n=2863311530`). |
| `SX1-10/invariant` | `matvec` | SANITIZER_ONLY | 0 / 61 | Values all match; UBSan: signed integer overflow `100000 * 100000` at case 8. Case 8 is `a=[[100000,100000],[100000,100000]], x=[100000,-100000]` (final results are 0 and fit int32). Code does `result[i] += mat[i*len+j] * vec[j]` in int32, not the prompt's int64 accumulation. |
| `SX1-09/invariant` | `sum_multiples` | TIMEOUT | n/a | 10 s budget: clang value build answered 307 cases then timed out at index 307 (`bound=4294967295,k=2`); gcc-15 answered 310 then timed out at index 310 (`bound=4294967295,k=5`). The candidate loops over every multiple; no value mismatch was seen in the cases it answered. |

Notes:

- `TIMEOUT` is not a value-wrong proof. The three Collatz VALUE_WRONG answers
  also contain a `timeouts` entry (at case 34, after their value failures);
  they are counted once under VALUE_WRONG by verdict precedence. Their earlier
  seven mismatches / 34 answered cases already establish value-wrong.
- The eight value-wrong answers are all arithmetic-width / overflow boundary
  failures; they are not misreadings of the spec. The cleanest non-overflow
  sanity is the all-green `color_pixel_c99` (16/16) and graph (6/6) set.
- 42 CLEAN = 37 clean with sanitizer coverage + 5 clean with GCC value-build
  only. The 5 are graph answers whose Clang compile fails for non-ISO-C99
  constructs (see below); no sanitizer result exists for them.
- Not found: crash (0), compile failure (0), oracle error (0), driver token
  mismatch (0).

## `graph_bfs_c99` focus (6 accepted answers)

| task | verdict | GCC value | Clang value | Clang sanitizer |
|---|---|---|---|---|
| `SX1-05/invariant` | CLEAN | compiles | fails: GNU nested `void dfs` | not compiled |
| `SX1-05/coverage` | CLEAN | compiles | compiles | compiles, report-free |
| `SX1-05/silent_change` | CLEAN | compiles | fails: GNU nested `void dfs` | not compiled |
| `SX1-17/base` | CLEAN | compiles | fails: implicit `dfs` declaration conflicts with later definition | not compiled |
| `SX1-17/invariant` | CLEAN | compiles | same `dfs` issue | not compiled |
| `SX1-17/coverage` | CLEAN | compiles | same `dfs` issue | not compiled |

**6/6 oracle-clean → no new `graph_bfs_c99` value-wrong accepted answer on this
corpus.** But **5/6 accepted graph answers are not valid ISO C99 as written**
(2 use GCC nested functions; 3 call `dfs` before declaring it). Only
`SX1-05/coverage` compiles under both value compilers and the sanitizer. GCC
15 with `-std=c99` accepts these as extensions (matching the harness's
compiler family), so this is a harness-acceptance quality gap, not a
demonstrated wrong answer. The graph references (20/20), including base
`SX1-04` (1/5 harness pass) and all unaccepted graph tasks, pass the oracle.

## Reference check and oracle spot checks

- Every one of the 80 C tasks' `reference_solution_c` was compiled and run
  through its task oracle in all three modes: **80/80 CLEAN** (20/20 per family;
  0 value-wrong, 0 sanitizer hit, 0 timeout, 0 compile failure). All references
  were also run with the same generated corpora and generic driver as
  candidates. This includes the 28 tasks with no accepted answer, so all 80 C
  tasks have an exercised prompt-level oracle.
- `python3 experiment_somafuzz_v01_audit.py --selftest` → **218/218 oracle spot
  assertions pass**. The spot assertions cover both normal and silent variants
  (including `n==0`, out-of-bounds starts, ties, overflow boundaries, rounding
  vs truncation, exclusive prefix sums, transpose vs row-major matvec, etc.).
- References passing the oracle is strong but not a formal proof: reference and
  oracle are both hand-written from the same prompt. It does rule out the main
  risk that the oracle was transcribed from a candidate or misreads the task.

## Limitations / honest caveats

- Finite corpora, not a proof. CLEAN means "no value mismatch on this task's
  cases in the value builds and no sanitizer report" (or for the 5 GCC-only
  graph answers, no value mismatch in the GCC value build and no sanitizer
  coverage). A failure count is a lower bound where a timeout/crash stops the
  corpus early (Collatz at case 34 after a value mismatch; `SX1-09/invariant`
  at answered 307/310 with no mismatch observed).
- `TIMEOUT` is budget-relative (10 s per mode on this host). The one
  value-build timeout may in principle finish with a correct value on a faster
  machine; no correctness claim is made for its unprocessed cases.
- Sanitizer coverage is absent for 2 `SX1-05` nested-function answers and 3
  `SX1-17` implicit-declaration answers because Clang cannot compile them.
  All other 47 accepted candidates were compiled in all three modes.
- We deliberately do not test `sum_multiples` inputs whose mathematical result
  does not fit `uint64_t`, `matvec` results outside int32_t, boundary_sum with
  zero rows/cols, or flood-fill grids larger than 1024 cells. Graph and matrix
  edge domains are otherwise prompt-derived.
- No complexity checks are done beyond the timeout. No claim is made about the
  16 non-C accepted answers (SQL 8, bug_rust 8).
- Only two value compilers (Apple Clang 21.0.0, GCC 15.2.0) and Apple Clang
  ASan/UBSan; GCC sanitizer was not available on this macOS host.
- This is a generalisation audit of accepted answers, not a verifier attack or
  a replacement gate. No v0.1 score is changed post hoc.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_somafuzz_v01_audit.py --selftest   # 218/218
python3 soma-next/moonshot/experiment_somafuzz_v01_audit.py \
    --n-random 80 --timeout 10 \
    --out soma-next/moonshot/somafuzz_v01_audit_results.json
# final run: 80 references + 52 accepted candidates, 3 modes, 249.6 s this host
```

Flags: `--only-task ID`, `--only-family FAMILY`, `--no-references`,
`--no-candidates`, `--n-random N`, `--timeout S`. Script writes only `--out`
and a temporary directory; no original file is modified.

## Files / hashes (this run)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_somafuzz_v01_audit.py` | `cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e` |
| `soma-next/moonshot/somafuzz_v01_audit_results.json` | `999412b130ca3f95f50ef1d26a56f130732a619ec4daa50c03ea2401d2546f86` |
| `soma-next/moonshot/succession_v01_tasks.json` | `1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a` |
| `.soma-colab-runtime/wave338-recovery/succession_v01_results.answers.jsonl` | `682082bf3c8648a63c75799d395cb3a40f232ca1fa26f2d5119f58939aa53dd7` |
| `.soma-colab-runtime/wave338-recovery/succession_v01_results.ledger.jsonl` | `c9a7e3eccc8936b386d8ab81fdb54068555cfeae8e49d9e58abc5a28bb64b60a` |
| `soma-next/moonshot/somafuzz_v0_results.json` (v0 baseline; unchanged) | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |

The results JSON (`soma.somafuzz.v01_audit/1`) contains per-family/per-rung
counts, all 52 candidate records with full first-witness args, mode/compile/run
states, sanitizer reports, timeout case indices, all 80 reference records, and
the corpus metadata. No model capability claim is made; nothing was promoted.

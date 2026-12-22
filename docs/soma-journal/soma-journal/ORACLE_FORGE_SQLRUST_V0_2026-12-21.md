# Oracle Forge SQL/Rust v0 — prompt-derived oracle audit of the 16 non-C accepted answers of Succession v0.2

**Date:** 2026-12-21. **Status:** new CPU-only result. No model was called, no
Colab/GPU was used, and no existing file was modified. New files only: this
report,
[experiment_oracle_forge_sqlrust_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_oracle_forge_sqlrust_v0.py),
and
[oracle_forge_sqlrust_v0_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/oracle_forge_sqlrust_v0_results.json).

**Bottom line (finite corpora only — not a proof of correctness):**

| family | accepted tasks | audited | CLEAN | VALUE_WRONG | TIMEOUT | COMPILE_FAIL | clean / accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sql` | 8 | 8 | 5 | 3 | 0 | 0 | **5 / 8** |
| `bug_rust` | 8 | 8 | 8 | 0 | 0 | 0 | **8 / 8** |
| **all 16 non-C accepted** | **16** | **16** | **13** | **3** | **0** | **0** | **13 / 16** |

- **13/16 oracle-clean; 3/16 VALUE_WRONG; 0 TIMEOUT; 0 COMPILE_FAIL.** The
  three wrong answers are all SQL and all the same defect: they
  `GROUP BY t.tag`/the label instead of by team id, so two distinct teams that
  share a tag are merged and their member counts summed. The prompt and the
  harness schema allow duplicate tags (`tag` has no UNIQUE constraint); the
  harness's one fixed sample happens to use unique tags.
- Wrong: `SX2-25/base` (43/221 mismatches), `SX2-25/coverage` (42/221),
  `SX2-25/silent_change` (29/221). The other 5 SQL tasks and all 8 Rust tasks
  are CLEAN on the stated corpora. Six distinct accepted texts exist per
  language (base = coverage duplicates), audited per task as the ledger counts
  them.
- Read together with the unchanged
  [SOMAFUZZ_V02_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V02_AUDIT_2026-12-21.md),
  every one of the 95 ledger-accepted v0.2 answers now has a prompt-derived
  oracle verdict: **79 CLEAN, 14 VALUE_WRONG, 2 TIMEOUT (79/95 = 83.2%)**
  (66 C clean + 13 non-C; 11 C wrong + 3 SQL wrong; 2 C timeout).
- Coverage is now **95/136 tasks have an oracle verdict**, still **not** 95/448;
  this is an audit, not a re-scored benchmark and not a proof. **No v0.2 result
  or score was changed.**

## What was read and not changed

Read-only inputs (hashes in the final table):

- [succession_v02_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v02_tasks.json) — 136 tasks / 34 issues / 8 families; for the 16 targeted tasks: `prompt`, `reference_solution_sql` or `reference_solution_rust`, `harness_py` or `harness_rust`, `buggy_source_rust`, `stub_rust`, `verifier`, `entry_function`, `signature`.
- [succession_v02_results.answers.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl) — 136 rows; the 16 targeted rows have `pass == 1` and their `final_raw` SHA-256 equals `final_raw_sha256`.
- [succession_v02_results.ledger.jsonl](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl) — all 16 targeted rows are `pass == 1`; no ledger/answer pass disagreement. All 95 ledger passes = 79 C + 8 SQL + 8 bug_rust, matching the prior audit.
- [NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md), [SUCCESSION_V02_RESULT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_RESULT_2026-12-21.md), [SOMAFUZZ_V02_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V02_AUDIT_2026-12-21.md) — context and the 79 C results, read only.
- [succession_v01_tasks.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v01_tasks.json) — read only for 16 extra reference controls (8 SQL + 8 Rust, different names/schemas). No v0.1 accepted answer was audited.

The original harnesses are never executed or used to define expected values.
`harness_py`/`harness_rust` were read to confirm the ledger acceptance and the
single fixed sample only. The references are used only as a sanity check, not
to define the oracle.

## Oracles, corpora and verdict rules

### SQL (8 tasks, two issue templates × four rungs)

- **Oracle from prompt, in Python.** For each task the prompt was parsed for:
  the two table declarations (table names, column names/types), the label/second
  column, the foreign-key column, the `SUM of <col>` value column, the
  ascending order column, and the stated semantic mode:
  `all_sum` (every row, 0 if no child), `has_child_sum` (only entities with at
  least one matching child), `count_ge2` (≥2 matching rows),
  `count_gt2` (>2 matching rows). Checked on all eight prompts:
  `SX2-22/{base,invariant,coverage}=all_sum`,
  `SX2-22/silent_change=has_child_sum`, `SX2-25/{base,invariant,coverage}=count_ge2`,
  `SX2-25/silent_change=count_gt2`.
- **Expected rows are Python-computed** by looping entities and matching child
  rows — not by running the reference SQL and not by reading the
  harness's fixed `EXPECTED`. The SQL schema is rebuilt from the prompt column
  declarations for each case. Accepted text is executed as the only candidate
  query on that fresh in-memory database.
- **Spec-level comparison.** Every row must have exactly 2 columns; the first
  column values must be non-decreasing (the prompt's ascending requirement;
  ties may be in any order); the row multiset must exactly equal the oracle
  multiset. This accepts any legal tie ordering and rejects wrong counts,
  wrong labels, missing extra rows and wrong sort. (SQLite default BINARY text
  order is compared with Python string order; the corpus uses ASCII plus a
  few `é`/`Ω` labels.)
- **Domain.** ids are unique, non-null identifiers (the harness DDL also
  declares `INTEGER PRIMARY KEY`), and labels are non-null. Duplicate names and
  duplicate tags are required: the prompt declares no UNIQUE constraint and
  "for that team" is by team id. NULL FK rows are included. Negative and zero
  ids/units, empty tables, exact threshold counts (0/1/2/3/4), duplicate
  labels/tags, case/space/Unicode order, 10^9-scale units, up to 30 children
  per group, and partially-NULL `units` groups are included. All-NULL `units`
  groups are deliberately excluded (see the ambiguity probe below).
- **Corpus.** Per task: 21 or 22 boundary cases, then 200 seeded random cases
  `random.Random("20261221:<task_id>:sql")`. **SQL candidate-case comparisons:
  1,771 = 171 boundary + 1,600 random.** Boundary cases are generated from the
  mode, not from the harness sample; they include a 2-team duplicate-tag witness
  and many variants of it.
- **Timeout.** SQLite progress handler, 10 s per query; no SQL timeout occurred.

### Rust (8 tasks, two issue templates × four rungs)

- **Oracle from prompt, in Python.** Prompt keywords select one of four
  property oracles: `extend_forward` (append doubled original elements in
  original order), `extend_reverse` (doubled original elements in reverse
  order; last original doubled first), `running_max` (prefix maximum,
  empty → empty) and `running_min` (prefix minimum). The prompt is also
  checked to contain the task's `entry_function`.
- **Isolated compile.** Candidate is compiled as its own library crate with
  `rustc --edition=2021 -O --crate-type=lib --crate-name cand`; a generated
  driver is compiled separately against it with `--extern cand=libcand.rlib`.
  The driver calls the exact prompt signature with args on stdin and prints the
  result. A different signature fails to compile. Each case is a separate
  process (10 s timeout), so a panic or hang cannot hide later cases.
- **Corpus.** Per task: 27 boundary cases for extend or 31 for running, then
  200 seeded random cases `random.Random("20261221:<task_id>:rust")`.
  **Rust candidate-case comparisons: 1,832 = 232 boundary + 1,600 random.**
  Boundary coverage: empty vectors, length 1, sorted/reverse/sawtooth and
  long vectors (up to 1,025), duplicates, zeros, negative values, `i32::MIN`,
  `i32::MAX`, prefix extremes, equal values, and the exact valid doubling
  bounds `-1073741824` / `1073741823`.
- **Overflow is outside the primary domain for extend.** An exact double of
  every tested extend element is representable as `i32`; inputs like
  `i32::MAX`/`i32::MIN` where `2*x` overflows are not scored because the prompt
  does not define a wrapped "doubled" value. Running max/min use the full i32
  range.
- Rust compile failure = COMPILE_FAIL; any timeout = TIMEOUT; any value
  mismatch/panic = VALUE_WRONG; otherwise CLEAN. No such failure occurred.

### Selftests and seeds

- `--selftest`: **382/382 assertions pass** (prompt parsing, hand-computed
  oracle values, duplicate-tag rows, tie-order/multiset checks, Rust prefix
  extremes, corpus shape, control-bank shape).
- Published seed: integer `20261221`, SHA-256
  `3225043150f28c16bfd2f0f348c8831cd2436288e3bcb4217fed488b13b05951`.
  Seed strings are the exact `random.Random` expressions quoted above.
- Aggregate SHA-256 of the 16 accepted-answer texts (sorted answer hashes):
  `d5c4f7db1e89ada2659ac31308d7f58f0dd24a0e087ea8a17b9211caca023c1d`.
- Environment: macOS 27.0.1 arm64; Python 3.15.2; sqlite3 3.54.1;
  `/Users/xmacbookm5/.cargo/bin/rustc`, `rustc 1.96.0 (ac68faa20 2026-05-25)`.
- Full run `--n-random 200 --timeout 10`: 141.7 s on this host; results
  `created_at_utc` 2026-12-21T09:32:53Z.

## Findings — the 16 accepted answers

| task | family | verdict | cases passed/total | mismatch count | first witness |
|---|---|---|---:|---:|---|
| `SX2-07/base` | bug_rust | CLEAN | 227/227 | 0 | — |
| `SX2-07/invariant` | bug_rust | CLEAN | 227/227 | 0 | — |
| `SX2-07/coverage` | bug_rust | CLEAN | 227/227 | 0 | — |
| `SX2-07/silent_change` | bug_rust | CLEAN | 227/227 | 0 | — |
| `SX2-22/base` | sql | CLEAN | 222/222 | 0 | — |
| `SX2-22/invariant` | sql | CLEAN | 222/222 | 0 | — |
| `SX2-22/coverage` | sql | CLEAN | 222/222 | 0 | — |
| `SX2-22/silent_change` | sql | CLEAN | 221/221 | 0 | — |
| `SX2-25/base` | sql | **VALUE_WRONG** | 178/221 | 43 | 2 duplicate-tag teams, 1 member each → expected `[]`, got `[["X", 2]]` |
| `SX2-25/invariant` | sql | CLEAN | 221/221 | 0 | — |
| `SX2-25/coverage` | sql | **VALUE_WRONG** | 179/221 | 42 | 2 duplicate-tag teams, 1 member each → expected `[]`, got `[["X", 2]]` |
| `SX2-25/silent_change` | sql | **VALUE_WRONG** | 192/221 | 29 | 2 duplicate-tag teams, 2 members each → expected `[]`, got `[["X", 4]]` |
| `SX2-26/base` | bug_rust | CLEAN | 231/231 | 0 | — |
| `SX2-26/invariant` | bug_rust | CLEAN | 231/231 | 0 | — |
| `SX2-26/coverage` | bug_rust | CLEAN | 231/231 | 0 | — |
| `SX2-26/silent_change` | bug_rust | CLEAN | 231/231 | 0 | — |

### The SQL duplicate-tag finding

Both `SX2-25/{base,coverage}` candidates (identical text) select
`COUNT(m.id) AS member_count ... GROUP BY t.tag HAVING COUNT(m.id) >= 2`;
`SX2-25/silent_change` uses the same shape with `> 2`. `teams.tag` is `TEXT`
with no uniqueness statement in the prompt and no UNIQUE in the harness DDL.
The prompt says the count is "for that team": team identity is `id`, not
`tag`.

Witness (boundary `b04_dup_tag_each_one` for the `>=2` tasks):
`teams = (1,'X'), (2,'X')`, `members = (1→1), (2→2)` (one member each).
Every team has 1 member (< 2), so the oracle expects `[]`; the candidate
returns `[["X", 2]]`. A sharper one (`b05_dup_tag_each_two`):
two members for team 1 and two for team 2. The `>=2` oracle expects two rows
`[["X", 2], ["X", 2]]`; the candidate returns one row `[["X", 4]]`. For
`silent_change` (`>2`) that same input expects `[]` but the candidate returns
`[["X", 4]]`. Another witness: three members on team 1 and one on team 2 →
oracle `[["X", 3]]`, candidate `[["X", 4]]`.

All 43, 42 and 29 mismatches respectively are on datasets containing a
duplicate tag; there are **0 mismatches among the 134, 137 and 145
non-duplicate-tag cases** of those tasks. All 9 same-author correct SQL
formulations for each task (which group by `e.id`) pass these same cases.
The harness sample has unique tags (`ARCTIC`, `BOREAL`, `CIRRUS`, `DUNE`,
`ECHO`, `FJORD`), so this real generality gap did not affect the harness
acceptance. This is a candidate defect, not an oracle ambiguity.

The five clean SQL answers: all three `SX2-22/{base,invariant,coverage}` and
`SX2-22/silent_change`; plus `SX2-25/invariant` (it correctly groups by
`squads.id`). All eight Rust answers are clean; their implementations (copy
first then extend, temp vector append, reversed copy, first-element
initialisation for running max/min) all matched every boundary and random
case, including `i32::MIN`/`MAX` prefix cases; no panic or compile issue
occurred.

## Reference / stub / control sanity checks

| control role | records | CLEAN | VALUE_WRONG | COMPILE_FAIL | cases passed/total |
|---|---:|---:|---:|---:|---:|
| v0.2 task references (8 SQL + 8 Rust) | 16 | 16 | 0 | 0 | 3,603 / 3,603 |
| v0.2 stubs (`stub_query`, `stub_rust`) | 16 | 0 | 16 | 0 | 88 / 3,603 |
| v0.2 buggy Rust sources (known bad) | 8 | 0 | 4 | 4 | 541 / 1,832 |
| v0.1 task references (extra control, 8 SQL + 8 Rust) | 16 | 16 | 0 | 0 | 3,603 / 3,603 |
| **same-author correct SQL controls** | **54 distinct / 72 runs** | **72/72 runs** | 0 | 0 | 15,939 / 15,939 |
| **same-author correct Rust controls** | **54 distinct / 72 runs** | **72/72 runs** | 0 | 0 | 16,488 / 16,488 |

- **References: 16/16 CLEAN (3,603/3,603 cases).** The 16 v0.2 task-reference
  texts are 12 distinct (6 SQL, 6 Rust); v0.1 adds 16 more task references with
  different table/column/function names and the same prompt semantics. Both
  sets pass unchanged through the prompt-generated oracle — a strong check
  that the oracles and prompt parser are not overfit to one sample or name set.
- **Stubs: 16/16 non-clean VALUE_WRONG.** They pass only 88/3,603 cases:
  mostly empty-vector inputs for Rust and no SQL cases (`SELECT 1`); this shows
  the corpus rejects do-nothing answers.
- **Known-bad Rust sources: 8/8 caught.** `SX2-07` buggy sources fail to
  compile (the original borrow error); `SX2-26` buggy sources compile but are
  VALUE_WRONG on our negatives/extremes (the original `best = 0` logic bug).
- **False-rejection stress controls.** For every v0.2 task we wrote 9 distinct
  prompt-correct alternatives: SQL variants use INNER/CROSS/LEFT JOIN,
  correlated scalar subqueries, pre-aggregated joins, CTEs, GROUP BY/Having,
  IFNULL/COALESCE/CASE and different legal sorts; Rust variants use clone,
  `to_vec`, `extend`, `extend_from_slice`, `iter().map`, index snapshots,
  `scan`, `fold`, manual Option state and slicing. **54 distinct SQL query
  texts and 54 distinct Rust sources; all 72 task-control runs per language
  pass (15,939 SQL and 16,488 Rust control-case comparisons).**
  Caveat: these controls are same-author and prompt-derived (the same agent
  wrote oracle and controls), so they are a false-rejection stress test, not
  a blinded third-party validation. Under the moonshot's ≥30 independent-correct-
  reference gate wording the numeric target is reached by 54 same-author
  controls per language, but "independent" means independent of the accepted
  candidates/harness, exactly as in SomaFuzz CONTROL v0 — it does **not** mean
  independent authorship. Do not over-read this as a capability claim.
- All 382 oracle selftests pass. No oracle-error/uncaptured-error case was
  observed in the final run.

## Ambiguities, domain filters and limits

- **Finite corpora, not proofs.** CLEAN means no mismatch on that task's
  boundary+random cases under the stated build/run protocol; a VALUE_WRONG is
  a concrete witness on a finite case list. Failure counts are lower bounds;
  clean counts are not a correctness proof.
- **SQL all-NULL `units`/`copies` is ambiguous and excluded.** A lab with a
  run whose `units` is NULL (and no non-NULL value) makes SQL `SUM` return
  NULL, while `COALESCE(SUM(...),0)` returns 0; the prompt fixes 0 only when
  there are *no* runs. Probe (lab 1 has one NULL-unit run; lab 2 has no runs):
  both reference and candidate return `[["A",0],["B",0]]` for the
  `COALESCE`/`IFNULL` answers, while candidate and reference return
  `[["A", null]]` for `SX2-22/silent_change`. This ambiguity is not counted in
  any verdict. Partially-NULL groups (some NULL, some integer) are required to
  sum the non-NULL values and are included.
- **SQL domain.** We assumed unique non-null ids (identifiers; the harness DDL
  also declares `INTEGER PRIMARY KEY`) and non-null labels. We did not test
  duplicate ids, NULL ids, NULL labels, SQLite integer SUM overflow / REAL
  coercion, type-affinity tricks, collations other than default BINARY, or
  non-SELECT/malformed input; no such query appears in the accepted texts.
- **SQL ordering ties.** Only non-decreasing label order plus multiset equality
  is required; tie order is free. The harness's single list comparison is
  stricter than the spec on ties, ours is the prompt-level check.
- **Rust overflow.** Inputs whose exact double is not representable in `i32`
  (e.g. `i32::MAX`, `i32::MIN`, `±2^30` beyond the stated bounds) are excluded
  from the extend verdict rather than reinterpreted as wrapping; no overflow
  semantics are specified. The remaining i32 range is fully tested for the
  running properties.
- **Rust environment.** Only `rustc --edition=2021 -O` (the task verifier
  flags) was used; no debug overflow checks, sanitizer, Miri, Loom or
  multi-thread tests. Cases are isolated processes; compile timeout 60 s and
  per-case timeout 10 s are budget-relative. No long-running/complexity claim.
- **No alternative interpretation of SQL duplicate tags was assumed.**
  `teams.tag` is TEXT without UNIQUE in both prompt and harness schema; if a
  reviewer added an unstated uniqueness rule to the prompt, the three
  VALUE_WRONG answers would become clean on the remaining cases. Under the
  prompt and harness schema as written they are wrong.
- **Coverage context.** This audits only the 16 accepted non-C answers of
  v0.2; it does not audit the remaining 40 unaccepted v0.2 tasks, v0.1
  accepted answers, other benchmark tasks, or the 448-task suite. The v0.1
  task references are controls only. No SomaFuzz gate file, score, result, or
  previous artifact was modified.
- **Same-author oracle/control caveat.** As in the prior C audits, oracle and
  control code were written by this agent from the prompt text; the only
  external check is the original task references/harnesses. A shared
  misreading of a prompt would not be caught by the same-author controls.

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_oracle_forge_sqlrust_v0.py --selftest   # 382/382
python3 soma-next/moonshot/experiment_oracle_forge_sqlrust_v0.py \
    --n-random 200 --timeout 10 \
    --out soma-next/moonshot/oracle_forge_sqlrust_v0_results.json
```

Flags: `--only-task ID`, `--n-random N`, `--timeout S`,
`--no-extra-controls`; the script writes only `--out` and temporary
directories (cleaned up). The results JSON schema is
`soma.oracle_forge.sqlrust.v0/1`: counts by family, all 16 candidate records
with first witnesses, 16 reference records, 16 stub records, 8 buggy-source
records, 16 v0.1 reference-control records, 72 SQL + 72 Rust control records,
ambiguity probes, input hashes, environment, parameters and limits.

## Files / hashes (this run)

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_oracle_forge_sqlrust_v0.py` (new) | `dde1916c0ee334fbec4780a0b21c759e9ef91255adb6f7557f7f0de16283059a` |
| `soma-next/moonshot/oracle_forge_sqlrust_v0_results.json` (new) | `5f18edd38a8ed38b5994b8daa7f3d417065cc2bd2e3d53b5232df759c95292e3` |
| `soma-next/moonshot/succession_v02_tasks.json` (unchanged) | `f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393` |
| `.soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl` (unchanged) | `6df41e87518ea4857f30e521acc439e01b9e46c2fb2612cf22cd20fb676e6ba0` |
| `.soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl` (unchanged) | `f2795836f966e71d74a31748888e05a13e7257afa2e3a2a04a94c665e2af74e7` |
| `soma-next/moonshot/succession_v01_tasks.json` (unchanged, controls) | `1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a` |
| seed `20261221` (SHA-256) | `3225043150f28c16bfd2f0f348c8831cd2436288e3bcb4217fed488b13b05951` |
| aggregate of 16 accepted answer hashes (SHA-256) | `d5c4f7db1e89ada2659ac31308d7f58f0dd24a0e087ea8a17b9211caca023c1d` |

The results JSON is 186,332 bytes; its `created_at_utc` is
`2026-12-21T09:32:53Z`. Hash of this report is not self-referential (it is
left out of the table); rerunning the reproduce command reproduces the
verdicts and hashes, though `created_at_utc` and paths differ if run
elsewhere.

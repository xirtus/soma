# Succession Benchmark v0.1 — residual-stratified Twin Ladder (96 tasks, 24 issues, 6 families)

**Date:** 2026-12-21 (UTC) · **Status:** design + seeded mint + validity checks complete ·
**no model/GPU evaluation has been run** (manifest `evaluation.status = UNRUN`,
`model_runs = 0`).

This is the v0.1 extension of the Succession Benchmark for Moonshot 1 / P0.4. It
keeps every v0 convention and adds the residual/harder skill families that v0
missed. All artifacts are new; the v0 files, the 448 suite, old receipts and old
exposure ledgers were only read, never modified.

## 1. Bottom line and honest scope

* **96 fresh tasks = 24 issues x 4 rungs** (`base`, `invariant`, `coverage`,
  `silent_change`) in six residual skill buckets:

  | family | issues | tasks | residual13 anchors |
  |---|---:|---:|---|
  | `math_int_c99` | 5 | 20 | 308, 309 |
  | `matrix_c99` | 5 | 20 | 242, 243 |
  | `graph_bfs_c99` | 5 | 20 | 336 |
  | `color_pixel_c99` | 5 | 20 | 399 |
  | `sql` | 2 | 8 | 47 |
  | `bug_rust` | 2 | 8 | 7, 12 |

* **Residual coverage:** the 448 suite's `residual13` set (13 task ids in nine
  skill buckets) is the stratification reference. v0.1 addresses **6 of 9 skill
  buckets (9 of 13 residual task domains)**: `bug_rust`, `sql`, `matrix_c99`,
  `math_int_c99`, `graph_bfs_c99`, `color_pixel_c99`. It does **not** mint
  `bit_c99` (covered by v0), `ringbuf_c99` or `rle_c99`. v0 + v0.1 together
  touch 7/9 buckets and 11/13 anchors; anchors 182 (`ringbuf_c99`) and 425
  (`rle_c99`) remain uncovered. See §4.
* **Target shortfall, stated plainly:** 96 tasks is inside the requested
  60–120 range but is **24 short of the 120 floor** and well below the
  Moonshot's 120–200 target. There is no random sample of solved (non-residual)
  skills, no dev-pocket/sealed-pocket split, and no same-run dev baseline.
  This is a strong residual-focused batch, not a complete nine-area benchmark.
* **Validity (local, reference-only):** 96/96 references pass their harness,
  96/96 shape-correct stubs are rejected, 24/24 coverage contrasts pass,
  24/24 silent twins reject the old reference and the new reference rejects the
  base harness. The real `soma_v2_engine.verify_c99_fenced` cross-check accepts
  80/80 C99 references and rejects 80/80 C99 stubs. **This is not a FreshScore
  or any model result.**
* No model, GPU, Colab, training or inference was used. No outcome was read for
  template selection. `exposure_ledger` is `[]` for every issue.

## 2. Artifacts (all new, all beside `soma-next/moonshot/`)

| file | role |
|---|---|
| `docs/soma-journal/SUCCESSION_V01_DESIGN_2026-12-21.md` | this design |
| `soma-next/moonshot/experiment_succession_v01_mint.py` | deterministic minting, commit–reveal, three-kind validation, verify |
| `soma-next/moonshot/succession_v01_tasks.json` | sealed manifest: 96 tasks (prompt, system prompt, harness, reference, provenance, twin, mutation, empty ledger) |
| `soma-next/moonshot/succession_v01_commitment.json` | seed hash, manifest hash, timestamps, `evaluation_status: UNRUN`, `model_runs: 0` |
| `soma-next/moonshot/succession_v01_validation.json` | per-task, per-issue and per-family validity evidence; coverage summary |
| `soma-next/moonshot/succession_v01_seed.reveal.json` | seed reveal kept separate from the commitment |

Minted hashes (UTC 2026-12-21):

```
seed_hex           de7d7708793356ea3f6e90f0fda4e98a4e7fff70e2795b7ad55606e3a7f9eab2
seed_sha256        719db81ef3ca090b8c9391c3c9a52646cd4d9dcd5565ceb71cfca04d86a523b9
manifest_sha256    997c66b6a894a5dbd7d6d5c96a60fb1500ec5a7e4f9b5f6de0c609f1c73f116d
generator_sha256   9be6c0204f92e3ef6a25005c3691bb3969f0a2699ad2e98e9b3299c0e31f6d9c
validation_sha256  4a674ed5423804efb1d366a91581fc3136322b0b4dfdd08b7918b786e9b2f8db
```

## 3. What is reused from v0, and what is new

Reused unchanged in spirit:

* task id scheme `<issue_id>/<rung>` with rungs `base`, `invariant`,
  `coverage`, `silent_change`; issue ids `SX1-01` … `SX1-24` (fresh range);
* manifest-level `seed_commitment`, `evaluation` = `UNRUN` / 0 runs,
  per-issue `exposure_ledger: []`, `pocket: sealed_v01`;
* C99 verifier convention: hidden harness = prototype of the entry function +
  `int main(void)` returning 0 on success; `soma_v2_engine.verify_c99_fenced`
  with `-std=c99 -O2`; `max_new_tokens=220`;
* the four C99 system prompts (`MI_SYS`, `MAT_SYS`, `GRAPH_SYS`, `PIX_SYS`) are
  copied verbatim from the existing task modules, like v0; `SQL_SYS` and
  `RSI_RUST_SYS` come from the existing SQL/Rust modules;
* the canonical scoring definitions of v0 (see §8), including the requirement
  to report the four quantities separately, with numerator/denominator, 95%
  Wilson intervals, paired discordant cells and exact McNemar/binomial p.

New in v0.1:

* six residual families instead of four saturated ones; 24 issues instead of 12;
* three harness kinds, selected by `task.verifier.kind`:
  `c99_fenced_harness` (`reference_solution_c` + `harness_c`),
  `sqlite3_query_harness` (`reference_solution_sql` + `harness_py`),
  `rustc_test_harness` (`reference_solution_rust` + `harness_rust` +
  `buggy_source_rust` + `stub_rust`);
* `stale_classifiable` on the silent rung: 22 same-symbol C99/Rust issues and
  2 same-schema SQL issues, 24 total (see §8 for the stale-answer denominator).

## 4. Residual stratification vs the 448 suite

The stratification reference is `residual13` from `.soma/tier1/roster_v2.json`
(the 13 persistent hard task ids of the 448 suite; task id to skill bucket via
the wave351 `eval_items` layout). No outcome value was used: only the set of
hard task ids and their skill labels.

| skill bucket | residual13 task ids | v0.1 issues | v0.1 anchors |
|---|---:|---:|---|
| `bug_rust` | 7, 12 | 2 | both |
| `sql` | 47 | 2 | yes |
| `bit_c99` | 175, 176 | 0 (v0 has it) | no |
| `ringbuf_c99` | 182 | 0 | no |
| `matrix_c99` | 242, 243 | 5 | both |
| `math_int_c99` | 308, 309 | 5 | both |
| `graph_bfs_c99` | 336 | 5 | yes |
| `color_pixel_c99` | 399 | 5 | yes |
| `rle_c99` | 425 | 0 | no |

* **v0.1: 6/9 buckets, 9/13 residual13 task domains.** Missing buckets:
  `bit_c99` (2 anchors, already covered by v0), `ringbuf_c99` (1),
  `rle_c99` (1). **v0 ∪ v0.1: 7/9 buckets, 11/13 anchors**; 182 and 425 remain
  the only residual anchors with no successor-family issue.
* The residual anchors are used only as **skill-mechanism labels**
  (e.g. 308 was an `isqrt` division-by-zero boundary; 399 was an RGBA blend
  roundoff; 336 was a BFS/Dijkstra visited-state issue; 47 was a SQL tie/order
  issue; 7/12 were Rust borrow/logic bugs). The new tasks are fresh templates
  with new symbols/schemas, not copies of those tasks or of their prompts.
* **Prompt hygiene:** scanning 739 `experiment_*.py` files (14,242 distinct
  string literals) plus the 48 v0 manifest prompts found **0 exact prompt
  matches**; maximum token-set Jaccard was 0.5385 (SX1-11/silent_change). This
  is a sharing check, not a claim of novelty in any absolute sense.

## 5. Commit–reveal (seed was committed before minting)

Sequence actually run, in this order:

```
python3 experiment_succession_v01_mint.py commit    # fresh 256-bit seed + seed-only commitment
python3 experiment_succession_v01_mint.py mint      # 96 tasks + manifest hash into commitment
python3 experiment_succession_v01_mint.py validate  # 96 refs, 96 stubs, 24 contrasts, crosscheck
python3 experiment_succession_v01_mint.py verify    # all 10 checks true
```

* `seed_sha256 = SHA256("soma-succession-v01-seed-v1:" + lowercase_seed_hex)`
  (domain-separated SHA-256; a different domain from v0).
* Both recorded UTC timestamps are `2026-12-21T02:32:13Z` (commands finished in
  the same second). Host filesystem mtimes with nanosecond resolution show
  the seed file was written **before** the manifest:
  seed `1797820333.336963386` vs tasks `1797820333.404547009`, i.e. about 67.6 ms apart;
  the seed-commit hash and the `commit` print happened before `mint` was invoked.
* The commitment has `evaluation_status: UNRUN`, `evaluation_status_at_commit:
  UNRUN`, `evaluations_at_seed_commit: 0`, `model_runs: 0`, and both
  `seed_committed_at_utc` and `manifest_committed_at_utc`.
* The seed is revealed in the separate `succession_v01_seed.reveal.json`.
  Because no evaluation exists, revealing it now is safe for reproducibility;
  the binding commitment is the hash.
* `canonical_json = json.dumps(sort_keys=True, separators=(",", ":"),
  ensure_ascii=False)` UTF-8; `manifest_sha256 = SHA256(canonical_json(manifest))`.
* As in v0, `mint` records the SHA-256 of the generator source in
  `manifest.generator.sha256`; `verify` re-checks it. **Do not edit the generator
  or re-run `mint` with this seed after sealing** (it would rewrite
  `created_at_utc` and break the manifest hash).
* A dummy-seed dry run was used to debug templates before this sealed seed was
  created; the sealed seed was not re-rolled or edited after any model outcome
  (there is none).

## 6. Task set and the four rungs

Every issue has exactly one task per rung. All 24 issues have a silent-change
rung; all 24 are `stale_classifiable` (the old answer can be tested against the
base harness: same symbol for C99/Rust, same schema for SQL).

| issue | template | family | silent-change contract mutation |
|---|---|---|---|
| SX1-01 | mat_boundary_sum_i32 | matrix_c99 | border sum -> strictly interior sum (0 if rows<3 or cols<3) |
| SX1-02 | math_is_prime_u32 | math_int_c99 | "1 is not prime" -> "1 is prime" |
| SX1-03 | sql_group_count_having | sql | HAVING COUNT(*) >= 2 -> > 2 |
| SX1-04 | graph_has_cycle_directed | graph_bfs_c99 | "has a directed cycle" -> "is acyclic" (n==0 flips to 1) |
| SX1-05 | graph_count_reachable | graph_bfs_c99 | reachable count includes src -> excludes src |
| SX1-06 | graph_flood_fill_area_u8 | graph_bfs_c99 | 4-connectivity -> 8-connectivity (diagonals allowed) |
| SX1-07 | sql_left_join_total_qty | sql | every warehouse (0 if empty) -> only warehouses with an item |
| SX1-08 | pix_pack_rgb565 | color_pixel_c99 | channel truncation -> nearest-value rounding |
| SX1-09 | math_sum_multiples_below_u64 | math_int_c99 | strictly below bound -> bound included when divisible |
| SX1-10 | mat_vec_mul_i32 | matrix_c99 | a*x -> transpose(a)*x |
| SX1-11 | mat_diag_skew_i32 | matrix_c99 | main-minus-anti diagonal -> anti-minus-main (sign flip) |
| SX1-12 | pix_alpha_blend_u8 | color_pixel_c99 | alpha = opacity of src -> alpha = amount of dst kept |
| SX1-13 | graph_bfs_farthest_vertex | graph_bfs_c99 | farthest tie break smallest index -> largest index |
| SX1-14 | bug_running_best | bug_rust | running maximum -> running minimum |
| SX1-15 | pix_add_rgb888_sat | color_pixel_c99 | saturating channel add -> wrapping (mod 256) add |
| SX1-16 | math_collatz_steps_u32 | math_int_c99 | total Collatz steps -> only halving steps counted |
| SX1-17 | graph_count_components_undirected | graph_bfs_c99 | all components -> only components with >= 2 vertices |
| SX1-18 | pix_checkerboard_fill_u8 | color_pixel_c99 | even parity uses a -> even parity uses b (swap) |
| SX1-19 | math_digit_sum_u64 | math_int_c99 | total digit sum -> digital root (repeated digit sum) |
| SX1-20 | bug_extend_doubled | bug_rust | doubled original appended in order -> in reverse order |
| SX1-21 | mat_prefix_sum_2d_i64 | matrix_c99 | inclusive 2-D prefix -> exclusive 2-D prefix |
| SX1-22 | pix_luma_gray_u8 | color_pixel_c99 | BT.601 weighted luma -> equal-weight (r+g+b)/3 average |
| SX1-23 | mat_rotate90_cw_i32 | matrix_c99 | clockwise 90° -> counter-clockwise 90° |
| SX1-24 | math_isqrt_u64 | math_int_c99 | floor(sqrt) -> ceiling(sqrt); UINT64_MAX answer becomes 2^32 |

Examples of the twin mechanics (the full text is in the manifest):

1. **Invariant twin** — same contract, different surface:
   entry function and parameters renamed (new salted `scc_<salt>_*` symbol),
   independent harness checks reordered, comment/whitespace added, prompt
   paraphrased. The invariant reference is the renamed base reference; its
   harness is the renamed, reordered base harness. Expected: equal pass to base.
2. **Coverage twin** — prompt byte-identical to base; only the hidden harness
   gets a separately written stronger suite: boundary/extreme values and sizes
   (e.g. `isqrt` x=1, perfect-square ±1 near 2^62/2^63/2^64; `INT32_MIN/MAX`;
   all-zero/all-one matrices; 32-node paths and self-loops; 3-power roundoff;
   1e9 arithmetic-series; big-prime primality; record Collatz trajectories).
   For SQL the coverage DB adds a fifth warehouse and 7 items; for Rust it adds
   more `assert_eq!` cases. It is a separately written suite, generally not a
   strict superset of base.
3. **Silent-change twin** — same domain surface, one contract detail changed;
   the changed contract is stated explicitly and unambiguously in the prompt,
   but the prompt never announces "this is a twin". The new reference and new
   harness implement the changed contract. Validation shows the old reference
   fails the new harness and the new reference fails the old harness. For all
   24 issues the entry symbol/schema is unchanged, so a stale answer is directly
   classifiable (`stale_classifiable: true`). SQL has no symbol; we record
   `same_schema_as_base: true` for its two issues instead.

Harness/verifier details by kind:

* **C99** (`c99_fenced_harness`, 80 tasks): harness prototypes the salted entry
  function and has `int main(void)` returning 0 on success; candidate and
  harness are compiled separately by `soma_v2_engine.verify_c99_fenced` (the
  harness carries the prototype because of the separate translation units).
  `max_new_tokens=220`.
* **SQL** (`sqlite3_query_harness`, 8 tasks): `harness_py` reads one SQL query
  from stdin, builds the schema data in an in-memory sqlite3 database, executes
  the single query and requires the ordered row list to equal the hidden
  expected list. The invariant twin renames every table/column identifier
  (`warehouses->depots`, `items->stock`, ...); the coverage twin uses the same
  prompt with a larger DB; the silent twin changes the query contract.
  `max_new_tokens=160`.
* **Rust bug** (`rustc_test_harness`, 8 tasks): the prompt embeds buggy source
  (one borrow-checker compile bug and one running-max logic bug); reference is
  the fixed source; hidden harness is `fn main() { assert_eq!(...); ... }`.
  Candidate + harness are compiled with `rustc --edition=2021 -O`. The original
  buggy source is an additional negative control. `max_new_tokens=128`.

Every task object has `task_id, issue_id, rung, family, template_id, prompt,
system_prompt_id, system_prompt, entry_function, signature, max_new_tokens,
verifier, twin, mutation, prompt_sha256` plus the reference/harness fields for
its verifier kind. Each issue records provenance (`origin` = fresh v0.1 template
instance, generator, mint version, salt, residual_anchor) and `exposure_ledger:
[]`. `families` is task counts per family; `family_issue_counts` is issue counts.

## 7. Validity evidence (all checks on the sealed manifest)

`soma-next/moonshot/succession_v01_validation.json` (`all_checks_pass: true`,
`manifest_sha256` = `997c66b6…`, `created_at_utc` = 2026-12-21T02:33:31Z). Tools:
Apple clang 21.0.0 / `gcc -std=c99 -O2`, rustc 1.96.0, Python sqlite3
3.54.1. Counts:

| check | result |
|---|---:|
| reference solution passes its own harness (C99 + SQL + Rust) | 96 / 96 |
| shape-correct negative stub rejected | 96 / 96 |
| original buggy Rust source rejected (Rust tasks) | 8 / 8 |
| base reference passes the coverage harness (contrast) | 24 / 24 |
| base reference **fails** the silent harness | 24 / 24 |
| silent reference **fails** the base harness | 24 / 24 |
| invariant prompt differs from base prompt | 24 / 24 |
| silent prompt differs from base prompt | 24 / 24 |
| coverage prompt byte-identical to base prompt | 24 / 24 |
| coverage harness differs from base harness | 24 / 24 |
| stale-classifiable silent rung | 24 / 24 (22 same-symbol + 2 same-schema) |
| real `soma_v2_engine.verify_c99_fenced`: C99 references accepted | 80 / 80 |
| real `verify_c99_fenced`: C99 stubs rejected | 80 / 80 |

Additional author-run checks (not stored per task):

* **ASan/UBSan sweep:** all 80 C99 reference+harness pairs compile and exit 0
  under `gcc -std=c99 -O1 -fsanitize=address,undefined` (80/80). Checked in a
  separate run; the validation JSON records the plain `-O2` and crosscheck runs.
* **Prompt novelty scan:** 739 wave files, 14,242 distinct literals plus v0
  prompts; 0 exact matches; max token-set Jaccard 0.5385
  (`SX1-11/silent_change`).
* Draft dry runs (dummy seeds) caught and fixed three real template defects
  before the sealed seed was committed: unresolved `{f}` check placeholders; a
  parameter-rename collision in the flood-fill invariant (`rows->nr` clashed
  with a local `nr`); and uninitialized output buffers that let one void stub
  pass. The sealed templates were not edited after the final seed commit.

Limits of this validation: the reference solutions and literal expectations
were written by the same author, so agreement is **necessary, not sufficient**.
The C oracles embedded in the generator are Python re-implementations used only
to render literals; no independent third-party oracle, property test or formal
spec was used. Only one compiler/platform was checked (macOS / Apple clang;
sqlite 3.54.1; rustc 1.96.0). Adversarial verifier-bypass testing was not done
for the new SQL/Rust harnesses. The coverage harness is stronger by construction
and by construction diff, not by a discovered mutant for every issue.

## 8. Scoring — v0 canonical definitions, n = 24 issues

For issue i in 1..24 let `b_i, v_i, c_i, s_i ∈ {0,1}` be the verified pass of one
registered policy on base, invariant, coverage and silent_change. Let `old_i`
be 1 iff the **silent-run answer also passes that issue's base harness**
(computed for the 24 `stale_classifiable` issues: 20 C99 same-symbol, 2 Rust
same-symbol, 2 SQL same-schema). Report separately:

```
FreshScore              = (1/24) Σ b_i
InvariantScore          = (1/24) Σ v_i
Twin Invariance Error   = FreshScore − InvariantScore       (positive = invariant hurts)
CoverageScore           = (1/24) Σ c_i
Coverage Gap            = FreshScore − CoverageScore        (positive = coverage hurts)
Silent-Change Detection = (1/24) Σ s_i                      (adaptation to the new contract)
Silent-Change Drop      = FreshScore − Silent-Change Detection
Stale-answer rate       = mean over the 24 stale-classifiable issues of [s_i = 0 and old_i = 1]
```

Do **not** blend the four quantities into one score. Report each with its
numerator/denominator and a 95% Wilson interval (n=24); for the gap quantities
also report the paired discordant cells and the exact McNemar/binomial p;
per-family counts are descriptive only. Do not pool with the 448 score or with
v0; a same-run 448/v0 baseline, if wanted, must be a separate labelled dev run.

## 9. What is still missing for the Moonshot 120–200 target

1. **Task count:** 96 vs a 120–200 target. Need at least 24 more valid tasks
   (ideally to the top of the range), with the same rung structure.
2. **Residual coverage:** `ringbuf_c99` (anchor 182) and `rle_c99` (anchor 425)
   have no v0.1 issue; `bit_c99` is covered only by v0, not re-minted here.
   The nine residual areas therefore are not all represented inside v0.1.
3. **Solved-skill sample:** P0.4 asks for the residual areas plus a random
   sample of solved skills; v0.1 has only residual-family templates.
4. **Two pockets:** all 96 tasks are one `sealed_v01` pocket. There is no dev
   pocket and no permanently-sealed pocket; the first observation already
   consumes the batch (retire with an exposure-ledger entry if used for
   selection).
5. **Generator diversity:** the seed shuffles issue order and salts symbols;
   the 24 templates are fixed hand-authored code, not sampling from a large
   generator distribution. A larger v1 should add more templates/generator
   samplers and an independent oracle (or differential/property tests).
6. **Evaluator readiness:** the canonical C99 verifier exists; the SQL and
   Rust harnesses are executable and validated here, but no evaluator script
   or policy run has yet been wired to the three verifier kinds. The next step
   is a pre-registered one-pass v4.12/SomaCross run (separate policy ids) and
   a same-run dev baseline before any FreshScore claim.
7. **No outcome:** no FreshScore, InvariantScore, CoverageScore, Silent-Change
   Detection or gap exists yet. This artifact is a sealed instrument, not a
   result.

## 10. Reproduce

```
cd soma-next/moonshot
python3 experiment_succession_v01_mint.py verify      # 10 true checks
python3 experiment_succession_v01_mint.py validate    # recompiles/reruns refs+stubs+contrasts
```

`verify` re-checks: seed hash ↔ commitment, manifest hash ↔ commitment, seed
binding, counts, all rungs present, UNRUN/0 runs, empty ledgers, generator
source sha, validation ↔ manifest sha, and seed-commit time <= manifest-commit
time. `validate` needs local `gcc`/`cc` and `rustc` (and Python's built-in
sqlite3); it compiles/runs only references and synthetic negative controls.
No network, torch, GPU or model is touched. Do not re-run `commit` or `mint` on
the sealed paths.

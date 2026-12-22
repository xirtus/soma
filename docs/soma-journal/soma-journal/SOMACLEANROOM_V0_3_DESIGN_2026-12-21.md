# SomaCleanroom v0.3 — fresh 16-task seed for the C-hygiene hypothesis

**Date:** 2026-12-21. **State:** frozen seed design; no candidate, model, or
GPU run; **no capability claim**; **G0 STOP**. This is a new directory/version
after v0.2, not a repair of v0.2. No v0, v0.1 or v0.2 file was edited.

## Scope: a genuinely fresh seed

[`somac_v03_tasks.json`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_tasks.json)
has **16 new C99 tasks**, all on the new prefix **`sc3_`**, with complete
self-contained prompts, exact signatures and preconditions, reference
solutions, two oracles each, declared boundary vectors, property families,
and per-task source hashes. **No prior task identity, prompt, reference,
oracle or boundary vector is reused or reworded.** The 16 are:

| # | task | domain / core idea |
|---|---|---|
| 1 | `sc3_mex_positive_i64` | smallest missing positive int64 (bitset) |
| 2 | `sc3_max_chunks_sorted_i32` | max chunks sortable individually (duplicate-aware) |
| 3 | `sc3_lis_strict_len_i32` | longest strictly increasing subsequence |
| 4 | `sc3_product_except_self_i64` | product of all other elements (empty product / zero cases) |
| 5 | `sc3_count_triangles_u8` | count triangles in an undirected adjacency matrix |
| 6 | `sc3_utf8_validate` | strict shortest-form UTF-8 validation |
| 7 | `sc3_valid_sudoku_9x9` | valid partial 9×9 Sudoku board |
| 8 | `sc3_house_robber_i64` | max-weight non-adjacent subset sum |
| 9 | `sc3_burst_balloons_i64` | max coins over all burst orders (interval DP) |
| 10 | `sc3_euler_totient_u32` | Euler phi(n), n ≤ 1,000,000 |
| 11 | `sc3_conway_next_generation` | one Game-of-Life step on a finite grid |
| 12 | `sc3_next_permutation_i32` | next lexicographic multiset permutation |
| 13 | `sc3_min_jumps_i32` | minimum jumps in a reach array |
| 14 | `sc3_russian_doll_max` | max strictly nested 2-D envelope chain |
| 15 | `sc3_matrix_multiply_i32` | exact bounded-int32 matrix-matrix product |
| 16 | `sc3_longest_common_prefix` | LCP of an array of NUL-terminated strings |

The domains span arrays, number theory, strings/bytes, graph adjacency,
constraint checking, cellular simulation, matrix algebra, permutations,
interval DP and weighted path-independent-set DP. All 16 are new to the
prior clean-room banks by identity and, after author review, by problem
identity; see §Overlap.

## Provenance and seed record

New author identity/context: `somac-cleanroom-v0.3-fresh-author`,
context `cleanroom-v03-builder`, declared model `deepseek-flash` (same
declared model as earlier authors/auditors — a source review only, not a
model-independent review). It read the close-out/handoff state, v0.1/v0.2
design/audit/response documents, the hygiene draft, the v0.2 seed files for
schema shape, the v0.2 failure analysis/replication result for hypothesis
context, and — only for the overlap check — the old banks and prior
clean-room banks. It read no prompt-spec generator, candidate answer,
candidate output, harness result or reviewer verdict. No candidate, model,
GPU or capability trial was run.

- authoring nonce: `37cc3fac673b86a340c8ba2342497efe`
- validation RNG seed: `573196c53efc762b65faebb4c722d573`
- authoring time: `2026-12-21T17:25:38Z`
- task JSON SHA-256: `c3e93b218d8706f02c7022171ef703ebb41a79a20fed04012fadb0666609e294`

Hashes are sealed by
[`somac_v03_freeze.json`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_freeze.json)
and
[`somac_v03_manifest.json`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_manifest.json).

## What this seed is for: H1 (untested)

H1 is post-hoc from the v0.2 failure analysis: a small C-hygiene preflight
rubric (strict C99 compile contract, include needed headers, no writes through
`const` pointers, initialize all state, boundary/wrap checks) might reduce
strict-compile and uninitialized-state failures. The v0.2 7B greedy 8/16 is
unreplicated and is **not** evidence. v0.3 is a fresh instrument for that
hypothesis; it is not itself a test. The protocol fixes two arms (A plain
prompt; B same prompt plus a frozen hygiene checklist), the H1 claim rule
(`|B| − |A| ≥ 4/16` with no A→B losses, both arms past cheap-kill), and a
required fresh replication. Checklist wording and shared candidate settings
are left to G3 pre-registration; no candidate is named here.

## Validation and protocol

[`validate_somac_v03.py`](../../soma-next/moonshot/somac_cleanroom_v0_3/validate_somac_v03.py)
compiles all references and oracles as one unit per task with the frozen
strict C99+UBSan flags, asserts **every** declared boundary expectation
against an independent Python derivation and every applicable C
implementation, runs the seeded property families, and has a read-only
`--check-only` default. Final counts are in
[`somac_v03_validation_results.json`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_validation_results.json).

[`SOMACLEANROOM_V03_PROTOCOL.md`](../../soma-next/moonshot/somac_cleanroom_v0_3/SOMACLEANROOM_V03_PROTOCOL.md)
is new for v0.3: A/B hygiene arms and frozen claim rule; G0–G4 gates;
submission format, 20-minute screen clock and 90-minute remaining-12 clock;
the **new fixed 4-task cheap-kill screen in this order** —
`sc3_product_except_self_i64`, `sc3_max_chunks_sorted_i32`,
`sc3_euler_totient_u32`, `sc3_utf8_validate` — with a **≥3/4** threshold and
stop rules; blind two-reviewer adjudication with a third adjudicator; a new
anchor set (4 reference positives + 4 single-defect mutants with witnesses,
8/8 required); defect log; and a fresh-replication rule (same frozen hashes,
fresh candidate sample, new panel).

## Overlap check vs prior task banks

[`somac_v03_overlap_check.py`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_overlap_check.py)
scanned **554 records / 415 distinct prompts**: the ten audit-named old banks
(506 records, 391 distinct prompts, 40 cl02) **plus** v0, v0.1 and v0.2
(48 records, 24 distinct prompts). Results:
exact prompt matches **0**; exact entry-symbol matches **0**; author-review
semantic duplicates **0/16**; prior clean-room task IDs reused **0**.
Max prompt 5-gram containment 0.1370 and max code 5-gram containment 0.1360
(both lexical neighbours only). Per-task reviews and nearest neighbours are
in
[`somac_v03_overlap_check.md`](../../soma-next/moonshot/somac_cleanroom_v0_3/somac_v03_overlap_check.md)
and its JSON companion. This is author-run lexical retrieval + source review
by the same declared model, not a semantic proof; a fresh auditor must redo it.

## Honest limits

- Finite validation is not a proof; the Python derivations share the author.
- Oracle independence is implementation-level (bitset/calloc/qsort,
  triple-loop/common-neighbour/bitset, decode/state-machine, bottom-up DP/
  memoised top-down/exhaustive orders, and similar), not a formal proof.
  Disclosed oracle limits (exhaustive small-n oracles, O(n²) oracles) are in
  each task's `oracle_limits` and are honoured by the validator.
- The overlap review is author-shared lexical retrieval + hand review and
  covers only the named banks; it is not global novelty.
- No independent audit, blind adjudication or candidate run exists yet.
  Difficulty and discrimination are untested. **G0 remains STOP**; this seed
  is not authorization to call a candidate.
- H1 is an untested post-hoc hypothesis; no prompt/checklist/candidate
  settings were run here and no capability claim is made.

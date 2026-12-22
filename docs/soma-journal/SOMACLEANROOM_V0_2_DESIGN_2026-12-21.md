# SomaCleanroom v0.2 — second audit-revised clean-room seed

**Date:** 2026-12-21. **State:** frozen seed design; no candidate, model, or GPU
run; **no capability claim**; **G0 STOP**. This is a new directory/version after
the v0.1 re-audit `SEED_AUDIT_FAIL` (B-01). No v0 or v0.1 file was edited.

## Scope and v0.1 repair

[`somac_v02_tasks.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_tasks.json)
has 16 C99 tasks with self-contained prompts, exact signatures/preconditions,
reference solutions, two C oracles, declared boundary vectors and seeded
property families. The only active identity changed from v0.1 is:

- **removed:** `scr_histogram_max_rectangle` — old-bank duplicate of
  `cl02_fresh_dev_qs_03 / max_hist_rect_area_i64` (B-01); it also carried the
  ambiguous width wording (N-01).
- **added:** `scr_matrix_chain_min_ops` — ordered matrix-chain minimum scalar
  multiplication cost, with interval-DP reference, memoized recursion oracle A,
  and exhaustive-parenthesization brute oracle B (declared n ≤ 10 limit).

The v0.1 fixes remain: F-01 corrected/recorded (`efabcd`, retired rotator),
F-02 target bound `|target| <= 2^62`, F-03 total-profit bound `<= INT64_MAX`,
declared-expectation assertions on all **95** active boundary vectors, strict
C99+UBSan validation, independently rewritten merge/schedule/edit oracles,
near-reference anchor mutants, and clarified protocol gates. The new matrix
prompt has its own self-contained cost definition; the retired histogram's
ambiguous width wording is gone.

## Provenance and seed record

Author role `somac-cleanroom-v0.2-author`, declared model `deepseek-flash`.
It revised its own immutable v0.1 seed. It read the two close-out files, the v0
and v0.1 audit documents, its own v0/v0.1 files, and — explicitly directed by
the lead for the required overlap check — the ten named old Soma task-bank JSON
files only. It read no prompt-spec generator, prior result log, or candidate
answer. No candidate, model, GPU, or capability trial was run. The v0/v0.1
audits are separate contexts but the same declared model; they are not a
model-independent review.

- authoring nonce: `4a8c20a2ec8b321c6e1590631bea51ba`
- validation RNG seed: `1a55c796a68b158cebb6b81b67c4c9ec`
- authoring time: `2026-12-21T14:00:55Z`
- task JSON SHA-256: `2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957`
- freeze/manifest hashes: [`somac_v02_freeze.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_freeze.json),
  [`somac_v02_manifest.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_manifest.json)

## Full old-bank overlap check (required by B-01)

The author-run check scanned **506 old records / 391 distinct prompts** in the
ten audit-named bank files, **including all 40 `cl02_fresh_tasks.json`
records** and `cl02_fresh_dev_qs_03 / max_hist_rect_area_i64`. It compared
every one of the 16 active v0.2 tasks for exact prompt/symbol matches, 5-word
shingle containment, and source-level problem identity, and recorded the
nearest topically adjacent old tasks for each. Exact prompt matches: **0**;
exact entry-symbol matches: **0**; author-review semantic duplicates: **0/16**.
The retired histogram is absent; the matrix-chain replacement had no exact or
retrieved same-identity match.

Files: [`somac_v02_overlap_check.py`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.py),
[`somac_v02_overlap_check.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.json),
[`somac_v02_overlap_check.md`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.md).
This is author-run lexical retrieval plus source review, not a semantic proof;
a fresh auditor must re-run it. The detailed point-by-point answer is
[`SOMACLEANROOM_V0_2_AUDIT_RESPONSE_2026-12-21.md`](SOMACLEANROOM_V0_2_AUDIT_RESPONSE_2026-12-21.md).

## Validation and protocol

[`validate_somac_v02.py`](../../soma-next/moonshot/somac_cleanroom_v0_2/validate_somac_v02.py)
compiles all references and oracles with strict C99+UBSan, asserts every
declared boundary expectation, checks seeded properties against Python, has a
read-only `--check-only` default, and now also cross-checks the freeze file's
task-record map and file hashes. Final counts are in
[`somac_v02_validation_results.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_validation_results.json).
[`SOMACLEANROOM_V02_PROTOCOL.md`](../../soma-next/moonshot/somac_cleanroom_v0_2/SOMACLEANROOM_V02_PROTOCOL.md)
retains v0.1's fixed gates: anchor/correctness protection with verified hidden
mutants, separate G4a/G4b, exact identity/leak controls, submission format and
wall-clock rules, G0 tied to ledger hash, cheap kill (fixed four tasks, 20 min,
≥3/4), blind two-reviewer adjudication, defect log and fresh replication.
The anchor set is unchanged in source content and re-hashed in v0.2.

## Limits

Finite tests are not a proof; Python checks share the author; the overlap
review is author-shared. No model-independent reviewer, blind adjudication or
new independent audit of v0.2 has occurred. Difficulty and discrimination are
untested because no candidate was run. **G0 remains STOP:** the ledger still
contains no positive claim passing its original gate, and this seed is not
authorization to call a candidate.

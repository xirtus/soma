# SomaCleanroom v0.2 — response to the v0.1 re-audit

**Status:** revision response to
[`SOMACLEANROOM_V0_1_AUDIT_2026-12-21.md`](SOMACLEANROOM_V0_1_AUDIT_2026-12-21.md)
(`SEED_AUDIT_FAIL`, blocking B-01). This is not a new audit verdict and not
G0/G1. **G0 remains STOP. No candidate/model/GPU run was made.** v0 and v0.1
remain untouched; v0.2 is a new directory/version with new nonce/time/hashes.

## B-01 — old-bank histogram duplicate (blocking)

**Fixed by removal and replacement, not rewording.**
`scr_histogram_max_rectangle` is absent from the active 16 and listed in
`retired_tasks_from_v01` with the old match
`cl02_fresh_tasks.json :: cl02_fresh_dev_qs_03 / max_hist_rect_area_i64`.
Its replacement is **`scr_matrix_chain_min_ops`**:

```
int64_t scr_matrix_chain_min_ops(const int32_t *dims, size_t n)
```

Given `n` matrices whose dimensions are the `n+1` entries of `dims`, return
the minimum scalar-multiplication cost over all parenthesizations (n=1 → 0).
The reference is interval DP; oracle A is memoized recursion; oracle B is
memo-free exhaustive parenthesization enumeration for n≤10; Python supplies an
independent DP expectation. The prompt has its own complete domain/cost
definition and no histogram wording.

### Full old-bank overlap check (all 16, including cl02)

[`somac_v02_overlap_check.py`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.py)
loaded all **506 records / 391 distinct prompts** from the ten audit-named
task-bank files, including **40/40 `cl02_fresh_tasks.json` records** and the old
histogram record itself. For every active v0.2 task it compared exact prompt
and entry-symbol equality, 5-word-shingle containment and token Jaccard over
all 506 records, then recorded a source-level problem-identity review and
topically adjacent old IDs. Results are in
[`somac_v02_overlap_check.json`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.json)
and [`somac_v02_overlap_check.md`](../../soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.md):

- exact prompt matches: **0**; exact entry-symbol matches: **0**;
- author source-review duplicate identities: **0/16**; all 16 classified distinct;
- blocked histogram active: **false**; old histogram record found: **yes**;
- replacement matrix-chain: no exact/retrieved same-identity old task (max
  5-word shingle containment 0.0); nearest matrix tasks are different operations;
- overall max lexical containment is 4.12% (`scr_lps_length` vs old
  palindrome check, which is only the previously declared adjacent task).

This is author-run lexical retrieval + source review, not a model-independent
audit or semantic proof. A fresh auditor must repeat it on v0.2.

## N-01 — histogram wording

Resolved by removal: the only prompt containing the erroneous
“width = count × height” sentence was the retired histogram prompt. It is not
in the active v0.2 tasks. The new matrix-chain prompt defines its own
dimensions and cost explicitly.

## Previously repaired findings retained and revalidated

| item | v0.2 status |
|---|---|
| F-01 wrong rotator expected / validator blind spot | Fixed and retained: `efabcd` in the F-01 regression; every one of **95** active declared boundary vectors is asserted against its declared expected (16 active boundary loops, 0 skipped). |
| F-02 subarray target overflow | Fixed and retained: `-2^62 <= target <= 2^62`, ±2^62 boundary vectors; strict C99+UBSan re-run. |
| F-03 schedule profit overflow | Fixed and retained: total profit ≤ `INT64_MAX`, exact-INT64_MAX vectors; strict C99+UBSan re-run. |
| merge/schedule/edit oracle independence | Retained: DSU overlap components, start-sorted suffix DP with linear scan, memo-free exhaustive alignment. v0.2's matrix-chain also has interval DP vs memo recursion vs exhaustive parenthesizations. These are materially independent implementations, not proof-grade independence. |
| anchor/correctness conflict and anchor strength | Retained: four references + four near-reference mutants, 8/8 rule, one locked round, and valid-counterexample-against-anchor invalidates the seed rather than the reviewer. Anchor source bodies are unchanged from v0.1 and `somac_v02_anchor_validation_results.json` is re-hashed to v0.2. |
| protocol identity/leak/format/time/G0 | Retained in `SOMACLEANROOM_V02_PROTOCOL.md`; author provenance now also records the directed old-bank overlap read. |
| v0.1 audit reproducibility | Re-run: 16/16 compile units and tasks PASS, 95 declared boundary vectors all asserted, 136 exercised boundary/edge cases, 3,566 seeded property cases, 10,303 value assertions (see v0.2 validation results; these include new seed RNG draws). |

## Other observations acknowledged

- Oracle independence remains "materially improved implementation" evidence,
  not an independent formal proof. We make no proof-grade claim.
- The limited coin-change brute oracle remains declared amount≤20 and passed
  its frozen draws; it is a robustness caveat, not an observed v0.2 failure.
- The v0.2 validator now also checks the freeze file's task-record map against
  the task JSON map and checks every freeze-file entry's hash, not only the
  embedded map. `--check-only` remains the no-write default.
- Author, auditors and reviewers so far are declared `deepseek-flash`; this is
  same-model source review. G1 bars that model as candidate and a
  model-independent panel is still required for a reopened claim.
- No candidate-shaped artefact, blind adjudication, or capability claim exists.
  The ledger still has no positive claim passing its original gate, so G0 STOP.

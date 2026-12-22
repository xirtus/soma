# SomaCleanroom v0.3 — independent seed audit (2026-12-21)

**Verdict: `SEED_AUDIT_PASS_WITH_CAVEATS`.** No blocking defect found.
**G0 remains STOP; no candidate/model/GPU run was made and this audit authorizes none.**

Auditor: delegated subagent `cleanroom-v03-auditor`, declared model
`deepseek-flash` — the **same declared model as the v0.3 author** and earlier
auditors. This is an independent-context source audit, not a model-independent
review, not blind adjudication, not a G0/G1 gate record. New files only: this
memo and its JSON companion
[`SOMACLEANROOM_V0_3_AUDIT_2026-12-21.json`](SOMACLEANROOM_V0_3_AUDIT_2026-12-21.json).
No seed, v0/v0.1/v0.2, protocol, validator, result, anchor or ledger file was
edited (one transient auditor-caused timestamp rewrite was restored exactly;
see §10).

## 1. Verdict summary

| item | result |
|---|---|
| hash / freeze chain | **all match** — manifest 17/17, freeze 15/15, 16 task-record hashes, prompt/ref/oracle hashes |
| validator rerun (CPU, strict C99+UBSan) | **PASS 16/16**; 197 declared vectors, 259 exercised boundary cases, 3,965 seeded property cases, 13,001 value assertions, 179 schema assertions |
| every declared vector asserted | **197/197** — independent recomputation 197/197 agree; 197/197 expectation mutations raised |
| task validity | 197/197 boundary inputs satisfy stated preconditions; no ambiguity blocker or in-domain UB found |
| fresh stress (independent) | 600 cases/task, **28,800** C calls (all 3 oracles where limits allow): **0 mismatches** |
| 16 fresh identities / overlap | 554 records/415 prompts; **0** exact prompt, symbol, prior-ID or reviewed semantic duplicate; rerun identical except timestamp |
| anchors | 4 positives == 4 screen references; 4 negative mutants reproduce witnesses **4/4** |
| protocol | cheap-kill 4 tasks/order, ≥3/4, `\|B\|−\|A\|≥4` + no A→B losses, blind panels, 8/8 anchors, fresh replication — present and consistent |

## 2. Hash chain and freeze (all reproduced)

- `somac_v03_manifest.json` **17/17** path/sha256/bytes entries match;
  `somac_v03_freeze.json` **15/15** match. Freeze sha256
  `82309e26…5f44` = manifest `freeze_sha256`.
- All **16** canonical task-record SHA-256s equal the task-JSON freeze map
  **and** the freeze file map (maps identical).
- Per-task prompt / reference_solution / oracle_a / oracle_b hashes all match
  their embedded `hashes` fields.
- Validation-results fields `task_json_sha256 c3e93b21…e294`,
  `freeze_sha256 82309e26…5f44`, `validator_sha256 9e32d0c0…4000`,
  `protocol_sha256 05cb1620…0432`, `design_sha256 0375e76b…5797` all equal
  the files; results file hash `1518535d…8c11` is the manifest-recorded one.
- Re-checked after all audit work: every manifest/freeze entry still matches.
- Authoring nonce `37cc3fac…7efe`, validation RNG seed
  `573196c5…d573`, authoring time `2026-12-21T17:25:38Z` agree across
  tasks/freeze/manifest/results.

## 3. Validator rerun (CPU-only, no candidate)

`python3 validate_somac_v03.py` in the seed directory, default/`--check-only`
(it does **not** write): exit 0, **16/16 compile units and tasks PASS**, every
per-task `(exercised_boundary, property, value_assertions, declared_vectors)`
tuple equals the frozen validation-results JSON. Totals:
**197 declared / 259 exercised boundary cases / 3,965 seeded property cases /
13,001 value assertions / 179 schema assertions** (259 = 197 declared + 62
hard-coded validator boundary calls; do not read 259 as authored vectors).
Compile flags are the frozen strict set (`-std=c99 -O2 -Wall -Wextra -Werror
-pedantic -fPIC -shared -fsanitize=undefined -fno-sanitize-recover=all`),
zero stderr. The results file hash was unchanged by the read-only rerun.

## 4. Declared expectations: asserted, recomputed, mutation-tested

- Every one of the 16 `check_*` functions loops over `task["boundary_vectors"]`
  and asserts `expected` against an independent Python value and every C
  implementation that covers that input size (per declared `oracle_limits`).
- **Independent recomputation:** fresh solvers written from the prompts (not
  the validator's `py_*` helpers) reproduce **197/197** declared expected
  values, 0 mismatches; per-task counts 11, 12, 12, 10, 9, 23, 7, 13, 14, 13,
  10, 15, 15, 10, 9, 14 = 197.
- **Domain legality:** all 197 inputs satisfy the stated preconditions (ranges,
  dimensions, symmetry/zero diagonal, matrix shapes, word lengths): 0 illegal.
- **Mutation test:** replacing each vector's `expected` with a sentinel in an
  in-memory copy and invoking the frozen per-task check raised for
  **197/197** vectors (0 misses). The v0 declared-expectation blind spot is
  closed for every task.

## 5. Fresh independent stress

A separate harness compiled each task's own reference + oracle A + oracle B
with the frozen flags and called them from fresh Python solvers: 600 random
cases per task, **28,800 C calls, 0 mismatches**, including exhaustive-style
duplicate-heavy small alphabets (mex, max-chunks, LIS, product, triangles with
symmetrised graphs, house-robber n≤22, burst n≤6, next-permutation duplicates,
min-jumps, Russian-doll, matrix, LCP) and valid/invalid UTF-8/Sudoku/Conway
cases. Oracle B was only called within its declared limit. (Two initial
harness-generator errors — asymmetric triangle graphs and calling house-robber
oracle B above `n≤22` — were auditor-side and corrected; not seed defects.)

## 6. Freshness / overlap

Rerunning the frozen overlap script **on a copy** reproduced its report exactly
except `recorded_utc`. Independent counts: ten old banks **506 records / 391
distinct prompts**, v0/v0.1/v0.2 **48 / 24**, totals **554 / 415**. Active
`sc3_` ids: 0 exact prompt matches (also 0 after whitespace/case
normalisation), 0 exact entry-symbol matches, 0 prior-cleanroom-ID reuse.
Max prompt 5-gram containment **0.136986**; max code 5-gram **0.136038**.
Per-task prompt/reference/oracle-A/oracle-B hashes are each 16/16 distinct.
Read of the nearest neighbours: different problem identities (all 16 are
well-known textbook-style tasks: LIS, next permutation, UTF-8 validation,
Sudoku, Game of Life, matrix multiply, Russian Doll, …). Caveat: the script's
"semantic review" is a hard-coded same-model judgement; lexical retrieval is
not a semantic proof and covers only the named banks; no global novelty is
claimed.

## 7. Anchors

- 4 positive anchors are **byte-identical** to the 4 screen references
  (product_except, max_chunks, euler_totient, utf8); source hashes match;
  covered by the 16/16 validator rerun.
- 4 negative anchors are near-reference single-defect mutants; all source
  hashes match and each differs from its reference. Independently compiled and
  executed, witnesses reproduce **4/4**: n=1 product → 0 vs 1; `[2,1,3,4]`
  chunks → 2 vs 3; phi(7) → 7 vs 6; UTF-8 `E0 80 AF` → 1 vs 0.
- Anchor set hash matches task JSON `tasks_sha256` and the freeze.

## 8. Task validity, ambiguity, UB, oracle independence

- Prompts are self-contained with exact signature, preconditions, output
  semantics and the important boundary cases (n=0/1, empty product, duplicates,
  strictness, signed wrap bounds, sentinel neighbours). No prompt ambiguity
  that blocks scoring was found.
- No in-domain overflow/UB found: mex answer ≤ n+1 and bitset 3127 words for
  n≤200000; product ≤ 10^18 < INT64_MAX; house-robber ≤ 100000·(2^31−1) ≈
  2.15e14; matrix sum ≤ 64·10^4 = 640000; burst ≤ 40·100^3 = 4e7; counts/LIS
  fit `int64_t`/`size_t`; comparators are subtraction-free; array/index bounds
  fit the stated domains. Strict C99+UBSan validation ran clean.
- Oracles are three materially different code paths per task (patience/LIS vs
  DP vs exhaustive; triple loop vs common-neighbour vs bitset; byte-range vs
  arithmetic decode vs state machine; bottom-up vs memoised top-down vs
  order-enumeration; etc.), and their declared size limits are honoured. Some
  share a recurrence (burst bottom-up/top-down; next-permutation pivot variants;
  next_perm oracle A exhaustive via Heap, etc.). **Independence is
  implementation-level, not proof-grade** (caveat C-02). Validator correctly
  uses only the subset of oracles that covers large-n inputs.
- Non-blocking validator prose nits: the `sc3_count_triangles_u8`
  `property_family` sentence is garbled ("checks only reference and oracle A …
  where oracle B is also exercised"); `check_burst` contains a tautological
  `v.eq(py_burst(nums), py_burst(nums), …)` assertion; "exhaustive-order
  cross-checks" wording is only realised by oracle B's n≤6 enumeration. None
  affects correctness or the asserted boundary expectations.

## 9. Protocol consistency

- Cheap-kill: exactly the four new tasks in the same order
  (`sc3_product_except_self_i64`, `sc3_max_chunks_sorted_i32`,
  `sc3_euler_totient_u32`, `sc3_utf8_validate`) in protocol §2/§4, the
  validator `SCREEN_IDS`, the anchor `screen_order` and the design; 20-minute
  clock; ≥3/4 final-CORRECT for **each** arm; otherwise KILL/no remaining-12.
- H1 rule: `|B|−|A| ≥ 4` **and** no A→B losses, equivalently A⊆B as the
  final-CORRECT sets; both arms must pass the screen; items not CORRECT in
  either arm stay in the 16 denominator; smaller lift/loss/gate/defect failure
  = KILL.
- Blind review: two reviewers + third adjudicator, sealed per-task verdicts,
  blind to arm/identity, disagreements retained; anchor audit is one locked
  round requiring **8/8** with counterexamples; anchor-defect handling present.
- Fresh replication: required for any claim — same frozen hashes, fresh
  candidate sample, new two-reviewer panel/adjudicator, same gates and rule;
  both initial run and replication must satisfy it. No prompt/seed/sample
  shopping.
- Gates: G0 tied to exact frozen-ledger hash (STOP expected), G1
  provider-verified identity and `deepseek-flash` barred, G3 fixes checklist
  wording/settings/arm order before prompts, G4a/G4b separately signed, strict
  compile command, defect log, clock and submission format present.
  **Textual only — no gate was exercised; no candidate output exists.**

## 10. Caveats / audit notes (all non-blocking)

- **C-01 same-model.** Author, earlier auditors and this auditor declare
  `deepseek-flash`; independent context only, not model-independent review /
  blind panel / G0-G1 record.
- **C-02 oracle independence is implementation-level**, not formal proof;
  some oracles share the same recurrence or enumeration, disclosed honestly.
- **C-03 finite evidence.** 197 recomputed vectors, 3,965 property cases,
  13,001 assertions and 28,800 stress calls are finite tests, not proofs; the
  Python derivations share the author.
- **C-04 overlap scope.** Only the ten named banks + v0/v0.1/v0.2; lexical
  retrieval + same-model hand review; task identities are standard textbook
  problems, not a global novelty claim.
- **C-05 validator prose nits** in §8 (garbled triangle sentence, tautological
  burst assertion); no effect on counts or correctness.
- **C-06 operational: `validate_anchor_set_v03.py` always rewrites
  `somac_v03_anchor_validation_results.json` (new `recorded_utc`).** One direct
  invocation during this audit changed only that timestamp; I restored the
  original timestamp, hash `c56999f6…a04a` re-verified and mtime restored.
  Subsequent writer runs used copies. Use a copy for this script; unlike
  `validate_somac_v03.py` it has no read-only default. No residual change.
- **C-07 untested difficulty/discrimination** and no blind adjudication exist;
  H1 is an untested post-hoc hypothesis. G0 STOP stands, no candidate call.
- **C-08** `sc3_utf8_validate` leaves `n` unbounded above (size_t); validation
  exercises ≤1000 bytes and all code is linear/O(n) — no practical defect, no
  realistic in-domain counterexample sought beyond the harness limits.

## 11. Final state

Verdict `SEED_AUDIT_PASS_WITH_CAVEATS`. No defect row needed in
`somac_v03_oracle_defect_log.md` (left untouched). All hashes re-verified after
the audit. **G0 remains STOP; no candidate/model/GPU run; no capability
claim.** The seed is suitable for pre-run gate work only.

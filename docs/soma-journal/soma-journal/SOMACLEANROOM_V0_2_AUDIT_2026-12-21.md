# SomaCleanroom v0.2 — independent seed re-audit after the v0.1 `SEED_AUDIT_FAIL` (2026-12-21)

**Verdict: `SEED_AUDIT_PASS_WITH_CAVEATS`.** No blocking defect remains.
The v0.1 blocker B-01 is repaired by removal plus a genuinely different
old-bank identity: `scr_histogram_max_rectangle` is out of the active 16 and
`scr_matrix_chain_min_ops` is in; the 10-bank check reproduces at 506 records
/ 391 distinct prompts / 40 cl02 records with 0 exact prompt matches, 0 exact
symbol matches and 0 source-review duplicate identities (16/16 distinct).
All hashes, the frozen validator run, the 95 declared vectors (all asserted and
all independently recomputed), the 136 exercised boundary cases, 3,566 seeded
property cases, 10,303 value assertions, strict C99+UBSan, anchors and protocol
gates reproduce. **G0 remains STOP; no candidate/model/GPU run exists and this
audit authorizes none.** The caveats are non-blocking documentation and
independence limits (§8), not correctness defects.

Auditor: delegated subagent `cleanroom-v02-auditor`, declared model
`deepseek-flash` — the **same declared model as the v0.2 author** and the
earlier auditors. This is an independent-context source audit, not a
model-independent review, not blind human adjudication, and not a G0/G1 gate
record. I authored none of the seed. New files only: this document and its JSON
companion [`SOMACLEANROOM_V0_2_AUDIT_2026-12-21.json`](SOMACLEANROOM_V0_2_AUDIT_2026-12-21.json).
No seed, v0, v0.1, protocol, task, validator, result, anchor or ledger file was
edited. All runs were in `/tmp` copies.

## 1. Verdict summary

| prior item | v0.2 status after this audit |
|---|---|
| B-01 `scr_histogram_max_rectangle` old-bank duplicate | **fixed** — histogram inactive and retired in `retired_tasks_from_v01`; matrix-chain is active; old histogram record is present in the re-scanned corpus; 0 duplicate identities across all 16 |
| replacement identity distinct | **yes in the 10-bank scope** — `scr_matrix_chain_min_ops` has 0.0 prompt 5-gram containment, 0.0 code 5-gram containment, no matrix-chain / parenthesization task or symbol in any old bank (independent grep); a standard textbook DP, like many retained tasks, so this is not a global novelty claim |
| F-01 declared-expectation validator blind spot | **fixed and retained** — all **95** active declared boundary expectations are asserted: 95/95 independent recomputation, 95/95 in-memory expectation mutations detected |
| F-02 subarray target bound ±2^62 | **retained** — same task record as v0.1; strict UBSan validation re-ran |
| F-03 schedule total-profit bound `<= INT64_MAX` | **retained** — same task record as v0.1; strict UBSan validation re-ran |
| oracle independence (merge/schedule/edit) | **retained**; matrix-chain adds interval DP / top-down memo / memo-free enumeration. Implementation-level, not proof-grade (§8 C-01) |
| anchors | **retained** — 8 anchor source bodies byte-identical to the re-audited v0.1 set; 4 positives equal the v0.2 screen references; 4 negative witnesses reproduced under strict C99+UBSan |
| protocol gates | present on reading; G0 hash window, separate G4a/G4b, strict compile command, clock, cheap kill, one-round 8/8 anchor rule, defect log |
| reproducibility | **passes** — see §2–§3 |

## 2. Hash chain and version integrity (all reproduced)

- `somac_v02_manifest.json`: **16/16** listed path/hash/byte-size entries match.
- `somac_v02_freeze.json`: **13/13** listed path/hash/byte-size entries match.
- All **16** canonical task-record SHA-256 values match *both* the task JSON
  `freeze.task_record_sha256` map and the freeze file map; the two maps are
  identical.
- Seed fields agree across tasks / freeze / manifest / validation results:
  RNG seed `1a55c796a68b158cebb6b81b67c4c9ec`, authoring nonce
  `4a8c20a2ec8b321c6e1590631bea51ba`, authoring `2026-12-21T14:00:55Z`.
- Re-running [`build_somac_v02.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/build_somac_v02.py)
  on an isolated copy reproduced `somac_v02_tasks.json` **byte-for-byte**
  (`2d034a7b…ac9957`), so the record hashes are not merely self-consistent.
- Per-task prompt/reference/oracle-A/oracle-B hashes all match their embedded
  `hashes` fields.
- `somac_v02_validation_results.json` is recorded by the manifest (hash
  `2cfa602d…91ee1`); the freeze is recorded in both the manifest and the
  results (`bd1461bb…31bf`); the results' `task_json_sha256`,
  `validator_sha256`, `protocol_sha256`, `design_sha256` all equal the files.

Key SHA-256 values I re-derived (all from the original tree, not the copies):

| file | sha256 |
|---|---|
| `somac_v02_tasks.json` | `2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957` |
| `somac_v02_freeze.json` | `bd1461bbcc5fc2b4cdad5dcd62be5cefe69b9ebb51e2ed0e17a70900e13171bf` |
| `validate_somac_v02.py` | `084e431e11bf0549ffae2157d859659ce11bc453e29949bb25506b762b111992` |
| `SOMACLEANROOM_V02_PROTOCOL.md` | `cb88f7b55373e9580e2d486df2696a8dfc35a0b3f24f1e533b681aeb45d16163` |
| v0.2 design | `4977eafd08a9c297d37a5259655c1ebbd551f243b92b6659f79e8557d2695413` |
| v0.2 audit response | `58958de669a22dce5b93cfaec17fae8a6aa8ea13199c85ed9c34ab8f0753122b` |
| `somac_v02_validation_results.json` | `2cfa602d4666957d88502227da0292a0d9895bd745f6d5e4f202ee5fa9a91ee1` |
| `somac_v02_manifest.json` | `1078ba5607dcb8e16597d1e60bcb26515c355dbaefff3cc08efa74a3281ebbd4` |
| `somac_v02_anchor_set.json` | `145a593da987e07c61f788ecce1c6194d32f746de62092ca8b852495378e574c` |
| `somac_v02_anchor_validation_results.json` | `f11eb2dec3cdc5476311b6bb7827b38fa6324e2bfa30529a132ed5cf7c38049d` |
| `somac_v02_overlap_check.json` | `fcc89367ca4266ebdd4c783f222a3838e1f6aa8df49ff78d65c52379192b5892` |
| `somac_v02_overlap_check.md` | `f499d8b346603266124050f07fb930d3cb580444b00a4e32c747ad425915cc6c` |
| `somac_v02_overlap_check.py` | `e2fb1ec5c99cacea4e41eece676d625e3394005e895386858ce08d280e17d929` |
| `SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md` | `a1cb72524857c208d0078e85ca2d154a16c780d37a2a842bbed380f2374d7798` |

**v0 and v0.1 are untouched.** All 11 hashes recorded by the v0.1 audit for
the v0.1 tree still match (`somac_v01_tasks.json` `f9146b70…b18b22d`, freeze,
validator, protocol, design, response, results, manifest, anchors, ledger);
the v0.1 manifest still matches 14/14 and freeze 11/11 entries. The v0 manifest
still matches 9/9 and its freeze 6/6 entries; the v0 key hashes equal those
recorded by the v0 audit. All of these were re-hashed again after my runs.

mtime/UTC ordering is coherent at second resolution: protocol 08:06:01,
anchor set 08:06:06, validator 08:07:33, design 08:07:56, response 08:08:09,
overlap JSON 08:11:12, freeze 08:11:13, validation 08:11:13→08:11:22,
manifest 08:11:29 (local CST = UTC−6). mtime order is supporting evidence only.

## 3. Validator re-run (CPU-only, isolated copy)

I copied the v0.2 directory and the two journal docs to `/tmp/somac_v02_audit_clean`
and ran `python3 validate_somac_v02.py --check-only` there. It returned 0 and:

- **16/16 compile units PASS, 16/16 tasks PASS**;
- **136 exercised boundary cases** = **95 declared boundary vectors** + 41
  boundary checks hard-coded inside the validator (do not read 136 as 136
  authored vectors);
- **3,566 seeded property cases**, **10,303 value assertions**, **172 schema
  assertions**;
- every per-task `(status, exercised, property, value_assertions)` tuple equals
  the frozen result; a clean-copy `--write-results` re-run was structurally
  identical to the frozen JSON except timestamps/elapsed seconds;
- `--check-only` (also the no-flag default) left the results file hash
  unchanged; `--write-results` is opt-in.

The validator now also compares the freeze file's task-record map to the task
JSON map and hashes all 13 freeze-file entries (see
[`validate_somac_v02.py:986`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/validate_somac_v02.py#L986));
those checks account for the schema assertion count rising from v0.1's 152 to
**172** and passed here.

Compile flags are the frozen strict set
([`validate_somac_v02.py:37`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/validate_somac_v02.py#L37)):
`-std=c99 -O2 -Wall -Wextra -Werror -pedantic -fPIC -shared
-fsanitize=undefined -fno-sanitize-recover=all`; all 16 units compiled with
zero stderr. (The shared-library flags are the validator's harness wrapper
around the protocol's fixed compile command.)

### Declared expectations are really asserted

- **Independent recomputation:** using fresh Python solvers written only from
  the 16 prompts (not the validator's `py_*` helpers), all **95/95** declared
  `expected` values agree, 0 mismatches (per task 5, 9, 6, 4, 8, 8, 6, 7, 7, 4,
  6, 5, 5, 5, 5, 5).
- **Mutation test:** for each of the 95 vectors I replaced its declared
  `expected` with a sentinel in an in-memory copy and called the frozen
  per-task check on the compiled unit; **95/95 raised** (no misses). This
  confirms the v0 blind spot stays closed for all 16 tasks, not just in code
  comments.
- Spot-check of declared domains on all vectors found no illegal input (e.g.
  all matrix-chain `dims` lengths are `n+1` with values in `[1,1000]`;
  schedule totals `<= INT64_MAX`; targets `±2^62`; unsigned endpoints present).

## 4. The replacement task `scr_matrix_chain_min_ops` — scrutiny

Task record: [`somac_v02_tasks.json:569`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_tasks.json#L569)
(prompt line 572; reference/oracle-A/oracle-B line 576–578; strategy/limits
579–580; 8 boundary vectors from line 581).

**Prompt.** It states: `1 <= n <= 64`; `dims` has `n + 1` positive signed
32-bit integers each in `[1,1000]`; matrix `i` has `dims[i]` rows and
`dims[i+1]` columns; a parenthesization determines the multiplication order;
a `p×q` result times a `q×r` matrix costs `p*q*r` scalar multiplications;
return the minimum total over all parenthesizations; `n == 1` returns 0; the
minimum fits in `int64_t`; compute in 64-bit; do not modify `dims`; no element
values are provided. This is a complete, self-contained domain/cost definition
and has no trace of the retired histogram wording (N-01 confirmed by removal:
no active prompt contains “histogram”).

**Ambiguity.** I found no residual ambiguity. Indexing is the normal C 0-based
reading implied by the `n+1`-entry dimension array and is fixed by the cost
formula and examples. The phrase “adjacent matrix dimensions are multiplied”
is slightly loose English for “adjacent matrices are multiplied”, but the very
next sentence gives the exact cost identity and the phrase “over all
parenthesizations”; this is not a contract ambiguity. `n == 1` is explicit
(the otherwise-vacuous empty product of costs would also give 0). Zero and
negative dimensions and `n == 0` are excluded by the preconditions.

**Overflow is not reachable.** For any legal input there are at most
`n−1 = 63` multiplications, each costing at most `1000^3 = 10^9`; every
parenthesization total, and hence every DP candidate, is at most
`63 * 10^9 = 63,000,000,000 < 2^63−1`. This is far below `INT64_MAX`, so
neither the product `p*q*r` (each factor cast to `int64_t` before multiplying)
nor the sum of two subchain costs plus it can overflow. Indices are bounded by
63 (`dp[0][63]`, `dims[64]` is the last of 65 entries); `i + length <= n`
never exceeds 64 in `size_t`; the fixed `dp[64][64]` / memo `[64][64]` tables
are exactly sufficient; recursion depth is at most 64. The boundary
`[1000]*65 → 63,000,000,000` satisfies the bound, and the DP result is the
minimum (not the maximum) of at-most-63e9 candidates. No in-domain UB.

**Three implementations.** Reference is bottom-up interval DP by chain length;
oracle A is the top-down recurrence with a `memo`/`seen` table; oracle B is the
same split recurrence with **no memoization**, i.e. exhaustive enumeration of
all recursive parenthesizations (Catalan many). They are three genuinely
different evaluation strategies and code paths, but all use the same standard
optimal-substructure recurrence; this is implementation diversity, not an
independent mathematical derivation (caveat C-01). Oracle B is only called for
`n <= 10` in the validator: boundary cases use `fns[:2]` when `n > 10`
([line 877](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/validate_somac_v02.py#L877)),
property cases guard with `if n <= 10` (line 888), and the two `n=64` extra
boundaries call only reference/oracle A. Its exponential cost is a declared
limit, not a defect.

**Independent stress (fresh, not the validator).** I compiled the task's own
reference/oracle source with the frozen strict C99+UBSan flags and drove it
from a fresh Python harness:

- 3,276 exhaustive small chains (`n = 1..6`, every dimension vector over
  `{1,2,3}`): 0 mismatches (reference, A, B);
- 1,200 random chains over the full `n = 1..64`, dims `1..1000` domain:
  0 mismatches (reference, A; B when `n <= 10`, also checked against a fresh
  brute parenthesization);
- 8 dimension patterns at `n=64` (all-1, all-1000, alternating 1/1000,
  cyclic 1000..997, arithmetic, 1..64, endcaps) and 30 extra `n=10` oracle-B
  cases: 0 mismatches;
- **4,514 cases total, 0 mismatches, no UBSan abort.** The observed largest
  minimum cost was 2,416,892,937 (random); the proven ceiling is 63e9.

All 8 declared matrix-chain boundary expectations were independently recomputed
(0, 4500, 18, 26000, 2001, 7, 63, 63000000000) and all agree. No new oracle,
reference, boundary, or overflow defect was found. This is finite evidence,
not a full-domain proof.

## 5. Old-bank overlap — independent rerun

Running the frozen [`somac_v02_overlap_check.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_overlap_check.py)
on a copy reproduced its report exactly except the `recorded_utc` timestamp.
I also independently counted the banks before running it:

| bank | records |
|---|---:|
| `succession_v0_tasks.json` | 48 |
| `succession_v01_tasks.json` | 96 |
| `succession_v02_tasks.json` | 136 |
| `cl02_fresh_tasks.json` | **40** |
| `cc_graph_fresh_tasks.json` | 40 |
| `somaboundary_v0_tasks.json` | 120 |
| `somawitness_v0_trial_tasks.json` | 5 |
| `somawitness_v0_1_trial_tasks.json` | 5 |
| `somasynth_v0_1_fresh_tasks.json` | 10 |
| `somasynth_v0_2_tasks.json` | 6 |
| **total** | **506 records / 391 distinct prompts** |

Result: exact prompt matches **0**, exact entry-symbol matches **0**,
source-review duplicate identities **0**, distinct **16/16**. Overall maximum
5-word prompt-shingle containment is 4.12% (`scr_lps_length` vs the old
whole-string palindrome check, the previously declared adjacency); mean of
per-task maxima is low. `scr_matrix_chain_min_ops` has 0.0 prompt containment,
0.0 token Jaccard at the top, and no nearest matrix task. My own keyword scans
of all 506 records for `matrix chain` / `parenthes*` / `triangul*` / `optimal`
found no matrix-chain/optimal-parenthesization task. I also computed 5-gram
containment of the new task's **code** (reference + both oracles) against every
stored old reference: maximum **0.0**. The blocked histogram
`cl02_fresh_dev_qs_03 / max_hist_rect_area_i64` is present exactly once in the
corpus and is absent from the active 16; the active prompts contain no
“histogram”.

For 15/16 tasks the source bodies and boundary vectors are record-identical to
the already-audited v0.1 tasks (only the matrix-chain task at index 6 was
replaced); the v0.1 audit found no other duplicate. I re-read the nearest old
neighbours for the 16 (e.g. old popcount64 vs cumulative popcount, old
primality boolean vs prime count, old sorted-merge vs interval union, old
subset-minimum-sum/rain-water vs target-sum counting); none is the same
problem identity. **16/16 semantic originality is plausible in the 10-bank
scope.** This is retrieval + hand review by a same-model reviewer, not a proof
of global novelty (caveat C-05/C-06).

## 6. Anchors and protocol

- The 4 positive anchors are **byte-identical** to the 4 screen-task v0.2
  reference solutions (floor_mod, merge, schedule, edit) and all source hashes
  match; all 4 negatives are byte-identical to the re-audited v0.1 set and are
  real one-line near-reference mutants, not stubs.
- I compiled the 4 negative anchors alone under the frozen strict C99+UBSan
  flags and reproduced their declared witnesses 4/4: floor_mod(−1,7)→5
  (expect 6); merge [[1,2],[2,3]]→[[1,2],[2,3]] (expect [[1,3]]);
  schedule [[0,1,5],[1,2,6]]→6 (expect 11); edit("a","a")→1 (expect 0).
- Anchor set / anchor-validation hashes match the freeze, and the positives
  are covered by the v0.2 validation rerun. Protocol §6's
  anchor/correctness conflict resolution (a valid counterexample against a
  positive anchor is `ANCHOR_DEFECT`, invalidating the seed; one locked 8/8
  round) is present; G4a/G4b are separately signed, G0 is tied to the exact
  ledger SHA-256, the strict compile command and single-wall-clock format are
  fixed, and the cheap-kill order/threshold (4 fixed ids, 20 min, ≥3/4) is
  unchanged. These are textual gates; none was exercised because there is no
  run.

## 7. G0 state and candidate-run check

**G0 remains STOP and is respected.** The frozen ledger hash is unchanged
(`a1cb7252…7798`); the ledger says no positive capability claim currently
passes its original gate and the expected one-shot answer is “none → STOP”.
The v0.2 design, protocol, manifest, freeze and validation results all say
“no candidate/model/GPU run”, `no capability claim`, `g0_state: STOP`. I found
no candidate-shaped artefact, harness output, blind map, or reviewer verdict
anywhere in the v0.2 tree; the only new files during the v0.2 interval are the
seed/authoring/validation/anchor/overlap artefacts and the two v0.2 journal
docs. The audit itself ran only local Python/C under `/tmp` and made no
candidate call.

## 8. Non-blocking observations / caveats

- **C-01 (oracle independence is implementation-level).** Matrix-chain's
  reference, oracle A and oracle B share the same optimal-substructure
  recurrence; A memoizes it and B enumerates it without memoization. That is
  three code paths, not three independent mathematical derivations.
  `oracle_strategy` says this honestly (“same split choices”); it does not
  claim proof-grade independence. Retained merge/schedule/edit oracles are
  carried from the re-audited v0.1 and remain materially improved, not
  proof-grade.
- **C-02 (stale v0.1 labels on the carried anchor files).**
  `somac_v02_anchor_set.json` still says `schema:
  somac-cleanroom-v0.1-anchor-set`, `version: 0.1.0` and
  `somac_v02_anchor_validation_results.json` still says
  `somac-cleanroom-v0.1-anchor-validation-results`; its `method` points at
  `somac_v01_validation_results.json`. Their content hashes and
  `tasks_sha256` are correct for v0.2 and the validation passes. Purely
  cosmetic version strings.
- **C-03 (stale v0.1 replacement metadata inside the v0.2 task JSON).**
  `audit_resolutions.overlap.replacements` still lists the now-retired
  `scr_histogram_max_rectangle`, and `retired_tasks_from_v0` still records it
  as the replacement for `scr_select_kth_smallest`
  ([`somac_v02_tasks.json:72`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_tasks.json#L72),
  [line 111](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_tasks.json#L111)).
  Those are historical v0.1 records; `retired_tasks_from_v01` and
  `v01_audit_resolutions` correctly retire it and name matrix-chain. No
  active task is affected. They should be read with the v0.2 overlay.
- **C-04 (copy-paste wording in the overlap markdown).** In
  `somac_v02_overlap_check.md` the five rows for schedule, edit, pow_mod,
  inversions and coin_change also say “none found (matrix-chain identity
  absent)”; that phrase applies only to matrix-chain. The JSON's per-task
  adjacent-id fields are correct (empty), and the sentence is harmless prose.
- **C-05 (overlap review is author-run + same-model).** The script's
  `semantic_review_verdict` is a hard-coded author judgement (DISTINCT unless
  the id is histogram), not a semantic classifier; it proves no novelty and
  covers only the ten named files. I repeated the lexical work and hand-read
  the neighbours; the 15 unchanged tasks rely on the prior v0.1 audit plus
  record-identity.
- **C-06 (standard-textbook identity, not global novelty).** Matrix-chain DP
  is a classic textbook algorithm. It is genuinely distinct from the ten-bank
  corpus and from the retired histogram, which is the relevant standard; no
  claim of novelty beyond that corpus is made.
- **C-07 (same-model audit).** Author, prior auditors and this audit all
  declare `deepseek-flash`. A model-independent panel is still required for
  any reopened claim; G1 bars `deepseek-flash` as the measured candidate.
  Same-model source review is not that panel.
- **C-08 (finite evidence).** 95 recomputed vectors, 136 boundary exercises,
  3,566 property cases, 10,303 assertions and my 4,514 matrix-chain cases are
  finite tests, not a full-domain proof; the Python checks share the author.

No C-01..C-08 is a correctness or identity blocker and no seed edit is needed
to address any of them.

## 9. Next action

1. **Record `SEED_AUDIT_PASS_WITH_CAVEATS` for v0.2; do not ask for another
   seed repair on this evidence.** Keep **G0 STOP** and do not call a
   candidate: no positive ledger claim passes its own gate, and this seed
   audit is not a run authorization.
2. Carry v0.2 forward as the current clean-room seed for pre-run gate work
   only. Any future candidate call still requires a fresh G0 one-shot check
   against the exact ledger hash, provider-verified G1 identity that is not
   `deepseek-flash`, signed G2/G3/G4a/G4b, and the pre-registered protocol.
   A model-independent reviewer panel is required for a reopened claim.
3. Do not edit the frozen v0.2 files. The §8 caveats are documentation only;
   if they are ever cleaned up, do it as a new version with a new
   nonce/hash/freeze, not in place.

## 10. Reproduction notes

All runs were in `/tmp/somac_v02_audit` and `/tmp/somac_v02_audit_clean`
copies; the original tree was only read. Scripts used (not part of the seed):
`independent_vectors.py` (95 fresh derivations), `mutation_test.py` (95-way
expected mutation), `stress_matrix_chain.py` (4,514-case matrix-chain stress),
`negative_anchor_check.py` (4 negative-anchor witnesses), the frozen overlap
script re-run, the frozen build script re-run, and hash-chain scripts. After
all work the originals were re-hashed: no mismatch. Machine companion:
[`SOMACLEANROOM_V0_2_AUDIT_2026-12-21.json`](SOMACLEANROOM_V0_2_AUDIT_2026-12-21.json).

**Verdict: `SEED_AUDIT_PASS_WITH_CAVEATS` — B-01 is repaired, no blocking
defect was found, validation and hashes reproduce, G0 STOP and no candidate
claim stand.**

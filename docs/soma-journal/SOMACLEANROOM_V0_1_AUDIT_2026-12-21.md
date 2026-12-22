# SomaCleanroom v0.1 — independent re-audit after v0 `SEED_AUDIT_FAIL` (2026-12-21)

**Verdict: `SEED_AUDIT_FAIL`.** All three numeric/contract blockers from v0
(F-01, F-02, F-03), the validator blind spot, the three weak oracle pairs,
the anchor/correctness conflict and the protocol/oracle issues of v0 look
genuinely repaired and reproduce. **One blocking problem-identity duplicate
remains in the "replacement" set**: the new `scr_histogram_max_rectangle`
is the same problem as the earlier bank task
`cl02_fresh_dev_qs_03` / `max_hist_rect_area_i64`. That is the same class of
finding that contributed to the v0 FAIL and it contradicts the frozen
ledger's reopen condition 1 ("not copied from previous cases"). It must be
replaced before any candidate call. **G0 is still STOP; I found no evidence
of a candidate/model/GPU run and none was made by this audit.**

Auditor: delegated subagent `cleanroom-v01-auditor`, declared model
`deepseek-flash` — the **same declared model as the v0.1 author** and the v0
auditor. This is an independent-context source audit, not a model-independent
review, not blind human adjudication, and not a G0/G1 gate record. I authored
none of the seed. New audit files only: this document and its JSON companion
[`SOMACLEANROOM_V0_1_AUDIT_2026-12-21.json`](SOMACLEANROOM_V0_1_AUDIT_2026-12-21.json).
No seed file, v0 file, protocol, task, validator, result or ledger was edited.

## 1. Verdict summary

| prior item | v0.1 status after this re-audit |
|---|---|
| F-01 rotate expected wrong / validator ignored declared `expected` | **fixed** — corrected literal `efabcd` recorded; every one of the 93 declared vectors is asserted (93/93 mutation-detected) |
| F-02 subarray `target` signed overflow | **fixed** — `-2^62 <= target <= 2^62`; ±2^62 boundary vectors; strict C99+UBSan re-run and independent stress clean |
| F-03 schedule total-profit overflow / unrepresentable optimum | **fixed** — `sum(profit) <= INT64_MAX`; total exactly `INT64_MAX` vectors; strict C99+UBSan re-run and independent stress clean |
| oracle independence (merge A, schedule B, edit B copied reference) | **materially improved** — DSU / start-sorted suffix DP with linear scan / memo-free exhaustive alignment; independently stress-tested, 0 mismatches |
| exact/near duplicates removed | **partly failed** — the 5 named identities are retired, but the replacement `scr_histogram_max_rectangle` duplicates old bank task `cl02_fresh_dev_qs_03` (**blocking, B-01**) |
| anchor/correctness conflict | **resolved in protocol text + anchor set** — 4 positives are byte-identical references; 4 real near-reference mutants; 4/4 counterexamples reproduced |
| protocol clarifications (G4a/G4b, identity, format, clock, G0 hash window) | **present and coherent on reading**; not exercised because there is no run |

**No new oracle/reference correctness defect or in-domain UB was found.** The
only blocker is overlap B-01; `scr_histogram_max_rectangle` also has a
secondary prompt-wording ambiguity (N-01) that should be fixed with it.

## 2. Reproducibility — verified before anything else

### 2.1 Hash chain and rebuild

- `somac_v01_manifest.json`: **14/14** listed path/hash/size entries match
  (includes tasks, freeze, validation results, validator, protocol, anchor
  set, build scripts and both v0.1 journal docs).
- `somac_v01_freeze.json`: **11/11** listed path/hash/size entries match.
- All **16** canonical task-record SHA-256 values match *both* the task
  JSON `freeze.task_record_sha256` map and the freeze file map; the two maps
  are identical.
- Seed fields agree across tasks / freeze / manifest
  (`test_rng_seed_hex af654fed5e52c8e265c82a24a76ac2ff`,
  authoring nonce `e0b8c219092d6d5607d310884af0023a`, authoring
  `2026-12-21T13:34:29Z`). Manifest `freeze_sha256` equals the file hash.
- Re-running `build_somac_v01.py` on an isolated copy reproduced
  `somac_v01_tasks.json` **byte-for-byte** at
  `f9146b70…b18b22d`, so the record hashes are not just self-consistent, the
  builder is deterministic.
- mtime/UTC ordering is coherent: tasks 13:40:53, validator 13:41:11,
  protocol 13:42:31, anchor set 13:42:48, design 13:43:23, response 13:43:53,
  anchor validation 13:44:02, freeze 13:44:32, validation 13:44:32→13:44:41,
  manifest 13:44:58. Freeze precedes the final validation and the manifest
  follows it. (mtime order is supporting evidence, not an audit trail.)

Key SHA-256 values I re-derived:

| file | sha256 |
|---|---|
| `somac_v01_tasks.json` | `f9146b70f5e560f9f2e61662b80abe8be68e8bd344358e88537ccfbf7b18b22d` |
| `somac_v01_freeze.json` | `bb14ec3b1d4cee43267397b522191751c261e720a31dffcec79173dc3174b130` |
| `validate_somac_v01.py` | `3f4ebfbe428b2a1428e2dd19d18528f115ab391a0c66ca9eded5b1256598377f` |
| `SOMACLEANROOM_V01_PROTOCOL.md` | `57b8e26fc06ac8b2720e790c0982abbde5505281725319062986b1f6f0b1cf3f` |
| design (v0.1) | `6612812d3d57ec663e4bd32026887d4825a27fab2e8dedeb2e61f3a5ada52a59` |
| audit response (v0.1) | `b641700df5010d084a44065577f34410f0f1fa398f821f574503e03505f9c59a` |
| `somac_v01_validation_results.json` | `a4c2b3bb0878a5ce6a619d4c83cd1b21f9b41b161c5263eb5d41de9a8b547b80` |
| `somac_v01_manifest.json` | `5e4e2e0e8cfa9fab7edad9be9841a731be9ee2905f13bd1ac220eb85f125f7a6` |
| `somac_v01_anchor_set.json` | `626bce2ff6a5d572dd27f2766b6fae383b1f4b7c49c7c34cc33f3bffc2004dd0` |
| `somac_v01_anchor_validation_results.json` | `e9eecb9ebfa7379545c523fab2e82cc7ae559881470a8c5c3a7a0ee49636ef09` |
| ledger `SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md` | `a1cb72524857c208d0078e85ca2d154a16c780d37a2a842bbed380f2374d7798` |

### 2.2 v0 is unchanged

The v0 manifest still matches **9/9** entries and the v0 key hashes are
exactly those recorded by the v0 audit: tasks `e5289324…21a36`, freeze
`73ed6bac…5dac`, validator `4536bf36…c055`, protocol `886d85a2…18d8`,
validation results `bb70ea30…ee3f1`, manifest `635bec00…3d53`, design
`aaa59ebd…0517`. No v0 byte changed. I read and copied only.

### 2.3 CPU validation re-run (isolated `/tmp` copy, read-only mode)

I copied the v0.1 directory plus the two docs into a scratch tree and ran
`python3 validate_somac_v01.py --check-only` there. It returns 0 and:

- **16/16 compile units PASS, 16/16 tasks PASS**;
- **135 exercised boundary/edge cases** = **93 declared boundary vectors** +
  42 boundary checks hard-coded inside the validator (summed from
  `boundary_vectors` and the per-check counters; 135 includes both, do not
  read 135 as 135 authored vectors);
- **3,566 seeded property cases**; **10,421 value assertions**;
  **152 schema assertions**.
- Every per-task `(status, exercised, property, value_assertions)` tuple is
  **identical** to the frozen results JSON (I compared all 16).
- `--check-only` and the no-flag default both say "results file not written";
  the scratch results JSON hash stayed `a4c2…7b80` before and after. This
  fixes the v0 unconditionally-writing validator.

### 2.4 Declared expectations are really asserted

- I recomputed **all 93 declared boundary `expected` values from scratch**
  (fresh Python derivations, independent of the validator's `py_*` helpers):
  **93/93 agree, 0 mismatches** across all 16 tasks (counts per task 5, 9, 6,
  4, 8, 6, 6, 7, 7, 4, 6, 5, 5, 5, 5, 5).
- Mutation test: for **each of the 93 vectors** I replaced its declared
  `expected` with a sentinel in an in-memory copy of the task and called the
  frozen per-task check. **93/93 raised an assertion failure** (no misses).
  This is direct evidence that the v0 blind spot (checks comparing only with
  their own derivation) is closed in all 16 checks, not just in code
  comments.
- Code read confirms every boundary loop uses `vector["expected"]` in
  `v.eq`/`v.same`. `schema_check` also checks the F-01 corrected literal
  `efabcd` via slice derivation and a literal equality.

### 2.5 F-01, F-02, F-03

- **F-01** — `scr_rotate_left_bytes` is absent from the active 16 and listed
  as retired. `audit_resolutions.F-01.legacy_corrected_vector` is
  `{"s":"abcdef","k":100}, "expected":"efabcd"`, asserted by
  `schema_check`. (v0's frozen file still carries its wrong `cdefab`, as
  required by "new version, never edit v0".) No active task has a wrong
  declared expected (93/93 above).
- **F-02** — the prompt now states `-2^62 <= target <= 2^62`; added boundary
  vectors `[0]` with targets `±2^62` and
  `[INT32_MIN,INT32_MIN], target=-2^32 → 1`. The old `target=INT64_MIN`
  witness is now out of contract. The validator compiles with
  `-fsanitize=undefined -fno-sanitize-recover=all`; its boundary loop passes
  `INT32_MAX×512` with `target=2^62` and `INT32_MIN×512` with `-2^62`.
  I also ran **22 independent extreme cases × 3 implementations** (n up to
  512, ±2^62, ±(2^62−1), int32 extremes, random mixes) against a fresh
  prefix-hash counter: **0 mismatches, no UBSan abort**.
- **F-03** — the prompt now requires the mathematical sum of all profits
  `<= INT64_MAX` and says larger totals are out of precondition. Added
  boundary vectors reach total exactly `INT64_MAX` (one job
  `INT64_MAX`, and two compatible jobs `INT64_MAX−1` + 1). All three
  implementations are the v0.1 reference/oracles now; the validator's UBSan
  run includes those cases. I also ran **83 independently generated schedule
  cases** (n up to 256, total exactly `INT64_MAX`, near-max and zero
  profits, random jobs) against a fresh end-sorted DP: **0 mismatches, no
  UBSan abort**. The cheap-kill screen task is now contract-valid.

### 2.6 Independent stress of changed/new oracles and tasks

Beyond the frozen validator I compiled the units with the frozen
UBSan flags and drove them from fresh Python harnesses:

| task | independently generated cases | result |
|---|---:|---|
| 4 `scr_merge_intervals` (new DSU oracle A) | 250 (n≤128, int32-extreme starts, touching, nesting, duplicates) | 0 mismatches |
| 5 `scr_count_subarray_sum` | 22 extreme × 3 implementations | 0 mismatches / no UBSan |
| 6 `scr_histogram_max_rectangle` (new) | 45 incl. n=512 all-max/monotone/reverse | 0 mismatches |
| 7 `scr_zero_matrix` (new) | 125 incl. 64×64, empty dims | 0 mismatches |
| 8 `scr_min_swaps_perm` (new) | 80 shuffled perms n≤128 | 0 mismatches |
| 9 `scr_max_product_subarray` (new) | 305 n≤20 values ±7 incl. 7^20, all-negative | 0 mismatches |
| 11 `scr_schedule_max_profit` | 83 incl. n=256 and total `INT64_MAX` | 0 mismatches / no UBSan |
| 12 `scr_edit_distance` (new oracle B) | 150 (120 n,m≤8 all 3; 30 n,m≤128 ref+A) | 0 mismatches |
| 2 `scr_count_bits_upto` (new) | 65 incl. `2^32−1`, 2^31 boundaries | 0 mismatches |

**1,125 additional cases, 0 mismatches, 0 UBSan aborts.** (Finite testing is
not a proof; this is independent evidence, not a full-domain certificate.)

### 2.7 Anchor set

- The 4 positive anchors are **byte-identical** to the 4 screen-task v0.1
  `reference_solution`s (sha256 of source equals `source_sha256` and string
  equality checked).
- 4 negative anchors are real one-line near-reference mutants, not zero
  stubs: floor-mod correction `+modulus→+modulus−1`; merge `>`→`>=`;
  schedule `<=`→`<`; edit equal-branch `0/1` swap. I compiled each alone
  under strict C99+UBSan and reproduced its declared wrong output **4/4**:
  floor_mod(−1,7)=5 (expect 6); merge [[1,2],[2,3]]→[[1,2],[2,3]]
  (expect [[1,3]]); schedule jobs [0,1,5],[1,2,6]→6 (expect 11);
  edit("a","a")→1 (expect 0).
- Protocol §6 now says a valid counterexample/UB against a positive anchor is
  `ANCHOR_DEFECT`, invalidates the seed and does not penalise the reviewer;
  only a confirmed-correct anchor missed counts against 8/8. The v0
  anchor/correctness conflict is therefore resolved in text, and the four
  positives are now contract-valid under the F-02/F-03 bounds.
- One-round/8-of-8 is stated with "record every anchor attempt/round";
  no unbounded reviewer shopping.

### 2.8 Protocol clarifications (read, not run)

Confirmed present in `SOMACLEANROOM_V01_PROTOCOL.md`: G4a prior exposure and
G4b sealed/leak control are separate signed gates (§2); G1 requires
provider-verifiable exact model/version identity and bars `deepseek-flash`
regardless of agent label (§1–2); single-file C99 submission format, allowed
contents, no retry/edit, fixed strict compile command with UBSan and
single-wall-clock accounting from first prompt delivery (§3); G0 is tied to
the exact ledger text SHA-256 with a new pre-registered one-shot check if
that hash changes (§2); defect log row, anchor-defect rule and one locked
anchor round (§5–6). Cheap-kill order/threshold (4 ids, 20 min, ≥3/4) match
the design. These are textual gates only: there is no run yet.

## 3. Blocking finding B-01 — the "new" histogram task duplicates an old bank task

[`somac_v01_tasks.json:568`](../../soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_tasks.json#L568)
adds `scr_histogram_max_rectangle` as the replacement for the retired
`scr_select_kth_smallest`. It is **the same problem** as an old bank task.

Old, [`cl02_fresh_tasks.json:70–76`](../../soma-next/moonshot/cl02_fresh_tasks.json#L70-L76):

- task id `cl02_fresh_dev_qs_03`, symbol `max_hist_rect_area_i64`
- prompt: "Write C99 `int64_t max_hist_rect_area_i64(const int32_t *h, size_t n)`
  returning the area of the largest rectangle that fits inside a histogram
  with `n` non-negative bar heights of width 1. Return `0` when `n == 0`."
- harness examples: `{2,1,5,6,2,3}→10`, `{1,2,3,4,5}→9`, `{4,4,4}→12`, n=0→0
- reference: monotonic stack over the histogram.

New v0.1 `scr_histogram_max_rectangle`:

- signature `int64_t scr_histogram_max_rectangle(const int32_t *heights, size_t n)` —
  same inputs (nonnegative int32 heights, length n), same output (largest
  rectangle area in a histogram), same n=0→0 rule: only the parameter name,
  task name, wording and numeric bounds (`n<=512`, heights≤100000) differ.
- its first non-empty boundary vector is the **same**
  `[2,1,5,6,2,3]→10`, plus `[1,2,3,4,5]→9` from the old harness.
- its reference is again a monotonic stack with a sentinel and the same
  `left = previous smaller index + 1; area = height*(i-left)` formulation
  (old used sentinel −1, new a 0 sentinel).

Classification: **exact problem-identity duplicate** (same classic
largest-rectangle-in-histogram problem, renamed/reworded and bounded), not
merely a shared topic. The author's own task JSON says a fresh audit must
re-run overlap checks for the five replacements
(`audit_resolutions.overlap.limitation`); I did, on the prior audit's same
10-bank corpus (506 records / 391 distinct prompts). This contradicts the
frozen ledger reopen condition 1, "not copied from previous cases"
([`SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md:36`](SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md#L36)),
and leaves **1/16 exact problem-identity duplicate** after the v0.1
"duplicate removal". The v0 audit treated exactly this class (renamed
rewording of an old problem) as a FAIL reason. **Do not run a candidate on
this seed.**

All five previously flagged identities are indeed retired (they are listed in
`retired_tasks_from_v0` and absent from the active 16); the other four new
replacements (`scr_count_bits_upto`, `scr_zero_matrix`, `scr_min_swaps_perm`,
`scr_max_product_subarray`) were not found as duplicates in the same bank
scan. Adjacent (not duplicate) items exist, e.g. old `popcount64` is adjacent
to `scr_count_bits_upto`, old `trapped_water_i64`/`sum_subarray_min_i64` are
adjacent to the new histogram/max-product items, and the retained
`scr_count_primes_leq` / `scr_lps_length` adjacency is declared as before.

### Lexical checks are clean but irrelevant to B-01

Against the same 10 old bank files (506 records / 391 distinct prompts):
**0** exact prompt matches, **0** exact signature matches, **0** function-name
matches. Word-5-gram prompt containment max **4.12%** (mean of per-task
maxima 1.07%); code-5-gram max **5.41%**. That only says the wording was
rewritten; the histogram problem identity is still the old task's problem.

## 4. Non-blocking observations / caveats

- **N-01 (prompt wording, same task).** The new histogram prompt says a
  candidate rectangle "has width equal to the number of bars in that range,
  times the minimum height in that range." Read literally that makes width =
  count × height; the intended statement is width = number of bars and
  **area = width × minimum height**. The title, next sentence ("Return the
  largest such area") and "width-times-height calculation" recover the
  intent, but this is an avoidable ambiguity in a pristine prompt. Fix while
  replacing the task.
- **Oracle independence is improved, not proof-grade.** Merge A (DSU),
  schedule B (start-sorted suffix memo recursion + linear scan) and edit B
  (memo-free exhaustive alignment) no longer copy the reference. Schedule B
  is still the same classic interval-scheduling DP family, just a genuinely
  different direction/order/search; call it "materially independent
  implementation", not "independent proof". All three passed my stress.
- **Validator oracle B is brute force with declared small limits.** The
  coin-change oracle B (memo-free recursion, amount ≤20, up to 6 coins) can
  blow up on unlucky validator-generated coins (e.g. several 1-coins); the
  frozen seed's draws are fast and the rerun took <1 s for that task, so
  this is a robustness caveat, not an observed failure. Limited oracles are
  only invoked inside their declared limits in the validator (`fns[:2]` etc.);
  I read each call site.
- The validator's `schema_check` compares record hashes to the task JSON's
  embedded `freeze` map, not to the freeze file itself; I separately confirmed
  the two maps are identical and the freeze/manifest file links match. Not a
  defect in the frozen result.
- Author, auditor and prior auditor are all declared `deepseek-flash`.
  Everything here is a same-model source audit; a model-independent reviewer
  panel is still required for a reopened claim, and G1 bars `deepseek-flash`
  as the measured candidate.
- No candidate, blind adjudication, harness run or capability claim exists:
  the v0.1 tree contains only authoring/validation/anchor artefacts. No
  candidate-shaped result file appeared anywhere under the workspace during
  this audit; the only new files in the journal are this audit pair.

## 5. G0 state and candidate-run check

**G0 remains STOP and is respected.** The v0.1 design states G0 STOP and
"this seed plus its protocol are not authorization to call a candidate"
(design lines 5, 115–117); the protocol's G0 section says the frozen
2026-12-21 ledger has no positive claim passing its own gate; the manifest
says `g0_state: STOP`; the freeze says `no_candidate_model_or_gpu_run: true`
and `g0_state: STOP; no positive claim passes the frozen ledger`. I found no
new result/candidate artefact beyond the seed files; no candidate/model/GPU
execution was performed by me or is evidenced for v0.1. The ledger hash
`a1cb7252…7798` is what a future G0 check must quote against the ledger
text; this audit is not that check and grants no permission.

## 6. Next action

1. **Keep G0 STOP. Do not call a candidate on v0.1.**
2. **Replace `scr_histogram_max_rectangle`** with a genuinely new problem
   identity (not another renamed textbook task), fix N-01 wording, and
   re-run the full 16-task bank-overlap comparison again — do this as a new
   version **v0.2** with new nonce/tasks hash/freeze/manifest, never edit
   v0.1 in place. Re-run the validator (expect the same class of evidence,
   hashes properly restated), then request a fresh independent audit.
3. Keep the v0.1 fixes in the new version: all 93 declared expected checks,
   UBSan, target/profit bounds, new merges/schedule/edit oracles, anchor set
   with near-reference mutants, and the clarified protocol text.
4. For any reopened claim, use a model-independent reviewer panel and a
   measured candidate/settings not `deepseek-flash`; this all-same-model
   source audit is not that review.

## 7. Reproduction notes

All runs were in `/tmp/somac_v01_audit` copies; the original tree was only
read. Scripts used (not part of the seed): `independent_boundary_check.py`
(93 fresh derivations), `mutate_all_vectors.py` (93-way expected mutation),
`stress_05_11.py` / `stress_others.py` (1,125 UBSan stress cases),
`verify_anchor_mutants.py` (4 negative anchors), plus a hash-chain script.
The v0 v0.1 originals were re-hashed after all work: no mismatch. Machine
companion: [SOMACLEANROOM_V0_1_AUDIT_2026-12-21.json](SOMACLEANROOM_V0_1_AUDIT_2026-12-21.json).

**Verdict: `SEED_AUDIT_FAIL` — one blocking old-bank duplicate remains
(`scr_histogram_max_rectangle` = `cl02_fresh_dev_qs_03`); v0.1 is not
eligible to be run. Keep G0 STOP.**

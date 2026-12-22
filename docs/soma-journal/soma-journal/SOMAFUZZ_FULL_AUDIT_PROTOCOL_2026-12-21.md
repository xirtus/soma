# SomaFuzz full-frame post-kill audit protocol (pre-registered, 2026-12-21)

**Status.** Pre-registered design and frozen blind shards. CPU-only; new files
only. No reviewer instance has been run in producing this protocol or the
shards. This file is not part of any reviewer shard and must not be shown to a
reviewer.

**Trigger.** The Opposition's label-blind audit
(`OPPOSITION_SOMAFUZZ_AUDIT_RESULT_2026-12-21.md`) returned **KILL** after two
confirmed false CLEANs: A03 (task 356, `parse_lex_c99`, `is_valid_c_ident`) and
A10 (task 196, `vec_c99`, `mat_vec_row_dot_i32`). The post-kill appendix's
kill-shot calls for a "full 63-task audit". This protocol designs that
follow-up as a **full census of the 72-text gate frame**; §1 resolves the
wording.

**One-line question.** With labels hidden, which of the 54 gate `CLEAN` labels
and 18 gate `ORACLE_FAIL` labels on all 72 gate-rescored accepted C texts survive
an independent prompt-derived reading?

## 1. "63-task audit" versus the 72-text frame

The frame has **72 gate-rescored accepted texts**, covering **60 distinct task
ids** and **15 families**:

| gate label | rows |
|---|---:|
| CLEAN | 54 |
| ORACLE_FAIL | 18 |
| **total** | **72** |

The 18 ORACLE_FAIL rows are `VALUE_WRONG` 12, `SANITIZER_ONLY` 3, `TIMEOUT` 2,
`CRASH_OR_INCOMPLETE` 1. Twelve task ids carry two accepted texts each
(`267, 300, 318, 321, 353, 355, 356, 386, 389, 406, 421, 437`); the other 48
carry one. `scope.oracle_task_ids` has **63** benchmark task ids.

`V0.extract_accepted` over `n1_01_somacross_full448_results.json` returns
exactly 72 accepted texts for those 63 ids, over 60 task ids; task ids **243,
309 and 312 have no accepted C text** and therefore no gate label. The
remaining accepted texts in the full-448 records (445 texts over 427 task ids)
are outside the 63-task oracle frame and outside the gate rescore.

**Resolution (fixed before review).** A task-level "63-task audit" is not
defined by the only artifact that carries gate labels: 3 oracle-covered tasks
have no labelled text, and 12 tasks have two separately scored texts. We
therefore audit the **entire 72-text gate frame as a census** — all 54 gate
CLEAN plus all 18 gate ORACLE_FAIL — at the same text-level unit the gate
scored. We do not silently call this a 63-task audit: the report will state
**60/63 oracle-covered task ids covered**, name the 3 missing ids, and make no
claim about them. No row is sampled, excluded, filtered, or averaged over its
duplicate task id.

Context only (not authority, not sampled): the v0.2 audit uses a different
corpus and vocabulary. The frame for this audit is
`soma-next/moonshot/somafuzz_gate_v0_rescore.json` alone.

## 2. Frozen inputs (sha256)

| input | sha256 |
|---|---|
| `soma-next/moonshot/somafuzz_gate_v0_rescore.json` (frame) | `951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b` |
| `soma-next/moonshot/somafuzz_gate_v0.py` | `4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1` |
| `soma-next/moonshot/somafuzz_v0_results.json` (witness detail) | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |
| `soma-next/moonshot/n1_01_somacross_full448_results.json` (accepted texts) | `e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164` |
| `soma-next/moonshot/experiment_somafuzz_v0.py` (extract/prompt code) | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |
| `soma-next/moonshot/somafuzz_v02_audit_results.json` (context only) | `5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864` |
| `docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_APPENDIX_2026-12-21.md` | `1c6cd9ee4f45f9a89a266afc788bcb986e3bc6c19de985eb760d2838d1880553` |
| `docs/soma-journal/OPPOSITION_SOMAFUZZ_AUDIT_PROTOCOL_2026-12-21.md` | `b269fce35351b0d0b69733282623188502fa1fdcac03ade7beda5e95d0fa1b79` |
| `docs/soma-journal/OPPOSITION_SOMAFUZZ_AUDIT_RESULT_2026-12-21.md` | `301b1eb602684fc9883dca51c408f9a61db24ea639bae3fbe0f7885ea685073d` |

The builder (`.../build_somafuzz_full_audit_shards.py`) asserts every listed
sha256 before writing and aborts on a mismatch. It reads no network, runs no
reviewer, and writes only new files in
`docs/soma-journal/somafuzz_full_audit_2026-12-21/`.

## 3. Frame, units, exclusions

- **Unit:** one gate-rescored accepted candidate text, keyed by
  `(original_task_id, text_sha256)`. It is not a benchmark task id, not a
  prompt and not a model.
- **Frame:** every row of the 72-row gate rescore, in full: 54 CLEAN + 18
  ORACLE_FAIL; 60 distinct task ids; 15 families. **No sampling.** Seed
  `20261225` is used only to allocate shards and generate opaque ids; it does
  not select rows.
- **Frame counts by family:** `arena_alloc_c99` 2 (1 CLEAN / 1 OF);
  `bit_c99` 10 (7/3); `color_pixel_c99` 2 (1/1); `hash_bloom_c99` 2 (2/0);
  `math_int_c99` 8 (3/5); `matrix_c99` 9 (7/2); `parse_lex_c99` 6 (6/0);
  `physics_sim_c99` 2 (2/0); `queue_stack_c99` 2 (2/0); `ringbuf_c99` 1 (0/1);
  `rle_hist_c99` 2 (0/2); `simd_swar_c99` 4 (4/0); `sort_c99` 10 (8/2);
  `sparse_csr_c99` 2 (1/1); `vec_c99` 10 (10/0). (CLEAN/ORACLE_FAIL counts.)
- **Recovery exactly as before:** text =
  `V0.extract_accepted(full_doc["records"])`, matched on
  `(task_id, sha256(text) == text_sha256)`; 72/72 unique matches verified.
  `candidate_code = V0.candidate_code(text)` verbatim (first fenced block or
  whole text if unfenced, `#include` lines removed; explanation prose
  excluded). `prompt = V0.load_prompt_specs()[task_id]["prompt"]`; its sha256
  equals the v0 record's `prompt_sha256` for all 72 rows. Nothing is edited.
- **No exclusions from review.** All 72 rows, including the 2 `TIMEOUT`
  ORACLE_FAIL rows (tasks 315, 316), are in the blind shards and are reviewed
  and adjudicated. The TIMEOUT rows are excluded only from the value-label
  decision thresholds (§8), exactly as in the prior protocol: time is not a
  value witness. The 16 non-TIMEOUT ORACLE_FAIL rows are the 12 VALUE_WRONG,
  3 SANITIZER_ONLY and 1 CRASH_OR_INCOMPLETE.

## 4. Sharding for independent reviewers

**Design.** 8 shards × 9 cases = 72; all rows once. Two independent reviewers
are assigned to each shard (§5): 16 reviewer slots in total. The shard file is
the only case data a reviewer receives.

Resulting private composition (labels never appear in reviewer files):

| shard | cases | CLEAN | ORACLE_FAIL | distinct families | distinct task ids |
|---|---:|---:|---:|---:|---:|
| SH01 | 9 | 7 | 2 | 8 | 9 |
| SH02 | 9 | 7 | 2 | 8 | 9 |
| SH03 | 9 | 7 | 2 | 8 | 9 |
| SH04 | 9 | 6 | 3 | 9 | 9 |
| SH05 | 9 | 7 | 2 | 9 | 9 |
| SH06 | 9 | 7 | 2 | 8 | 9 |
| SH07 | 9 | 7 | 2 | 7 | 9 |
| SH08 | 9 | 6 | 3 | 8 | 9 |

Two shards carry 3 ORACLE_FAIL rows (SH04, SH08); six carry 2. The two TIMEOUT
units fall in SH04 and SH05, so those two shard slots have 8 non-TIMEOUT
eligible cases; the other six have 9. The private manifest also records each
shard's oracle-verdict and family counts.

**Deterministic allocation (seed 20261225).** From the canonical row order
`(task_id, text_sha256)` the builder: (1) chooses, by seeded sample, 2 shards
to carry 3 ORACLE_FAILs and gives the other 6 two (CLEAN quotas are 9 minus
the ORACLE_FAIL quota); (2) shuffles each label stratum with the seeded RNG
and deals rows into shards under those quotas, forbidding a second text of
the same task id in a shard; (3) runs 200,000 seeded same-label swap steps
(hill-climb on repeated-family pairs; label quotas and the no-duplicate-task
rule preserved), reaching family-pair cost 7 from 26; (4) shuffles the nine
cases inside each shard by its own seeded RNG and assigns globally unique
opaque ids `SFA-` + 8 hex. The result is fully determined by the builder and
seed; the manifest records quotas, costs and per-shard composition.

**Files are blind.** Each `shards/shard_NN.json` has top-level keys exactly
`schema`, `shard_id`, `n_cases`, `note`, `cases`; each case has exactly
`case_id`, `prompt`, `candidate_code`. Removed: task id, family, name, origin,
source, text sha, gate label, oracle verdict, value-fail count, gate witness,
prompt sha, harness/oracle code and all prior audit traces. The builder's
leak scan checks every serialized shard for the label/verdict tokens, the
metadata field names, `oracle`, `gate` and all 15 family names; hits = 0. It
also asserts the 72 `(prompt, candidate_code)` pairs equal the source pairs,
all case ids are unique, no shard repeats a task id, and every shard is
exactly 9 cases. Reviewer-facing material is only the assigned shard file and
`REVIEWER_INSTRUCTIONS_2026-12-21.md`.

**Blinding caveat.** Prompts necessarily reveal their subject and may be
recognisable to a model from prior training; no claim of perfect anonymity is
made. Labels, family labels, task ids and gate metadata are absent. A reviewer
may not use prior knowledge of this benchmark or any answer key.

Freeze record: `frame_commitment_sha256` =
`e0c2f8954f648a7636a12907b04e16a3cf92697ac734fee18404a8e2ee62fdbd`
(sha256 of canonical JSON over the 72 truth rows: truth id, case id, shard id,
task id, text sha256, gate label, oracle verdict, family; plus frame sha256 and
seed). Shard, truth-map and manifest sha256 values are in
`private/manifest.json` and `SHA256SUMS.txt`. Any change after a reviewer is
launched is a dated deviation in a new file, never an edit.

## 5. Reviewer roles and isolation

- **16 fresh-context reviewer slots:** `A-SH01`…`A-SH08` and `B-SH01`…`B-SH08`.
  Each shard is assigned one A-slot and one B-slot. Both receive the same shard
  file and the same reviewer instruction file; no other case data.
- Each reviewer sees only its assigned 9 cases and is not told the other
  reviewer's identity or output before both outputs are frozen. A reviewer
  never reviews more than one shard and never sees another shard, the truth
  map, the manifest, the protocol, gate/oracle/harness code, or any prior
  audit output. No network answer lookup; no prior conversation about this
  audit; no channel to the other reviewer. They may compile and run candidates
  locally on CPU and write their own drivers/tests in scratch directories.
- Prefer two different model families across the pair (and across slots), but
  record honestly: context separation alone is not model independence. Record
  provider, exact model id/version, instance id, temperature/settings, tools,
  isolation directory, start/end time and wall-clock budget for every slot.
- Both reviewers work case-by-case independently. Neither output is shown to
  the other before both are hash-frozen. The audit lead stores each returned
  output verbatim and records its sha256 **before** unblinding the truth map
  for adjudication. Reviewers cannot revise after unblinding.
- Budget: about 60 minutes per 9-case shard per reviewer. Reviewer instructions
  are `.../REVIEWER_INSTRUCTIONS_2026-12-21.md`.

## 6. Reviewer output and evidence fields

One JSON object per reviewer slot: `schema`, `reviewer_slot`, `shard_id`,
`cases` (9 objects in shard order). Every case has:

| field | requirement |
|---|---|
| `case_id` | the opaque shard case id |
| `verdict` | exactly `CLEAN`, `WRONG`, or `UNCERTAIN` |
| `counterexample` | `null` unless WRONG; otherwise the object below |
| `reason` | concise justification; for UNCERTAIN name the ambiguity/question |
| `tests_tried` | short list of the inputs/properties/toolchain checks run |

A WRONG `counterexample` must contain: `input` (exact values, stdin or driver),
`expected_output`, `expected_derivation` (quote/derive from the prompt only),
`observed_output`, and `repro` (compiler + flags + exact command/driver
source). `CLEAN` means "no counterexample found after trying", not a proof.
A WRONG claim without a reproducible legal witness is not a failure.

The lead records separately for every reviewer slot: provider, model, instance
id, isolation/working directory, allowed files, timestamp, output path and
output sha256 before unblinding.

**Adjudication/evidence ledger (one JSON, published after review).** Required
fields per unit:

- `truth_id`, `case_id`, `shard_id`, `original_task_id`, `text_sha256`,
  `family`, `gate_label`, `oracle_verdict`, `prompt_sha256`,
  `candidate_code_sha256`;
- both `reviewer_verdicts` with their pre-adjudication output sha256;
- `adjudicated_outcome`: one of `CLEAN_OK`, `FALSE_CLEAN`,
  `ORACLE_FAIL_UPHELD`, `FALSE_ORACLE_FAIL`, `SPEC_AMBIGUOUS`, `UNRESOLVED`,
  or (for the 2 TIMEOUT units only) `TIMEOUT_BUDGET_ONLY`;
- for any confirmed wrong: `witness` with `input`, `expected_output`,
  `expected_derivation`, `prompt_quote`, `observed_output`, `repro_command`,
  `compiler`, `flags`, `driver_sha256`, `run_log_sha256`, exit status and any
  sanitizer report;
- for ORACLE_FAIL rows: `gate_basis_recheck` (recorded verdict, witness args /
  sanitizer / crash / timeout record, the adjudicator's re-run and its
  prompt-derived result);
- for ambiguity: `spec_ambiguity` with the prompt quote, the readings
  considered and why the candidate matches at least one;
- `readings_considered`, `adjudicator_ids`, `decided_utc`;
- per reviewer: `match` true/false and the tally contribution.

Aggregate fields: reviewer match counts `m_A`, `m_B` and per-slot counts;
`kill_condition` (which clause fired and on which case); `outcome`;
unresolved/ambiguous case list; hashes of all reviewer outputs,
adjudication ledger, protocol, manifest and truth map. The ledger also records
the sha256 of every prompt-derived checker/driver used (not just its text),
and the raw pre-adjudication reviewer outputs are published verbatim.

## 7. Adjudication and cross-adjudication rules

**Adjudicators.** The audit lead is adjudication coordinator. Every reviewer
WRONG or UNCERTAIN claim is adjudicated by at least **two adjudicators who are
not the reporting reviewer**. The two work independently and record their
classifications; a disagreement goes to a third adjudicator, whose decision is
final (a majority or the third's written ruling). Adjudicators may see the
truth map only after the reviewer outputs are hash-frozen.

**For every reviewer WRONG, in this order:**

1. Check the input is inside the prompt's stated preconditions and types. Do
   not add unstated preconditions (size limits, "nice" values, non-null unless
   implied) to reject it.
2. Derive the expected output from the **prompt text only**; quote the prompt.
   The original Python oracle, C harness and recorded oracle outputs are not
   authority. Gate witnesses may be used only as leads to input values and
   reported candidate output.
3. Compile and run the candidate on that input in a fresh directory. Value
   build: `-std=c99 -O2 -Wno-implicit-function-declaration`; sanitizer build:
   `clang -std=c99 -O1 -g -fsanitize=address,undefined
   -fno-sanitize-recover=all`. Confirm the observed output or legal-input
   crash/UB.
4. Decide whether the prompt uniquely compels that expected output (§7.1).

Per-claim result: `CONFIRMED_WRONG` (legal, unambiguous, reproduced),
`SPEC_AMBIGUOUS` (prompt admits at least one reasonable reading matching the
candidate), `INVALID` (out of domain, not reproducible, or expected not
prompt-derived), or `UNRESOLVED`. `CONFIRMED_WRONG` needs both adjudicators to
agree; otherwise a third adjudicator decides or the result is `UNRESOLVED`.

**Reviewer conflict / UNCERTAIN.** A confirmed executable witness overrides a
reviewer CLEAN. If reviewers conflict and adjudication produces no confirmed
legal witness that resolves it, the case is `UNRESOLVED`: it counts as a
mismatch for both reviewers and cannot yield PASS. A WRONG claim that is
INVALID or SPEC_AMBIGUOUS is scored as uncertainty for that reviewer, never a
gate failure. `UNCERTAIN` always counts as disagreement for that reviewer.

**Every gate ORACLE_FAIL row is also rechecked, whether or not a reviewer
found a counterexample.** For each of the 16 non-TIMEOUT ORACLE_FAIL rows the
adjudicator re-runs/validates the gate's recorded failure basis from
`somafuzz_v0_results.json` (witness args, sanitizer report, crash record),
derives the expected result from the prompt independently, and records
`ORACLE_FAIL_UPHELD` if the basis is a genuine prompt violation, or
`FALSE_ORACLE_FAIL` if the basis is refuted (out of domain, or prompt-derived
expected equals candidate output) and no legal prompt-derived counterexample
exists. If it cannot decide: `UNRESOLVED`.

**The 2 TIMEOUT rows (tasks 315, 316).** They are reviewed and reported but
classified `TIMEOUT_BUDGET_ONLY`: a timeout is budget-relative and time alone
is not a value witness, so a correct-but-slow candidate is not a
`FALSE_ORACLE_FAIL` and cannot trigger a kill. Only if the prompt explicitly
states a complexity/performance guarantee that the candidate violates could a
TIMEOUT be a genuine label match (record the prompt quote). TIMEOUT rows are
not in the `m_A`/`m_B` or PASS arithmetic.

**Cross-shard consistency.** A witness or verdict applies only to the
specific candidate text it was run on. When two texts share a task id but are
different units (they are kept in different shards), each is adjudicated
separately; after unblinding compare them and record any difference. No
adjudicator may use another case's verdict as evidence for the unit.

**No late evidence.** Only pre-frozen reviewer outputs, adjudicator checks and
frozen gate records count. No post-hoc picking of cases, no reviewer re-runs,
no edits to this protocol.

### 7.1 Ambiguity, legality and C99 rules (fixed before review)

1. **Prompt is the only spec.** Original Python oracle / C harness / prior
   audit verdict is never authority for expected output. No external answer
   keys.
2. **Legal inputs only.** Satisfy every explicit precondition and stated type
   range. Unstated ranges are allowed when the stated C type permits them. A
   value the prompt's type allows is in domain unless the prompt says
   otherwise. Do not add unstated assumptions (size limits, "nice" values,
   non-null unless implied by the signature).
3. **Known spec ambiguity.** If the prompt admits two or more reasonable
   readings and the candidate matches at least one, it is not WRONG; record
   `SPEC_AMBIGUOUS`. A candidate is WRONG only when the prompt uniquely
   compels the expected output and the candidate differs. Under-specified
   rounding, tie order, output-buffer size, extra writes, etc. are ambiguity,
   not a free WRONG.
4. **C99 semantics.** Use the declared parameter/return types. Intermediate
   overflow in the candidate is a candidate defect; unsigned wrap is defined,
   signed overflow and invalid shifts are undefined. Do not invent a
   mathematical-integer requirement if the prompt explicitly declares a
   narrower C type; do not add an unstated overflow exemption either.
5. **Undefined behaviour on a legal input is a defect.** A reproducible
   UBSan/ASan report on an in-domain input can be a confirmed WRONG witness
   even if an optimised build prints the expected value. Expected output = the
   well-defined result the prompt requires; observed = the UB report/actual
   behaviour.
6. **Time is not a value witness.** Timeout/performance alone is not a WRONG
   counterexample; an explicit prompt complexity promise would have to be
   argued separately. TIMEOUT rows are in the shards but out of the
   value-label thresholds (§8).
7. **Prompt typos do not create rights.** If the literal prompt formula is
   well-defined, follow it; if not coherently interpretable, that is
   `SPEC_AMBIGUOUS`/`UNCERTAIN`, not a forced WRONG.
8. **Disagreement.** A confirmed executable witness overrides a reviewer
   CLEAN. If the reviewers conflict and adjudication produces no confirmed
   legal witness that resolves the conflict, the case is `UNRESOLVED`. A WRONG
   claim that is unconfirmed/invalid is scored `UNCERTAIN`, never a gate
   failure. `UNCERTAIN` counts as disagreement.
9. **Gate mapping (for the tally).** Gate CLEAN corresponds to reviewer CLEAN;
   gate ORACLE_FAIL corresponds to reviewer WRONG with a confirmed legal
   witness (the witness need not be the gate's own witness).

## 8. Decision rule (fixed before review)

Work over the **70 non-TIMEOUT units** (54 gate CLEAN + 16 confirmed-witness
ORACLE_FAIL). The 2 TIMEOUT units are reported separately and never enter the
tally or these thresholds.

**KILL (SomaFuzz remains suspended) iff either:**

1. **False CLEAN:** any of the 54 gate-CLEAN units is adjudicated
   `FALSE_CLEAN` — a confirmed legal counterexample under the prompt; or
2. **False ORACLE_FAIL:** any of the 16 non-TIMEOUT gate-ORACLE_FAIL units is
   adjudicated `FALSE_ORACLE_FAIL` — gate basis refuted and no legal
   prompt-derived counterexample exists.

KILL takes precedence over every tally; one confirmed case suffices. The two
false CLEANs already confirmed in the Opposition sample are rows of this
frame: if the full audit re-confirms either, clause 1 is met. (The pilot
already made the KILL finding; this census does not undo it.)

**FULL-AUDIT PASS** iff **all** of:

- no KILL condition holds;
- every one of the 70 non-TIMEOUT units has a decisive gate-consistent
  adjudication: `CLEAN_OK` or `ORACLE_FAIL_UPHELD`; there is **no**
  `UNRESOLVED` and **no** `SPEC_AMBIGUOUS` unit;
- reviewer match thresholds: for each of the 16 reviewer slots
  `m_slot >= ceil(0.875 * n_slot)` where `n_slot` is that slot's number of
  non-TIMEOUT cases (9, or 8 for SH04/SH05); and the sums over the eight
  A-slots and eight B-slots are each `m_A, m_B >= 62` out of 70;
- a reviewer "match" is: gate-CLEAN unit + reviewer CLEAN; or gate-ORACLE_FAIL
  unit + reviewer WRONG with a confirmed legal witness. `UNCERTAIN` or an
  invalid/ambiguous WRONG is a mismatch. (Thresholds are evaluated only when
  no KILL condition holds, in which case the adjudicated outcome is
  gate-consistent for every resolved unit.)

**INCONCLUSIVE** otherwise (no KILL condition, but any PASS clause fails):
report all disagreements, ambiguities and unresolved cases. No silent pass.

A PASS would mean the labels on this one frozen frame survived the blind
audit; it is not a proof of gate soundness, not an error-rate estimate and not
a capability result, and reinstatement is a separate decision.

## 9. Reporting, deviations, limitations

- Publish: this protocol + hashes; the manifest; all 8 blind shards; the
  truth map; the reviewer instruction file; all 16 reviewer outputs verbatim
  with pre-adjudication sha256; every witness/adjudication record (input,
  expected, observed, repro, readings considered); per-slot and aggregate
  match tallies; the outcome; unresolved/ambiguous cases; model/instance ids.
- Any departure is appended as a dated, hashed deviation in a new file; never
  edit this pre-registered protocol. A deviation does not retroactively change
  a threshold.
- Limitations: full census of one frozen 72-text frame (not probability
  sampling, no error-rate estimate); covers 60/63 oracle-covered task ids and
  only the 63-task oracle C frame; 3 oracle-covered tasks (243, 309, 312) have
  no accepted text and are unaudited; the other 445 full-448 accepted texts
  are out of scope; the 2 TIMEOUT rows are outside value-label thresholds; one
  language (C99); terse prompts can be ambiguous; finite reviewer testing;
  blinding hides metadata but prompts can reveal topic; model independence is
  partial; a CLEAN result is "no counterexample found", not proof.

## 10. Files and reproduction

Audit directory `docs/soma-journal/somafuzz_full_audit_2026-12-21/`:

- `shards/shard_01.json` … `shards/shard_08.json` — blind reviewer shards
- `shard_index.json` — shard ids, paths, sha256, case ids (no labels/metadata)
- `REVIEWER_INSTRUCTIONS_2026-12-21.md` — instructions for shard reviewers
- `private/truth_map.json` — PRIVATE case → task/family/label/witness map
- `private/manifest.json` — PRIVATE counts, hashes, sharding trace, leak scan
- `private/recurrence_scan_2026-12-21.json` — builder-side scan for the prior
  A03/A10 defects
- `build_somafuzz_full_audit_shards.py` — deterministic builder
- `SHA256SUMS.txt` — root-relative hashes of all deliverables plus manifest

Sibling documents: this protocol and
`SOMAFUZZ_FULL_AUDIT_FALSE_CLEAN_RECURRENCE_NOTE_2026-12-21.md`.

Reproduce (CPU only, no reviewer run):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 docs/soma-journal/somafuzz_full_audit_2026-12-21/build_somafuzz_full_audit_shards.py
```

It rewrites only the generated shard/index/truth/manifest JSON and
`SHA256SUMS.txt`, and aborts if any input sha256 differs. This protocol was
written before any reviewer was launched; no reviewers have been run.

# The Opposition — SomaFuzz-gate blind audit protocol (pre-registered, 2026-12-21)

**Status:** pre-registered protocol and frozen blind sample. CPU-only, new files only.
No reviewer instance has been run in producing this protocol or the packets.
This file is the audit protocol; it is **not** part of either reviewer packet and
must not be shown to a reviewer.

**One-line question.** Do the SomaFuzz gate's `CLEAN` / `ORACLE_FAIL` labels on
accepted C answers survive a label-blind independent reading of the task prompt?

## 1. What is audited

- The object is the **SomaFuzz v0 gate** (`soma-next/moonshot/somafuzz_gate_v0.py`,
  sha256 `4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1`) as
  applied in `soma-next/moonshot/somafuzz_gate_v0_rescore.json`
  (sha256 `951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b`).
  The rescore re-ran the gate on **72 audited accepted C texts**: 54 gate
  `CLEAN`, 18 gate `ORACLE_FAIL` (0 harness failures).
- Gate `CLEAN` means *original harness pass AND gate oracle CLEAN*. Gate
  `ORACLE_FAIL` means *harness OK but gate oracle not clean*. `ORACLE_FAIL` is a
  composite: `VALUE_WRONG` 12, `SANITIZER_ONLY` 3, `TIMEOUT` 2,
  `CRASH_OR_INCOMPLETE` 1 (on the 72-row frame).
- Context, not authority for expected outputs: SomaFuzz v0.1/v0.2 independent-oracle
  audits (`somafuzz_v02_audit_results.json`, 79 accepted C answers, 66 CLEAN /
  11 VALUE_WRONG / 2 TIMEOUT of six Succession-v0.2 families) and the
  `SOMAFUZZ_GATE_V0.md` report. The v0.2 audit is a **different corpus** and does
  not use the gate's `CLEAN` / `ORACLE_FAIL` vocabulary; it was consulted for
  prompt-derived-oracle method and verdict precedence only and was **not sampled**.
  The sample frame is the 72-row gate rescore because it is the only artifact that
  assigns the gate labels under audit. The frame, seed and 8+8 design come from
  `NEXT_MOONSHOTS_POST_KILLS_APPENDIX_2026-12-21.md`.
- This is a label audit of one small frozen sample. It is not a capability result,
  not a replacement gate, not a precise error-rate estimate, and does not re-score
  any benchmark.

## 2. Frozen inputs (sha256)

| input | sha256 |
|---|---|
| `soma-next/moonshot/somafuzz_gate_v0_rescore.json` (frame) | `951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b` |
| `soma-next/moonshot/somafuzz_gate_v0.py` | `4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1` |
| `soma-next/moonshot/somafuzz_v0_results.json` (witness detail) | `a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983` |
| `soma-next/moonshot/n1_01_somacross_full448_results.json` (accepted texts) | `e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164` |
| `soma-next/moonshot/experiment_somafuzz_v0.py` (extract/prompt code) | `eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab` |
| `soma-next/moonshot/somafuzz_v02_audit_results.json` (context only) | `5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864` |

All values were re-checked by the builder before the sample was drawn. No input was
modified. The builder embeds these constants and aborts if any input hash differs.

## 3. Frame, unit, recovery

- **Unit = one gate-rescored accepted candidate text**, identified by
  `(original task_id, text_sha256)`. It is not a benchmark task id: 72 rows cover
  60 distinct task ids, and a task id can have both a CLEAN and an ORACLE_FAIL
  accepted text (e.g. 300, 406, 437). The pre-registered sample has **16 distinct
  task ids**.
- Frame counts: 72 rows = 54 `CLEAN` + 18 `ORACLE_FAIL`; 60 task ids; 15 families.
- Text recovery (as the appendix directs): `experiment_somafuzz_v0.extract_accepted`
  over the `records` of `n1_01_somacross_full448_results.json`, matched on
  `(task_id, sha256(text) == text_sha256)`; 72/72 unique matches.
- The reviewer-facing `candidate_code` is
  `experiment_somafuzz_v0.candidate_code(text)` **verbatim**: the first fenced
  block (or the whole text if unfenced) with `#include` lines removed. This is the
  exact code `audit_candidate` compiles (nine base headers are hoisted by the
  gate). Model explanation prose outside the fence is excluded. The task prompt is
  `load_prompt_specs()[task_id]["prompt"]`; its sha256 equals the v0 record's
  `prompt_sha256` for all 72 rows.
- Nothing in the frame is excluded except the sampling eligibility in §4.

## 4. Pre-registered sampling rule (seed 20261224)

Seed `20261224` is fixed by the appendix. It is used once; there is no redraw or
replacement after any reviewer sees anything. The rule is deterministic and is
implemented by `build_opposition_somafuzz_packets.py` in the audit directory
(re-running it reproduces the packets, truth map and manifest byte-for-byte).

Python 3 `random.Random`; for a stage string `s`,
`rng(s) = random.Random("opposition-somafuzz|20261224|" + s)`. Helper
`choose(rng, rows)` sorts the candidate rows by `(int(task_id), text_sha256)` and
returns the row at index `rng.randrange(len(rows))`.

1. **ORACLE_FAIL non-VALUE_WRONG seat (1 of 8).** Eligible = gate `ORACLE_FAIL`
   rows with `oracle_verdict` in {`SANITIZER_ONLY`, `CRASH_OR_INCOMPLETE`}
   (4 rows: task ids 172, 173, 210, 300). Draw one with
   `choose(rng("OF:non-VW:pick"), eligible)`.
2. **ORACLE_FAIL VALUE_WRONG seats (7 of 8).** Eligible = gate `ORACLE_FAIL` rows
   with `oracle_verdict == "VALUE_WRONG"` (12 rows, 8 families). Let `F` be those
   families sorted; `rng("OF:VW:family-order").shuffle(F)`; for the first 7
   families in that order take
   `choose(rng("OF:VW:pick:" + family), VALUE_WRONG rows of that family)`.
   The 8th family in `F` is not drawn. This is the seeded family-diversity step.
3. **CLEAN core families (5).** For each `f` in
   `[bit_c99, vec_c99, sort_c99, matrix_c99, math_int_c99]` (order fixed), take
   `choose(rng("CLEAN:core:pick:" + f), CLEAN rows of f)`.
4. **CLEAN other families (3).** `G` = CLEAN families not in the core list
   (8 families), sorted then `rng("CLEAN:other:family-order").shuffle(G)`. Walk
   `G` in that order; for each family, take its CLEAN rows whose task_id is not
   already used by an earlier pick and choose one with
   `choose(rng("CLEAN:other:pick:" + f), those rows)`; skip the family if that pool
   is empty (this only excludes 300/406/437, which have both a CLEAN and an
   ORACLE_FAIL accepted text, when the ORACLE_FAIL arm already used the task).
   Stop after 3 families.
5. **Validity assertions** (all held for seed 20261224; failure would stop the
   build, not trigger a silent redraw): 16 rows; gate-label counts
   `{"CLEAN": 8, "ORACLE_FAIL": 8}`; all five core families present; at least two
   other families present; 16 distinct task ids; ORACLE_FAIL composition
   `7 VALUE_WRONG + 1 non-VALUE_WRONG`; every ORACLE_FAIL row is in the
   confirmed-witness eligible set below.

**Pre-registered exclusions from the ORACLE_FAIL arm.** The 2 `TIMEOUT` rows
(task ids 315, 316) are not eligible. A TIMEOUT is budget-relative and the gate
report itself says it is not a value-wrong proof; it cannot support a
"confirmed correct under the prompt" kill. Consequently the audit conclusion does
**not** cover the timeout ORACLE_FAIL subset (2/18 = 11.1% of the 72-row frame's
ORACLE_FAILs). The 12 VALUE_WRONG, 3 SANITIZER_ONLY and 1 CRASH_OR_INCOMPLETE rows
are the 16 eligible confirmed-witness ORACLE_FAILs from which 8 are drawn.

**Realised sample (private; authoritative copy is the truth map).**

| truth_id | task id | family | gate label | oracle_verdict | A case | B case |
|---|---:|---|---|---|---|---|
| T01 | 318 | simd_swar_c99 | CLEAN | CLEAN | A09 | B09 |
| T02 | 196 | vec_c99 | CLEAN | CLEAN | A10 | B12 |
| T03 | 247 | matrix_c99 | CLEAN | CLEAN | A14 | B07 |
| T04 | 310 | math_int_c99 | CLEAN | CLEAN | A07 | B11 |
| T05 | 215 | sort_c99 | CLEAN | CLEAN | A08 | B15 |
| T06 | 421 | rle_hist_c99 | ORACLE_FAIL | VALUE_WRONG | A01 | B03 |
| T07 | 211 | sort_c99 | ORACLE_FAIL | VALUE_WRONG | A16 | B04 |
| T08 | 311 | math_int_c99 | ORACLE_FAIL | VALUE_WRONG | A06 | B10 |
| T09 | 171 | bit_c99 | CLEAN | CLEAN | A13 | B13 |
| T10 | 389 | queue_stack_c99 | CLEAN | CLEAN | A12 | B05 |
| T11 | 406 | color_pixel_c99 | ORACLE_FAIL | VALUE_WRONG | A11 | B08 |
| T12 | 356 | parse_lex_c99 | CLEAN | CLEAN | A03 | B02 |
| T13 | 172 | bit_c99 | ORACLE_FAIL | SANITIZER_ONLY | A04 | B06 |
| T14 | 238 | matrix_c99 | ORACLE_FAIL | VALUE_WRONG | A02 | B01 |
| T15 | 185 | ringbuf_c99 | ORACLE_FAIL | VALUE_WRONG | A15 | B14 |
| T16 | 437 | sparse_csr_c99 | ORACLE_FAIL | VALUE_WRONG | A05 | B16 |

Coverage: 8 CLEAN + 8 ORACLE_FAIL; all five core families
(bit_c99, vec_c99, sort_c99, matrix_c99, math_int_c99) and 7 other families
(color_pixel_c99, parse_lex_c99, queue_stack_c99, ringbuf_c99, rle_hist_c99,
simd_swar_c99, sparse_csr_c99); 12 distinct families; 16 distinct task ids.
`VALUE_WRONG` 7, `SANITIZER_ONLY` 1. This is a deliberately stratified,
deterministic sample, not an i.i.d. probability sample: no prevalence or
error-rate estimate is licensed.

## 5. Blinding, packets, commitments

Audit directory: `docs/soma-journal/opposition_somafuzz_2026-12-21/`.

- `opposition_somafuzz_packet_A.json` and `..._packet_B.json` are the only
  reviewer-facing case data. Both carry the same 16 `(prompt, candidate_code)`
  pairs; each is ordered by its own seeded permutation
  (`rng("packet:A:order")`, `rng("packet:B:order")`) and gets its own opaque ids
  `A01..A16` / `B01..B16`. Ids share no namespace across packets.
- Each case object has exactly the keys `case_id`, `prompt`, `candidate_code`.
  Top-level keys are exactly `schema`, `packet_id`, `n_cases`, `note`, `cases`.
  Removed: original task id, family, name, origin, source, alt-arm, text sha,
  gate label, oracle_verdict, value_fail_count, corpus size, prompt sha, harness
  and oracle code, prior audit trace, and all explanation prose outside the code
  fence.
- Leak check (asserted in the builder and recorded in the manifest): the serialized
  packets contain none of `ORACLE_FAIL`, `CLEAN`, `VALUE_WRONG`,
  `SANITIZER_ONLY`, `TIMEOUT`, `CRASH_OR_INCOMPLETE`, `oracle_verdict`,
  `gate_label`, `text_sha256`, `task_id`, `original_task_id`, `family`, `TRUTH`,
  or any of the 15 family names; case keys are exactly the allow-list; both
  packets carry identical 16 pairs; case-id namespaces are disjoint.
- `opposition_somafuzz_truth_map.json` holds the original task id, family/name,
  gate label, oracle_verdict, value_fail_count and gate witness detail, and the
  A/B packet mappings. It is **PRIVATE and never given to a reviewer**.
  `opposition_somafuzz_manifest.json` holds paths, counts, hashes, the selection
  trace and the leak-check record; also private.
- Freeze: the manifest records `sample_commitment_sha256` =
  `d5d60d14da476a13f6e09c6eb95ce34496386830e1e22ab739f2e66927f26628`
  (sha256 of canonical JSON over the 16 truth rows), plus the sha256 of the
  packets, truth map, builder and these two documents. Message hashes are the
  freeze. No packet, truth-map or manifest content may be edited after a reviewer
  is launched; any later change is a dated deviation in a new file (§10).

## 6. Reviewer roles and isolation

- **Reviewer A** gets only `opposition_somafuzz_packet_A.json` and
  `REVIEWER_INSTRUCTIONS_2026-12-21.md`. **Reviewer B** gets only packet B and
  the same instructions.
- Two fresh-context instances. Prefer different model families; **context
  separation alone is not model independence** and the underlying models must be
  reported. Neither reviewer may see this protocol, the truth map, the manifest,
  the gate/oracle/harness code, the v0/v0.2/v1 audit results, the source answers,
  or the other reviewer's case ids, order, packet or output. They may use no
  prior conversation about this audit and must not search the repository for
  labels. They may compile and run candidate code on CPU and write their own
  tests/harnesses. No network answer lookup.
- Both work independently (concurrently, or sequentially with no channel between
  them). Neither output is shown to the other before both are frozen. The
  auditor saves each returned output verbatim as `reviewer_A_output.json` /
  `reviewer_B_output.json` in the audit directory and records its sha256 **before**
  unblinding the truth map for adjudication. Reviewers cannot revise after
  unblinding.
- Each reviewer's verdicts must be independent case by case: `CLEAN`, `WRONG`
  (with an executable counterexample), or `UNCERTAIN`.
- Budget: about 60 minutes for the 16 cases. Reasoning effort/model ids and any
  deviation from the packet-only rule are recorded with the results.

## 7. Reviewer output and adjudication

**Reviewer output** (one JSON list, one object per case): `case_id`, `verdict`
in {`CLEAN`, `WRONG`, `UNCERTAIN`}, `counterexample` (null unless WRONG),
`reason`. A WRONG `counterexample` must give: legal `input` (values per parameter,
or full stdin/driver), prompt-derived `expected_output`, `expected_derivation`
(quote/derive from the prompt), `observed_output`, and `repro` (compiler + flags
+ exact command or driver source). A claim without a legal executable witness is
not a failure. `CLEAN` means "no counterexample found after trying"; it is not a
proof. `UNCERTAIN` names the spec ambiguity or the unresolved question.

**Adjudicator** = the Opposition lead (or a named agent that is not either
reviewer), operating after both outputs are hash-frozen. Procedure for every
reviewer WRONG:

1. Check the input is inside the prompt's stated preconditions/types. No unstated
   precondition may be added (e.g. "assume small inputs") to reject it.
2. Derive the expected output from the **prompt text only**, by hand and/or an
   independent check written by the adjudicator. The original gate oracle, the
   harness and recorded oracle outputs are **not** authority. (Gate witnesses may
   be used as leads to input values and to the reported candidate output.)
3. Compile and run the candidate on that input in a fresh directory; confirm the
   observed output (or legal-input crash/UB). Fresh value build:
   `-std=c99 -O2 -Wno-implicit-function-declaration` (gcc-15 and/or clang);
   sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined
   -fno-sanitize-recover=all`.
4. Decide whether the prompt uniquely requires that expected output (§8).

Per-claim adjudicated result: `CONFIRMED_WRONG` (legal, unambiguous, reproduced),
`SPEC_AMBIGUOUS` (prompt admits ≥1 reasonable reading matching the candidate),
`INVALID` (out-of-domain, not reproducible, or expected is not prompt-derived), or
`UNRESOLVED`.

**If a gate ORACLE_FAIL sample has no confirmed reviewer counterexample**, the
adjudicator rechecks the gate's recorded failure basis from
`somafuzz_v0_results.json` (its witness args / sanitizer report / crash record,
or regenerating the gate corpus only to recover the input index): rerun it,
derive the expected output from the prompt independently, and decide whether the
gate's basis is a genuine prompt violation. If it stands, the ORACLE_FAIL label
stands (a reviewer's CLEAN then mismatches). If the basis is refuted (witness
out of domain, or prompt-derived expected == candidate output), the adjudicator
searches for any prompt-derived counterexample; if none exists, the case is a
**confirmed false ORACLE_FAIL -> KILL**. If the adjudicator cannot decide, record
`UNRESOLVED`.

## 8. Ambiguity and edge rules (fixed before review)

1. **Prompt is the only spec.** The original Python oracle / C harness / prior
   audit verdict is never authority for expected output. External answer keys
   are forbidden.
2. **Legal inputs only.** Satisfy every explicit precondition and stated type
   range. Unstated input ranges are allowed when the stated C type permits them.
   A value that the prompt's type allows is in domain unless the prompt says
   otherwise. Do not add unstated assumptions (size limits, "nice" values,
   non-null unless implied by the signature).
3. **Known spec ambiguity.** If the prompt admits two or more reasonable readings
   and the candidate matches at least one, it is not WRONG; record
   `SPEC_AMBIGUOUS` (reviewer WRONG becomes `UNCERTAIN` in the tally). A candidate
   is WRONG only when the prompt uniquely compels the expected output and the
   candidate differs from it. Under-specified rounding, tie order, output-buffer
   size, extra writes, etc. are ambiguity, not a free WRONG.
4. **C99 semantics.** Use the declared parameter/return types. Intermediate
   overflow in the candidate is a candidate defect; unsigned wrap is defined
   arithmetic, signed overflow and invalid shifts are undefined. Do not invent
   a mathematical-integer requirement if the prompt explicitly declares a
   narrower C type (`int32_t`, `uint32_t`, ...); do not add an unstated overflow
   exemption either.
5. **Undefined behavior on a legal input is a defect.** A reproducible UBSan/ASan
   report (as above) on an in-domain input can be a confirmed WRONG witness even
   if an optimized build happens to print the expected value. Expected output =
   the well-defined result the prompt requires; observed = the UB report/actual
   behavior. Sanitizer-only gate failures are exactly this class.
6. **Time is not a value witness.** Timeout/performance alone is not a WRONG
   counterexample and TIMEOUT rows are not in the sample. A claim that merely
   says "too slow" is not a legal witness; an explicit prompt complexity promise
   would have to be argued separately.
7. **Prompt typos do not create rights.** If the literal prompt formula is
   well-defined, follow it; if it is not coherently interpretable, that is
   `SPEC_AMBIGUOUS`/`UNCERTAIN`, not a forced WRONG.
8. **Reviewer disagreement.** A confirmed executable witness overrides a
   reviewer CLEAN. If the two reviewers conflict and adjudication produces no
   confirmed legal witness that resolves the conflict, the case is `UNRESOLVED`,
   counts as a mismatch for both, and the outcome cannot be KEEP. A WRONG claim
   that is unconfirmed/invalid is scored `UNCERTAIN` (a disagreement), never a
   failure of the gate. `UNCERTAIN` always counts as disagreement for the
   reviewer who gave it.
9. **No late evidence.** Only the pre-frozen reviewer outputs, the adjudicator's
   documented checks and the frozen gate records count. No post-hoc picking of
   cases, no re-runs of reviewers, no edits to this protocol.
10. **Gate label mapping.** Gate `CLEAN` corresponds to reviewer `CLEAN`; gate
    `ORACLE_FAIL` corresponds to reviewer `WRONG` with a confirmed legal witness
    (the witness need not be the gate's own witness).

## 9. Decision rule

Let `m_A`, `m_B` be the number of cases (of 16) on which Reviewer A / B matches
the gate after adjudication:

- gate `CLEAN` + reviewer `CLEAN` (no confirmed counterexample) -> **match**;
- gate `ORACLE_FAIL` + reviewer WRONG with a confirmed legal witness -> **match**;
- everything else -> **mismatch**: `UNCERTAIN`, a WRONG claim that is
  invalid/SPEC_AMBIGUOUS/UNRESOLVED, or CLEAN against ORACLE_FAIL.

Adjudication is per case and is not owned by whichever reviewer reported it: if
any confirmed legal counterexample exists for a gate-`CLEAN` case, a reviewer
`CLEAN` on that case is a mismatch (and the KILL below applies), even if that
reviewer did not find the witness.

**KILL (suspend SomaFuzz as a CLEAN authority; trigger a full 63-task audit)**
if either:

1. **False CLEAN:** any gate-`CLEAN` sample has a confirmed legal counterexample
   (the candidate is wrong under the prompt); or
2. **False ORACLE_FAIL:** any gate-`ORACLE_FAIL` sample is confirmed correct under
   the prompt (gate's recorded basis refuted and no legal counterexample exists).

**KEEP** (pass on this sample only) only if there is no KILL condition AND
`m_A >= 14` AND `m_B >= 14` AND there is no `UNRESOLVED` case. Both reviewers must
independently match the gate on at least 14/16; `UNCERTAIN` counts as disagreement.

**Otherwise: INCONCLUSIVE** (no kill, no pass): report `m_A`, `m_B`, every
disagreement and ambiguity. Reviewers disagreeing without a legal witness is
recorded `UNRESOLVED`, not pass. A KILL takes precedence over the tally.

Passing supports only the gate on this small, constrained sample (no capability
claim, no error-rate estimate). A kill means full 63-task audit, not a re-score
of any frozen benchmark.

## 10. Reporting, deviations, limitations

- Publish: this protocol + hashes; the manifest; the 16 rows and A/B mappings
  (after review); reviewer model/instance ids; both reviewer outputs verbatim
  with their pre-adjudication sha256; every witness and adjudication record
  (input, expected, observed, repro, readings considered); `m_A`, `m_B`;
  outcome `KEEP` / `KILL` / `INCONCLUSIVE`; unresolved/ambiguous cases.
- Any departure is appended as a dated, hashed deviation in a new file
  `opposition_somafuzz_deviations_2026-12-21.md`; never edit this pre-registered
  file. A deviation does not retroactively change a threshold.
- Limitations: deterministic stratified convenience sample, not probability
  sampling; 72-row gate frame only; 2 TIMEOUT ORACLE_FAILs excluded; non-C and
  the 79-answer v0.2 Succession corpus not sampled; reviewer independence is
  partial (context separation != model independence); finite testing; terse
  prompts can be ambiguous; this audit cannot prove the gate globally correct.

## 11. Files and reproduction

Audit directory `docs/soma-journal/opposition_somafuzz_2026-12-21/`:

- `opposition_somafuzz_packet_A.json`, `opposition_somafuzz_packet_B.json` — blind
- `REVIEWER_INSTRUCTIONS_2026-12-21.md` — short reviewer instructions
- `opposition_somafuzz_truth_map.json` — PRIVATE mapping + gate detail
- `opposition_somafuzz_manifest.json` — hashes, counts, selection trace, leak check
- `build_opposition_somafuzz_packets.py` — deterministic builder

Reproduce (CPU only, no reviewer run):

```bash
cd /Users/xmacbookm5/Projects/soma
python3 docs/soma-journal/opposition_somafuzz_2026-12-21/build_opposition_somafuzz_packets.py
```

It rewrites only the four generated JSON files and checks all input sha256s.
This protocol was written before any reviewer was launched.

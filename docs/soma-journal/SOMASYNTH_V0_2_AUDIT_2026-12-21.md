# SomaSynth v0.2 REPAIR — independent audit (2026-12-21, CPU)

**Verdict: CONFIRMED_WITH_CAVEATS for the sealed 6/6 gate and its reproduction; FAIL for the substantive "non-answer-revealing contract" repair.**

The sealed outcome reproduces exactly: **6/6 `SYNTHESIZED_CBMC_VERIFIED`**, validation ok, transcription
control 0 accepted. All hashes, counts and receipts check out. **But the contracts remain semantically
answer-revealing.** An independent audit probe wrote one loop-free body per task directly from the
frozen `__CPROVER_ensures` text (no sketch family, no CEGIS, no Z3), and the same frozen CBMC scorer
returned **6/6 ACCEPTED, 0 failed properties**, with **6/6 boundary PASS (469 vectors)**. Every probe
body differs from every sketch-family emission and from the reference body. The v0.1 audit's
operational test — "can the contract alone be transcribed into a passing body?" — is therefore still
a 6/6 attack. The v0.2 repair removed only the v0.1 literal `return_value == <answer RHS>` syntax.

No existing file was modified and no GPU was used. The reproduction ran on hash-identical copies in
`/tmp/somasynth_v02_audit/`. New files: this memo and
[the evidence JSON](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMASYNTH_V0_2_AUDIT_2026-12-21.json).

## 1. Deterministic reproduction

I copied the six v0.2 artifacts plus the frozen scorer to `/tmp/somasynth_v02_audit/`, then ran
`--validate`, `--control`, and `--run` (using the freshly reproduced validation receipt). Decision-
relevant fields match the sealed JSON exactly; the only differences are wall-clock fields and temp
path strings.

- **Run:** 6/6 `SYNTHESIZED_CBMC_VERIFIED`, `gate_met=true`, `decision=REPAIR_FEASIBLE`, seed
  20261223, budget 600 s/task. Rerun wall was **2.74 s** and, with the freshly reproduced validation receipt, **2.85 s** vs sealed
  **3.82 s**; last-run synthesis sum 0.230 s vs 0.348 s; CBMC sum 0.281 s vs 0.357 s. Timing noise only.
- **Counts (sealed, recomputed):** **19 Z3 checks = 13 SAT + 6 UNSAT + 0 unknown**, **12
  counterexamples fed back**, **228 CBMC properties / 0 failed**, 6/6 ACCEPTED, **469 boundary
  vectors** = 85 named + 384 random, 6/6 PASS. `cbmc.steps` all rc 0, not timed out.
- **Per task (sealed):** V01 3 props, 82 vectors; V02 3, 80; V03 3, 80; V04 208, 78; V05 3, 75;
  V06 8, 74. Z3 calls 13,1,1,2,1,1. All `contract_source=candidate_verbatim`.
- **Validation reproduced:** 6/6 reference ACCEPTED, 6/6 oracle boundary PASS, 6/6 trivial mutant
  REJECTED (and its boundary FAIL), `validation_ok=true`.
- **Control reproduced:** 5 candidates from 2 tasks, 0 accepted (same five bodies, same verdicts).
- Every `prefix_sha256`, `candidate_body_sha256` and `candidate_source_sha256` recomputes. The aggregates
  above are recomputed from the records, not copied summary values. The full record-level comparison
  (only timing/temp-path diffs) is recorded in the audit JSON.

Two accounting details inherited from v0.1: `manual_per_input_patches=0` is **hardcoded**
([script:1040,1087](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_2.py#L1040));
`cegis()` never reads the seed — seed 20261223 is used only for the boundary RNG
([script:194](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_2.py#L194));
determinism is candidate enumeration order. `contract_source_check=="prefix_verbatim"` is a tautology
built from the same prefix string. The "independent Python oracle" contains full answer
implementations for all six tasks ([script:118–147](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somasynth_v0_2.py#L118-L147)).
The synthesis path does not read `reference_body` (only validation and a post-hoc comparison do).

## 2. Hashes and receipts

All six design-note hashes match the real files (I recomputed them): tasks
`f9a3a7ec…c2fb3`, amended script `9366a7ff…1b33b`, protocol `af22e5dd…029e`, validation
`291d1752…a89a`, control `bfa9f141…80fc`, results `0c309daa…1d2b` (full values in the JSON). The
protocol's tasks/script/scorer hashes, the result's protocol/validation/control hashes, and all
validation/control tasks+script hashes also match. The frozen SomaWitness scorer is unchanged
(`5527ee79…141b`).

**The amendment is exactly the six shim macro lines.** Reverting only the six variadic
`__CPROVER_*` macros in the current script to single-argument `(x)` yields sha256
`7138140c8dfaba4de005f45a62275df6b1cc2f6b490cee7ffd625b51b4bcc300`, exactly the recorded
`script_sha256_before`. Running the reconstructed old script's `--validate` reproduces the described
pre-fix state: references 6/6 ACCEPTED, **boundary 5/6 (V04 `COMPILE_ERROR`)**, mutants 6/6 CBMC
REJECTED, `validation_ok=false`. `MACRO_SHIM` is used only by the boundary harness; the CBMC scorer
builds from the official prefix directly. So the edit was validation-only and did not change the
synthesis/Z3/CBMC claim. **Strict preregistration caveat:** a post-seal script edit did occur 24 s
after the seal, and the failed first validation receipt was overwritten and not retained; do not call
the sealed artifacts "untouched after seal".

## 3. Timeline: sealed before validation/control/synthesis, no pre-seal smoke

File birth times (UTC; APFS `st_birthtime`) agree with the recorded chronology:

| UTC | evidence |
|---|---|
| 10:20:04.349 | tasks file born (but its `created_utc` field says 10:15:00 — metadata is not the real time) |
| 10:20:07–10:20:10 | leftover `…/T/v02_refcheck_2sak77k_` with V01–V06 `.c/.gb` only; every `.c` is exactly prefix + **reference_body** + suffix. This is the disclosed authoring CBMC contract check, not a synthesis smoke |
| **10:22:00.948816** | protocol `sealed_utc`/`created_utc`; file birth 10:22:00.950295 |
| 10:22:09.515569 | first post-seal validation receipt born (then overwritten) |
| 10:22:21.074 | script mtime (shim fix); protocol amendment utc 10:22:24.901 (mtime .902) |
| 10:22:32.045 | final validation created; 10:22:36.218 control file born (consistent with the disclosed standalone `--control`) |
| 10:22:42.850 → .973 | control created by `--run`, results created 10:22:42.855, results file born 10:22:42.973 |
| 10:23:12 | design note born |

So the seal predates validation, control and synthesis; the only pre-seal v0.2 execution trace is the
disclosed reference-body CBMC check. I found no pre-seal CEGIS/validation/control artifact, and the
amendment preceded the control/results artifacts. This supports the "no smoke" claim (one cannot prove
a negative, but no contrary trace exists). The first validation was genuinely post-seal; the old
script reconstruction explains its failure. The `tasks.created_utc` field is fictional metadata, as in
v0.1 — use hashes/birth times.

## 4. The six contracts are answer-revealing in the v0.1 operational sense

**Literal syntax claim: true.** No ensures clause is a bare `__CPROVER_return_value == <complete
answer expression>`. V03 has a boolean equivalence `(rv==1) == (x!=0 && exists k…)`; V06 has a
membership disjunction `rv==a || rv==b || rv==c` plus three lower bounds; V01/V02 are inequalities;
V04 is pointer sortedness + six old-value permutations; V05 is a `forall` byte relation. So the
v0.1 RHS-copy attack is gone.

**Semantic claim: false.** All six clauses completely and uniquely determine the result, and each
yields a short loop-free body by one direct transcription step. I wrote these from the ensures text
(not from any sketch family), scored with the frozen `score_one` and the same boundary harness:

| id | one-line derivation from the ensures (audit body, abridged) | CBMC | boundary |
|---|---|---|---|
| V01 | `y=x+7u; return y-(y%8u);` — the unique multiple of 8 in [x,x+7] | ACCEPTED 3/3 | PASS 82 |
| V02 | `s=(uint64)a+b; return (uint32)((s+1)/2);` — the unique integer with 2r∈[s,s+2) | ACCEPTED 3/3 | PASS 80 |
| V03 | literal 32-term OR `x==1u ∥ x==2u ∥ … ∥ x==0x80000000u` (unroll of ∃k) | ACCEPTED 3/3 | PASS 80 |
| V04 | six-case `if/else` assigning the sorted permutation of old x,y,z | ACCEPTED 307/307 | PASS 78 |
| V05 | substitute i=0..3 into the ∀-clause, four OR-ed byte terms | ACCEPTED 3/3 | PASS 75 |
| V06 | `r=a; if(b>r)r=b; if(c>r)r=c; return r;` — order+membership | ACCEPTED 4/4 | PASS 74 |

**Totals: 6/6 CBMC ACCEPTED, 323 properties / 0 failed, 6/6 boundary PASS, 469 vectors.** The probe
bodies are not equal to any candidate emitted by their own task's family (676 candidates total) and not
equal to the reference bodies. Exact bodies and hashes are in the audit JSON §`direct_contract_transcription_probe`.

So the v0.2 repair changed the contract style, not the epistemic situation: a human/LLM can still
write the code straight from the postcondition with no search. "Non-answer-revealing" is true only
in the narrow syntactic sense; it is not true as a description of the information the contracts
convey. This is the same defect as v0.1, one step of algebra further away.

## 5. The transcription control is not adequate

The control harvests only top-level `rv == EXPR` disjuncts and `COND ==> rv == EXPR` clauses; it
excludes the quantifier clauses. It found **5 candidates on 2 of 6 tasks** (V03: `return 0;`,
`return 1;`; V06: `return a;`, `return b;`, `return c;`), all CBMC-REJECTED, and **0 candidates for
V01, V02, V04, V05**. Its 0 accepted is therefore a syntactic false negative, not evidence that the
contracts do not reveal the answer. The audit's direct probe (§4) shows the correct
answer-reading attack succeeds 6/6. An adequate anti-triviality control would have to attempt
constraint-solving / human-style derivation from the whole ensures, not just regex-match a special
RHS shape. The design note calls the control "syntactic"; the gate nevertheless reports its 0
accepted as the anti-triviality pass.

## 6. Freshness and claim scope

- **No literal reuse:** new task IDs and function names, no identical prefix/reference body, no v0.1
  result or claim is loaded by the v0.2 script, and the results JSON contains no `v0_1` or F-task
  strings (script uses only its own task JSON). This part of "fresh" is true.
- **Thin semantic freshness:** 5/6 are renamed/retyped same-family variants of the v0.1 microfunctions:
  V01 align-up vs F10 align-down; V02 ceil-average vs F07 floor-average; V04 sort3 adjacent to F03
  median3; V05 byte-reverse adjacent to F08 swap16; **V06's ensures are exactly F02 max3_i32's
  contract with int32→uint32 and imax3→umax3**; V03 is the only clearly new function kind. Raw prefix
  token Jaccard max vs v0.1: V01→F10 .808, V02→F07 .621, V03 .500, V04→F03 .625, V05 .576,
  V06→F02 .771 (inflated by boilerplate, but the relationship is real). So "fresh" = new instances
  at best, matching v0.1's own template-level novelty.
- **Hand-written families / co-authoring:** 10–250 candidate grammars per task, family literals
  are the contract's own thresholds and answer shapes; selected ranks are V01 **75/250**, V02
  **2/128**, V03 **1/10**, V04 **17/216**, V05 **24/24**, V06 **1/48**. The loop's Z3 QF_BV
  equivalence + counterexample feedback is real (V01 used 12 cex; V04 had one SAT then UNSAT), but
  this is contract-guided completion in a supplied grammar, not algorithm discovery. The builder's
  caveat says this, and the audit confirms it.

## 7. What survives the audit

1. The sealed numeric gate: 6/6, 19 Z3 checks (13/6/0), 12 CEGIS counterexamples, 228 CBMC
   properties / 0 failed, 469 boundary vectors, repair decision as defined by its own protocol.
2. Validation/receipt reproducibility and the disclosed validation-only shim amendment (verified
   exactly; claim unaffected).
3. The modest claim the design note already makes in §6: a hand-written sketch-family CEGIS loop
   can complete six tiny loop-free tasks. The v0.1 capability/GO claim stays withdrawn; nothing
   here justifies restoring it.
4. Honest seal ordering (no pre-seal synthesis smoke) at the level the artifacts can show.

**What does not survive:** "the contracts are non-answer-revealing" as a substantive repair
(audit transcription 6/6 ACCEPTED) and "the mandatory anti-triviality control passes" as meaningful
evidence (5 candidates on 2/6 tasks, 0 for the relational four). Call the outcome **contract-guided
completion in supplied grammars on complete specifications**, not a repaired answer-revelation claim.

**Verdict: CONFIRMED_WITH_CAVEATS for the sealed gate; FAIL for the semantic repair claim.**

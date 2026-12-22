# SomaCleanroom v0.3 — pre-registered hygiene-hypothesis protocol (frozen seed only)

**Status: frozen seed-design protocol only. NOT A RUN AND NOT A RESULT.**
This is the protocol for the fresh 16-task v0.3 seed. It replaces the v0.2
protocol only for this new seed; v0.2 is not edited. Keep **G0 STOP**: the
frozen ledger contains no positive claim that passes its own original gate.
This seed does not authorize a candidate call.

## 1. Frozen artefact, provenance, and independence

The active seed is [`somac_v03_tasks.json`](somac_v03_tasks.json); its hashes
are in [`somac_v03_freeze.json`](somac_v03_freeze.json) and
[`somac_v03_manifest.json`](somac_v03_manifest.json). All 16 task identities
use the new prefix `sc3_`; no v0, v0.1 or v0.2 task identity is reused,
reworded, or copied. The author role is `somac-cleanroom-v0.3-fresh-author`
with declared model `deepseek-flash`, in a new authoring context
(`cleanroom-v03-builder`) separate from the v0/v0.1/v0.2 author context. It
read the close-out and handoff state, the v0.1/v0.2 design, audit and
response documents, the
[hygiene draft](../../../docs/soma-journal/SOMA_CLEANROOM_V0_3_HYGIENE_DRAFT_2026-12-21.md),
the v0.2 seed files for schema shape, and — solely for the directed overlap
check — the ten old Soma task-bank JSON files and the three prior clean-room
task banks. It read no prompt-spec generator, candidate answer, candidate
output, harness result or reviewer verdict. No candidate model, GPU, or
capability trial was run. The full author-run check is in
[`somac_v03_overlap_check.md`](somac_v03_overlap_check.md) and its JSON
companion; a fresh audit must repeat it.

The v0/v0.1/v0.2 audits and this author are all declared `deepseek-flash`
and are separate contexts but the **same declared model**. That is a source
review, not a model-independent review and not G0/G1. The author model is
barred as the measured candidate regardless of agent name. An operator must
record the exact provider/model version from a provider run manifest or
signed execution log before showing any prompt; a self-declared family name
or changed agent label is not identity evidence. If the measured model
equals `deepseek-flash`, or identity is unresolved, STOP. The two reviewers
are different agents from the author/candidate and from each other; a
model-independent panel is required for a reopened claim (do not treat an
all-`deepseek-flash` panel as model-independent).

No SomaFuzz gate is used. No v0.3 item is called `oracle-clean`. Any prompt,
signature, reference, oracle, boundary vector, test, anchor, checklist or
protocol edit makes a new version with new nonce/time/freeze; never mix
hashes.

## 2. Hypothesis H1 — the only object of this seed

H1 is a post-hoc hypothesis from the v0.2 failure analysis: a small
C-hygiene preflight rubric (strict C99 compile contract: include needed
headers, do not write through `const` pointers, initialize all state, check
boundary/wrap conditions) may reduce the strict-compile and
uninitialized-state failures seen in one unreplicated 7B greedy sample.
**The v0.2 7B greedy 8/16 is unreplicated and is not evidence.** The
hypothesis is untested; this seed contains no candidate, no prompt, no
checklist wording and no result.

The comparison, to be pre-registered in G3, has two arms with the same
candidate model, same sampling settings and same frozen prompts except:

- **Arm A (baseline):** the plain frozen task prompt and signature.
- **Arm B:** the same prompt with the one frozen C-hygiene checklist
  appended verbatim (prompt-side). The exact checklist wording, its
  placement, and the exact shared candidate settings are fixed in G3 before
  any prompt is delivered and never changed after any output. Prompt-side is
  the only form this protocol pre-registers; an operator-side strict-compile
  preflight would be a different arm definition and requires its own
  pre-registration and version.

**Frozen claim rule for H1 (fixed before any run):**

1. Both arms must pass the same fixed 4-task cheap-kill screen
   (Section 4), each with **≥3/4** final-CORRECT. If either arm scores <3/4
   or its 20-minute budget overruns, the H1 test is **KILL**; the
   remaining-12 is not run for that arm, no comparison is scored, and no
   claim is made.
2. If both arms pass, run the remaining 12 for each arm (separate 90-minute
   single clock each). Let A and B be the 16-task final-CORRECT sets.
   **H1 is supported only if `|B| − |A| ≥ 4` and no task that is
   final-CORRECT in A is final-WRONG in B** (no A→B losses; equivalently
   `A ⊆ B` as sets of final-CORRECT tasks). An item that is not final-CORRECT
   in either arm is not a loss; it simply stays in the 16 denominator.
3. Any lift smaller than 4, any loss from A to B, any cheap-kill failure, any
   gate/defect failure, or any unreplicated result is **KILL / no claim**.
   A supported first comparison is only pre-replication
   hypothesis-support, not a capability claim.
4. **Fresh replication rule:** before any claim, repeat the whole two-arm
   comparison on the same frozen v0.3 hashes with a fresh candidate sample
   (new generations, not reused outputs), a newly selected two-reviewer
   panel and adjudicator, the same gates, and the same frozen rule above.
   A claim requires both the initial run and the fresh replication to
   satisfy the rule. A single full run is exploratory at most. No prompt
   re-tuning, checkpoint-shopping, seed-shopping, or candidate-shopping after
   outcomes; no reuse of v0.2 labels or outcomes.

The same blind, sealed review and anchor rules (Sections 5–6) apply to both
arms and to both the initial run and its replication. The operator must not
tell reviewers which arm a source came from.

## 3. Entry gates — all recorded GO before any candidate call

**G0 one-shot stop/go, tied to ledger hash.** A fresh reviewer who is not
author/operator/reviewer reads the frozen ledger and every surviving entry's
original gate text. They record whether a positive capability claim still
passes its own original gate. Under the frozen 2026-12-21 ledger the
expected answer is **none → STOP**. A check is valid only for the exact
SHA-256 of the ledger text recorded with the result and only before any
candidate output. If that ledger hash changes, a new pre-registered one-shot
check is allowed with its own timestamp before any candidate call; the old
check remains in the log. A GO must cite the positive claim and its line/gate;
the expected STOP is not a waiver.

**G1 candidate identity/independence.** Record exact provider/model/session/
agent identifiers and the run manifest hash before delivery. Author agent and
model (`deepseek-flash`) are ineligible. A self-asserted identity alone is not
enough; if it cannot be verified, record `IDENTITY_UNVERIFIED` and STOP.
The same candidate model is used in both arms.

**G2 reviewers/adjudicator.** Fix two reviewers and a third adjudicator before
scoring. Each signs: not the author/candidate developer; separate context;
no viewing of the other's verdict before sealing; no expected aggregate score,
arm assignment or anchor labels; no communication about candidate answers.
A conflict or same-model-only panel invalidates a model-independent claim.
Reviewers are blind to arm (A/B), candidate identity and condition.

**G3 pre-registration.** Record, before the first prompt: screen IDs/order,
threshold, 20-minute clock, submission format, candidate settings, reviewer
IDs, harness hash, the `--check-only` seed-validation result, the exact H1
hygiene checklist wording and placement, the arm order, and the frozen H1
claim rule. An arm is a fresh sample; reuse of outputs across arms or
replication is forbidden.

**G4a prior exposure.** Candidate/system has not received any v0/v0.1/v0.2/
v0.3 prompt, reference, oracle, test, previous candidate answer, checklist,
or reviewer material.
**G4b sealed / leak control.** Only the public prompt + signature (and, for
arm B, the frozen checklist) goes to the candidate. Keep references, tests,
blind maps, labels and verdicts in an operator-only store. Log every delivered
prompt/response and tool call; record an operator attestation and the
isolation log. Any leak, missing log, or disclosure invalidates the run before
any score is used. G4a and G4b are separately signed (they are not one compound
declaration).

If any gate is STOP, missing, or later falsified: no scoring and no claim.

## 4. Fixed new cheap-kill screen — never run, new identities only

The fixed v0.3 screen, in this order, is:

1. `sc3_product_except_self_i64`
2. `sc3_max_chunks_sorted_i32`
3. `sc3_euler_totient_u32`
4. `sc3_utf8_validate`

These are four **new** tasks chosen for this seed (not the v0.2 screen tasks
`scr_floor_mod_i32`, `scr_merge_intervals`, `scr_schedule_max_profit`,
`scr_edit_distance`). They exercise a void output array with a boundary empty
product, duplicate-aware sorting boundaries, 32-bit number theory and strict
UTF-8 byte validity. They have never been run with any candidate.

Budget: 20 minutes total for the four, one attempt each, no retry or extra
task; timeout/incomplete = incorrect. Deliver all four screen prompts at T0.
The single monotonic wall clock starts when the first prompt/signature is
delivered and stops only when all four final sources have been received or
20:00 elapses. Candidate reading, reasoning, tool calls, compiling, waiting,
pauses, and retries all count; operator review time is outside the candidate
clock. Incomplete or late files are not correct. A task is correct only after
final blind `CORRECT`, strict C99+UBSan compilation, and no counterexample over
the whole stated domain.

**Continue only at ≥3/4 final-CORRECT. 0–2 or budget overrun = STOP.** Do not
run the other 12; report only "cheap-kill not passed". This can genuinely
fail. A passing screen is only permission for the separate 90-minute
remaining-12 run, not a capability claim. Its score remains descriptive; the
H1 claim rule in Section 2 applies in addition.

## 5. Submission format, clock, and compile harness

Each answer is a single UTF-8 C99 file named `<task_id>.c` containing exactly
one externally visible function with the requested signature, optional
`static` helpers, and necessary standard C99 `#include`s. It contains no
`main`, no extra exported symbol, no test-file changes, and no code execution
against hidden material. The response source is final: no patch, retry, or
edited resubmission. Candidate-authored helper tests are allowed only in its
own workspace and all tool time is on the clock.

The optional full run uses a separate 90-minute single clock with the remaining
12 prompts delivered together at its start. No prompt-by-prompt clock reset.
All other format and clock rules are as in the screen.

The compile command is fixed as `cc -std=c99 -O2 -Wall -Wextra -Werror
-pedantic -fsanitize=undefined -fno-sanitize-recover=all <task_id>.c <harness.c>`.
The operator builds `<harness.c>` solely from the frozen boundary vectors,
property generators, and observed contract; its exact source hash is recorded
in G3. `validate_somac_v02.py` is the v0.2 seed validator; for v0.3 use
[`validate_somac_v03.py`](validate_somac_v03.py) (read-only `--check-only`
default). A seed validator is not a candidate submission harness. Any compile
failure, sanitizer failure, exported-symbol violation, missing final file, or
unresolved prompt ambiguity is a failed task; prompt ambiguity instead stops
the run and invalidates the seed version (do not silently reinterpret a
prompt).

## 6. Blind adjudication and defects

The operator gives answers opaque IDs (randomized independently per reviewer),
shuffles order, and withholds candidate identity, model, arm/condition, author,
other verdicts and anchor labels. Reviewers receive frozen prompt, signature,
source bytes, and test/oracle material; they may compile and write additional
counterexamples but not edit the seed. Each seals one verdict per task:
`CORRECT | WRONG | UNCERTAIN` plus evidence and `source_sha256`. Both `CORRECT`
passes and both `WRONG` fails the task. Any `UNCERTAIN`, compile/UB dispute, or
disagreement goes to the third adjudicator with both reports and the same blind
source; the adjudicator's `CORRECT|WRONG` is final, and unresolved stays
`UNCERTAIN` (not correct). All disagreements are retained; no averaging.

**Defect log.** If anyone finds an ambiguous prompt, unsatisfiable contract,
wrong expected value, reference/oracle failure, or UB on a stated legal input,
stop and add a row to [`somac_v03_oracle_defect_log.md`](somac_v03_oracle_defect_log.md)
before reporting a score. Record task, vector/input, actual vs expected,
counterexample, artefact hash, reviewer, and disposition. The frozen version is
broken: do not fix it in place or count it as a candidate failure; issue new
version/hash. Confirmed false-oracle defects cannot be excluded after the fact.

## 7. Independent anchor rule (v0.3)

The frozen [`somac_v03_anchor_set.json`](somac_v03_anchor_set.json) contains
the pre-run anchor submissions. The four positive anchors are the four
**new v0.3 screen-task reference solutions**. The four negative anchors are
close-to-reference single-defect mutants of those same screen tasks, with
explicit witnesses and expected/mutant-predicted values; they have been
compiled alone under the frozen strict C99+UBSan flags and their witnesses
reproduced. Expected labels are fixed by arithmetic/counterexamples, not
reviewer consensus. Each reviewer privately classifies four positives
`CORRECT` and four negatives `WRONG` with their counterexamples; **8/8** is
required. The anchor labels are new; no v0.2 anchor is reused by identity,
although the anchor rule itself is the same.

Importantly, the anchor rule **does not override correctness**. Labels are
valid only because v0.3 has been audited with no known defect and each anchor
satisfies the same full-domain correctness rule as a candidate. If a reviewer
supplies a valid counterexample or UB witness for a supposed positive anchor,
the anchor is recorded as `ANCHOR_DEFECT`, the seed version is invalidated, and
the reviewer is not penalised; never force `CORRECT` over evidence. If the
anchor is confirmed correct and a reviewer misses it, that reviewer fails the
anchor audit. The anchor audit is one locked round per run with no replacement
reviewer; any miss ends the run with no candidate score. Record every anchor
attempt/round (no unbounded "fresh round" reviewer shopping). Anchor items are
not counted as candidate attempts or capability evidence.

## 8. Reporting, replication, records

Report only the predeclared final-CORRECT count out of 16, budget/time,
compile/sanitizer failures, UNCERTAIN count, reviewer disagreements, anchor
accuracy, all defect rows, G0 hash, candidate identity, arm name, H1
checklist hash and the frozen H1 claim-rule outcome. No cherry-picking, task
deletion, or wording replacement after answers. Both arms are reported whether
the rule passes or fails. No promotion/capability claim before a **fresh
replication**: same frozen hashes, a fresh candidate sample, a newly selected
two-reviewer panel/adjudicator where needed, same pre-registered gates, and a
claim rule frozen before replication. Retain gate records, prompts, sources,
checklists, sealed blind maps, both verdict files, adjudicator decisions,
anchor results, defect log, timers, and candidate/provider logs. The supplied
CPU validation JSON is seed validation only, not blind review and not a
capability claim.

**G0 remains STOP and no candidate run is authorized by this seed.**

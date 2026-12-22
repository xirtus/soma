# SomaCleanroom v0.2 — pre-registered reopen protocol

**Status: frozen seed-design protocol only. NOT A RUN AND NOT A RESULT.**
This supersedes the v0.1 protocol after the v0.1 re-audit's
`SEED_AUDIT_FAIL` (B-01). Keep **G0 STOP**:
the current ledger contains no positive claim that passes its own original
gate. This seed does not authorize a candidate call.

## 1. Frozen artefact, provenance, and independence

The active seed is [`somac_v02_tasks.json`](somac_v02_tasks.json); its hashes
are in [`somac_v02_freeze.json`](somac_v02_freeze.json) and
[`somac_v02_manifest.json`](somac_v02_manifest.json). The author role is
`somac-cleanroom-v0.2-author` with declared model `deepseek-flash`. It revised
its own immutable v0.1 seed. In addition to the two close-out files, the v0
and v0.1 audits, and its own v0/v0.1 files, the author was explicitly directed
by the lead to run the full old-bank overlap check, so it read the ten named
old task-bank JSON files for that check only. It read no prompt-spec generator,
prior result log, or other benchmark, and no candidate model, GPU, or
capability trial was run. The full check and author review are in
[`somac_v02_overlap_check.md`](somac_v02_overlap_check.md) and its JSON
companion; a fresh audit must re-check them.

The v0 and v0.1 audits were separate contexts but the **same declared model**
(`deepseek-flash`). That is a source audit, not a model-independent review and
not G0/G1. The author model is barred as the measured candidate regardless of
agent name. An operator must record the exact provider/model version from a
provider run manifest or signed execution log before showing any prompt; a
self-declared family name or changed agent label is not identity evidence. If
the measured model equals `deepseek-flash`, or identity is unresolved, STOP.
The two reviewers are different agents from the author/candidate and from each
other; a model-independent panel is required for a reopened claim (do not
treat an all-`deepseek-flash` panel as model-independent).

No SomaFuzz gate is used. No v0.2 item is called `oracle-clean`. Any prompt,
signature, reference, oracle, boundary vector, test, anchor, or protocol edit
makes a new version with new nonce/time/freeze; never mix hashes.

## 2. Entry gates — all recorded GO before any candidate call

**G0 one-shot stop/go, tied to ledger hash.** A fresh reviewer who is not
author/operator/reviewer reads the frozen ledger and every surviving entry's
original gate text. They record whether a positive capability claim still
passes its own original gate. Under the frozen 2026-12-21 ledger the expected
answer is **none → STOP**. A check is valid only for the exact SHA-256 of the
ledger text recorded with the result and only before any candidate output. If
that ledger hash changes, a new pre-registered one-shot check is allowed with
its own timestamp before any candidate call; the old check remains in the log.
A GO must cite the positive claim and its line/gate; the expected STOP is not
a waiver.

**G1 candidate identity/independence.** Record exact provider/model/session/
agent identifiers and the run manifest hash before delivery. Author agent and
model (`deepseek-flash`) are ineligible. A self-asserted identity alone is not
enough; if it cannot be verified, record `IDENTITY_UNVERIFIED` and STOP.

**G2 reviewers/adjudicator.** Fix two reviewers and a third adjudicator before
scoring. Each signs: not the author/candidate developer; separate context;
no viewing of the other's verdict before sealing; no expected aggregate score
or anchor labels; no communication about candidate answers. A conflict or
same-model-only panel invalidates a model-independent claim.

**G3 pre-registration.** Record screen IDs/order, threshold, 20-minute clock,
submission format, candidate settings, reviewer IDs, harness hash, and the
`--check-only` seed-validation result before the first prompt.

**G4a prior exposure.** Candidate/system has not received any v0/v0.2 prompt,
reference, oracle, test, previous candidate answer, or reviewer material.
**G4b sealed / leak control.** Only public prompt + signature goes to the
candidate. Keep references, tests, blind maps, labels, and verdicts in an
operator-only store. Log every delivered prompt/response and tool call; record
an operator attestation and the isolation log. Any leak, missing log, or
disclosure invalidates the run before any score is used. G4a and G4b are
separately signed (they are not one compound declaration).

If any gate is STOP, missing, or later falsified: no scoring and no claim.

## 3. Submission format, clock, and compile harness

Each answer is a single UTF-8 C99 file named `<task_id>.c` containing exactly
one externally visible function with the requested signature, optional
`static` helpers, and necessary standard C99 `#include`s. It contains no
`main`, no extra exported symbol, no test-file changes, and no code execution
against hidden material. The response source is final: no patch, retry, or
edited resubmission. Candidate-authored helper tests are allowed only in its
own workspace and all tool time is on the clock.

Deliver all four screen prompts at T0. The single monotonic wall clock starts
when the first prompt/signature is delivered and stops only when all four final
sources have been received or 20:00 elapses. Candidate reading, reasoning, tool
calls, compiling, waiting, pauses, and retries all count; operator review time
is outside the candidate clock. Incomplete or late files are not correct.
The optional full run uses a separate 90-minute single clock with the remaining
12 prompts delivered together at its start. No prompt-by-prompt clock reset.

The compile command is fixed as `cc -std=c99 -O2 -Wall -Wextra -Werror
-pedantic -fsanitize=undefined -fno-sanitize-recover=all <task_id>.c <harness.c>`.
The operator builds `<harness.c>` solely from the frozen boundary vectors,
property generators, and observed contract; its exact source hash is recorded
in G3. `validate_somac_v02.py` is the seed validator (it has a read-only
`--check-only` mode), not a candidate submission harness. Any compile failure,
sanitizer failure, exported-symbol violation, missing final file, or unresolved
prompt ambiguity is a failed task; prompt ambiguity instead stops the run and
invalidates the seed version (do not silently reinterpret a prompt).

## 4. Pre-registered cheap kill

Fixed screen, in this order: `scr_floor_mod_i32`, `scr_merge_intervals`,
`scr_schedule_max_profit`, `scr_edit_distance`. Budget: 20 minutes total for
the four, one attempt each, no retry or extra task; timeout/incomplete =
incorrect. A task is correct only after final blind `CORRECT`, strict C99+UBSan
compilation, and no counterexample over the whole stated domain.

**Continue only at ≥3/4 final-CORRECT. 0–2 or budget overrun = STOP.** Do not run
the other 12; report only “cheap-kill not passed”. This can genuinely fail: a
returning-zero stub, noncompiling source, timeout, or systematically wrong
answer can score 0/4. A passing screen is only permission for the separate
90-minute full run, not a capability claim. Its score remains descriptive;
fresh replication is required for promotion.

## 5. Blind adjudication and defects

The operator gives answers opaque IDs (randomized independently per reviewer),
shuffles order, and withholds candidate identity, model, condition, author,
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
stop and add a row to [`somac_v02_oracle_defect_log.md`](somac_v02_oracle_defect_log.md)
before reporting a score. Record task, vector/input, actual vs expected,
counterexample, artefact hash, reviewer, and disposition. The frozen version is
broken: do not fix it in place or count it as a candidate failure; issue new
version/hash. Confirmed false-oracle defects cannot be excluded after the fact.

## 6. Independent anchor rule (v0.2)

The frozen [`somac_v02_anchor_set.json`](somac_v02_anchor_set.json) contains the
pre-run anchor submissions. They are unchanged from the re-audited v0.1 set:
positive anchors are the four screen-task v0.2 reference solutions, now checked
on their full stated domains under strict C99+UBSan with two independent
oracles. Negative anchors are not returning-zero stubs: they are
close-to-reference mutants with explicit counterexamples (floor-mod boundary
correction, touching-interval merge, touching-job compatibility, equal-byte
edit substitution). Expected labels are fixed by arithmetic/counterexamples,
not reviewer consensus. Each reviewer privately classifies four positives
`CORRECT` and four negatives `WRONG` with their counterexamples; **8/8** is
required.

Importantly, the anchor rule **does not override correctness**. Labels are
valid only because v0.2 has been audited with no known defect and each anchor
satisfies the same full-domain correctness rule as a candidate. If a reviewer
supplies a valid counterexample or UB witness for a supposed positive anchor,
the anchor is recorded as `ANCHOR_DEFECT`, the seed version is invalidated, and
the reviewer is not penalised; never force `CORRECT` over evidence. If the
anchor is confirmed correct and a reviewer misses it, that reviewer fails the
anchor audit. The anchor audit is one locked round per run with no replacement
reviewer; any miss ends the run with no candidate score. Record every anchor
attempt/round (no unbounded “fresh round” reviewer shopping). Anchor items are
not counted as candidate attempts or capability evidence.

## 7. Reporting, replication, records

Report only the predeclared final-CORRECT count out of 16, budget/time,
compile/sanitizer failures, UNCERTAIN count, reviewer disagreements, anchor
accuracy, all defect rows, G0 hash, and candidate identity. No cherry-picking,
task deletion, or wording replacement after answers. A single full run is
exploratory at most. No promotion/capability claim before a **fresh
replication**: same frozen hashes, a fresh candidate sample, a newly selected
two-reviewer panel/adjudicator where needed, same pre-registered gates, and a
claim rule frozen before replication. Retain gate records, prompts, sources,
sealed blind maps, both verdict files, adjudicator decisions, anchor results,
defect log, timers, and candidate/provider logs. The supplied CPU validation
JSON is seed validation only, not blind review and not a capability claim.

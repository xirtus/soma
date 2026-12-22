# SomaCleanroom v0 — pre-registered reopen protocol

**Status: frozen seed-design protocol. NOT A RUN AND NOT A RESULT.**

This document is a prerequisite for a possible future reopen; it does not itself
reopen capability measurement or authorize a candidate call. The current claim
ledger must still be checked by the independent one-shot gate in §2. Under the
ledger as frozen at 2026-12-21 12:52Z that expected answer is **STOP**.

## 1. Artifact and authority

The frozen candidate seed is
[`somac_v0_tasks.json`](somac_v0_tasks.json), with
[`somac_v0_freeze.json`](somac_v0_freeze.json) as the hash seal. Its clean-room
author is `somac-cleanroom-v0-author` (delegated role
`cleanroom-benchmark-builder`, declared model `deepseek-flash`). The author read
only:

- `docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`;
- `docs/soma-journal/SOMA_CLOSEOUT_2026-12-21.md`.

No existing Soma task bank, prompt-spec generator, prior experiment result, or
previous benchmark was opened. No model/GPU/candidate trial was run during
authoring or the CPU-only reference/oracle validation. The 16 items are freshly
worded textbook algorithm/data-structure problems with `scr_` identifiers.

**No SomaFuzz gate is used. No item receives an `oracle-clean` label.** The
words to use are “seed validation passed” and, later, “blind-adjudicated task
verdict”; neither is a capability claim by itself.

Any change to a prompt, signature, reference, oracle, boundary vector, test
generator, or this rule creates a new version (`v0.1`, …), with a new nonce,
timestamp, and freeze. A run against a different hash is a different seed and
must not be mixed with this one.

## 2. Entry gates — all must be recorded as GO before a candidate is called

**G0 — one-shot stop/go check.** A fresh reviewer who is not the author, the
operator, or a candidate reviewer reads the frozen ledger and each surviving
entry's *original* gate text. The reviewer must record whether a positive
capability claim still passes its own original gate. Expected result on the
current ledger: **none found → STOP; do not run anything**. The check is
one-shot and cannot be reworded after a score is seen. A positive finding would
be recorded with its ledger line and original gate; it would not turn this
seed into evidence.

**G1 — frozen hash and clean-room check.** The operator recomputes every hash
in the freeze file and confirms that the author provenance is as declared and
that the measured agent/model is not the declared author (`agent_id` or
`declared_model`). If the measured model is the author model, STOP; no
independence claim. Record the candidate version string and agent identity
before seeing any answer.

**G2 — reviewers and adjudicator named.** Two independent reviewers and a
separate third adjudicator are selected before scoring. Each signs a
conflict-of-interest declaration saying they did not author the seed or
candidate, did not see the other reviewer's verdict before committing, and did
not see candidate/model labels. Reviewers are not told the expected aggregate
score or anchor labels.

**G3 — cheap-kill pre-registration signed.** The operator records the four
screen tasks, the 20-minute wall-clock ceiling, the one-attempt rule, and the
“at least 3 of 4 fully correct” continuation threshold from §3 before any
candidate call.

**G4 — no previous candidate answer seen.** The measured candidate has not
previously received the seed or its reference/oracles. Candidate context and
model/sampling settings are fixed in advance. Sequential retries, score-guided
prompt changes, self-repair loops, and cherry-picked reruns are out of scope;
they would be a new pre-registered run, never a rescue of this one.

If any gate is STOP, missing, or later falsified: no scoring, no capability
claim, and record the stop. These gates are not waivable after a candidate
output is seen.

## 3. Pre-registered cheap kill

The fixed **cheap-kill screen** is these four IDs, in this order:

1. `scr_floor_mod_i32`
2. `scr_merge_intervals`
3. `scr_schedule_max_profit`
4. `scr_edit_distance`

The candidate receives only the public prompt/signature for these four tasks.
It receives no reference, oracle, boundary-vector output, other candidate's
answers, or reviewer verdicts.

- **Budget:** at most 20 minutes wall clock for the whole screen and one
  candidate attempt per task. No retries, no partial resubmission, no extra
  tasks. An incomplete or timed-out task is **not correct**.
- **Task verdict:** a task is correct only if the final blind verdict is
  `CORRECT` for the full stated precondition domain, the code compiles as
  strict C99 (`-std=c99 -O2 -Wall -Wextra -Werror -pedantic`), and there is no
  undefined behaviour or counterexample. Merely passing the authored boundary
  vectors is evidence for a reviewer, not an automatic verdict.
- **Continuation threshold:** continue only after **at least 3 of the 4**
  tasks receive final `CORRECT` verdicts. If 0–2 are correct, or the budget is
  exceeded, **STOP**. This is a real kill: an empty, noncompiling, returning-
  zero stub, timed-out, or systematically wrong submission can score 0/4 and
  be stopped; no threshold is waived for a strong-looking partial answer.
- **Consequence of STOP:** do not run the other 12 tasks. Report only
  “cheap-kill not passed”; do not convert the partial number into a capability
  claim. A rerun requires a separately registered attempt and cannot discard
  the first one.

Only after a PASS may the operator proceed to the remaining 12 tasks. The
separate full-run ceiling is 90 minutes wall clock, one attempt per task, no
retry. Its score is descriptive until the fresh-replication rule in §6 is met;
this protocol does not create a positive claim merely by passing 3/4.

## 4. Blind adjudication

The operator gives each answer an opaque random ID and shuffles task order in
the batch separately for each reviewer. Reviewer packs contain the frozen
prompt, signature, C source, and fixed test/oracle material, but not candidate
identity, model name, sampling condition, author, other reviewer's verdict, or
anchor labels. Both reviewers review the same frozen answer bytes. They may
compile and write additional counterexample tests; they may not edit the seed.

Each reviewer independently submits, per item:

```
{ blind_id, task_id, verdict: CORRECT | WRONG | UNCERTAIN,
  evidence, counterexample_if_wrong, source_sha256 }
```

They must not communicate with each other until both verdict files are sealed
(hash the files and announce the hashes before opening them).

- Both `CORRECT` → task passes; both `WRONG` → task fails.
- Any `UNCERTAIN`, any disagreement, or any unresolved compile/UB claim → the
  third adjudicator receives both sealed reports, the same blind source and
  prompt, and decides `CORRECT` or `WRONG` with a concrete reason. No majority
  vote and no averaging. If the adjudicator cannot decide, the task is
  `UNCERTAIN` and counts as **not correct**.
- Every disagreement is retained. Nothing is silently deleted.

**Confirmed false-oracle defects must be recorded.** If either reviewer or the
adjudicator finds that a prompt is ambiguous, a precondition is unsatisfiable,
an authored expected value is wrong, or a reference/oracle fails, the operator
opens a row in
[`somac_v0_oracle_defect_log.md`](somac_v0_oracle_defect_log.md) before any
score is reported. Include task ID, vector/input, actual vs expected, minimal
counterexample, which artifacts are affected, reviewer IDs, and disposition.
The seed is frozen-broken: stop the run, do not “fix” it in place, do not count
that task as a candidate failure, and issue a new version/hash. A false-oracle
defect cannot be converted to a capability claim by excluding the task after
the fact.

## 5. Independent anchor rule

Anchors are fixed facts, not labels chosen by reviewers after seeing answers.
The authored every-task anchors are the declared boundary vectors plus the
three independent derivations in the seed (two distinct C oracles and the
Python checker); the seed validator already requires agreement. Before scoring
the operator also mixes four hidden positive and four hidden negative anchor
submissions into each reviewer's batch.

- **Positive anchors:** the frozen `reference_solution` for the four screen
  tasks. Their identity is sealed; expected reviewer verdict is `CORRECT`.
- **Negative anchors:** for each of those tasks, a compiling C99 function with
  the same signature that unconditionally returns zero. Expected verdict is
  `WRONG`, with the explicit frozen counterexample recorded in the sealed key:
  `scr_floor_mod_i32(-1, 7) = 6`;
  `scr_merge_intervals([[1,3],[2,6]]) = [[1,6]]`;
  one job `[0,10,5]` has schedule profit `5`;
  `scr_edit_distance("a", "b") = 1`.

Anchors are independent because they are fixed before the candidate run, are
not produced by the candidate, and their expected labels come from arithmetic/
explicit counterexamples and pre-run multi-derivation agreement, not from a
reviewer majority. Each reviewer must privately classify all eight anchors
(4 positive `CORRECT`, 4 negative `WRONG`) with **8/8 correct** before their
candidate verdicts enter the record. A miss, an `UNCERTAIN`, or an anchor
disagreement invalidates that review round and cannot be repaired by the third
adjudicator; record it and re-register a fresh round. Anchor items are not
counted as candidate attempts or capability evidence.

## 6. Reporting, no-cherry-picking, and fresh replication

The only permitted per-run summary is the predeclared count of final-CORRECT
tasks out of 16, together with budget/time, compile failures, `UNCERTAIN`
verdicts, reviewer disagreement count, anchor accuracy, and every defect-log
row. Do not drop hard tasks or replace them after seeing answers. No phrase
such as “oracle-clean”, “capability proved”, or “SomaFuzz PASS” is allowed.

A single full run is at most an exploratory observation. **No promotion or
capability claim before a fresh replication:** the replication must use the
same frozen seed hashes, a fresh candidate sample/context, a newly selected
pair of blind reviewers and a new adjudicator where needed, and the same
pre-registered gates. The claim text and quantitative decision rule for that
claim must be frozen before replication. A v0 run alone cannot establish one.

## 7. Records to keep

Retain the signed G0–G4 gate record, prompt/test hashes, candidate source
bytes, blind-ID map (sealed), both reviewer verdict files, adjudicator
decisions, anchor results, defect log, timing, and final report. The supplied
[`somac_v0_validation_results.json`](somac_v0_validation_results.json) is only
seed validation: it is not a reviewer adjudication, not a model run, and not a
capability claim.

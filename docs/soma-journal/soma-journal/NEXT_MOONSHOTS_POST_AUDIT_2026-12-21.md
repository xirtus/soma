# Soma post-audit priority — 2026-12-21

**Bottom line.** Do not promote a new capability claim from the current evidence. The useful
result is sharper: on a finite C audit the old acceptance system passed wrong programs, and the
baseline was affected too. Make semantic acceptance trustworthy on CPU first; then re-score
saved answers; only then spend L4 on a fresh sealed readout or another mechanism pilot.

Scope: read the current [handoff][handoff], [SomaCross correction][audit], [SomaFuzz v0][fuzz],
[Harness Hardening V1][hardening], [Succession v0.1][suc], [CL-02][cl02], the [N1 cards][cards],
the [queue audit][queue], and issue #70 through its latest comment
(2026-12-21T02:52:41Z, 259 comments total).[issue] No model was called, no GPU/Colab session was
touched, and no existing file was modified; this is the only new file. Costs below are estimates
at the recorded L4 rate of 2.73 CU/hour. No A100 capacity is assumed.

## 1. What survives, is held, or is dead

| Line | Status after the audit |
|---|---|
| **v4.12 recovery** | **Alive:** behavioral recovery qualification under the matched T1-03 verifier, 427/448; the current hardened-verifier baseline is 416/448. **Not alive as a claim:** weight identity, or a single comparable score series across 427/416/423. The 427 matched run is not the baseline for new work; do not compare future scores with it. SomaCross used a fresh same-run baseline of 423, which is separately protocol-bound.[handoff] |
| **SomaCross** | **Held:** promotion. The canonical gates literally passed (full-448 427 vs fresh baseline 423; confirmation 8W/0L). **Dead as capability evidence:** the claimed clean +4 net, eight clean confirmation wins, and the clean residual13 win at 308. After audit, only task **47** is a clean full-448 net win (**+1**); the confirmation's four plausible wins include two that rely on header hoisting, with only 353 and 406 fully clean; plausible confirmation is 4W/0L, p=.0625, not the pre-registered p≤.05. Full-448's 22 alt passes split 16 plausible / 5 weak / 1 harness exploit. **Alive:** canonical-verifier statistics as verifier-defined results and an exploratory signal.[audit] |
| **SomaFuzz v0** | **Alive:** a concrete finite measurement on 63 task oracles / 72 accepted C texts: **12 value-wrong, 1 crash, 3 sanitizer-only, 2 timeout, 54 clean**; core five families 7/47 value-wrong. It found baseline faults as well (including 175, 211, 238, 242, 311, 313, 406, 437, 421). **Dead:** “harness pass = spec-correct,” “the baseline is clean,” or any population-rate claim from 12/72. **Held:** gate status. There is no independent-C-reference false-rejection control; 385 other tasks/families and all eight non-C alt passes are unaudited.[fuzz] |
| **Succession** | **Dead:** v0's 12/12 as generalisation evidence; v0.1 as a selectable or reusable test set; certainty from a 5-issue family count. v0 was saturated and is consumed. **Alive only as one fresh harness readout:** v0.1 = 96 tasks / 24 issues, FreshScore **17/24 (70.8%)**, Invariant 18/24, Coverage 16/24, Silent-Change 17/24, stale 0/24; graph_bfs base **1/5**, math_int coverage **2/5**. It is below 120 tasks, has no dev/sealed pockets, and has no independent-oracle audit of its accepted answers.[suc] |
| **CL-02 dose transfer** | **Alive:** queue_stack↔vec passes the dose gate only on reused 10-task panels (q→v avg +2.333, worst +2; v→q avg +1.000, worst +1; no losses). **Dead:** a cycle or transfer claim. `cycle_claimed=false`; old W300 verifier, no fresh-panel replication, and the same semantic-harness limitation. Do not reopen other alpha choices.[cl02] |
| **Harness Hardening V1** | **Alive:** targeted proof-of-concept only. 6/6 full-448 audit cases plus 332 can be rejected by some proposed addition: value assertions reject 35, 185, 308, 421; UBSan rejects 300; stdlib isolation rejects 218; 332 needs strict C99 + UBSan. **Dead:** “the acceptance problem is solved,” or “42/42 self-tests is a new score.” It is a 7-case proposal using spec-derived references, not validation over 448; frozen harnesses were deliberately untouched.[hardening] |

Already-retired claims stay retired: the CL-01 single-run BO4 alarm is not confirmed; SomaGauge
does not support a total-score KEEP gate; SomaAngle has no pair-level merge labels and its json and
math payloads are byte-identical (43 distinct arms). Do not reopen J0-01, M7-01, D12-01, D12-06,
v4.12R, teacher/regeneration sweeps, extra-sampling plateaus, or linear-alpha merge retries without
a new mechanism.[queue][handoff]

## 2. Priority order

Steps 1–2 are CPU-only and block every semantic capability claim. Steps 3–5 are conditional GPU
experiments; launch none of them until step 1 passes. Only one L4 assignment at a time.

### 1. CPU (blocking): validate a semantic gate and its false-rejection rate — 0 CU

**Do.** Freeze a 30-task calibration set from the already-audited C tasks. Add independently
written, spec-derived correct C implementations and measure whether they pass the new
boundary/oracle corpus; replay the 12 known value-wrong answers and the 42 hardening self-tests.
Reuse [`experiment_somafuzz_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py)
and [`somafuzz_v0_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v0_results.json),
plus [`harness_hardening_v1.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1.py)
and its [self-test](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/harness_hardening_v1_selftest.py).
No false-rejection test exists yet; v0's 260.8 s final audit run is not that test. Estimated cost:
1–2 CPU-days, 0 CU.

**Why.** Without this, SomaFuzz is a useful diagnostic, not a gate. Rejecting correct solutions
would be worse than the current weak gate. This is the one result that lets every later
“semantic win” mean something.

**Pre-registered gate.** 105/105 oracle spot checks and 42/42 hardening checks; **≥29/30**
independent correct C implementations pass; **12/12** known value-wrong texts remain rejected;
all known sanitizer/import failures remain caught; no new false accept from the extra boundary
checks. Record the fixed corpus hash before running it.

**Kill-shot.** If fewer than 29/30 correct references pass, or the known 12 cannot be reproduced
as rejects, stop calling it an acceptance gate. Keep it audit-only and do not launch steps 3–5.

### 2. CPU (parallel with 1): re-adjudicate saved answers, not the models — 0 CU

**Do.** Using the validated gate, score the answers already stored for Succession v0.1's 68
accepted tasks (all five graph_bfs issues and the math_int coverage cases first), then the
remaining C baseline families and the eight non-C alt passes. v0.1's ledger, preregistration and
accepted-answer JSONL are local:
[`succession_v01_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/succession_v01_results.json),
[`succession_v01_results.answers.jsonl`](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/wave338-recovery/succession_v01_results.answers.jsonl).
SomaCross's accepted texts and the semantic audit live in
[`n1_01_somacross_full448_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json)
and [`N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json).
Estimated cost: 1–3 CPU-days, 0 CU.

**Why.** The 70.8% is a harness number; graph_bfs 1/5 is only five issues and may be model failure
or harness leniency. Replay is cheap and may explain both the weak family and SomaFuzz's baseline
faults before any new generation. This is an audit, not selection on v0.1.

**Pre-registered gate.** Report official harness scores and oracle-clean scores separately.
Count a failure only if the input is inside the prompt's stated preconditions and the minimal
witness is hand-checked and reproduced by an independent oracle. Publish per-family oracle-clean
counts for all 68 accepted v0.1 tasks; leave the official 17/24 unchanged. No post-hoc score edit
and no tuning on v0.1 outcomes.

**Kill-shot.** If all 68 accepted answers pass a valid boundary oracle, drop “harness leniency
explains v0.1's low score” for that set and proceed to a fresh set. Any reproducible mismatch
retires that task's semantic “solve” and any claim built on it. If step 1 failed, do not publish a
semantic score.

### 3. GPU: one fresh, oracle-labelled Succession v0.2 — about 0.5–0.8 CU plus CPU authoring

**Do.** Mint a new seed and **≥30 issues / ≥120 tasks** with the existing
[mint script](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v01_mint.py)
and [evaluator](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v01_eval.py),
not by editing v0.1. Keep graph_bfs and add the missing ringbuf/rle residual buckets. Prefer independent
oracle labels and boundary tests at construction time; use the current hardened v4.12 protocol,
no SomaCross. Freeze seed/manifest before the one run. Authoring/validation is an estimated 1–3
CPU-days; the v0.1 96-task run took 534.3 s, so 120–160 tasks is roughly 0.5–0.8 CU on L4.

**Why.** v0.1 is the first residual-stratified readout and is already consumed; v0.2 is the only
credible way to test whether the 70.8% (and the graph_bfs clue) reproduces on new task instances.
Another full 448 or a v0.1 retest cannot supply that evidence.

**Pre-registered gate.** At construction: every reference passes the independent oracle and
boundary battery, every stub is rejected, all twin/coverage contrasts hold, and seed/manifest
hashes are committed before evaluation. A capability claim requires **oracle-clean FreshScore
≥24/30 (80%; Wilson 95% lower bound about 63%)** with invariant and coverage gaps within ±10pp.

**Kill-shot.** Oracle-clean FreshScore **<20/30** closes this generalisation direction; do not mint
v0.3 from its failures without a new mechanism. **≥28/30** means the set is too easy: retire it as
a validation set, not as proof of generalisation.

### 4. GPU: counterexample-driven repair pilot on the 12 known wrong accepts — 0.1–0.3 CU

**Do.** Take the 12 SomaFuzz value-wrong accepted texts and one concrete witness for each accepted
text (421's two bad texts can share a witness). Ask
for a minimal repair after showing only that witness, then test on a disjoint held-out boundary +
random corpus. Run a matched same-token-budget retry without the witness as the control. No
weight training; no new hidden-harness sampling. The data are in
[`somafuzz_v0_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v0_results.json)
and the accepted texts above. No dedicated repair script exists; adapt the generation loop from
N1-01/the Succession evaluator.

**Why.** It directly tests whether semantic counterexamples turn known false accepts into
transferable repairs. This is the cheapest way to turn the audit into a capability experiment,
and it is not just another sample from the same harness.

**Pre-registered gate.** At least **6/12** repairs are clean on the entire held-out corpus, and at
least **3/12 more** than the matched resample control; all reported against the validated gate.

**Kill-shot.** Fewer than 3/12 held-out clean, or no separation from the control, closes the
repair route. Do not test the witness alone or count a repair that only memorizes it.

### 5. GPU: fresh-panel, fixed-dose CL-02 confirmation only — estimated <1 CU

**Do.** Replace the reused panels with fresh, semantically validated tasks; freeze **α=.65**;
run both directions and baselines once, then a separate sealed replication. Reuse
[`experiment_cl_02_sg_dose_02.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_cl_02_sg_dose_02.py)
and its [receipt](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/cl_02_sg_dose_02_results.json),
but use the current hardened verifier and validated semantic gate. The old 480-eval sweep took
495.3 s (about 0.38 CU); a focused fixed-dose replication plus baselines is an estimate below 1 CU.

**Why.** It is the only post-audit positive dose signal with a measured effect; the claim is cheap
to falsify. It is not a cycle claim until an untouched panel replicates in both directions.

**Pre-registered gate.** Both directions show more wins than losses with **zero task-level
losses** on the fresh panel, and both repeat on the sealed replication, with oracle-clean scoring.

**Kill-shot.** If either direction disappears or is negative, or any new task-level regression
appears on the sealed panel, close the cycle claim. Do not sweep other doses or panels.

## 3. New moonshot / mechanism ideas aimed at verifier weakness

These are distinct from the killed lines. They should be piloted after step 1, not scaled before it.

1. **SomaWitness — proof-carrying acceptance with a trusted checker.** Require a bounded-C subset
   to carry pre/postconditions and loop invariants; an independent checker (e.g. CBMC/Frama-C)
   must discharge the obligations. A candidate-written test table is **not** a certificate.
   This targets arbitrary-input correctness, not just a wider fixed corpus. Start with 5–10 tiny
   functions from the known bads; CPU 0.5–2 days. Gate: trusted checker proves the spec-derived
   references, rejects 185/308, and the model supplies verifiable annotations for ≥4/10 with one
   attempt. Kill if it needs manual proofs or annotation burden removes most solves. This is a
   bounded-verification cousin of unrun D12-05, not a reopened kill.
2. **SomaAdversary — active boundary fuzzing as reward and gate.** Grow inputs against the current
   candidate from the 12 known witnesses and boundary grammar instead of a one-off random corpus.
   Gate: at equal evaluation budget, find at least twice as many value-wrong accepts as fixed
   random SomaFuzz, while correct references still pass ≥29/30. Kill if there is no lift over random or the oracle
   becomes ambiguous. CPU-first; a small L4 proposer is optional. This turns audit time into a
   reusable falsifier.
3. **SomaJury — independent-arbiter skill ensemble.** For hard tasks, require two independently
   generated implementations from different skill arms or languages to agree on **checker-chosen,
   sealed** inputs, then accept only on that agreement plus the spec tests. Unlike SomaCross, the
   arms are mutual checks rather than fallback candidates, and no same-harness pass counts as a win.
   Compare with the best single arm and equal-budget retry on 30 fresh tasks; gate on more
   oracle-clean solves with no extra false accepts. Kill if errors are correlated and agreement
   adds nothing. A pilot is roughly 0.3–0.8 CU.
4. **SomaBoundary — boundary-generated task families.** Programmatically generate new tasks whose
   distinguishing axis is a known boundary (zero length, 255↔256 runs, signed overflow, extreme
   graph shapes) with independent oracles and pinned preconditions. This avoids hand-authored
   saturation and gives v0.2 or later training a harder, fresh family; it is not a v0.1 retest.
   Gate at construction: ≥30 issues over ≥3 new boundary axes, all references pass, all stubs
   fail, baseline is not at ceiling. Kill on ambiguous preconditions or if the generator only
   reproduces previously audited exact cases. Cost: 1–2 CPU-days plus an estimated 0.3–0.5 CU.

## 4. Stop doing

- Stop promoting or packaging SomaCross on the old gate. Do not call the +4, eight confirmation
  wins, or task 308 clean; do not turn a canonical-verifier pass into a capability claim.
- Stop using the old 427, freshly matched 423, and hardened 416 as one leaderboard. Report the
  protocol beside every score; never compare a future score with 427.
- Stop more 448 reruns or same-weights sampling in search of a friendlier score. Do not launch
  training waves, teacher/regeneration sweeps, or alpha searches before the semantic gate passes.
- Stop selecting on Succession v0/v0.1 outcomes, reusing v0.1 as a test set, or presenting v0's
  12/12 as generalisation. Do not build v0.2 from tasks copied from v0.1.
- Stop calling CL-02 a cycle or fresh transfer. Do not run its old panels or old verifier again,
  and do not expand it into a fresh alpha sweep.
- Stop treating SomaFuzz's 12/72 as a population estimate or a validated gate before the
  false-rejection control. Do not treat its self-tests as independent reference evidence.
- Stop claiming Harness Hardening V1 fixed the benchmark: it is a seven-case proposal, not a new
  score or universal coverage.
- Do not reopen J0-01, M7-01, D12-01, D12-06, v4.12R, teacher sweeps, regeneration retries, or
  extra-sampling retries without a genuinely new mechanism.

## Evidence read

The named documents and artifacts above, plus issue #70's latest comments through
2026-12-21T02:52:41Z. The most recent handoff update records Succession v0.1, SomaFuzz v0,
CL-02, the SomaCross correction, and no active GPU assignment. No inference from this review
should be read as a new experimental result.

[handoff]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md>
[audit]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMACROSS_SEMANTIC_AUDIT_CORRECTION_2026-12-21.md>
[fuzz]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V0_DESIGN_2026-12-21.md>
[hardening]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/HARNESS_HARDENING_V1_2026-12-21.md>
[suc]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V01_RESULT_2026-12-21.md>
[cl02]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/CL_02_SG_DOSE_RESULT_2026-12-21.md>
[cards]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_LEAD_2026-12-20.md>
[queue]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_QUEUE_AUDIT_2026-12-20.md>
[issue]: <https://github.com/xirtus/soma/issues/70>

# Soma strategy refresh for the next watchdog delivery — 2026-12-21 ~12:55Z

Reading-only review. No model call, experiment, GPU/Colab contact, or change to the handoff,
manifest, issue comments or any frozen file. Evidence cut: handoff through the 12:50Z update,
both NEXT_MOONSHOTS memos, issue #70 comments through 12:47Z, and the SomaFuzz holdout/audit
receipts. This is the only new file.

## Bottom line

Keep the capability loop stopped. Both moonshot lists are now fully consumed: every top item
has closed (SomaWitness prompt repair 0/5; Oracle Forge SQL/Rust only moved a score whose
referee then died; SomaSynth transcription 10/10 and 6/6; SomaAdversary, SomaJury, Capability
Compiler, Department of Almost, SomaBoundary, counterexample repair, fresh CL-02 all killed).
There is no live capability direction, and none of the three directions below is one either:
they attack the instrument.

## (a) Single most important untested question

**Can a label-blind, prompt-grounded acceptance oracle be prospectively validated on a fresh
frame at >=95% CLEAN precision while accepting >=29/30 independently authored correct
references — and, if so, what is the oracle-clean score?**

Every "oracle-clean" number is downstream of this instrument. With it dead a capability run is
uninterpretable. SomaFuzz v0 called 22/54 gate-CLEAN labels wrong (<=32/54 even survives as
unrefuted); SomaFuzz v1, fitted to those failures, reached flag precision 6/16 and called 9/16
sampled v1-CLEAN texts wrong on a fresh holdout. So this is not a fixed bug list to patch. No
procedure has ever had a fresh, uncontaminated estimate of both false-CLEAN and false-rejection
rates. If this question cannot be answered once on a properly pre-registered frame, stop making
capability claims on this benchmark rather than inventing another mechanism to score with a
broken ruler.

Two non-answers to exclude: "does v2 catch more of the known 22?" (dev-fit, not evidence) and
a new capability score measured with the current gate (not evidence).

## (b) Three candidate directions

All three are oracle/instrument lines, CPU-first; optional fresh candidate generation is not
evidence until the oracle passes. My subjective prior that any one succeeds is low (~10-20%);
if the first full attempt fails its gate, close the programme instead of opening another.

### 1. Clean-room executable reference oracle (priority)
**Mechanism:** a fresh context that has never seen any candidate text, gate label or
adjudication writes a full reference implementation and input generator from the prompt alone;
acceptance = reference and candidate agree on every frozen case plus ASan/UBSan clean — a total
spec-derived program, not a probe bank fitted after seeing the defects.
**Fresh data:** >=30 tasks / >=60 accepted texts from a new seed, disjoint from the 72-text
dev frame and the 79-unit/63-text v1 holdout; refs, case corpus, sample seed and thresholds
hashed before scoring, and candidate answers frozen before refs are revealed.
**Gate:** refs pass their own harness >=29/30; on a pre-registered random sample of >=60
accepted texts (blind two-reviewer adjudication, not conditioned on any detector label) CLEAN
precision >=57/60 (<=3 false CLEAN); a separate enriched set of >=30 known-wrong texts is
rejected >=27/30; >=29/30 independent correct references accepted.
**Kill:** a miss below 29/30 references, or <95% precision on the random sample, closes this
referee; do not build v2 on its misses. Low prior: the 63/63 "independent" control was
same-author; a truly separate author may read the prompt differently and is expensive.

### 2. Oracle-exact task family: exhaustive small domains
**Mechanism:** mint fresh tasks whose prompt states a small finite input domain, so correctness
is decided by enumerating every input with two independently written spec implementations
rather than by statistical acceptance testing; a candidate is clean iff it matches on all
inputs and is UB-free.
**Fresh data:** new seed; >=30 issues / >=120 tasks, each domain enumerable in <=1e6
configurations, nontrivial code paths, no reused prompts; task/spec/reference sealed before any
model run.
**Gate (construction):** 120/120 tasks have 100% agreement between the two spec implementations
on all enumerated inputs; >=29/30 references accepted; 100% of stubs and >=1 injected mutant per
task rejected. Only then a capability readout at the old thresholds: oracle-exact FreshScore
>=24/30 (80%), kill <20/30.
**Prior:** low; exhaustively checkable tasks may be too easy. This is benchmark redesign, not a
capability probe, and not SomaBoundary (no boundary panel or usability tuning).

### 3. Push-button bounded verification (no model annotations)
**Mechanism:** run a symbolic model checker/executor (CBMC, KLEE or Frama-C) on the candidate C
exactly as written, with loop bounds from the prompt's stated finite domain and assertions from
an independent formal spec; accept only if the tool proves the postcondition and UB-freedom,
with no model-authored invariants and no sampling.
**Fresh data:** >=20 fresh bounded tasks with formal specs that must fail an
answer-transcription control (the spec alone must not yield a passing body); >=30 correct
references and >=20 known-wrong candidates/mutants authored fresh.
**Gate:** >=29/30 references verify in <=5 min CPU each; >=19/20 known-wrong rejected; zero
false accepts among >=20 blind-adjudicated texts. If it passes, report oracle-exact capability
on the same fresh 30-task set at >=24/30 (80%), kill <20/30.
**Prior:** lowest (~10%); prompt-to-formal-spec and loop-bound derivation are the same
bottlenecks that killed SomaWitness and SomaSynth, now with the model removed from annotation.

## (c) Contradictions / stale claims worth flagging

1. **v1's "23/23 V1_DEFECT valid, 0 false alarms" is DEV-FRAME ONLY.** It was fitted
   label-visibly with prompt-keyed hardcoded witnesses. The holdout gives flag precision 6/16
   (37.5%; 6 units/4 texts) and 9/16 sampled v1-CLEAN texts wrong. Do not quote 23/23 as
   detector quality. "18/18 ORACLE_FAIL retained" is tautological (v1 never rewrites those
   labels) and is not performance.
2. **"<=32/54 survive" is an upper bound, not 32 clean.** The full audit confirmed 22/54
   gate-CLEAN false (40.7%); the holdout found 9/16 further false CLEANs in a different,
   v1-CLEAN-conditioned sample. Do not merge them into one rate: dev census vs selected
   holdout sample, and n=16 has a wide CI (~33-77%).
3. **Unit/text denominators are mixed** in the handoff and comment: 79 units = 63 texts; 16
   flagged units = 12 distinct texts; the 16-text sample is distinct texts; "63 CLEAN" is
   units, not texts. Every rate must say units or clusters.
4. **"63/63 independent C references pass" is not independent.** The control's own report says
   the same agent wrote the Python oracles and the C references. It is a same-author control:
   no observed false rejection on 63 tasks, not soundness evidence. "Validated SomaFuzz gate"
   and "preserve the gate" in the earlier moonshot memos are stale after 12:10Z.
5. **All SomaFuzz-derived oracle-clean numbers are withdrawn.** Succession v0.2's 16/34 (47.1%)
   and the later 19/34 (55.9%) must not be quoted. Only harness numbers (24-26/34 over seven
   runs; 70.6-73.5% reruns) remain, labelled verifier-defined and below 80%. The kill is robust
   (withdrawing clean labels can only lower it) but its supporting numbers are void.
6. **Both NEXT_MOONSHOTS memos are stale.** POST_KILLS' three items (SomaWitness, Oracle Forge,
   SomaSynth) have closed or run out, and POST_AUDIT's four new ideas (SomaWitness,
   SomaAdversary, SomaJury, SomaBoundary) are all killed or failed; Harness Hardening was only
   a seven-case proposal. Use the CLOSEOUT reopen condition (independently authored
   benchmark/spec + pre-registered blind adjudication), not either memo, as the next-step
   source.
7. **The full-audit "18/18 ORACLE_FAIL upheld" is a dev-frame result**; the holdout did not
   re-adjudicate ORACLE_FAIL labels, so do not carry that 18/18 over as a holdout result.

## Stop doing

- No new capability runs while there is no valid referee; the queue is exhausted.
- Do not count keepalive15+ or let any keepalive repeat enter the claim ledger; T4 warmth is
  not evidence. (The T4 session itself has been held at ~1.3 CU/hr while warm, before filler
  compute.)
- No SomaFuzz v2 or probe retune; the 72-text dev frame and 79-unit holdout are consumed. The
  22+9 confirmed wrongs are regression seeds only, never a fresh evaluation frame.
- Do not call the 63/63 same-author control independent; do not call the gate validated; do not
  report "oracle-clean" for any prior score.
- If the next instrument fails its pre-registered gate, write the close-out and stop; do not
  spawn another idea.

## Evidence
- [SOMA_CONSOLIDATED_HANDOFF.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md) (12:50Z update)
- issue #70 comments 10:17-12:47Z
- [SOMAFUZZ_V1_HOLDOUT_ADJUDICATION_RESULT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V1_HOLDOUT_ADJUDICATION_RESULT_2026-12-21.md)
- [SOMAFUZZ_FULL_AUDIT_RESULT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_FULL_AUDIT_RESULT_2026-12-21.md)
- [SOMAFUZZ_CONTROL_V0.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_CONTROL_V0.md)
- [SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md)
- [NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_2026-12-21.md), [NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md), [NEXT_MOONSHOTS_POST_KILLS_CLOSEOUT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_CLOSEOUT_2026-12-21.md)

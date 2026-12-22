# Post-kill appendix — The Opposition: blind-audit the referee (≤2 h)

**Decision.** Run one experiment only: a role-isolated, label-blinded audit of SomaFuzz's
`CLEAN` vs `ORACLE_FAIL` labels on accepted C answers. It is CPU-only and does not disturb the
T4 keepalive driver.

## Why this is the best two-hour shot

The three follow-ups from the last refresh are closed: SomaWitness prompt repair got 0/5;
Oracle Forge extended the SQL/Rust audit but left v0.2 oracle-clean Fresh at 19/34, below the
kill floor; SomaSynth was closed because transcription from the contract alone solved its tasks.
Another capability prompt now has a very low prior.

The one reusable positive asset is the SomaFuzz gate. Its 63/63 false-rejection control passed,
but the report explicitly admits that **the same agent wrote the Python oracles and the C
references; it was not blinded**. We just learned from SomaSynth that same-author,
answer-revealing artefacts can look excellent (10/10 and 6/6) and mean little.[control][synth]
Before spending more GPU on claims scored by this gate, test whether its labels survive an
independent reading of the prompt. A failure here matters more than another 1/5 capability probe.

The other untouched moonshots are weaker fits for two hours: **Soma Colosseum** needs task
writers, anchors, an auditor and a transfer test; **Autopoietic Soma** needs an agent/tool trace
loop that this code-generation setting does not have; **The Cartographer** would mostly relabel
the already-visible math/rle/graph failures without testing an intervention. The Opposition can
test the claim we already rely on, with receipts, in the time available.

## The 105-minute protocol

1. **Freeze a blind sample (15 min).** From the 72 accepted texts with gate labels in
   [`somafuzz_gate_v0_rescore.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_gate_v0_rescore.json),
   draw by the fixed seed `20261224` **8 `CLEAN` and 8 `ORACLE_FAIL`** tasks, covering all five
   core families and at least two other families. Recover the accepted C text via
   `experiment_somafuzz_v0.extract_accepted` from
   [`n1_01_somacross_full448_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json).
   Write one shuffled JSONL containing **only task prompt and candidate code**, with opaque case
   ids. Strip verdicts, task ids, source/alt-arm fields, oracle/harness code and all prior audit
   traces. Hash the sample list before any review.
2. **Two fresh-context reviewers (60 min).** Separate reviewer instances (preferably different
   model families; context separation alone is not model independence) see only that bundle.
   Each returns `CLEAN`, `WRONG`, or `UNCERTAIN` per case, and for every `WRONG` an executable
   counterexample: input, expected output from the stated prompt, and observed candidate output.
   They may not read the oracle, harness, gate labels, or one another's output.
3. **Adjudicate only executable witnesses (15 min).** For every `WRONG`, check the input is
   inside the prompt's stated preconditions, run the candidate, and confirm the discrepancy.
   A claim without a legal witness is not a failure. Resolve disputed spec readings against the
   prompt text; do not use the original Python oracle as authority.
4. **Tally (15 min).** Compare two-reviewer decisive labels and verified witnesses to the gate
   labels. Report the 16 case ids, hash, reviewer outputs and any witness.

## Pre-registered gate and kill-shot

**Keep the gate** only if no `CLEAN` sample has a confirmed counterexample, no `ORACLE_FAIL`
sample is confirmed correct under the prompt, and **both** reviewers independently assign the
gate's same verdict on at least **14/16** cases (`UNCERTAIN` counts as disagreement). Passing
supports only the gate on this small sample — it is not a capability result and does not
estimate the gate's error rate precisely.

**Kill-shot:** any confirmed `CLEAN` answer that is wrong, or any confirmed `ORACLE_FAIL` answer
that is correct, suspends SomaFuzz as a `CLEAN` authority and triggers a full 63-task audit.
If reviewers disagree without a legal witness, record `UNRESOLVED`, not pass. Cost: about two
hours of CPU/reviewer time, **0 CU**, no model training.

[control]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_CONTROL_V0.md>
[synth]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMASYNTH_V0_2_AUDIT_2026-12-21.md>

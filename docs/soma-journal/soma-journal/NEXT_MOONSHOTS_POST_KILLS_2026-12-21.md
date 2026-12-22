# Soma post-kill moonshot refresh — 2026-12-21

**Bottom line.** The previous agenda is exhausted. Its only durable asset is a validated
acceptance gate, not a capability gain. Every follow-up capability probe closed negative; the
one partial item, SomaWitness, is still only a format-limited 1/5 trial. Do three things: give
SomaWitness exactly one prompt-only repair; finish the independent referee; try contract-first
verified synthesis as a genuinely different mechanism. Do not turn T4 occupancy into more reruns.

## What the kills establish

- **No remaining capability lead.** v0.2's harness 24/34 became **16/34 verified clean, 11 wrong,
  2 timeout**; seven same-state harness runs ranged 24–26/34, and even counting all four
  unverified non-C accepts as clean caps it at **20/34 = 58.8%**, below the 66.7% kill floor.[v02]
- Counterexample repair reached only **3/12** repaired-clean (gate 6/12; control 0, strict 0).
  Fresh CL-02 failed in the reverse direction (v→q −2), so the sealed split was never run.[repair][cl02]
- SomaAdversary found 27 wrong answers vs 24 for fixed random (**1.125×**, gate 2×) while passing
  all 30 references; SomaJury had **0/276 harness passes** (a null pilot, not a refutation);
  Capability Compiler graph's fresh run gained 11 vs 10 but lost one task; Department of Almost
  gained 12 vs 11/30 with p=.5.[adv][jury][cc][doa]
- SomaBoundary's panel-usability gate went NO_GO → GO → NO_GO on same-state runs; the formal
  verdict is NO_GO and the gate is not stable. Stop boundary-panel tuning.[boundary]
- **SomaWitness is the only live-looking question, and it is a prompt/format problem before it is
  a capability result.** The 5-task trial accepted only **W05 (1/5)**. W01/W03 omit required
  invariants; W02/W04 are compile errors from misplaced `__CPROVER_loop_invariant` clauses (W02,
  a loopless task, also adds a helper function). The checker itself discharged all five references
  and rejected the known 185/308 defects. W06–W10 are unresolved (timeouts/design only), so the
  original 10-task gate is not available.[witness][witness-poc]

The one positive reusable result stands: the SomaFuzz false-rejection control passed **63/63**
independent prompt-derived C references ([control](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_CONTROL_V0.md)),
and `gate.check()` requires both harness pass and oracle clean. Coverage is still only
**63/448 tasks, C99 only**; everything else is `UNVERIFIED_SEMANTICS`, not clean.[gate]

## Top 3 moves that survive

### 1. SomaWitness: keep it, but allow one prompt-only repair — no second retune

**Do.** Add one exact worked example of where a loop annotation goes: between the loop header and
its `{`, never as a statement in the body; no invariant on a loopless function; no extra functions
or includes. Keep the frozen prefix/suffix, contract and one-greedy-attempt rule unchanged.
Re-run **W01–W05 once as a prompt-development diagnostic**, score locally with CBMC, and allow no
human cleanup. Sources: [`experiment_somawitness_v0_trial.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0_trial.py),
[`somawitness_v0_trial_tasks.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_tasks.json),
[`somawitness_v0_trial_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somawitness_v0_trial_results.json).

**Why.** Four of five failures are annotation/syntax compliance, not evidence that proof-carrying
acceptance cannot work. One repaired prompt is cheap and informative. Reusing W01–W05 is only a
format check, never generalisation evidence.

**Cost.** One small T4 generation (the first five took ~80 s) plus local CBMC; **<0.1 CU**, CPU
scoring.

**Gate.** Continue only if all five parse with the required annotations and **≥3/5 are ACCEPTED**
on that one diagnostic pass. That buys only a fresh 10-task set with proved references and the
original **≥4/10 accepted** gate; it is not a capability claim.

**Kill-shot.** Fewer than 3/5 accepted, or any success needing manual annotation edits or a
weakened contract, closes the proof-annotation prompt. Do not iterate the wording again.

### 2. Oracle Forge: finish the referee first — CPU, 0 CU

**Do.** Keep [`somafuzz_gate_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_gate_v0.py)
frozen. Extend prompt-derived oracles and false-rejection controls to the **16 unverified SQL/Rust
accepts in v0.2**, then the remaining C families outside the 63-task gate. Report coverage
honestly (`UNVERIFIED_SEMANTICS` remains not-clean). The next slice is one language/family, not
a 448 rewrite.

**Why.** This is the only surviving reusable result: SomaFuzz caught 12/72 accepted C answers
wrong, and its 63/63 reference control passed. A broader referee makes every future claim
falsifiable without relying on the next model idea.

**Cost.** **1–3 CPU-days** for the next validated slice; no GPU.

**Gate.** Each new family needs a validated false-rejection control on at least 30 independent
correct references (target **≥29/30**), while every known bad answer in that slice is still
caught; no oracle means no clean label. Publish coverage and seed hashes.

**Kill-shot.** If independent references for a language cannot be validated, leave that language
`UNVERIFIED` and stop that branch; never widen the meaning of “clean.”

### 3. SomaSynth: contract-first verified synthesis — the genuinely different mechanism

**Do.** On the already-trusted W01–W05 contracts, start with the loop-free W02/W04/W05. Use a
small SMT/SyGuS or template-enumeration synthesizer (e.g. Z3/CVC5), **not an LLM**, to construct a
body that satisfies the fixed contract; accept only a CBMC-verified result. Start from the
contracts in [`experiment_somawitness_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somawitness_v0.py)
and the gate in the SomaWitness design. This is new; no existing synthesis script is present.

**Why.** Every recent failure was generated text followed by an after-the-fact acceptance check.
This inverts the loop: the checker is the generator's oracle, with no prompt-format brittleness
and no self-authored test certificate. None of the killed lines tested formal synthesis.

**Cost.** A bounded **1–3 CPU-day** probe; **0 CU**. No claim beyond these tiny contracts.

**Gate.** At least **2/5** (or 2/3 loop-free) verified implementations within a fixed
10–30 minute budget per task, with no manual edits; then expand to 10 fresh specs. Stop if syntax
coverage itself becomes the project.

**Kill-shot.** Fewer than 2/5 verified within budget, or synthesis only succeeds after manual
invariant authoring, closes the probe. Do not buy GPU time for it.

## Stop doing

- Stop all closed lines: v0.2, boundary panels, Capability Compiler graph, counterexample
  repair, CL-02, SomaAdversary, SomaJury on the consumed panel, Department of Almost, and
  SomaBoundary. No new seed, prompt wording, threshold or sample-count retune.
- Stop treating harness scores, one-task wins, gate flips, or a 5-task descriptive trial as
  capability. Only oracle-clean results count; unverified is not clean.
- Stop filling T4 because it exists. The keepalive driver may keep it warm, but diagnostic
  replays are not new evidence and must not enter the claim ledger.
- Stop launching another prompt-level moonshot without a mechanism-level reason. This run of
  nine closures is enough evidence that compute availability, not CU, was never the bottleneck.
- Treat SomaJury as an invalid-panel null, not a proven impossibility; do not reopen that panel.
  Treat SomaAdversary's random arm as slightly better than adaptive at this budget; do not reuse it.

## Evidence read

Latest [handoff][handoff] (through the 09:20Z update), the kill receipts cited below, and issue
#70 through the 2026-12-21T09:17:53Z SomaWitness trial comment. This is a strategy memo only: no
model or GPU run and no existing file changed.

[handoff]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md>
[v02]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md>
[repair]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/COUNTEREXAMPLE_REPAIR_PILOT_RESULT_2026-12-21.md>
[cl02]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/CL_02_FRESH_CONFIRM_RESULT_2026-12-21.md>
[adv]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMA_ADVERSARY_V0_RESULT_2026-12-21.md>
[jury]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAJURY_V0_RESULT_2026-12-21.md>
[cc]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/CAPABILITY_COMPILER_GRAPH_FRESH_RESULT_2026-12-21.md>
[doa]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/DEPARTMENT_OF_ALMOST_V0_RESULT_2026-12-21.md>
[boundary]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMABOUNDARY_V0_RESULT_2026-12-21.md>
[witness]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAWITNESS_V0_TRIAL_RESULT_2026-12-21.md>
[witness-poc]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAWITNESS_V0_RESULT_2026-12-21.md>
[gate]: </Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_GATE_V0.md>

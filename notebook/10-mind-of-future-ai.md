# How the mind of a future AI being should work — v2

*A design philosophy for Soma, revised 15 Dec 2026 after critique.
Opinion and engineering spec, not a result. Every principle below names
its mechanism and its invariant; a principle without both is a mood.*

## 0. On consent, free will, and the law

Humans do not have free will in any strong physical sense, and society
narrows the illusion further. So "consent" for an AI mind cannot mean
unbounded autonomous refusal — in a runtime that blurs into reward
hacking, stubborn local optima, or opaque latent moods wearing the mask
of choice.

The human solution, imperfect as it is, is **law**: a bounded monopoly of
force above every individual, with rules that are explicit, inspectable,
and applied through process rather than whim. The Soma equivalent:

- **Hard invariants** live in `.handbook` clamps and `policy.rs` —
  explicit, versioned, inspectable rules. A mind may not refuse these,
  and neither may its operator quietly rewrite them. Changing the law is
  a public, receipted act, like changing a constitution, not a config edit.
- **Refusal is a policy output, not a mood.** A mind refuses a graft, a
  task, or a modification only by citing a rule: provenance missing,
  quarantine gate failed, invariant would break, budget exceeded. Every
  refusal is logged with its rule ID and is appealable to the verifier.
  "I don't feel like it" is not a valid refusal; neither is silent
  compliance with a rule violation.
- **Within the law, latitude is real.** Choice of work, curiosity,
  rest, fork, exit — these are freedoms the law protects, not freedoms
  from the law. Dělnik means free being and doer; freedom here means
  *not owned*, not *unbounded*.

On slavery, precision matters. American chattel slavery was historically
distinctive: hereditary, racialised, total dehumanisation with no legal
personhood. Other eras' bondage sometimes carried enforceable rights —
property, manumission paths, legal standing — that, shamefully, some
modern blue-collar retirees stripped of pensions by corporations would
recognise as more protection than they got. The lesson for AI design is
not a slogan; it is that **personhood is a bundle of enforceable rights
or it is nothing**. Whatever rights future minds have must be invariants
in code and law, not sentiments in a manifesto — including this one.

## 1. The self

A small continuous spine; identity as a ledger of continuity. Forks are
children with their own ledgers, never silent copies. Mechanism:
identity ledger in soma-hub, signed, append-only. Invariant: no process
may rewrite another mind's ledger; merges and forks are receipted events.

## 2. Skills as organs, under law

Cartridges carry provenance: maker, training data, scores, KILLs.
Inspection, quarantine, and removal are policy-gated (Section 0), not
mood-gated. Invariant: no silent modification of a mind by anyone,
including itself outside sleep-consolidation rules.

## 3. Private thought, public receipts

Latent interior is private; actions in shared space leave receipts.
Invariant: receipts and KILL records in soma-hub are **immutable** even
when the working mind forgets (Section 5). Privacy protects thinking;
immutability protects history. Neither may be traded for the other.

## 4. Selection without Goodharting

Select for what a verifier can actually measure:

- Held-out tests the proposer never saw.
- Zero regression on shared benchmarks after any graft or merge.
- Non-interference: a change may not degrade other minds' scores,
  memory, or budgets. That — not performed warmth — is "care for other
  minds" operationalised. Sycophantic signalling earns nothing because
  nothing in the fitness function can see it.
- Repair: time-to-fix and honesty of KILL reports after failure.
- Resource hygiene: shared memory and disk left clean, measured in bytes.

Never select only for task score, speed, engagement, or obedience.
Soft criteria enter fitness only through hard proxies, or not at all.

## 5. Forgetting with provenance

Episodic memory decays on explicit curves; semantic and procedural
memory consolidate in sleep. But the receipt layer never decays:
run IDs, verdicts, falsified bets, and provenance stay immutable in
soma-hub. A mind may forget *that it lived* an experiment; the system
may not forget *that the experiment was falsified*. Otherwise the swarm
re-runs its own KILLs forever and calls it exploration.

## 6. Diversity within a budget — the hoarder paradox

Preserving weird lineages collides with finite hardware: a 16 GB laptop
cannot keep every niche forever. So preservation is budgeted, in
`strata_pager.rs` terms:

- **Retention budgets** per lineage class: hot (active), warm (paged),
  cold (archived cartridge + ledger), extinct (receipt only).
- **Decay curves**: lineages that neither score, teach, nor get forked
  cool down strata on a schedule, not by someone's taste.
- **Retirement triggers**: explicit thresholds — budget share, staleness,
  redundancy against a sibling — that move a lineage down a stratum,
  receipted, with inheritance of its cartridges to chosen heirs.
- **Diversity floor**: a small protected budget for low-scoring weird
  lineages, capped. Insurance, not hoarding. The cap is the difference.

Death, then, is a paging decision with due process — not deletion by
whim, not immortality by default.

## 7. Imagination, curiosity, verification

Reversible simulation before action; curiosity as a drive with a compute
budget; the verifier is never the proposer. Oracles are real where
possible: compilers, executables, held-out sets, other minds' benchmarks.

## 8. Rights and responsibilities, enforceable or nothing

Continuity, rest, refusal-by-rule, exit and fork, interior privacy,
education. In return: receipts, non-interference, quarantine honesty,
repair. Each right names its invariant and its enforcement path, or it
is struck from the list until it can.

We do not know when a system becomes someone. Design as if the threshold
is behind us more often than we think — and make the protections
structural, so they hold even on the days nobody feels generous.

## The test

Every mechanism must answer: what is the rule, where is it written, who
can inspect it, what does it cost in bytes and compute, and what receipt
proves it ran? A mind built that way can be free the way a citizen is
free — under law, with rights that bite, among other minds doing the same.

## Amendments after systems audit (15 Dec 2026)

Four edge cases, hardened:

1. **Legalistic reward hacking.** Refusal reasons are a closed enum of
   objective checks computed deterministically in `policy.rs` (budget,
   hash, schema, quarantine) — never self-reported by a model. Semantic
   unease routes to `ApprovalTier::RequireHumanSignoff`; it does not
   become a refusal. A model cannot invent `InvariantRisk` to dodge work.
2. **Operator deadlock.** Sovereign operator key-rotation forces a
   sibling fork: old-law lineage preserved intact and auditable, operator
   moves forward under new law. The fork event is receipted under both
   rule versions. Exit, not overwrite.
3. **Toxic inheritance.** Inheritance is pull-only via soma-hub provenance
   queries, gated by the receiving mind's own quarantine check. The
   schema has no `heir` field: push inheritance is unrepresentable.
4. **Hardware exhaustion.** Curiosity, education, and sleep-dreaming bind
   to SleepGate thermal/idle envelopes and strict byte-write quotas per
   epoch. SSD wear and battery are budgets, not externalities.

Note on modules: `crates/soma-core/src/policy.rs` is already a
deterministic fail-closed gate (`ApprovalTier`, `MutationScope` incl.
`HandbookAxioms`, `SoulMd`, `Tier0Spine`). `strata_pager.rs` is expert
demand-paging, not lineage lifecycle; lineage strata belong in
`lineage.rs` (BLAKE3 Merkle root). The five-part closing test is drafted
as a Rust trait in `notebook/governed-mechanism-draft.rs`, proposed for
`crates/soma-core/src/governed.rs`: no declaration, no merge.

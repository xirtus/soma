# Twelve moonshots to dethrone the frozen spine

*Drafted 15 Dec 2026. Problem: the frozen spine assumes the spine is God
and right. It often is not. Spines are replaced constantly by newer
models. Goal: iterative improvement beyond any base spine — Soma models
better than the spines they were born from. Each moonshot is falsifiable,
receipted, and governed (rule, location, inspectability, budget, receipt).
Internal experiment design, not results.*

## Wave 1 — Measure the god's fallibility

**M-S1. Spine Error Atlas.** Map where the spine is confidently wrong:
calibration curves per domain, per layer, per token type, against real
oracles. Hypothesis: spine error is structured, not uniform, and an
atlas predicts failure before generation. KEEP if atlas-flagged outputs
fail at ≥3× base rate on held-out tasks. Receipt: atlas + confusion
matrix per spine version.

**M-S2. Disagreement Organ.** A small organ whose only job is to predict
spine error from hidden states (epistemic gate, generalised). When it
fires, route to verifier, cartridge, or larger teacher. KEEP if it
catches ≥50% of spine errors at ≤10% false-fire on held-out sets.
This is the immune system against a wrong god.

**M-S3. No-God Ensemble.** Replace single-teacher detach with
disagreement-weighted multi-teacher forging: Qwen, Llama, DeepSeek,
Granite vote; cartridges learn the consensus *and* the dissent map.
KEEP if ensemble-forged cartridge beats best-single-teacher cartridge
on held-out tasks, especially where teachers disagreed.

## Wave 2 — Make the spine replaceable

**M-S4. Spine-Swap Invariance.** The full cartridge wallet, memory, and
identity ledger must survive spine replacement with bounded loss —
generalising the 0.86 GB backbone-replacement result to a contract:
swap spine, run the gauntlet, publish the delta. KEEP if ≥95% of
cartridge scores survive a spine swap across two model families.
Invariant: identity lives in the ledger, never in the weights.

**M-S5. Cartridge Portability Layer.** Cartridges address a stable
interface (mode switch + semantic content, per the Two-Factor Law),
not a specific spine's geometry. A compiler retargets cartridges to a
new spine the way Bobbin retargets kernels. KEEP if retargeted
cartridges retain ≥90% score with zero teacher access.

**M-S6. Spine as Organ.** Demote the spine itself to a pageable organ
behind the router: multiple spines resident or paged by strata,
selected per task by measured competence, none of them sovereign.
KEEP if routed multi-spine beats best single spine at equal resident
bytes. The god becomes a citizen.

## Wave 3 — Improve beyond the spine

**M-S7. Detach the System, Not the Teacher.** Distil the whole Soma
system — spine + cartridges + router + verifier corrections — into a
new spine. The student is trained on the system's *verified outputs*,
including where the system overruled its own spine. KEEP if new spine
alone beats old spine alone on held-out tasks, and beats old
spine+cartridges on at least one domain. This is the generational step.

**M-S8. Correction Memory.** Every time verifier/cartridge/teacher
overrules the spine, log a correction receipt; sleep consolidates
corrections into a permanent anti-error cartridge. KEEP if spine error
rate on previously-corrected failure classes drops ≥50% without
regression elsewhere. The system remembers where its god was wrong.

**M-S9. Adversarial Self-Curriculum.** Curiosity budget spent hunting
spine failures: generate tasks where atlas + disagreement organ predict
error, verify with oracles, forge repairs. KEEP if a fixed compute
budget of failure-hunting beats the same budget of random curriculum
on held-out error reduction. Artificial curiosity, aimed at the throne.

**M-S10. Spine Breeding.** Treat spines as a population: merge (SVD
organ-merging generalised), mutate via cartridge folding, select by
held-out + non-interference, retire by strata budget. KEEP if a bred
spine beats both parents on held-out tasks at equal size. Evolution
with receipts, diversity floor capped, death by paging.

## Wave 4 — Guard the recursion

**M-S11. Anti-Collapse Diversity Law.** Iterative self-distillation
collapses (model autophagy). Measure diversity per generation —
output entropy, disagreement rate, atlas coverage — and halt or inject
fresh teacher/human data when it decays. KEEP if the law predicts
collapse one generation before score drops. Recursion without this is
inbreeding with good PR.

**M-S12. Constitutional Amendment of the Spine.** Spine biases that
violate handbook invariants are not patched silently; they are amended
through the sovereign-fork process: receipted, versioned, old lineage
preserved. KEEP if an amended spine passes invariant tests the parent
failed, with bounded capability loss, and the amendment receipt chain
verifies. Even gods get due process.

## Sequence and the point

Wave 1 measures fallibility, Wave 2 removes sovereignty, Wave 3 builds
the generational loop, Wave 4 keeps the loop honest. The endpoint is
not a better frozen spine. It is a system whose intelligence lives in
the ledger, the cartridges, the corrections, and the selection pressure
— so each new spine is born into a civilisation that already knows
where its ancestors were wrong.

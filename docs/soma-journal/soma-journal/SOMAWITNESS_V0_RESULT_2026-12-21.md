# SomaWitness v0 — proof-carrying acceptance probe result (2026-12-21 ~08:57Z, CPU)

**Partial proof-of-concept; the full gate is NOT met; no model trial yet.**

Installed CBMC 6.11.0 (Homebrew arm64 bottle) and tested C pre/post/loop-contract flow
(goto-cc → goto-instrument apply-loop-contracts/enforce-contract → cbmc).

- **Discharged 5 of 10 spec-derived references** over all in-precondition inputs:
  W01 isqrt_u16 14/14 (0.67 s), W02 biquad_q15_value (185 clamp) 30/30 (15.7 s),
  W03 slab_alloc_u32 (300) 102/102 (0.08 s), W04 sum_multiples_below_u64 5/5 (0.02 s),
  W05 dot2_i32_exact 10/10 (18.8 s).
- **Rejected**: R185 clamp-omitted mutant (postcondition FAILURE, 1/29); R308 observed
  isqrt_u32 candidate at x=1 (division-by-zero FAILURE).
- **W06 literal isqrt_u32**: proof timed out (300 s, SAT+SMT2; 32-bit product invariant).
  W07–W10 design-only. R300 rejected by annotation incompleteness (no loop invariant),
  not by a CBMC value counterexample.
- No model was called → no annotation-success rate. Gate (references prove, 185/308
  rejected, model supplies ≥4/10 annotations one attempt) **not met**.
- Next: finish W06–W10 annotated references, then the one-attempt 10-task model trial.
- Receipts: `somawitness_v0_results.json`, `somawitness_v0_protocol.json`,
  `experiment_somawitness_v0.py`, design `SOMAWITNESS_V0_DESIGN_2026-12-21.md`.

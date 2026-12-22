# SomaWitness v0 — 5-task model trial (2026-12-21 ~09:17Z, T4 generation + Mac CBMC)

**DESCRIPTIVE_ONLY: 1/5 accepted** (W05 dot2_i32_exact); `gate_claim_allowed=false`.
Trial scope = the 5 discharged references W01–W05 only (W06–W10 still open). One greedy annotated
C attempt/task from Qwen2.5-Coder-1.5B-Instruct; pre-registered `swt_6240b60b97f2e21f` before tokens.
Generated on T4; scored with CBMC 6.11.0 locally via `--score-only` (T4 lacks CBMC).

| task | verdict |
|---|---|
| W01 isqrt_u16 | ANNOTATION_INCOMPLETE |
| W02 biquad_q15_value | COMPILE_ERROR |
| W03 slab_alloc_u32 | ANNOTATION_INCOMPLETE |
| W04 sum_multiples_u64 | COMPILE_ERROR |
| W05 dot2_i32_exact | **ACCEPTED** (10 props, 0 failed, 9.97 s) |

- No ≥4/10 gate claim possible (scope 5; only 1 accepted).
- Files: `somawitness_v0_trial_results.json`,
  `somawitness_v0_trial_results.generation.json`, task/protocol/staging manifest,
  `experiment_somawitness_v0_trial.py`. See earlier SOMAWITNESS_V0_RESULT for W06–W10 gaps.
- Interpretation: proof-carrying annotation one-attempt yield is low at this model/prompt; this
  does not invalidate the checker (references discharge 5/5), but no annotation-success claim.

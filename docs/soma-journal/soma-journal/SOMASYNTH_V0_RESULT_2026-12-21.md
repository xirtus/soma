# SomaSynth v0 — contract-first SMT/CEGIS probe (2026-12-21 ~09:48Z, CPU)

**Gate MET on the loop-free branch.** CEGIS: hand-written sketch family → independent
spec-oracle tests → Z3 QF_BV full-input equivalence → counterexample feedback.
Synthesized + CBMC-verified **W02 biquad_q15_value, W04 sum_multiples_below_u64,
W05 dot2_i32_exact** — 3/3 loop-free, 3/5 overall. W01/W03 (loop-bearing) NOT attempted.

- Frozen SomaWitness contracts used verbatim; SomaWitness CBMC scorer ACCEPTED all three
  (30/30, 5/5, 10/10 properties; 0 failed). Spec-oracle boundary+random with UBSan:
  75/82/81 vectors PASS. Synthesis 15.77/1.02/0.03 s; CBMC 16.33/0.03/21.28 s; total 55.6 s
  under a 600 s/task budget; 0 manual per-input patches; reference body NOT used.
- **Caveat:** sketch families are hand-written; this is contract-guided completion within a
  supplied grammar, not open-ended synthesis. W01/W03 need loop invariants; v0 has none.
- Gate rule: GO if ≥2/5 (or ≥2/3 loop-free) contracts return CBMC-verified implementation
  within budget without manual per-input patch/invariant. Decision:
  **GATE_MET_LOOP_FREE → expand to fresh 10-spec set**.
- Files: design `SOMASYNTH_V0_DESIGN_2026-12-21.md`, script
  `experiment_somasynth_v0.py`, results `somasynth_v0_results.json`.

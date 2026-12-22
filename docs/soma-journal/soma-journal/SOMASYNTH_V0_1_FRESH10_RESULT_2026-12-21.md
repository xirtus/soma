# SomaSynth v0.1 fresh-10 — GO (2026-12-21 ~09:55Z, CPU)

**GO_FRESH10: 10/10 fresh contracts F01–F10 SYNTHESIZED_CBMC_VERIFIED** (gate ≥4/10; seed
20261222; 600 s/task budget; whole run 4.65 s; 0 manual per-input patches; 0 manual body edits).

- All 10 contracts were CBMC ACCEPTED via the frozen SomaWitness scorer with zero failed
  properties; candidate-verbatim contracts; boundary+random oracle harness PASS (762 vectors).
- Pre-seal validation: 10/10 references ACCEPTED, 10/10 oracle PASS, 10/10 return-0 mutants
  REJECTED. 61 Z3 checks (51 SAT, 10 UNSAT, 0 unknown), 36 counterexamples.
- **Caveats:** sketch families are hand-written and tasks/families co-authored → contract-guided
  completion in a supplied grammar, not open-ended synthesis/capability. Protocol sealed after
  a 60 s smoke had already seen 10/10 (two pre-seal bug fixes documented) → **not a blind
  prediction**; single deterministic seed, no repeat-variance study.
- Exploratory, not in gate: W01/W03 loop-bearing accepted only with the full reference-derived
  invariant atom set; no proper subset accepted (W01 8 rejected/6 timeout; W03 6 rejected) —
  feasibility look at invariant-candidate completion, not automatic invariant synthesis.
- Files: `SOMASYNTH_V0_1_FRESH10_DESIGN_2026-12-21.md`, `somasynth_v0_1_protocol.json`,
  `somasynth_v0_1_fresh_tasks.json`, `somasynth_v0_1_reference_validation.json`,
  `experiment_somasynth_v0_1_fresh.py`, `somasynth_v0_1_results.json`,
  `somasynth_v0_1_loop_explore_results.json`.

## Independent audit (2026-12-21 ~10:16Z) — CONFIRMED_WITH_CAVEATS; capability reading withdrawn

Audit report `SOMASYNTH_V0_1_AUDIT_2026-12-21.md` (+ .json). It independently reran the run:
8 sealed sha256 match; 10/10 SYNTHESIZED_CBMC_VERIFIED again; 4.65→5.83 s timing only; 61 Z3
calls (51 SAT/10 UNSAT/0 unknown), 36 cex, 31 CBMC props 0 failed, 10/10 ACCEPTED, 762
vectors PASS; synthesis path does not read reference_body and has no hard-coded answers.
BUT:
- **Self-answering contracts:** 6/10 ensure RHS is literally the answer C expression
  (F05–F10); F01/F04 complete case tables; F02/F03 full characterizations. Auditor's
  transcription probe — copy one body per task from its postcondition, not from any sketch —
  got **10/10 CBMC ACCEPTED, 0 failed props, 10/10 boundary PASS**. A trivial one-candidate
  family is the answer itself.
- Preregistration is **post-smoke confirmation**: a 60 s smoke (10/10) preceded the seal; two
  pre-seal edits (F03 contract, F06 signedness) with no prior version retained. Hash-sealing
  only rules out post-hoc cherry-picking.
- Freshness is only a new instance of the same microfunction template (max prompt Jaccard vs
  W01–W05 0.250); families contract-derived/co-authored.
- Loop exploratory: W01/W03 accepted only with full reference-derived atom set, all proper
  subsets rejected — not invariant synthesis.

**Conclusion:** the 10/10 gate outcome is real/reproducible but is post-smoke confirmation
on self-answering contracts; no synthesis-capability evidence. Downgrade/close SomaSynth
claim; a future edition would need independent natural-language specs + non-answer-revealing
contracts.

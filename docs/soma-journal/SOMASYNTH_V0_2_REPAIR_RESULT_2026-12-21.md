# SomaSynth v0.2 repair (post-audit) — 6/6 verified, transcription control passes

**REPAIR_FEASIBLE, provisional pending independent audit.** Six new tasks V01–V06, NL-first
relational/quantified contracts (no `return_value == answer` RHS, per builder): order+minimality,
64-bit inequalities, exists k: x=2^k, pointer sortedness+permutation-of-old, forall byte
relation, order+membership.

- Sealed protocol (seed 20261223, 600 s/task) written before validation/control/synthesis, no
  pre-seal smoke. Sealed run: **6/6 SYNTHESIZED_CBMC_VERIFIED** (0 failed props, 469 boundary
  vectors PASS), 19 Z3 checks (13 SAT/6 UNSAT), run 3.82 s, 0 manual patches.
- **Mandatory transcription control: 5 harvested candidates, 0 accepted** (V03 returns 0/1,
  V06 returns a/b/c); control pass. **Caveat:** these 5 candidates cover only 2 of 6 tasks —
  the other 4 had no syntactically extractable candidate. Independent audit will test
  hand-transcription for all six.
- Validation: 6/6 refs accepted, 6/6 oracle PASS, 6/6 mutants rejected. Disclosure: a
  post-seal validation-only 1-arg macro bug required a script-shim variadic fix, recorded as
  protocol amendment before any synthesis; tasks/families/seed/gate unchanged.
- Families hand-written → contract-guided completion, not capability. v0.1 result NOT reused.
- Files: `SOMASYNTH_V0_2_REPAIR_DESIGN_2026-12-21.md`, `somasynth_v0_2_protocol.json`,
  `somasynth_v0_2_tasks.json`, `somasynth_v0_2_results.json`,
  `somasynth_v0_2_transcription_control.json`, `experiment_somasynth_v0_2.py`.

## Independent audit (2026-12-21 ~10:28Z) — gate reproducible, substantive repair FAILS

`SOMASYNTH_V0_2_AUDIT_2026-12-21.md` (+.json). Reproduced hash-identically: 6/6
SYNTHESIZED_CBMC_VERIFIED; 19 Z3 (13 SAT/6 UNSAT); 228 CBMC props 0 failed; 469 boundary
vectors PASS; 6/6 refs/oracle/mutants. Protocol sealed before validation/control/synthesis
(timeline verified); post-seal validation-only shim disclosed and exact old hash reproducible.

**DECISIVE — contracts are still semantically self-answering.** Auditor wrote one loop-free
body per task directly from the ensures text (no sketch, no Z3), each distinct from candidates:
V01 `y=x+7u; return y-(y%8u);`; V02 `s=a+b; return (s+1)/2;`; V03 literal 32-term OR;
V04 six-case sorted permutation; V05 four OR-ed byte terms; V06 max of a,b,c.
**6/6 CBMC ACCEPTED (323 props/0 failed), 6/6 boundary PASS.**
Transcription control is inadequate: 5 candidates only on 2/6 tasks (0 on V01/V02/V04/V05).
Novelty thin: 5/6 are adjacent variants of v0.1 contracts; only V03 new. Surviving claim is
only contract-guided completion in supplied grammars; **no algorithm-discovery/capability
evidence. v0.1 capability claim stays withdrawn; close SomaSynth.**

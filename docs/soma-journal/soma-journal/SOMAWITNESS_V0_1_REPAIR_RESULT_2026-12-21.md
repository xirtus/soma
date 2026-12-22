# SomaWitness v0.1 prompt-repair trial — result (2026-12-21 ~09:36Z)

**Description only: 0/5 ACCEPTED** — repair failed; close SomaWitness prompt-repair line.
Same 5 discharged tasks (W01–W05), same model/decode, one greedy attempt; new prompt adds
FROZEN/BODY/loop-invariant placement rules, CBMC-verified example, self-check, hints, BODY
slot skeleton. Generated on T4, scored with CBMC 6.11.0 via --score-only.

- W01, W03, W05 **ANNOTATION_INCOMPLETE**; W02, W04 **TIMEOUT (120 s)**.
- v0.1 = 0/5 accepted vs v0 = 1/5 (W05). Worse; gate (≥3/5 after prompt repair) not met.
- Diagnostic only; differences in prompt/timing; no generalisation claim, no capability claim.
- Files: `experiment_somawitness_v0_1_trial.py`, `somawitness_v0_1_trial_results.json` +
  generation, `somawitness_v0_1_failure_analysis.json`, design
  `SOMAWITNESS_V0_1_REPAIR_2026-12-21.md`.

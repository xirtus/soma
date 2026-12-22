# SomaFuzz v1 DEV repair — result on the 72-text audit frame (2026-12-21, CPU)

**DEV FIT ONLY — not held-out evidence, no new CLEAN claim.**
Built after the full-frame KILL (22/54 gate-CLEAN false). v1 keeps the frozen v0 verdicts and
augments with prompt/signature-derived probes: extreme-value mutation, scalar sign-flip,
alias same-buffer rewrite, zero-length NULL rewrite, ctype/locale probe, linear-scan
upper_bound oracle, large-index/width constructors.

| metric | result |
|---|---:|
| confirmed false-CLEAN detected | **22 / 22** |
| ORACLE_FAIL retained | **18 / 18** |
| false alarms on 32 remaining CLEAN | **1 / 32** (SFA-fa304678, task 355 find_matching_paren) |

- v1 verdicts: 31 CLEAN / 23 V1_DEFECT / 18 ORACLE_FAIL_RETAINED.
- The single remaining-CLEAN flag is a sibling text of confirmed SFA-e93d5d16 with the same
  `int depth` overflow on a legal 2^31-'(' string. Reported as **label-level false alarm
  pending fresh adjudication** — not a new confirmed defect, no new claim.
- 0 probe errors; ~29 s; preflight 27 checks PASS. 18 ORACLE_FAIL labels were not re-probed
  (inherited from frozen v0 rescore).
- **This is a dev repair fit on the audit labels.** It needs independent adjudication and a
  fresh held-out frame before any gate claim. Do not call v1 a validated oracle.
- Files: `SOMAFUZZ_V1_DESIGN_2026-12-21.md`, `somafuzz_v1.py`, `somafuzz_v1_results.json`,
  `somafuzz_v1_preflight.json`.

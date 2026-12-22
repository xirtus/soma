# SomaJury v0 — result (2026-12-21 ~06:00Z, T4)

**Verdict: `KILL_NO_GO` — 0 accepted candidates in every condition (null result).**

Design: 69-task hard C dev panel = consumed v0.1 28 + v0.2 41 tasks that were frozen v4.12
failures; 40 checker corpora, 3,422 distinct sealed cases; 12 arms, A-specialist/B-partner
pairs; one sampled candidate per arm per task + feedback retry (138+138=276 attempts,
57,195 tokens); T4, 1040.8 s, run_id somajury-v0-20261221T054303Z.

- **0/276 attempts passed the canonical verifier harness.** Errors: 66 missing_accept_nonce_or_nonzero_exit,
  3 forbidden_exit_or_constructor, 4 timeout, misc compile errors. Battery 2×2: both 0,
  only-A 0, only-B 0, **neither 69**. `agreement_count=1`, `agree_and_clean_count=0`.
- All conditions: accepted 0, oracle-clean 0, false accepts 0 (single_A/B, retry_A/B,
  samegate_A/B, jury, jury_agree_only, jury_no_harness). `gate_checks`: every "beats_*" false,
  no_extra_false_accepts true (vacuous) → `gate_verdict=KILL_NO_GO`.
- **Interpretation:** the hard-failure panel produced no single-arm harness pass, so the jury
  vs single comparison was untestable at this budget; this is a null pilot, not evidence the
  mutual-agreement idea can never work. Do not continue/tune this panel; a proper test needs a
  panel with some base solvable candidates and fresh replication.
- Environment: T4 with clang 18.1.3 and system gcc 13.3.0 mapped into the `gcc-15` mode slot
  (no gcc-15 package existed); recorded by the script's mode metadata. The previous T4 session
  had expired idle and a fresh T4 was allocated after A100/L4 503s.
- Files: `soma-next/moonshot/experiment_somajury_v0.py`, `somajury_v0_results.json`,
  `somajury_v0_protocol.json`, prereg/launcher/log under wave338-recovery; design
  `SOMAJURY_V0_DESIGN_2026-12-21.md`.

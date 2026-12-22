# SomaCleanroom v0.2 fresh replication — FAIL (0/4 cheap-kill)

Pre-registered replication sample: same frozen v0.2 and 16-task gates; Qwen2.5-Coder-7B-Instruct
4-bit NF4, now stochastic sampling T=0.2, top_p=0.95, seed 20261235. Screen generation 100.6 s.
Blind reviewers CK5-A and CK5-B: both anchors 8/8, unanimous **all four screen candidates WRONG**:
floor_mod, merge_intervals, schedule_max_profit, edit_distance. Errors included negative-mod
wrong outputs, touching intervals not merged, inverted edit substitution, const-qualified
pointer writes causing strict C99 compile failures.

**Replication rule: supports claim iff cheap-kill ≥3/4 and full 16 ≥8/16. Result 0/4 → FAIL.**
The original greedy 8/16 stays descriptive only and is not replicated; no capability claim.
Per protocol, remaining-12 was not run. Sampling at T=0.2 substantially degraded the candidate.
Report: this file; pre-reg `SOMA_CLEANROOM_V0_2_REPLICATION_PREREG_2026-12-21.md`; generation JSON
`.soma-colab-runtime/wave338-recovery/somac_v02_replication_screen_generations.json`.

## Close-out decision (17:10Z)

The SomaCleanroom v0.2 claim is **closed**: the greedy 8/16 was descriptive; the pre-registered
replication failed 0/4 (anchors 8/8, unanimous). No temperature/prompt tuning or further
candidate-shopping. Publish as a negative robustness finding: Qwen2.5-Coder-7B 4-bit produced
one 8/16 greedy sample that did not replicate under the pre-registered stochastic check.
Do not use this claim as evidence for any other mechanism.

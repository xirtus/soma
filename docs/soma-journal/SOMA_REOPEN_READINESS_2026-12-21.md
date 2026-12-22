# Soma reopen readiness — 2026-12-21 (G0 STOP remains)

Everything needed for a fresh cheap-kill screen is ready **except the protocol's G0 STOP
decision**: the frozen ledger has no positive capability claim still passing its original
gate (independent stop/go verdict PASS_NO_CAPABILITY_CLAIM), so the Cleanroom protocol says
do not run a candidate.

Ready:
- Independent clean-room benchmark: SomaCleanroom v0.2, `SEED_AUDIT_PASS_WITH_CAVEATS` — 16
  fresh tasks, 95 declared expected vectors, two/three oracles, anchors; task SHA 2d034a7b….
  Protocol: fixed 4-task/20-min cheap kill (≥3/4 fully correct to continue), two blind
  reviewers + adjudicator, 8/8 hidden anchors (4 refs + 4 mutants), defect log, fresh
  replication.
- Candidate proposed (not run): Qwen2.5-Coder-1.5B-Instruct greedy one attempt/task,
  no retries, strict C99; not the author model deepseek-flash. Needs G1 identity check,
  signed G2/G3/G4 and a model-independent blind panel before use.
- T4 keepalive23 running under driver (no idle gap); close-out ledger unchanged.

**Blocking decision:** G0 returned STOP because the ledger has no positive capability claim.
To proceed, the operator must explicitly authorize reopening the closed-out capability
programme for this one pre-registered cheap-kill attempt; without that, no candidate call is
made and T4 continues keepalive only.

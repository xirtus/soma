# Soma claim ledger — post-closeout addendum (2026-12-21, 19:45Z)

The frozen ledger of 12:52Z is **not edited**. This addendum records later events only.
**No positive capability claim is open.**

- SomaCleanroom v0.2: 4-task cheap-kill PASS 3/4 (Qwen2.5-Coder-7B 4-bit greedy;
  16-task run 8/16 descriptive) → pre-registered fresh replication **0/4 cheap-kill FAIL**.
  Claim CLOSED; negative robustness finding. See `SOMA_CLEANROOM_V0_2_REPLICATION_RESULT_2026-12-21.md`.
- SomaCleanroom v0.3: fresh sc3_ seed, independent audit PASS_WITH_CAVEATS
  (`SOMACLEANROOM_V0_3_AUDIT_RESULT_2026-12-21.md`), not a capability result.
- H1 hygiene A/B probe (pre-registered G3): Arm A 2/4, Arm B 1/4, both blind reviewers
  anchors 8/8 and exact agreement → **H1 KILL at cheap-kill screen**, no lift comparison,
  no claim. `SOMA_CLEANROOM_V0_3_HYGIENE_SCREEN_RESULT_2026-12-21.md`.
- All earlier SomaFuzz-derived oracle-clean numbers remain WITHDRAWN (frozen ledger).
- Capability program: CLOSED; T4 kept running only as infrastructure (keepalive driver).

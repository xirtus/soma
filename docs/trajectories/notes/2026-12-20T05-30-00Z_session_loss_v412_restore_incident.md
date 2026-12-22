# 2026-12-20T05-30-00Z_session_loss_v412_restore_incident

- **Timestamp:** `2026-12-20T05:30:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-session-incident`
- **Verifier:** `FAIL` via `v4.12 exact restoration and seeding reproducibility` (repaired=False)

## Task
Recover after Colab session loss during seeded v4.12 re-evaluation; test seeding reproducibility; document irrecoverable v4.12 cascade.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Restore /content from tar, rerun per-call seeded and deterministic variants, detect bundle size drift 5.479→5.489, trace to lost Wave326 sort teacher, attempt regeneration, then session expired again and L4 allocation refused.
**Action:**
```
Created incident report T1_03_SESSION_LOSS_INCIDENT.md, posted issue70 comment 7885884554.
```
**Observation:**
```
Pre-loss seeded runs 421/427 (same code+5.479). After restore (5.489 not v4.12): percall 425/428, deterministic 426. Wave326 regen KILL CRC0x00E6FE4E not original0x52C3A1E0. Session expired again; L4 allocation refused.
```

## Verifier Notes
v4.12 cascade was never downloaded; restored runs invalid for comparison. Last valid v4.12=427/448. Session unavailable.

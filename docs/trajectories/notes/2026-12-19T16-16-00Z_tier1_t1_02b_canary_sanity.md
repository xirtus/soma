# 2026-12-19T16-16-00Z_tier1_t1_02b_canary_sanity

- **Timestamp:** `2026-12-19T16:16:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-tier1-gate`
- **Verifier:** `FAIL` via `Canary sanity pass-rate probe; hypothesis was the 3 failed canaries are simply unlucky seeds` (repaired=False)

## Task
T1-02b: replay the three T1-02 canary regressions (164 repo_edit, 320 simd_swar_c99, 350 parse_lex_c99) with 12 fresh seeds each to distinguish a routing artifact from genuine pass-rate fragility.

## Context
T1-02 Phase-0 passed but canary35 had 3 confirmed regressions and aborted before frontier. Posted T1-02 blocker issue70 comment 7870105270. Lead said fix/interpret before any new gate.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Replay the three failed canaries on new seeds, same v4.12 stage1_one and learned router. High pass rate would indicate an unlucky seed; low pass rate means the canary pool is fragile.
**Action:**
```
Built experiment_t1_02b_canary_sanity.py from T1-02 with an early diagnostic block; L4 launch first timed out and after one retry succeeded. Ran 3 tasks x12 seeds.
```
**Observation:**
```
Pass counts 164=2/12, 320=4/12, 350=2/12 (8/36, 22%). v4.12 learned-router arms repo_edit, simd_swar_c99, parse_lex_c99. Phase0 checksum still identical cbfb3512...; T1-02b elapsed 552.89s. Posted issue70 comment 7870386162.
```

## Verifier Notes
Evidence says canary tasks 164/320/350 are fragile (2/12,4/12,2/12). Absolute 0/35 canary gate not usable as frozen. Recommended canary revalidation screen or paired-relative canary; awaiting lead sign-off. No new GPU work until decision.

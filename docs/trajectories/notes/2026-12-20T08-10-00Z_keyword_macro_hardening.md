# 2026-12-20T08-10-00Z_keyword_macro_hardening

- **Timestamp:** `2026-12-20T08:10:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-verifier-redteam`
- **Verifier:** `PASS` via `keyword macro hardening` (repaired=True)

## Task
Test and harden against C keyword macro override (if/return).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Found if((x)||1)+return0 bypass accepting wrong bit_reverse32. Blanket directive reject broke valid ref336; narrowed to allow uppercase integer constant macros. Tests7/7, central valid10/10.
**Action:**
```
Patched both verifiers, added regression test, uploaded, posted comment 7887216505.
```
**Observation:**
```
keyword attack before accepted; after forbidden_preprocessor_directive. New central sha 2cad7e03...; valid refs10/10.
```

## Verifier Notes
narrow preprocessor policy; tests7/7

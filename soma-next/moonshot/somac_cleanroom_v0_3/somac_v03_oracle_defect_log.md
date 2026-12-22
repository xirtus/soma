# SomaCleanroom v0.3 — oracle/seed defect log (initially empty)

Status: **frozen seed validation; no candidate/model/GPU run; no capability claim.**

No defect has been recorded yet. Add one row per confirmed finding **before**
reporting any score. A confirmed prompt/oracle/boundary/UB defect means the
frozen version is broken: stop, do not fix it in place, and issue a new
version/hash.

| date_utc | task | vector/input | actual | expected | counterexample / evidence | artefact sha256 | reviewer | disposition |
|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — |

Seed-validation checks that passed before this log was frozen: 16/16 compile
units and 16/16 tasks under strict C99+UBSan; every declared boundary
expectation asserted; seeded property families compared against independent
Python derivations. Counts: see `somac_v03_validation_results.json`.

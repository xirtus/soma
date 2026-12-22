# SomaCleanroom v0.2 — oracle / prompt defect log

**No candidate run or blind adjudication has occurred.** The v0 audit defects
F-01/F-02/F-03 and the v0.1 re-audit findings B-01/N-01 are recorded and
dispositioned in the v0.2 task JSON `audit_resolutions`/`v01_audit_resolutions`
and audit response; they are not new v0.2 correctness defects.

| defect_id | date (UTC) | task_id | artifact/sha256 | input / vector | actual | expected | counterexample | finder/reviewer | disposition | affected run |
|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | no v0.2 candidate-run defect entries yet | none |

If a prospective reviewer finds an ambiguous prompt, wrong expected value,
reference/oracle failure, or UB on a stated legal input, stop, add a row, and
invalidate the frozen version rather than editing it in place.

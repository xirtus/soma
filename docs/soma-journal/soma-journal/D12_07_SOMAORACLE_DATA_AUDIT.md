# D12-07 SomaOracle — data audit: blocked, not testable from current ledger

**Verdict: DATA_BLOCKED_NOT_TESTABLE.** The 490-row
`soma-next/moonshot/experiment_ledger.jsonl` does not contain the pre-outcome
intervention-feature table D12-07 requires, so a leave-one-wave-out forecast
would not test the stated hypothesis.

## What the ledger contains

- 490 rows. Verdicts: 229 KEEP, 189 KILL, 50 REPAIR, 22 missing.
- Field coverage: `verdict` 468, `run_id` 415, `title` 395, `hardware` 347,
  `hypothesis` 44, `mutation_summary` 44, `baseline_score` 44, `new_score` 44,
  `eval_points_delta` 26, `score` 276, `metrics` 107, `receipt` 245.
- **`wave` = 0, `alpha` = 0, `rank` = 0, `best_dora_alpha` = 0** as structured
  fields. Free-text mentions exist for alpha (15), rank (40), layer (26), but
  these are not parseable matrix properties and cover only 9% of rows.
- `score` is numeric for **0/276** rows (always text). There is no consistent
  numeric pass-count target; the only baseline/new numeric scores are the early
  44 M1–M13 rows.
- `run_id` values are unique (no duplicate group). There is no wave identifier.

## Why the gate cannot be evaluated

D12-07 asks for delta singular values, rank, alpha, layer block, skill family,
prior failures → per-task gain / KEEP probability / cost. None of those six
pre-outcome features is recorded in structured form for the ledger. A model
trained on the available title/hardware/time fields would learn
post-outcome title language or hardware/period confounds — exactly the
failure mode the card says to kill.

No model was fit. Gate status: blocked pending a normalized intervention
ledger with pre-outcome config fields and numeric outcomes. Once available,
the planned test is leave-one-wave-out KEEP prediction plus calibrated
pass-count interval coverage against random/last-result/linear baselines.

Artifacts: `soma-next/moonshot/d12_07_somaoracle_data_audit.json`.

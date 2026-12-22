# CL-02 — SG_DOSE_02 result-schema notes

Companion to `docs/soma-journal/CL_02_SG_DOSE_DESIGN.md` and
`soma-next/moonshot/experiment_cl_02_sg_dose_02.py`. This is a field note, not
a JSON-Schema validator. Schema id: `soma.cl02.sg_dose_02.v1`.

## Three JSON shapes

| mode | top-level content |
|---|---|
| `--state-check` | the `preflight_state()` object only (printed to stdout; not written by the script) |
| `--dry-run` | `experiment`, `schema`, `dry_run:true`, `warning` ("SYNTHETIC SELF-TEST DATA — NOT AN EXPERIMENT RESULT"), `created_utc`, `seed`, `preflight`, `summary` (computed from synthetic cells), `selftest` (`checks`, `n_checks_passed`, `deltas_are_synthetic:true`) |
| `--yes-run-gpu` | `experiment` = `CL-02_SG_DOSE_02`, `schema`, `dry_run:false`, `status:"completed"`, `created_utc`, `design_doc`, `result_schema_doc`, `queue_ticket`, `host`, `host_revision`, `seed`, `device`, `protocol`, `verifiers`, `cascade`, `host_state`, `preflight`, `baseline`, `cells` (48), `summary`, `elapsed_s`, `notes` |

## `seed` / `cells` / `baseline`

- top-level `seed`: `20261218` (same as the original probe). Greedy decoding
  consumes no RNG.
- `baseline`: `{skill: {"greedy":[10 bools], "greedy_total":int, "elapsed_s":float}}`
  for the 4 active skills (bare host, no cartridge; 40 evals).
- `cells`: list of exactly 48 objects:
  `prior`, `target`, `alpha` (0.35 / 0.65 / 1.05), `seed`, `greedy` (10 bools,
  per-task result), `greedy_total`, `baseline_total`, `delta` (int tasks),
  `gains` (task indices baseline-fail→prior-pass), `losses` (task indices
  baseline-pass→prior-fail), `elapsed_s`. Full 4×4 grid, including the 4
  self-cells.

## `summary`

- summary fields: `active_skills`, `alphas`, `tasks_per_cell`,
  `baseline`, `edges`, `pairs`, `pre_registered_candidates`, `overall`.
- `edges`: 16 objects, one per directed (prior,target) incl. 4 self:
  - `prior`, `target`, `is_self`
  - `by_alpha`: 3 objects in the fixed dose order, each with `alpha`, `total`,
    `baseline_total`, `delta`, `gains`, `losses`, `gain_task_indices`,
    `loss_task_indices` — this is where every dose, including defeats, lives.
  - `dose_deltas` (3 ints), `dose_average_delta` (float),
    `worst_dose_delta` (int), `worst_dose_alphas` (list), `defeat_alphas`
    (alphas with delta<0), `all_doses_nonnegative`, `dose_average_positive`,
    `direction_passes_dose_gate` (= dose-average > 0 AND all deltas >= 0).
- `pairs`: all 6 unordered distinct pairs: `pair`, `pre_registered_candidate`
  (true only for queue_stack↔vec and queue_stack↔dsu_graph), `a_to_b`,
  `b_to_a` (direction summaries), `gate` with the four directional booleans
  plus `passes_dose_gate`, `verdict`, `fresh_panel_confirmed:false`, `note`.
  Verdict is `DOSE_GATE_PASS_ON_REUSED_PANELS__NOT_FRESH_CONFIRMED` or
  `DOSE_GATE_FAIL`.
- `pre_registered_candidates`: the 2 ticketed pairs with
  `passes_dose_gate`, `verdict`, each direction's `dose_deltas`,
  `dose_average_delta`, `worst_dose_delta`, `defeat_alphas`,
  `fresh_panel_confirmed:false`.
- `overall`: counts, `pairs_passing_dose_gate`,
  `pre_registered_candidates_passing_dose_gate`,
  `fresh_panel_replication_performed:false`, `cycle_claimed:false`.
  A pass is **not** a cycle claim: all panels are reused; fresh-panel
  replication is required before calling a cycle.

## `verifiers`, `cascade`, `preflight`

- `verifiers`: `mode` (`w300` default / `current` sensitivity), per-skill
  function dispatch (`verify_c99_fenced` for queue_stack/sparse_csr/dsu_graph;
  `run_vec_c_test` for vec_c99), `w300_verify_routing`, `c99_verifier`
  (`path`, `sha256`, `expected_sha256`, `matches_expected`), `vec_verifier`
  (same plus `compiler`, `command`).
- `cascade`: `path`, `source`, `scan` (file bytes/sha256 and the 4 member
  names/bytes/sha256), `pinned_v47_sha256`, `pinned_v47_match`, `note`.
  `pinned_v47_match:false` marks a non-primary state (e.g. v4.12
  reconstructed) that must not be pooled with primary results.
- `preflight` records the same availability facts as `--state-check`:
  host cache, torch/transformers presence, compiler, verifier hashes, task
  sources/lengths, cascade candidates and v4.7-vs-v4.12 member comparison,
  W300 super-cartridge score context (not a CL-02 baseline).

## Invariants (checked by `--dry-run`)

- `len(cells) == 48 == 4*4*3`; dose-grid task evals `480`; baseline evals `40`.
- `len(edges) == 16` (4 self); `len(pairs) == 6`; exactly 2 pre-registered.
- every edge has exactly 3 `by_alpha` entries; `dose_average_delta` is their
  arithmetic mean; `worst_dose_delta == min(dose_deltas)`.
- for every cell, `delta == greedy_total − baseline_total ==
  len(gains) − len(losses)`.
- `passes_dose_gate == (a_to_b.direction_passes_dose_gate and
  b_to_a.direction_passes_dose_gate)`.
- `cycle_claimed` is always false and `fresh_panel_confirmed` is always false
  in this reused-panel design.

# SOMA Causal Failure Wiki — Tier 1 (Round 31+)

An **append-only** memory of failed experiments and the structural knob regions
they closed.  It is intentionally a *separate* manifest from
`.soma/manifest.toml`: a skill-manifest rollback must never roll back a failure
lesson (hard invariant #6).  Failure lessons are used only by the offline
Proposer and SleepGate — never injected into live LobePager inference prompts
(hard invariant #3).

## Layout

```
.soma/failure_wiki/
  manifest.toml                 monotonic epoch + BLAKE3 root
  incidents/blake3_<hex>.toml   immutable (one closed experiment)
  patterns/blake3_<hex>.toml    immutable aggregate of incidents
```

- `incident_id = BLAKE3(candidate_hash || 0x00 || task_id || 0x00 || step_hash)`
- `pattern_id  = BLAKE3(task_cluster || 0x00 || root_cause_tag || 0x00 || step_sig)`
- `manifest.root = BLAKE3(concat(sorted("kind:filename:file_blake3")+"\n"))`
  computed by `failure_wiki.compute_wiki_root()`.
- `manifest.epoch` is monotonic and only bumped by appends; an existing record
  is never rewritten (`WikiImmutableError` on any differing overwrite).
- Writes are temp-file + fsync + `os.replace` (atomic rename).

## How an incident closes a knob region

Every incident carries a structural `knob_fingerprint`
(`incident.knob_fingerprint`):

```toml
knob_fingerprint = { mechanism = "linear_alpha_merge_cascade",
                     adapter_set = ["dsu_graph_c99", "matrix_c99", ...],
                     adapter_set_key = "dsu_graph_c99|matrix_c99|sql",
                     alpha_band = [0.65, 0.65],
                     fingerprint = "blake3:..." }
```

A proposal **re-enters a dead region** (hard reject) when all three match:

1. same `mechanism`,
2. same canonical `adapter_set_key`,
3. overlapping `alpha_band` interval (`lo1 <= hi2 && lo2 <= hi1`).

Only a **different mechanism** escapes — prose cannot unlock the region.
Patterns also carry `dead = true`, so the gate looks up every incident in every
dead pattern.

## Pre-eval citation gate

`failure_wiki.verify_proposal_citations(proposal, wiki_dir)` is the gate.  A
proposal JSON must contain:

```json
{
  "task_cluster": "cascade448",
  "task_ids": [12, 45],
  "wiki_root": "<manifest root>",
  "cited_pattern_ids": ["blake3:<pattern>", "..."],
  "knob_fingerprint": {
    "mechanism": "...", "adapter_set": ["..."], "alpha_band": [0.65, 0.65]
  }
}
```

Checks, all fail-closed:
- wiki integrity (recompute root, every id recipe, pattern→incident refs);
- proposal `wiki_root` == manifest root;
- every pattern relevant to `task_cluster` (or to a cited `task_id`) is in
  `cited_pattern_ids`;
- every cited pattern id is known;
- no dead-region hit (see above).

CLI:

```bash
soma-repo/.venv-fnords/bin/python soma-next/moonshot/failure_wiki.py \
    show --wiki .soma/failure_wiki
soma-repo/.venv-fnords/bin/python soma-next/moonshot/failure_wiki.py \
    verify --wiki .soma/failure_wiki --proposal proposal.json
```

The `#![no_std]`, allocation-free mirror is
`wave1-ms1/crates/soma-core/src/citation_gate.rs`
(`check_proposal_citations`, `DeadRegion`, `KnobRegion`,
`CitationGateOutcome`).  `cargo test -p soma-core --lib citation_gate
--no-default-features` passes 5 tests.

## Seeding (last 10 KILLs, including v4.16)

`tier1_seed_failure_wiki.py` seeds waves 348, 345, 344, 343, 342, 339, 336,
333, 330, 329 from their on-disk result receipts.  Re-running is idempotent
(identical records are no-ops; the epoch does not bump).

Two aggregate patterns are currently in force:

| pattern_id (short) | root_cause_tag | incidents |
| --- | --- | --- |
| `29d57f29…` | `cascade448 / linear_alpha_blend_regression` | 348 (v4.16, SQL @0.65), 343 (v4.14, SQL @0.45) |
| `41026c34…` | `skill_suite_unseen10 / 14b_teacher_distill_no_net_gain` | 345, 344, 342, 339, 330 |
| `62db11a8…` | `cascade448 / single_skill_cart_swap_regression` | 336 (v4.11) |
| `9c6fe0ee…` | `cascade448 / seed_variance_unreplicated_gain` | 333 (v4.9 seeded) |
| `e270777d…` | `cascade448 / stage2_turn_extension_no_gain` | 329 (v4.9 r002 turn5) |

See `manifest.toml` for the current root and epoch; never hard-code them in a
proposal.

## Data-loss note (wave348 ledger)

The wave338/347/348 scripts did not persist per-task pass/fail ids; only
aggregate counts and per-skill breakdowns survive.  The exact per-task arrays
in `.soma/tier1/failure_sets_v412_v415_v416.json` are from the wave350/351
replays (`stage1_fail_ids_before/after`, `final_fail_ids_*`), plus their
intersections.  The 93 Stage-1 misses / 21 double failures of the original
v4.12 run are **not** reconstructed.  New waves must persist per-task records
(see `shadow_gate.FrontierTracker.records`).

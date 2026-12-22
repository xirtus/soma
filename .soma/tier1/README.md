# SOMA Round 31 — Tier 1 receipts (2026-12-19)

State when this Tier-1 MVP landed: v4.12 is still the standard-budget champion
(355/448 Stage-1, 427/448 total); v4.15 best Stage-1 357/426; v4.16 KILL
352/420; wave 349 ORACLE_DIAG 358/424 (router accuracy 440/448 = 98.21%);
waves 350/351 HEADROOM_PASS 435 and 434 total (12 extra samples at both
stages).  Wave 352 (48 extra samples per failure) finished at 13:43Z:
baseline Stage-1 363 → 403 after extra, total 435 (same as wave350) —
`HEADROOM_FAIL` on its pre-registered `total >= 440` stretch gate.  The
extra-sampling plateau at 435 is a key Round-31 input: more expensive
same-weights sampling does not close the last 13 residuals.

## What exists now

| Artifact | Role |
| --- | --- |
| [failure_wiki.py](../../soma-next/moonshot/failure_wiki.py) | append-only `.soma/failure_wiki`; BLAKE3 ids; manifest root/epoch; `verify_proposal_citations` |
| [shadow_gate.py](../../soma-next/moonshot/shadow_gate.py) | Phase-0 logit checksum, 35-task Canary with 2-of-3 retry, paired 85 Frontier tracker + exact McNemar + delta-LP, early-futility abort, `bisect_causal_flip`, `build_wave_report` |
| [citation_gate.rs](../../wave1-ms1/crates/soma-core/src/citation_gate.rs) | `#![no_std]` zero-allocation mirror of the citation gate (also added identically to `integration-all-upgrades/crates/soma-core`) |
| [failure_sets_v412_v415_v416.json](failure_sets_v412_v415_v416.json) | authoritative counts + exact per-task sets that survive |
| [gate_selftest_receipt.json](gate_selftest_receipt.json) | gate rejects dead-region retry / missing citations, allows new mechanism, 81-task abort saving |
| [tier1_seed_failure_wiki.py](../../soma-next/moonshot/tier1_seed_failure_wiki.py) | seeds the last 10 KILLs from receipts, idempotent |
| [tier1_dump_failure_sets.py](../../soma-next/moonshot/tier1_dump_failure_sets.py) | regenerates the failure-set receipt |
| [tier1_gate_selftest.py](../../soma-next/moonshot/tier1_gate_selftest.py) | regenerates the gate selftest receipt |

The wiki manifest is the authority for the root/epoch
(`.soma/failure_wiki/manifest.toml`); at seeding time:
`root = blake3:1ae8d82408e96e45486ace1b38c86df70db44102ead929214b3006f3bcfc904d`,
epoch 16, 10 incidents, 5 patterns.  Re-run `failure_wiki.py show` for the
current value.

> Caveat from the Dec-19 audit: the v4.16 drop (357→352) is a single run and
> sits inside the 347–358 same-config Stage-1 spread.  `dead = true` here is a
> run-policy exclusion (do not re-spend on that exact structural region
> without a changed mechanism or a paired replication), not causal proof
> that linear-alpha merging cannot work.  The 343/348 pattern aggregates both
> SQL alpha-band kills as policy evidence.

## Verification commands (observed pass)

```
soma-repo/.venv-fnords/bin/python -m pytest -q \
  soma-next/moonshot/test_failure_wiki_tier1.py \
  soma-next/moonshot/test_shadow_gate_tier1.py          # 21 passed
(cd wave1-ms1 && cargo test -p soma-core --lib --no-default-features)  # 24 passed
(cd integration-all-upgrades && cargo test -p soma-core --lib citation_gate --no-default-features)  # 5 passed
cd wave1-ms1/packages/soma-harness && PYTHONPATH="$PWD:$PWD/../soma-contract" \
  ../../../soma-repo/.venv-fnords/bin/python -m pytest -q tests/test_bundle.py \
  -k "rollback_never or promote_then_rollback"                         # 2 passed
soma-repo/.venv-fnords/bin/python soma-next/moonshot/failure_wiki.py \
  show --wiki .soma/failure_wiki                         # ok: true
soma-repo/.venv-fnords/bin/python soma-next/moonshot/tier1_gate_selftest.py  # ok: true
```

## Failure sets — the honest version

From the wave338/347/348 receipts:

| version | wave | Stage-1 ok | Stage-1 misses | Stage-2 rescued | total | double failures |
| --- | --- | --- | --- | --- | --- | --- |
| v4.12 | 338 | 355 | 93 | 72 | 427 | 21 |
| v4.15 | 347 | 357 | 91 | 69 | 426 | 22 |
| v4.16 | 348 | 352 | 96 | 68 | 420 | 28 |

**The per-task ID arrays for these three standard runs were never written by
their scripts.**  Only counts and 44-skill breakdowns exist in the result JSON.
So the requested "exact 21 double-failure ids" / "93 Stage-1 misses ids" are
not recoverable from any logged artifact; they are recorded as missing, not
fabricated.  The exact per-task lists that *do* exist are the wave350/351
headroom replays (v4.12 weights, standard budgets):

- wave350 baseline Stage-1 fail ids: 101; wave351: 90;
  wave352 baseline: 85; intersection of 350/351 = 78; 3-way intersection = 70.
- wave350/351 common final misses after 12-extra at both stages:
  `[12, 45, 47, 176, 182, 211, 243, 336, 399]` (9).
- wave350/351/352 common final misses after extra sampling (7):
  `[12, 47, 176, 182, 243, 336, 399]`.
- After Stage-1 extra only: 47 common persistent Stage-1 misses.
- Full arrays + arm layout: `failure_sets_v412_v415_v416.json`.
- The nearest single list to "93 misses" is wave351's baseline (90, different
  sample).  Use the 78-task intersection for canary/frontier selection.

**Remedy (now required for every future wave):** persist one task record per
task: `task_id`, `stage1_pass`, `stage2_pass`, `champion_pass`,
`candidate_pass`, `delta_lp`, `seed`, and causal flip if lost.  `FrontierTracker.records`
is the canonical per-task ledger; do not ship another wave that only writes
counts.

## Gate usage for the next proposal

1. Proposer fills:
```json
{
  "task_cluster": "cascade448",
  "wiki_root": "<manifest.root>",
  "cited_pattern_ids": ["<all relevant pattern ids>"],
  "knob_fingerprint": {"mechanism": "fp32_product_space_ties",
                       "adapter_set": ["..."], "alpha_band": [0.65, 0.65]}
}
```
2. Run `failure_wiki.py verify --proposal proposal.json`.
3. Launch only when `ok == true`.  The selftest proves a literal v4.16
   `linear_alpha_merge_cascade` / same adapter set / alpha 0.65 retry is
   hard-rejected (`dead_mechanism_adapter_alpha_region`), a missing-citation
   proposal is rejected, and a new mechanism (`fp32_product_space_ties`) with
   all citations passes.
4. Wave receipt must include exactly the fields assembled by
   `shadow_gate.build_wave_report`: `wiki_root`, `cited_pattern_ids`,
   determinism status, Canary `(0/35)`, Frontier `(wins, losses, mean_delta_lp,
   p_val)`, early-abort savings, causal flip steps, verdict.

## What is NOT claimed

- No new L4 weight experiment was launched by this Tier-1 build (wave 352 was
  already running and finished during the build at 435, HEADROOM_FAIL).
- The gate thresholds have not yet been exercised on a live paired wave; only
  unit/selftest receipts exist.  Wave 349 was already spent on oracle routing
  and waves 350-352 on the headroom protocol before this gate existed.
- Moonshot #4 (product-space/TIES) and #8 (top-32 sparse logit sketch) remain
  queued behind an actual gated wave.

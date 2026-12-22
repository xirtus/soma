# 2026-12-19T13-30-00Z_wave349_tier1_failure_wiki_shadow_gate

- **Timestamp:** `2026-12-19T13:30:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `soma-repo/.venv-fnords/bin/python -m pytest -q soma-next/moonshot/test_failure_wiki_tier1.py soma-next/moonshot/test_shadow_gate_tier1.py && (cd wave1-ms1 && cargo test -p soma-core --lib --no-default-features) && soma-repo/.venv-fnords/bin/python soma-next/moonshot/failure_wiki.py show --wiki .soma/failure_wiki && soma-repo/.venv-fnords/bin/python soma-next/moonshot/tier1_gate_selftest.py` (repaired=True)

## Task
Round 31 Tier 1: seed .soma/failure_wiki from the last 10 KILL receipts (incl v4.16), implement shadow_gate.py (Phase-0 logit checksum, 35-task 2-of-3 Canary, paired 85 Frontier with exact McNemar + delta-LP, early abort, O(log L) causal-flip bisect), mirror the citation gate allocation-free in no_std soma-core, and dump the recoverable failure sets with the unrecoverable-ID gap made explicit.

## Context
Repo /Users/xmacbookm5/Projects/soma; Colab L4 deepseek-gpu-rsi. Actual state at turn start: wave348 v4.16 KILL 352/420; wave349 ORACLE_DIAG 358/424; wave350/351 HEADROOM_PASS 435/434; wave352 (48 extra samples) already RUNNING (lease started ~12:55Z, 363/448 Stage-1 baseline at 649.8s).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reconcile the directive with reality: waves 349-351 are already consumed and wave352 is running. Do not launch concurrent GPU work; build the Tier-1 gate and seed the wiki from receipts. Locate the failure-ID source data before claiming any exact list.
**Action:**
```
Read .soma-colab-runtime episodes 348-352, wave result JSONs, soma_colab_runner.py, and crates/soma-core. Checked Colab lease with the PYTHONPATH=.soma-colab-runtime sitecustomize (colab CLI config redirected).
```
**Observation:**
```
v4.12 355/427, v4.15 357/426, v4.16 352/420 (KILL). wave349 router accuracy 440/448, oracle 358/424. wave350 391/435, wave351 390/434. wave352 RUNNING baseline 363/448. Per-task ID arrays exist only for wave350/351; wave338/347/348 result JSON contains counts and skill breakdown only.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Build the append-only wiki with BLAKE3 recipes: incident id = BLAKE3(candidate_hash||task_id||step_hash); pattern id = BLAKE3(task_cluster||root_cause_tag||step_sig); root over sorted file digests; temp+fsync+replace manifest; immutable records; structural dead region check on (mechanism, adapter_set_key, alpha_band overlap) that only a changed mechanism escapes.
**Action:**
```
Wrote soma-next/moonshot/failure_wiki.py + tier1_seed_failure_wiki.py; seeded last 10 KILLs (348,345,344,343,342,339,336,333,330,329).
```
**Observation:**
```
failure_wiki.py show -> ok true, epoch 16, 10 incidents, 5 patterns, root blake3:1ae8d82408e96e45486ace1b38c86df70db44102ead929214b3006f3bcfc904d. Pattern aggregates: 2 linear-alpha cascade kills (348,343), 5 14B-teacher no-net-gain kills, plus v4.11 (336), v4.9 seeded (333), v4.9 r002 turn5 (329).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement the shadow gate as pure functions so it is testable without a GPU; exact one-sided McNemar, early-futility two rules, Canary 2-of-3 confirmation (first-attempt pass immediate), online FrontierTracker that refuses further rollouts after abort, and a monotone-bracket-checked prefix-splice bisection.
**Action:**
```
Wrote soma-next/moonshot/shadow_gate.py and tests; fixed two bugs found by tests (canary first-attempt pass must count even with 1 attempt; tracker rec always exposes abort_reason). Added build_wave_report.
```
**Observation:**
```
21/21 pytest tests passed: includes McNemar exact values, abort at 4 unanimous losses and at 25 with net loss 5, incomplete frontier cannot promote, 2-of-3 canary retry, logits checksum match/mismatch, bisection causal_flip_step=11 in <=6 probes for L=16.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Mirror the citation gate inside soma-core as a no_std zero-allocation module: borrowed KnobRegion/DeadRegion, fixed 64-entry stack citation buffer, boolean/count outcome, no heap in the check. Add unit tests using Value::parse_json.
**Action:**
```
Added wave1-ms1/crates/soma-core/src/citation_gate.rs and pub mod citation_gate in lib.rs.
```
**Observation:**
```
cargo test -p soma-core --lib citation_gate --no-default-features -> 5 passed; all soma-core lib tests -> 24 passed. Tests cover stale root, missing relevant citation, unknown citation, missing knob, dead-region hit, non-overlap allowed, changed-mechanism allowed.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** The 93 Stage-1 misses and 21 double failures for wave338 were never persisted as per-task IDs, so do not fabricate them. Dump the authoritative counts and the exact surviving per-task arrays (wave350/351) plus their intersections; record the gap as a first-class receipt and require per-task task_records in future waves. Run a gate selftest showing a v4.16 dead-region retry is rejected while a new mechanism with full citations passes.
**Action:**
```
Wrote tier1_dump_failure_sets.py, tier1_gate_selftest.py, .soma/tier1/README.md; generated failure_sets_v412_v415_v416.json and gate_selftest_receipt.json; added failure_wiki.py/shadow_gate.py to soma_colab_runner core syncing.
```
**Observation:**
```
failure counts: v4.12 93 misses/21 double-failures, v4.15 91/22, v4.16 96/28. Exact surviving: wave350 baseline Stage1 fails 101, wave351 90, intersection 78; common final misses after extra3b = [12,45,47,176,182,211,243,336,399]. gate_selftest -> ok true; dead retry rejected with dead_mechanism_adapter_alpha_region; missing-citations rejected; fp32_product_space_ties proposal allowed; early abort skips 81 Frontier tasks. Started a background watcher for the still-running wave352 lease.
```

## Verifier Notes
21/21 Python tests, 24/24 soma-core lib tests, wiki ok (root blake3:1ae8d824..., epoch 16, 10 incidents, 5 patterns), gate selftest ok. No new L4 experiment launched; wave352 remains RUNNING.

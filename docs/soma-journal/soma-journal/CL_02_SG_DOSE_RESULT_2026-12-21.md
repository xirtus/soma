# CL-02 SG_DOSE_02 — dose-robust transfer adjacency result (2026-12-21 ~01:56Z)

**Status: pre-registered queue_stack↔vec pair passes the dose gate on reused panels; fresh-panel
replication NOT performed → `cycle_claimed=false`.** L4, 495.3 s, 48 cells × 10 tasks = 480
greedy evals + 40 baselines; pinned v4.7 cascade 99efe3bc; W300 verifier snapshot 2e6ead6b;
seed 20261218. Result `soma-next/moonshot/cl_02_sg_dose_02_results.json` (79,060 B), stdout
`.soma-colab-runtime/wave338-recovery/cl_02_sg_dose_02_stdout.txt`.

Baselines /10: queue_stack 6, vec 7, sparse_csr 7, dsu_graph 4.

## Pre-registered candidate — queue_stack ↔ vec **PASS (reused panels only)**
- queue→vec deltas by α: 0.35 **+2**, 0.65 **+2**, 1.05 **+3** → avg **+2.333**, worst **+2**; no losses at any dose.
- vec→queue deltas: **+1,+1,+1** → avg **+1.000**, worst **+1**; no losses.
- both directions positive in dose average and never negative at any dose → DOSE_GATE_PASS on reused panels.

## Other pairs (exploratory; not pre-registered)
- queue_stack↔sparse_csr: passes dose gate (q→s avg .667, worst 0; s→q avg 2.333, worst +1) — not pre-registered.
- sparse_csr↔dsu_graph: passes dose gate (avg 2.0 / 1.0, worst +2 / 0) — not pre-registered.
- queue_stack↔dsu_graph: FAIL (q→d worst −1 at α=.35).
- vec_c99↔sparse_csr & vec_c99↔dsu: FAIL with catastrophic direction: sparse→vec deltas −2,−6,−7; dsu→vec −1,−6,−7 (α≥.65 destroys vec).
- all self-pairs mostly positive/small, not pre-registered.

**Caveats:** reused 10-task panels only; old W300 verifier; no fresh-panel replication;
verifier/semantic-harness weakness applies (see SomaCross audit). The true effect of the
queue_stack↔vec cycle needs an untouched panel and spec-level verification before a claim.
All 48 cells/doses reported; no α cherry-picking.

**Suggested next test (only after fresh panel):** hold α fixed at 0.65 for a confirm; do not call
it a cycle from these reused-panel results.

# Capability Compiler fresh graph_bfs replication — result (2026-12-21 ~06:35Z, T4)

**Verdict: FRESH_GATE_NO_GO.** New 40-task graph panel SXG-01..10 ×4 rungs (new seed,
new templates/symbols, committed before mint), 10 new oracle kinds, 20 corpora / 2,511
cases. 4 arms × 40 greedy generations, T4 108 s, run cc-graph-fresh-20261221T063335Z.

| arm | accepted | oracle-clean | false accepts |
|---|---:|---:|---:|
| B0 baseline | 10 | 10 | 0 |
| C0 neutral prompt | 10 | 10 | 0 |
| **I1 boundary checklist** | **11** | **11** | 0 |
| I3 alt arm | 10 | 10 | 0 |

- Primary gate: beats baseline (11 vs 10) true; **zero losses false** — I1 loses
  SXG-02/silent_change while gaining SXG-05/silent_change and SXG-08/silent_change.
  No new false accepts. → **FRESH_GATE_NO_GO; selected=None.**
- Secondary pre-declared S1 (also beats neutral C0) and S2 (oracle gate applied) also fail on
  zero losses.
- **Conclusion:** the dev-only boundary-checklist signal (3 vs 1 with a false accept) did not
  replicate on fresh graph tasks. Close Capability Compiler graph v0; no claim, no training.
- Receipt `soma-next/moonshot/cc_graph_fresh_results.json`; design
  `CAPABILITY_COMPILER_GRAPH_FRESH_DESIGN_2026-12-21.md`.

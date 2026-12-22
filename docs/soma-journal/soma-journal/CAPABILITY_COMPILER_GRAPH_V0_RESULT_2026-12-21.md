# Capability Compiler v0 — graph_bfs_c99 dev screen result (2026-12-21 ~06:17Z, T4)

**Verdict: NO_GO_DEV.** 40-task graph_bfs dev panel (consumed v0.1+v0.2 tasks; exploratory
only); frozen v4.12 Stage-1 1.5B greedy; 5 arms × 40 = 200 generations, T4 100.0 s,
run_id cc-graph-v0-20261221T061613Z. Oracle-clean = verify_c99_fenced accepts AND SomaFuzz
v0.1 graph oracle CLEAN (20 corpora / 2,882 cases).

| arm | accepted | oracle-clean | false accepts |
|---|---:|---:|---:|
| B0 baseline | 1 | 1 | 0 |
| C0 length-matched neutral prompt | 0 | 0 | 0 |
| **I1 boundary checklist** | **4** | **3** | **1** |
| I2 self-plan | 0 | 0 | 0 |
| I3 alt arm (dsu_graph_c99) | 1 | 1 | 0 |

- I1 beats baseline clean solves 3 vs 1 and neutral control 0, zero losses — but has
  **1 new false accept (SX2-11/base)** → fails pre-registered condition (3). Gate verdict
  **NO_GO_DEV**, selected_intervention=None; fresh replication NOT unlocked.
- I2 and I3 don't beat baseline; baseline's only clean solve is SX1-05/invariant.
- **Reading: boundary-checklist prompt is the first promising signal in this round (3 clean
  vs 1 baseline) but the gate is a strict no; do not claim or ship. A future pre-registered
  test could combine the checklist with the SomaFuzz oracle gate / repair the single false
  accept on a fresh panel, not tune on this dev set.**
- Files: `experiment_capability_compiler_graph_v0.py`, `capability_compiler_graph_v0_results.json`,
  protocol/preflight/reference check; design `CAPABILITY_COMPILER_GRAPH_V0_DESIGN_2026-12-21.md`.

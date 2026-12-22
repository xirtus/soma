# 2026-12-14T01-41-00Z_ncm_soma_triage_and_backlog_mb115_117

- **Timestamp:** `2026-12-14T01:41:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `ml_systems_research`
- **Verifier:** `PASS` via `grep -n 'MB-11[567]\|NCM-Spine-Replace' docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md` (repaired=False)

## Task
Evaluate Next-Concept Modeling (arXiv:2610.14162 / MindStudio DGX Spark benchmark) against Project Soma and queue falsifiable NCM-inspired sub-component experiments into Soma's living moonshot test log.

## Context
Repo: xirtus/soma, backlog: docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Verify what MindStudio's 31x NCM speed claim actually measures vs arXiv:2610.14162, and inspect Soma's verified architecture and active moonshot backlog.
**Action:**
```
search_web(mindstudio ncm vs llm speed benchmark, arXiv:2610.14162) + read_file(docs/soma-journal/SOMA_SCIENTIFIC_REPORT_DEC13.md, soma-next/SOMA_NEXT_ARCHITECTURE.md, docs/soma-journal/TTCA_LATENT_LOOP_MOONSHOTS.md)
```
**Observation:**
```
31x is vs diffusion AURORA-LM on XSum; vs matched AR on DGX Spark NCM is ~2x summarization / ~4x translation at batch=1 but loses to AR at batch=64; max scale 725M with 2-stage from-scratch VQ-VAE training, bounded length, and non-streaming decode. Soma already achieves ~6.0x-7.6x lossless batch=1 decode speedup via Q4_1/Hadamard + 0.5B->3B spec + EpistemicChimeraGate.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Pre-screen full NCM Tier-0 spine replacement as KILL to avoid wasted A100 compute, and queue 3 falsifiable NCM-inspired bets (MB-115 batch=1 block drafter, MB-116 coarse-to-fine constraint/AST planner fixing p26 0% Sudoku, MB-117 progressive multiscale residual KV-Teleport codebook) into docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md without disturbing active Track K runs (MB-113 RUNNING).
**Action:**
```
edit_file(docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md) && grep -n 'MB-11[567]\|NCM-Spine-Replace' docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md
```
**Observation:**
```
Applied 4 edits cleanly (+11/-3 lines); verified MB-115 (Track I, 9.90 EV/min), MB-116 (Track J, 10.03 EV/min), MB-117 (Track E, 13.00 EV/min) in both Top-20 Priority Execution Queue and track tables, plus NCM-Spine-Replace KILL triage note.
```

## Verifier Notes
All three moonshot IDs and the pre-screened KILL triage note verified in docs/soma-journal/SOMA_LIVING_100_MOONSHOTS.md.

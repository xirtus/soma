# 2026-12-19T17-55-00Z_j0_01_jepa_controls_kill

- **Timestamp:** `2026-12-19T17:55:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-attribution`
- **Verifier:** `FAIL` via `J0-01: visible transport must beat DPO-only and shuffled correspondence on shared task pairs` (repaired=False)

## Task
J0-01: four-skill, two-seed control arms for Wave-280 360-JEPA visible-token transport (DPO-only, surprisal, uniform, shuffled, masked).

## Context
T1-02R null control finally passed with roster_v2. Next queue item J0-01: re-run Wave280 visible-token transport across four skills with controls and two seeds; gate transport must beat DPO-only and shuffled correspondence.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Build parameterized trainer from Wave 280, same harvested triples/teacher states across arms, add DPO-only / uniform / shifted correspondence / masked50 controls. Pilot str_c99 seed101 revealed masked-arm device bug; fixed and reran. Then seed202, then remaining 3 skills x2 seeds.
**Action:**
```
Wrote experiment_j0_01_jepa_controls.py; ran str_c99 seed101 (441s) and 202 (450s), then sparse_csr/bit/sort ×two seeds (2395s). Downloaded results, computed per-skill and pooled paired statistics, wrote report and posted issue #70 comment 7872847647.
```
**Observation:**
```
Pooled Bo4 out of80: base26, DPO-only56, vis_surprisal56, vis_uniform56, shuffled53, masked50 56. vis vs DPO 3W/3L p=.656; uniform/masked same; vis vs shuffled 6W/3L p=.254. Per skill: str15 vs13 (2W0L); csr16 vs17; bit13 vs13; sort12 vs13. Verdict KILL: transport adds zero over DPO-only; close JEPA line; do not open J1/SomaRay.
```

## Verifier Notes
KILL — DPO-only equals vis_surprisal 56/80; pooled 3W/3L. Old JEPA gains not attributable to transport. Report docs/soma-journal/J0_01_CONTROL_REPORT.md.

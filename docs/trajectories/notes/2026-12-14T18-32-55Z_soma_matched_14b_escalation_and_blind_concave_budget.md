# 2026-12-14T18-32-55Z_soma_matched_14b_escalation_and_blind_concave_budget

- **Timestamp:** `2026-12-14T18:32:55Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `python3 -B a100-forge/research_board.py --check && python3 -B a100-forge/run_index.py --capture && python3 -B a100-forge/run_index.py --check && (cd a100-forge && python3 -B -m unittest -q test_run_index test_moonshot_lane && cd mesh_bench && python3 -B -m unittest -q test_triangular_cap test_mesh_cascade test_mesh_score && python3 -B cap_study.py check && (cd concave_holdout && shasum -a 256 -c manifest.sha256 && python3 -B -m unittest -q test_concave)) && python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=False)

## Task
Verify 14B matched diagnostic and failure-only escalation against the same 84 cases. Measure strict Polyamour calls needed to recover ambiguous noncoplanar openings. Preserve per-job evidence without counting shared timers twice.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
python3 a100-forge/research_board.py --session soma-ttca-a100-20261213-132834 --archive 007z7-adapt14-all && python3 -B a100-forge/mesh_bench/mesh_14b_stage.py 007z6-mesh-train-14b --serve-job 007z7-adapt14-all --score-out a100-forge/mesh_bench/reports/007z7-adapt14-all.json && python3 -B a100-forge/mesh_bench/mesh_forensics.py soma-next/moonshot/colab_20261214/007z7-adapt14-all
```
**Observation:**
```
The 14B bank 413f866d05e2e86010bff969da7e58612419db1f3567babea3db0eb8dece0b99 passed staging. Full only 34/72 exact, 12/12 clean and 73.16 s.
```

### Turn 2
**Action:**
```
python3 a100-forge/research_board.py --session soma-ttca-a100-20261213-132834 --archive 007z8-adapt14-retry && python3 -B a100-forge/mesh_bench/mesh_14b_stage.py 007z6-mesh-train-14b --serve-job 007z8-adapt14-retry --score-out a100-forge/mesh_bench/reports/007z8-adapt14-retry.json && python3 -B a100-forge/mesh_bench/mesh_forensics.py soma-next/moonshot/colab_20261214/007z8-adapt14-retry && python3 -B a100-forge/mesh_bench/matched_cascade.py
```
**Observation:**
```
53 failed inputs sent, 14 additional repairs. Identical final repair sets. Warm 48.46 s vs 56.73 s. Including startup 74.50 s vs 73.16 s.
```

### Turn 3
**Action:**
```
python3 a100-forge/research_board.py --session soma-ttca-a100-20261213-132834 --archive 007za-adapt14-test && python3 -B a100-forge/mesh_bench/mesh_14b_stage.py 007z6-mesh-train-14b --serve-job 007za-adapt14-test --score-out a100-forge/mesh_bench/reports/007za-adapt14-test.json && python3 -B a100-forge/mesh_bench/mesh_forensics.py soma-next/moonshot/colab_20261214/007za-adapt14-test
```
**Observation:**
```
Base, compact and full gave 8, 32 and 34 verified exact repairs. No arm fixed a combined defect.
```

### Turn 4
**Action:**
```
cd a100-forge/mesh_bench && python3 -B cap_study.py prepare && python3 -B cap_study.py score && python3 -B cap_study.py check
```
**Observation:**
```
Frozen public plans SHA 9a454d83e398cd5cf383e0e8458b75202bdfaad6e0e768b5aebb7c495a7030d2. With one to five tries, 36, 60, 84, 108 and 132 of 132 exact. At five, all 66 pairs passed both indexings, 12 clean unchanged and 516 calls in 31.5318 seconds. A visual reference is necessary to distinguish hidden completions.
```

### Turn 5
**Action:**
```
cd a100-forge/mesh_bench && python3 -B secondary_replay.py 009b-patch-14b
```
**Observation:**
```
The stock 14B model fenced all 144 replies. Secondary replay executed 136 proposals with zero damaged repairs and five visual regressions.
```

### Turn 6
**Action:**
```
python3 -B a100-forge/research_board.py --check && python3 -B a100-forge/run_index.py --capture && python3 -B a100-forge/run_index.py --check && (cd a100-forge && python3 -B -m unittest -q test_run_index test_moonshot_lane && cd mesh_bench && python3 -B -m unittest -q test_triangular_cap test_mesh_cascade test_mesh_score && python3 -B cap_study.py check && (cd concave_holdout && shasum -a 256 -c manifest.sha256 && python3 -B -m unittest -q test_concave)) && python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check
```
**Observation:**
```
Exit 0. Verified 51 jobs and 55 decisions at this snapshot. 8 + 12 + 5 tests passed. Manifest, budgets and 20 linked report jobs checked. REPORT.md SHA 287c8bdeb9da6a2831ed68b8a280bb3c9d73307fbeb850b47cd901b81a8b14a2.
```

## Verifier Notes
Sealed input and receipt hashes plus native replay results. No model promotion, no deployment inference. Multiple targets and permutations of the same shape are dependent.

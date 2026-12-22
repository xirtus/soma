# 2026-12-14T18-16-11Z_soma_verified_cpu_mesh_and_a100_replay

- **Timestamp:** `2026-12-14T18:16:11Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `python3 -B a100-forge/research_board.py --check && python3 -B a100-forge/mesh_bench/mesh_14b_stage.py 007z6-mesh-train-14b && python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check && (cd a100-forge/mesh_bench && python3 -B -m unittest -q test_verified_route test_iterative_repair && (cd shell_holdout && python3 -B -m unittest -q test_shell test_shell_control) && (cd patch_holdout && python3 -B -m unittest -q test_convex_control test_patch) && python3 -B -m unittest discover -s mixed -q && (cd tool_holdout && python3 -B -m unittest -q test_tool_panel test_score_panel)) && (cd a100-forge/mesh_bench && python3 -B -m unittest -q test_secondary_replay test_compact_ablation test_mesh_cascade)` (repaired=True)

## Task
Measure cost across five frozen Polyamour panels, audit new compact-report and matched-model experiments, and check Soma tuning results using the two headless Colab lanes.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
python3 -B a100-forge/mesh_bench/verified_route.py benchmark
```
**Observation:**
```
Independent proposals followed by 618 native verifier calls. Exact damaged repairs were 72/72 original, 84/84 tool, 24/24 ambiguous, 42/42 convex patches and 56/56 nested shells. All 50 intact controls preserved. These results require declared geometry priors and independent visual references.
```

### Turn 2
**Action:**
```
python3 -B a100-forge/mesh_bench/shell_holdout/shell_control.py
```
**Observation:**
```
Bounding boxes alone repaired 50/56 and changed two of eight clean controls. Exact supporting-plane and separation tests restored 56/56, preserved eight, and agreed across paired indexings.
```

### Turn 3
**Action:**
```
python3 -B a100-forge/mesh_bench/mixed/mixed_check.py 008h2-mixed-train-3b --score 008i4-mix-tool
```
**Observation:**
```
Paired mixed training failed the registered tool criterion. Compact 16/84 and full 19/84, no mixed repairs. Corresponding visual regressions were 13 and 11.
```

### Turn 4
**Action:**
```
python3 -B a100-forge/mesh_bench/iterative_repair.py 2
```
**Observation:**
```
23 monotone partial attempts were retried, yielding 18 verified and 17 exact repairs. One extra verified single involved an alternative tessellation. Three trajectories remained eligible.
```

### Turn 5
**Action:**
```
python3 -B a100-forge/mesh_bench/mesh_14b_stage.py 007z6-mesh-train-14b --stage
```
**Observation:**
```
007z5 failed before fitting. The offline snapshot API demanded repository documentation. The replacement resolves cached config and verifies each of 13 artifacts. 007z6 completed after a transient allocator warning. All three fitted tensor banks validated, 18889112 bytes SHA256 413f866d05e2e86010bff969da7e58612419db1f3567babea3db0eb8dece0b99.
```

### Turn 6
**Action:**
```
uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B soma-next/moonshot/experiment_mb019_r003_batched_depth.py --verify soma-next/moonshot/colab_20261214/009-mb019-r003/result.json
```
**Observation:**
```
PASS paired order, bounded rescoring, gates and cache dimensions 360 rows. Fixed affine solved 46/60 against 38/60 simulated Q4. The null revision limits the claim, so confirmation 009d pins artifacts.
```

### Turn 7
**Action:**
```
python3 -B soma-next/moonshot/experiment_mb060_r004_decimal.py --verify soma-next/moonshot/colab_20261214/008-mb060-r004/result.json --out soma-next/moonshot/colab_20261214/008-mb060-r004/scored.json
```
**Observation:**
```
Local sandbox verification passed its reference controls and marked FAIL_WEIGHT_STREAM. Best 4.3 GB stream solved 6/12 against 8/12 BF16. The required score was 7/12.
```

### Turn 8
**Action:**
```
python3 -B a100-forge/mesh_bench/refresh_report.py --check
```
**Observation:**
```
Report SHA256 83f840d4d02bca70e5012114fbecdd1c165320fb4153c74ac812181779cb9bad. The local reader links original evidence, timings, scope, independent viewer, and job index.
```

## Verifier Notes
45 job archives and 49 scoped decisions verified. A 15-job mesh report rechecked. All 48 selected geometry, replay, drift and ablation tests passed. No signed promotion. Matched serving and programming outcomes pending.

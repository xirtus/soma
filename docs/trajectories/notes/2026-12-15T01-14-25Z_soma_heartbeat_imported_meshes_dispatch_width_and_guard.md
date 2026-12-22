# 2026-12-15T01-14-25Z_soma_heartbeat_imported_meshes_dispatch_width_and_guard

- **Timestamp:** `2026-12-15T01:14:25Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
(cd a100-forge/mesh_bench/imported_originals
shasum -a 256 -c manifest.sha256
python3 -B -m unittest -v test_imported
python3 -B verify.py --out "$(mktemp -d)/controls.json"
)
(cd a100-forge/mesh_bench/imported_cpu
python3 -B -m unittest -v test_gate
python3 -B run_gate.py --out "$(mktemp -d)/run"
)
(cd a100-forge/dispatch_width && /tmp/soma-mesh-verifier-env/bin/python -B -m unittest -v test_width)
set -e
python3 -B - <<'PY'
from pathlib import Path
p=Path('a100-forge/mesh_bench/replication/verify_14b_40g.py')
compile(p.read_bytes(), str(p), 'exec')
print('40 GB transfer comparison verifier syntax passed')
PY
python3 -B a100-forge/research_board.py --check
python3 -B a100-forge/run_index.py --capture
python3 -B a100-forge/run_index.py --check
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check
set -e
(cd a100-forge/mesh_bench/imported_sparse
python3 -B -m unittest -v test_sparse_import
python3 -B sparse.py --out "$(mktemp -d)/results.json"
)
set -e
python3 -B - <<'PY'
from pathlib import Path
p=Path('a100-forge/mesh_bench/replication/verify_14b_40g.py')
compile(p.read_bytes(), str(p), 'exec')
print('40 GB transfer comparison verifier syntax passed')
PY
python3 -B a100-forge/research_board.py --check
python3 -B a100-forge/run_index.py --capture
python3 -B a100-forge/run_index.py --check
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check
(cd soma-next/moonshot/mb058_r010 && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_prefill)
cd soma-next/moonshot/mb058_r010 && uv run --offline --no-project --python 3.13 --with tokenizers python -B - <<'PY'
import json
from pathlib import Path
import score

root=Path('../colab_20261214/036-mb058-r010')
raw=(root/'result.json').read_bytes()
published=json.loads((root/'scored.json').read_bytes())
run=score.verify(json.loads(raw))
assert published["result_sha"]==score.w.sha(raw)
assert published["local"]==score.seal()==score.w.LOCAL
del run["cpu_seconds"]
assert json.loads(json.dumps(run))=={k:published[k] for k in run}
print('MB058 r010 score and sealed inputs replay passed')
PY
(cd soma-next/moonshot/mb058_r011 && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_prefill)` (repaired=True)

## Task
Measure exact imported-mesh feasibility, repair batching cost and guarded routing on the surviving A100.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read handoff, board and recent episode. Check colab sessions, usage and worker.
```
**Observation:**
```
One active 40 GB assignment, 4400.38 units, 9.59/hr. No second assignment request during the backoff to 01:53 UTC.
```

### Turn 2
**Action:**
```
Archive 035-mb181-static-width14 and run replay_width.py with the original restricted Mac hidden suites.
```
**Observation:**
```
534.68 s receipt and 512 new answers. B16 warm service savings 34.4–39.4% in all matched conditions, four of four group wins. 49/64 unchanged on first panel; B16 36/64 vs B8 35/64 on second, one repeated gain and no losses. 118/128 exact token parity across all runs. Frozen hidden equality and token gates missed. REPAIR.
```

### Turn 3
**Action:**
```
Check sealed imported_origins manifest and rerun test_imported and verify.py. Run imported_cpu test_gate and fresh full replay.
```
**Observation:**
```
Four origin tests and five CPU tests passed. Import gold passes on all 18 cases. Isolated incidence restored all 15 damaged cases from three imported originals and left all three clean cases intact. No regressions or extra actions. Frozen recorded 105.85 ms per verified repair including diagnostics and native replay. No GPU candidate qualifies.
```

### Turn 4
**Action:**
```
Run imported_sparse test_sparse_import and sparse.py on the three newly reserved source packs.
```
**Observation:**
```
All four tests and 75 native calls passed. Balanced original and alternative exact targets over six identical-input pairs. No ray 6/12 exclusively alternatives, 16-bin ray 11/12, 4096-bin ray 12/12. All clean kept. CPU reaches the public-information ceiling for every arm. Ray simulated, no physical capture evidence or GPU comparison.
```

### Turn 5
**Action:**
```
Preflight and submit 036 r010, archive after receipt, run offline scorer and replay stable outputs.
```
**Observation:**
```
Five tests passed. 169.24 s receipt. Guard exact choices 150/150 relative to plain in each repeat, both main accuracy 62/64. Three full retries per repeat charged, warm time down 52.6% and 52.7%. Raw cache contributed no choice errors on this fixture. KEEP scoped measurement, no demonstrated correction or production claim.
```

### Turn 6
**Action:**
```
Run r011 test_prefill and upload worker.py plus public.json as 037-mb058-r011.
```
**Observation:**
```
Four tests passed including actual whole-batch fallback in tiny CPU Qwen. 037 began on the existing 40 GB worker. Original r009 G/H near-tie and 86-request closure are the only regression target. Correctness and cost separately preregistered, receipt pending.
```

### Turn 7
**Action:**
```
Regenerate and check board, run index and mesh report.
```
**Observation:**
```
134 closed jobs, 139 scoped decisions, 60 geometry-report worker records. Report SHA 6dbaab3b465faf511da4dfb31f89923af3f94b881cbbefd2f760a927cc579e37. No signed promotion.
```

## Verifier Notes
Local replay and report gates passed as operational checks. Scientific gates documented separately. 037 still running. Imported panels use small, purposive cohorts and source approvals are independent only within the simulated exact replay definition.

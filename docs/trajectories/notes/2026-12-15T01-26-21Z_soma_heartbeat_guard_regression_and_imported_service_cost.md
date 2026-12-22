# 2026-12-15T01-26-21Z_soma_heartbeat_guard_regression_and_imported_service_cost

- **Timestamp:** `2026-12-15T01:26:21Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
(cd a100-forge/mesh_bench/imported_service
shasum -a 256 -c manifest.sha256
python3 -B -m unittest -v test_service
T=$(mktemp -d)
python3 -B service.py --out "$T/timings.json"
jq -e '[.comparisons[].passed]|all' "$T/timings.json"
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
cd soma-next/moonshot/mb058_r011 && uv run --offline --no-project --python 3.13 --with tokenizers python -B - <<'PY'
import json
from pathlib import Path
import score

archive=Path('../colab_20261214/037-mb058-r011')
raw=(archive/'result.json').read_bytes()
published=json.loads((archive/'scored.json').read_bytes())
replay=score.verify(json.loads(raw))
assert published["result_sha"]==score.w.sha(raw)
assert published["local"]==score.local()
del replay["cpu_seconds"]
assert json.loads(json.dumps(replay))=={k:published[k] for k in replay}
print('Regression, cost, archive SHA and stable evidence all match.')
PY
(cd a100-forge/dispatch_graph && /tmp/soma-mesh-verifier-env/bin/python -B -m unittest -v test_audit && /tmp/soma-mesh-verifier-env/bin/python -B replay_graph.py && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_graph)
python3 -B -m unittest discover -s a100-forge -p test_run_index.py` (repaired=True)

## Task
Verify the known cache regression and reduce end-to-end verified repair cost on the imported CPU baseline while filling the standard A100.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read the unattended notes, board and latest trajectory. Check Colab and local collector.
```
**Observation:**
```
One 40 GB A100 assigned. Available 4398.79 units at 9.59/hr. Second-assignment backoff until 01:53 UTC. Sealed 037 complete.
```

### Turn 2
**Action:**
```
Archive 037-mb058-r011, run the pinned offline scorer and regenerate stable scored fields in memory.
```
**Observation:**
```
132.39 worker seconds. Both repeats reproduced the exact wrong cached logits and selected H with raw cache. Charged plain re-forward ran on all four rows, restored G and matched the plain vector. 78/86 guard and plain, 77/86 raw. Three retries each. Warm guard 3.121/3.124 s vs plain 5.049/5.078 s. Both cost and regression gates passed. KEEP scoped known-fixture result.
```

### Turn 3
**Action:**
```
Run dispatch graph archive preflight and tests, then upload 038-mb181-b8-graph14.
```
**Observation:**
```
Two audit tests and one tiny BF16 CPU graph-partition parity test passed. Four-file closure exact. 038 started and reached timed eager and graph batches; sampled 30,344 MiB after startup. No receipt or task-level parity yet. Require the frozen exact-token and hidden replay at completion.
```

### Turn 4
**Action:**
```
Verify imported_service manifest, run test_service and repeat full service.py in temporary output.
```
**Observation:**
```
Three tests passed including fresh serial and pooled independent replay. Archived 34 calls matched actions and stable native receipts for 15 repairs and three clean, including warmups and 30 paired-measurement runs. Six-round serial medians 129.74, 85.65 and 50.20 ms per repair for isolated, loaded and unused-diagnostic-omitting routes. Separate one/four-worker medians 44.05/15.52 ms. Original and fresh repeat met all four paired speed thresholds. No routes bypassed private native replay.
```

### Turn 5
**Action:**
```
Check board, run index, geometry report and report manifest after edits.
```
**Observation:**
```
135 closed jobs, 140 decisions and 60 geometry-report worker records. Digest 6bb2c539fafe7c2ea899f26563f1b60b83bccd2f1d79e8173c250d1baf63f5be. New imported visibility sweep and independent SQLite routing feasibility delegated locally. No signed promotion.
```

## Verifier Notes
Verified retrospective guard correction and local paired CPU service costs. 038 hardware test remains active. CPU medians apply to this imported 18-request panel; serial and block replay pool timings are separate paired studies.

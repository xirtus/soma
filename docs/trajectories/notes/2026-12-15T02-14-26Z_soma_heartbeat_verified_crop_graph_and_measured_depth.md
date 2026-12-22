# 2026-12-15T02-14-26Z_soma_heartbeat_verified_crop_graph_and_measured_depth

- **Timestamp:** `2026-12-15T02:14:26Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_serial/score_crop.py 042-mesh-crop-serial
(cd a100-forge/mesh_bench/crop_b1 && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_crop)
uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_b1/score_crop.py --smoke
(cd a100-forge/checkpoint_cost && python3 -B score.py && uv run --offline --no-project --python 3.13 python -B -m unittest -v test_hash)
(cd a100-forge/dispatch_cost && set -o pipefail && python3 -B audit.py | cmp - audit.json)
set -e
(cd a100-forge/mesh_bench/capture_projection
shasum -a 256 -c manifest.sha256
BOP_ARCHIVES=/tmp/realmesh.6P9ftHFv uv run --offline --no-project --python 3.12 --with numpy python -B -m unittest -v test_projection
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
set -e
(cd a100-forge/mesh_bench/capture_visibility
shasum -a 256 -c manifest.sha256
BOP_ARCHIVES=/tmp/realmesh.6P9ftHFv uv run --offline --no-project --python 3.12 --with numpy python -B -m unittest -v test_visibility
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
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=True)

## Task
Verify the 40 GB crop transfer, continue cost measurements and qualify physically measured depth without weakening exact repair gates.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read unattended handoff, board and latest Soma trajectory. Check Colab sessions, usage and worker.
```
**Observation:**
```
One active 40 GB assignment, 4391.58 units and 9.59/hr. Second-request backoff until 02:54 UTC. Collector sealed 042.
```

### Turn 2
**Action:**
```
Archive 042 and independently score native proposals and composed outcomes with crop_serial/score_crop.py.
```
**Observation:**
```
448.95 s full receipt; all four B4 runs have identical tokens and native results, 55/132 exact with 12/12 clean and one visual regression. Graph won all 96 matched groups; ratios 0.77565 and 0.77662 warm and about 9.2% saved with setup/capture. Startup 27.53 GiB reserved, whole sampled peak 32.25 GiB, zero retries and OOMs. KEEP under measured scope. Previous 040 retained as startup failure.
```

### Turn 3
**Action:**
```
Run matched archived dispatch audit and exact-checkpoint preflight, queue 044-mb181-sha14 behind active 043.
```
**Observation:**
```
Stable paired audit reproduced; graph capture cost recovered by B4 mesh batch eight. Six exact digest tests passed. 044 uses the same signed-off individual file length and SHA-256 checks, no device allocation and locked nine-pass order for 1/2/4 CPU workers. The accepted job is waiting, result pending.
```

### Turn 4
**Action:**
```
Run crop_b1 local shape/adapter/memory tests and gold smoke, prepare 13-asset closure and submit 043.
```
**Observation:**
```
Four tests, 60 native gold outcomes and 84 component requests passed locally. 043 began on the standard A100. Remote status recorded the largest-shape stress check passing at 30,647,779,328 bytes reserved. Timed whole-case B1 equality and cost results pending.
```

### Turn 5
**Action:**
```
Verify four bounded PNG recoveries against CRC and pinned SHA, and retest original source projections and released instance visibility.
```
**Observation:**
```
Four projection tests and three visibility tests passed. Original topology unchanged; no derivative. Unmasked p95 abs depth differences LM 54.33/5.41mm and T-LESS 53.24/22.02mm. Masks reduced three tails and raised one; 54.09mm remained at T-LESS frame 1. No independently calibrated acceptance threshold.
```

### Turn 6
**Action:**
```
Rebuild and check board, run index and mesh report with the two depth receipts.
```
**Observation:**
```
The first report check treated dataset-level transport counters as frame entries, then restricted comparison to the PNG receipts. Final checks passed 140 archives, 145 decisions and 64 mesh worker records. Digest e5a7d48906a90432c70e9ad658ec392198135bdec85378f02ee99f4864a42391. No signed promotion.
```

## Verifier Notes
042 scientific gates passed. Reproduced independently measured depth and verified local tools. 043 is running after stress success; 044 is queued. The source depth work establishes no repair approval.

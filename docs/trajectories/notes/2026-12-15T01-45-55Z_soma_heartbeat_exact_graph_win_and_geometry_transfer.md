# 2026-12-15T01-45-55Z_soma_heartbeat_exact_graph_win_and_geometry_transfer

- **Timestamp:** `2026-12-15T01:45:55Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `/tmp/soma-mesh-verifier-env/bin/python -B a100-forge/dispatch_graph/replay_graph.py 038-mb181-b8-graph14
cd soma-next/moonshot/mb058_r012 && uv run --offline --no-project --python 3.13 --with tokenizers python -B - <<'PY'
import json
from pathlib import Path
import score
archive=Path('../colab_20261214/039-mb058-r012')
raw=(archive/'result.json').read_bytes()
old=json.loads((archive/'scored.json').read_bytes())
new=score.verify(json.loads(raw))
assert old["result_sha"]==score.w.sha(raw)
assert old["local"]==score.seal()
del new["cpu_s"]
assert json.loads(json.dumps(new))=={k:old[k] for k in new}
print('SQL archive hash, fixture pin, decisions and performance gates match.')
PY
(cd a100-forge/mesh_bench/imported_resolution && shasum -a 256 -c manifest.sha256 && python3 -B -m unittest -v test_resolution && python3 -B resolution.py --out "$(mktemp -d)/timings.json")
(cd a100-forge/mesh_bench/capture_sources && shasum -a 256 -c manifest.sha256 && python3 -B audit.py && python3 -B audit.py --archives /tmp/realmesh.6P9ftHFv)
(cd a100-forge/mesh_bench/crop_graph && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_crop)
uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_graph/score_crop.py --smoke
(cd a100-forge/dispatch_single && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest discover -p 'test_*.py' -v)
python3 -B -m unittest discover -s a100-forge -p test_run_index.py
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
Verify same-shape GPU performance without answer drift, measure native resolution cost, and keep actual 40 GB work queued.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read unattended notes, board and latest verified trajectory. Run colab sessions, usage and detached-worker status.
```
**Observation:**
```
One active standard 40 GB A100, 4396.36 units, 9.59/hr. Second standard allocation in backoff until 01:53 UTC. Collector sealed 038.
```

### Turn 2
**Action:**
```
Archive 038 and run dispatch_graph/replay_graph.py with the hidden sandbox. Independently compare raw recorded token IDs to 035.
```
**Observation:**
```
527.21 s receipt. Both shapes here are B8, two repeats and two panels. All 512 token streams reproduce historical B8, full independent hidden replay reproduced 49/64 and 35/64. Graph saves 40.1–41.0% warm time and wins 32/32 matched groups. Capture cost 1.451s, peak device ~30.14 GiB, both lifecycle gates passed. Scoped KEEP.
```

### Turn 3
**Action:**
```
Run MB058 r012 CPU preflight, submit 039 with exact public/worker closure, archive and run sealed scorer.
```
**Observation:**
```
Three local tests passed. Receipt 124.36 s. All choices agree and solve 51/64 vs strongest online CPU 42/64. Five charged retries each, 9.3%/9.4% warm savings, below 20%; six eligible faster sessions each. No raw decision drift and no independent correction. KILL the measured SQL guard substitution.
```

### Turn 4
**Action:**
```
Check imported_resolution manifest and four tests, rerun full sweep.
```
**Observation:**
```
Exact approval blocked all 12 wrong diagonals and passed all 15 correct/no-op controls at every setting. Visual checks alone allowed 4, 2, 4, 4 wrong completions as resolution increased. Archived service 10.08/16.00/24.23/35.51 batch ms per verified repair. 48 remains primary and independent exact check mandatory.
```

### Turn 5
**Action:**
```
Check capture_sources manifest, archive headers and offline pinned model archive audit.
```
**Observation:**
```
LINEMOD and T-LESS releases yielded 120 inspected PLY members over both native budgets. Distinct RGB-D frames and published poses exist but no fit for intact meshes; no approved derivative or native result. Full model archives verified, capture images inspected selectively.
```

### Turn 6
**Action:**
```
Run crop_graph test_crop, score_crop.py --smoke and --prepare; submit 040-mesh-crop-graph.
```
**Observation:**
```
Two local tests passed. Verified 192 prompt rows and 144 composed native outcomes. Closure has 11 files and digest b653e645b5dd95b9de92f08fab20883ad5acfb8343b09af5805516ce2cc0fd20. Detached worker running. Exact largest shape, frozen LoRA, measured allocator peak and prompt-probe conditions precede timed study.
```

### Turn 7
**Action:**
```
Verify dispatch_single tests and submit 041-mb181-b1-graph14 after 040 started.
```
**Observation:**
```
Four local tests passed; agent replayed all 32 prespecified source controls. Two public-and-code bundles accepted, with 040 running and 041 waiting, as confirmed by remote status. No live outcome yet.
```

### Turn 8
**Action:**
```
Rebuild and check ledger, run index and mesh report after final edits.
```
**Observation:**
```
137 archived jobs and 142 decisions. Mesh report verifies 61 Worker records, digest 2402e4898b307b8cb4ff4f4f910ba33dd439f743e402d601f6db770b2e747fcd. No promotion.
```

## Verifier Notes
Operational verifiers passed. 038 scientific gates passed; 039 scientific cost gate missed. Two additional real tests remain running and queued in the standard lane.

# 2026-12-15T00-55-42Z_soma_heartbeat_cache_parity_and_static_dispatch

- **Timestamp:** `2026-12-15T00:55:42Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `(cd a100-forge/dispatch_width && /tmp/soma-mesh-verifier-env/bin/python -B -m unittest -v test_width)
uv run --offline --no-project --python 3.13 --with tokenizers python -B soma-next/moonshot/mb058_r009/score.py soma-next/moonshot/colab_20261214/034-mb058-r009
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
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=False)

## Task
Check second standard A100 capacity, verify the width-four cache confirmation and keep legitimate compute running.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read the routine handoff, latest board and episode. Run colab sessions, colab usage and lane status.
```
**Observation:**
```
One live 40 GB A100. Balance 4403.56 units at 9.59/hr. Collector sealed 034 after 130.83 worker seconds.
```

### Turn 2
**Action:**
```
colab new -s soma-a100-standard-20261214-1852 --gpu A100
```
**Observation:**
```
Normal allocation returned a precondition refusal. Rechecked sessions and confirmed the surviving assignment. Keep it. Revisit second allocation on or after 01:53 UTC.
```

### Turn 3
**Action:**
```
Archive 034-mb058-r009, run sealed scorer and regenerate stable scientific fields in memory.
```
**Observation:**
```
130.83 s receipt, exact score replay. Width-four cache warm time down 63.3% and 63.6%, 8/8 wins both repeats. Mixed admission down 54.4% and 54.2%. One deterministic cached wrong choice, long 55/64 vs 56/64 and mixed 77/86 vs 78/86. Both frozen parity gates fail. KILL these unguarded substitutions.
```

### Turn 4
**Action:**
```
Compare exact per-case decisions and first-batch raw score vectors across plain, gap, cache and admit.
```
**Observation:**
```
Plain and gap agree everywhere. Cache and admit changed only module 3 request 1 in both repeats. Before cache crop, the last two plain logits tied 19.125/19.125, while cache produced 19.125/19.25. Agent is preparing an empirical guard on disjoint routing evidence with real fallback and no standalone safety claim.
```

### Turn 5
**Action:**
```
Run test_width in Mac verifier environment; submit preregistered 035-mb181-static-width14 with dispatch_worker.py and requests.json.
```
**Observation:**
```
Three tests passed. Independent agent preflight replayed original hidden outcomes on all 128 cases. Detached worker accepted the two-asset job, loaded checkpoint and reported first real generation group at 31,452 MiB sampled VRAM. No final receipt yet.
```

### Turn 6
**Action:**
```
Verify updated run index, ledger, and mesh report.
```
**Observation:**
```
Four index tests passed. Verified 132 closed jobs and 137 scoped decisions. Mesh report still binds 59 worker records with digest 2cba157e199ab2654d977a0f348d4f2e0baad5bc4ae0b1aa157579001a74fbdf. No model promotion.
```

## Verifier Notes
Local operational and reproducer gates passed. Capacity attempt was refused, and scientific cache parity failed. Normal 40 GB job remains running. Imported mesh family feasibility is being investigated separately.

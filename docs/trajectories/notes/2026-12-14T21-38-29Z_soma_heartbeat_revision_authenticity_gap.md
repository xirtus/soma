# 2026-12-14T21-38-29Z_soma_heartbeat_revision_authenticity_gap

- **Timestamp:** `2026-12-14T21:38:29Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
(cd a100-forge/mesh_bench/partial_revision_auth && uv run --offline --no-project --python 3.13 --with numpy python -B -m unittest -q test_auth && uv run --offline --no-project --python 3.13 --with numpy python -B audit_auth.py --check)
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
Maintain the 14B Colab lane and independently verify whether revision identity checks prevent stale-data edit harm.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
colab sessions; colab usage; inspect receipt and queue
```
**Observation:**
```
Standard A100 active at 9.59 compute units/hour with 4434.74 available. The 14B coding task was running around 36,924 MiB, two transfer jobs waiting and no new completed worker receipt. A second allocation was not retried inside the current backoff.
```

### Turn 2
**Action:**
```
Validate partial_revision_auth on the pinned CPU toolchain
```
**Observation:**
```
Four tests and audit of 244 native calls passed. Fresh honest-current inputs yielded 9/9 repairs. Old-revision and wrong-ID conditions each went 11 unsafe to 0 by deferring all 12 attempts. Valid metadata bound to wrong evidence still admitted 11 unsafe edits.
```

### Turn 3
**Action:**
```
Extend mesh report with a separately pinned identity pilot section
```
**Observation:**
```
Bound all measured artifacts and dependency hashes, verified cohort counts, preserved deployment withheld and regenerated the report. Verified report digest ca5ea3aa1f6c9b76e3c94c3e2bdd4b770c1ad7c15f9a1b7507c19eac71d773f9.
```

### Turn 4
**Action:**
```
Request bounded local two-view consistency pilot
```
**Observation:**
```
Include both directions of unilateral error and correlated stale evidence, charge extra capture cost and measure false deferrals. A provenance match does not imply valid content.
```

## Verifier Notes
Four CPU tests, archive verification, ledger, inventory and mesh report commands passed.

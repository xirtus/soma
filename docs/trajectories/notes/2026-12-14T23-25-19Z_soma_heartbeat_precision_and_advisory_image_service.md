# 2026-12-14T23-25-19Z_soma_heartbeat_precision_and_advisory_image_service

- **Timestamp:** `2026-12-14T23:25:19Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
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
Continue A100 tests and verify reusable mesh precision and service-cost controls.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
colab sessions; colab usage; inspect active queue
```
**Observation:**
```
One 40 GB A100, 4417.94 units. Existing worker had drained. No second allocation attempted inside backoff.
```

### Turn 2
**Action:**
```
Submit 026-mb060-r009-curve and 027-mesh-luma-cost; reinstall ordinary worker
```
**Observation:**
```
Authenticated CLI confirmed both uploads and worker startup. The 3B fixed-budget curve was generating, with the linear-renderer measurement behind it.
```

### Turn 3
**Action:**
```
Replay precision imports and audit test_precision
```
**Observation:**
```
All four offline tests and both non-timing archive comparisons passed. 18-bit first to retain all four Jubilee parts, but one facet area ratio .491. 25 native calls and 1,382,400 rays verified. Single-site sample.
```

### Turn 4
**Action:**
```
Verify luma controls and advisory service table
```
**Observation:**
```
Five local CPU tests passed. The strict 96 px audit had one CWBVH shared-edge luma mismatch. In the separate 24-proposal service pilot, 13 native approvals retained through four repeats and seven deferrals; warm median 1.958 to 1.570 s. No cold or deployment claim.
```

### Turn 5
**Action:**
```
Extend report for precision and service results
```
**Observation:**
```
Report verification first exposed rotated packing orders and a missing statistics import. Reconstructed the exact two-position per-part rotation and added the import. Regeneration passed, report SHA-256 28e44c2fe08788a112b2902ac4a7429beea3dd6d6cc976cef2dd5f0187a80e0e.
```

## Verifier Notes
Final ledger, inventory and regenerated report verified. CPU test and native audit commands also completed in the pinned environments.

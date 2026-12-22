# 2026-12-15T03-05-02Z_soma_heartbeat_049_numeric_and_mirror_gate

- **Timestamp:** `2026-12-15T03:05:02Z`
- **Teacher:** `openai/GPT-6 Codex` (`cot_access=none`, `effort=high`)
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
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=False)

## Task
Leave the existing 40 GB A100 running a new repair-cost comparison and verify the reserved Mirror outcome.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
From a100-forge run score_numeric.py --prepare, lane_ctl.py pack with numeric_worker.py and assets retry.json/compact14.safetensors, standard_bootstrap/readiness.py --bundle with independent seal, then lane_ctl.py -s soma-a100-lane2 send 049-mesh-crop-numeric
```
**Observation:**
```
11 public assets sealed at ec3bdd7282b5adc13b53e82612acb7013261eaa54de351b5bae89cb1f165e298. Six local tests passed. Worker accepted and ran 049 at 03:03:54 UTC. All three policies receive the same 77 frozen public rejects. Plain 152891 tokens, numeric 155047, full 309350, longest 4645. No GPU science results yet.
```

### Turn 2
**Action:**
```
cd a100-forge/mesh_bench/mirror_budget && shasum -a 256 -c SHA256SUMS && uv run --offline --no-project --python 3.13 --with torch --with safetensors --with numpy python -B verify.py
```
**Observation:**
```
All 29 checksums and independent verifier passed. Calibration policy fixed 128/128 at 10 probes; reserved policy returned 124/128 at 11 probes with four wrong choices outside the fallback. All 64 clean controls were preserved. All-probe policy repaired 128/128. The reserved science gate correctly failed despite lower cost per verified repair than the radial lookup.
```

## Verifier Notes
Report and inventory checks passed with 70 verified mesh worker records. Only the original 40 GB assignment was available. 049 stays running between check-ins; 047 and 048 receipts were verified and recorded separately. No promotion.

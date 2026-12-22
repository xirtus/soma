# 2026-12-14T20-01-03Z_soma_second_standard_a100_attempt

- **Timestamp:** `2026-12-14T20:01:03Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `PYTHONPATH=a100-forge python3 -B - <<'PY'
import hashlib, json, zipfile
from pathlib import Path
p=Path('/tmp/soma-lanes/soma-a100-lane2/soma-lane-job-015c-mb072-r008.zip')
with zipfile.ZipFile(p) as z:
 m=json.loads(z.read('job.json'))
 assert m['id']=='015c-mb072-r008'
 assert len(m['hashes'])==7 and set(z.namelist())=={'job.json',*m['hashes']}
 assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in m['hashes'].items())
 print('verified all seven pinned r008 inputs')
PY
colab sessions` (repaired=False)

## Task
Try running two standard 40 GB A100 assignments concurrently while preserving the current worker.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
colab sessions; colab usage
```
**Observation:**
```
One active 40 GB runtime and about 4,450 compute units.
```

### Turn 2
**Action:**
```
colab new -s soma-a100-standard-20261214-1400 --gpu A100
```
**Observation:**
```
Colab refused the second assignment with an allocation precondition error. The exact reason was not exposed. Left the running assignment in place.
```

### Turn 3
**Action:**
```
stage_mb072_r008.py and lane_ctl.py submit 015c-mb072-r008
```
**Observation:**
```
Seven pinned inputs staged and the headless Colab upload was accepted on the active lane.
```

### Turn 4
**Action:**
```
PYTHONPATH=a100-forge python3 -B - <<'PY'
import hashlib, json, zipfile
from pathlib import Path
p=Path('/tmp/soma-lanes/soma-a100-lane2/soma-lane-job-015c-mb072-r008.zip')
with zipfile.ZipFile(p) as z:
 m=json.loads(z.read('job.json'))
 assert m['id']=='015c-mb072-r008'
 assert len(m['hashes'])==7 and set(z.namelist())=={'job.json',*m['hashes']}
 assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in m['hashes'].items())
 print('verified all seven pinned r008 inputs')
PY
colab sessions
```
**Observation:**
```
Archive manifest and all seven payload hashes passed. The inventory still shows the original 40 GB A100.
```

## Verifier Notes
Job staging and active inventory verified. No second assignment was granted.

# 2026-12-14T20-39-37Z_soma_heartbeat_14b_on_40gb_and_mirror_cpu_controls

- **Timestamp:** `2026-12-14T20:39:37Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
(cd a100-forge && python3 -B -m unittest -q test_run_index)
python3 -B a100-forge/research_board.py --check
python3 -B a100-forge/run_index.py --capture
python3 -B a100-forge/run_index.py --check
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=True)

## Task
Run the pinned 14B experiment on available Colab capacity and independently verify the newest mesh and coding evidence.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
colab sessions; colab usage; inspect worker status
```
**Observation:**
```
One 40 GB assignment, 4,444.33 units, 9.59 per hour. The deferred checkpoint preparation succeeded. Job 017-mb019-r005-40g was running with about 31 GB sampled VRAM and had progressed past 190 batches by final observation.
```

### Turn 2
**Action:**
```
Archive and verify 016-mb181-function3 against pinned sandbox
```
**Observation:**
```
Function hint improved applicable edits 2 to 7 and compilation 2 to 3. Both passed 1 of 20. No semantic gate cleared.
```

### Turn 3
**Action:**
```
Submit 018-mb107-r004 by headless Colab CLI
```
**Observation:**
```
Uploaded the pinned prompt pack and cartridges. The 72-row CPU compiler is an explicit control; GPU experiment tests framing sensitivity only.
```

### Turn 4
**Action:**
```
set -e
cd a100-forge/mesh_bench/mirror_route
OUT=$(mktemp -d)
uv run --offline --no-project --with torch --with safetensors --with numpy python -B score.py 5e49449cbe992f326be4f1925bd3aa5609b36dcc882bbe0b9f00f9f87d104e10 predictions.json 82c99cb9d656bc822466c81ed3d31871655355980d98ad6862a7574dd4ca0006 --out "$OUT/replay.json" > "$OUT/score.log"
python3 -B - "$OUT/replay.json" <<'PY'
import json,sys
def read(name):
    d=json.load(open(name))
    return {r['id']:(r['truth'],{arm:(v['choice'],v['passed']) for arm,v in r['outcomes'].items()}) for r in d['trace']}
a=read("scored.json")
b=read(sys.argv[1])
assert a==b and len(a)==192
print("192 cases, 1,344 native edit and no-op replays reproduced")
PY
```
**Observation:**
```
A first wrapper command lacked a newline after its here-document delimiter. Added it and reran successfully. Native replay reproduced 1,344 calls across 192 case IDs. Lookup and always-neural both repaired 104 of 128; direct flags 98 and margin route 102. All left the 64 asymmetries unchanged. Native render and replay dominate full cost.
```

### Turn 5
**Action:**
```
Bind three Mirror cohorts in mesh_bench/mirror_sections.py; refresh run index and report
```
**Observation:**
```
Verified 109 job archives, 114 scoped decisions, and 49 mesh report worker records. New report digest 7f1a686fa9cf0d91fa0387c87ac024b2678e0d857d83573f734b853b4bc0b5d2.
```

## Verifier Notes
Index unit tests, ledger, inventory and generated report all passed. The 14B worker was running, with accuracy and final cost pending.

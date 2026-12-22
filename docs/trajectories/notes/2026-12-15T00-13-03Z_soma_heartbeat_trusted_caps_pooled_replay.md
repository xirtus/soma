# 2026-12-15T00-13-03Z_soma_heartbeat_trusted_caps_pooled_replay

- **Timestamp:** `2026-12-15T00:13:03Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `set -e
(cd a100-forge/mesh_bench/excluded_caps && python3 -B -m unittest -v test_pilot && python3 -B pilot.py --out "$(mktemp -d)/results.json")
(cd a100-forge/mesh_bench/excluded_caps_expansion && python3 -B -m unittest -v test_expansion && python3 -B pooled_native.py --out pooled_native.json)
(cd a100-forge/fresh_infill && /tmp/soma-mesh-verifier-env/bin/python -B score_028b.py 028b-mb181-fresh-infill14 --final)
(cd soma-next/moonshot/mb177_r008 && python3 -B -m unittest -v test_catalog)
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
(cd a100-forge/fresh_infill && /tmp/soma-mesh-verifier-env/bin/python -B audit_028b.py | cmp - audit_028b.json)` (repaired=True)

## Task
Lower verified repair cost on excluded meshes and keep the available 40 GB A100 supplied.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
colab sessions; colab usage; lane_ctl.py status
```
**Observation:**
```
One 40 GB assignment, 4,410.74 compute units at 9.59/hr. There was an empty lane after the completed Rust control. Second allocation backoff until 00:52 UTC.
```

### Turn 2
**Action:**
```
Archive 028b and run score_028b.py 028b-mb181-fresh-infill14 --final and the read-only audit.
```
**Observation:**
```
Complete 219.24 s job. Hidden complete-function 49/64, prefix 46/64. Prefix lost four and gained one. Generation cost ratio 0.90748 and lifecycle ratio 0.97603, with both frozen gates missed. Paired sandbox audit reproduced all five disagreements. KILL for standalone prefix.
```

### Turn 3
**Action:**
```
Run excluded_caps test_pilot and fresh pilot, and excluded_caps_expansion test_expansion.
```
**Observation:**
```
Both five-test suites passed. Original panel 12/21 exact repairs, all three clean kept. Trusted exact digest shortened 58 native calls to 15. Expanded panel 12/24 original vs 21/24 loops and 24/24 wide. Six clean kept. Wide failed cost gate against loops. Six conflicting counterfactual pairs yield no public-only authorization.
```

### Turn 4
**Action:**
```
Run pooled_native.py against the frozen expanded panel.
```
**Observation:**
```
Initial run tried unique IDs and failed coverage because six counterfactuals share parent IDs. Switched to validated frozen request order. All 18 runs reproduced exact edits and unchanged native outputs other than timing. Median 26.73, 14.03, 8.20 batch ms per repair at 1, 2, 4 concurrent requests. Both pooled settings beat serial by at least 20% in all 6 pairs. Fresh repetition passed.
```

### Turn 5
**Action:**
```
Run MB177 r008 test_catalog. Submit 030-mb177-r008, install the worker and start collector.
```
**Observation:**
```
Three tests passed. Worker stage running on 40 GB with the catalog abstention comparison. Scoring requires the offline verifier and still awaits the GPU receipt.
```

### Turn 6
**Action:**
```
Check board and run index, regenerate and check mesh report.
```
**Observation:**
```
126 archived jobs, 131 decisions, 56 mesh worker records, report digest 317660873bee4fb1b76214668b2979fa355e4bbdb0cd978cdce4da3e33d87275. No promotion.
```

## Verifier Notes
Observed passing local gates, including hidden Rust replay and geometry verification. Geometry outcomes require trusted exact authority and procedural cohorts. New GPU receipt pending.

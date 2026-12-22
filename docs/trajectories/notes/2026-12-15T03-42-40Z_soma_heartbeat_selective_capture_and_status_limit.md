# 2026-12-15T03-42-40Z_soma_heartbeat_selective_capture_and_status_limit

- **Timestamp:** `2026-12-15T03:42:40Z`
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
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=True)

## Task
Verify the standard A100's selective-capture and report-compression experiments and measure evidence headroom on new compound families.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Respect the existing allocation backoff and continue ordinary work on the surviving host.
**Action:**
```
colab sessions; colab usage; python3 -B a100-forge/lane_ctl.py -s soma-a100-lane2 status
```
**Observation:**
```
One standard 40 GB A100, 4378.04 compute units at 9.59/hour. 052 finished and 053 started automatically. No second request before 21:55 Chicago.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** KEEP narrow fixed-trace B4-only policy for charged cost. Its modest 0.4–0.9% improvement over dual trades a measured sparse response increase and does not establish production speed.
**Action:**
```
Archive 052 and run uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_selective/score_crop.py 052-mesh-crop-selective
```
**Observation:**
```
429.55 worker seconds, all gates passed. B4-only charged 120.49/122.27 s versus dual 121.63/122.76 and eager 126.80/128.48. B4-only sparse p95 1.55/1.61 s vs dual 1.01/1.03. All six sessions matched output tokens and native replay, 18/48 exact, 12 clean, two burst regressions.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** KILL bounded status as full replacement because retained fixes, visual and charged gates missed. KEEP bypass as a scoped replay baseline. Completed raw receipt and verified archive remained intact.
**Action:**
```
Archive 053; on initial FileNotFoundError use python3 -B a100-forge/lane_ctl.py -s soma-a100-lane2 get 053-mesh-crop-status, then archive and run uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_status/score_evidence.py 053-mesh-crop-status
```
**Observation:**
```
Remote status preceded local completed ZIP. Authenticated retrieval recovered the verified package. 199.83 worker seconds. Bounded 16/32, full 18/32, one gain and three losses vs full. Both kept eight clean, bounded had two visual regressions vs zero. Prompt bytes 52842 vs 172546, warm sec/exact 1.86 vs 2.24, charged 5.76 vs 5.71. Public bypass keeps eight and retains raw 14/32, with two vs five final regressions. CPU 32/32 and eight clean.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** The additive simulated cues do not resolve equal serialized packets. Exact oriented replay finds wrong fills that geometry and visual checks admit. Current CPU reaches every ceiling, so the next useful feasibility test concerns scaling independent holes and evidence noise rather than training on this panel.
**Action:**
```
cd a100-forge/mesh_bench/compound_mass && python3 -B -m unittest -v test_mass && python3 -B verify.py --native
```
**Observation:**
```
Three tests passed; read-only 102 development and 306 held-out native reruns passed. Public CPU forced results none/coarse/fine/combined = 12/19/39/43 out of 48, matching every information ceiling. Combined abstaining policy 39 exact, nine deferred. Six clean kept. Five wrong forced fills passed ordinary native checks. Lock 4ea6db0d21312f23ae30bd6ff4f0538e22fc66ea182ce7293f0030f7e9b4e73f, audit d16f5b28bc7d4452e1330904b11f381c2ac22aaa42a4cb20ba998ec5cd422b77.
```

## Verifier Notes
Report and run index verified at 152 closed runs, 162 scoped decisions, 75 verified mesh workers. Original standard host drained after 053 and remains assigned. 054 was being prepared with paired same-width boundary graph dispatch and offline exactness controls. No promotion.

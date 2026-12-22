# 2026-12-15T03-32-58Z_soma_heartbeat_diagnostic_factorial_and_selective_capture

- **Timestamp:** `2026-12-15T03:32:58Z`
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
Verify the original-holdout diagnostic evidence factorial, run the new selective capture experiment and advance prospects for unseen physical meshes.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the existing standard host for a new sealed experiment.
**Action:**
```
colab sessions; colab usage; python3 -B a100-forge/lane_ctl.py -s soma-a100-lane2 status
```
**Observation:**
```
One live standard 40 GB A100, 4380.44 compute units, usage 9.59/hr. Existing 051 reached 504 calls then produced verified receipt 577.33 worker seconds. No second capacity request was made before the scheduled backoff.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use a local in-memory projection before calling the existing full scorer and preserve its receipt, pin and replay validation.
**Action:**
```
Inspect the sealed evidence_worker.py and score_evidence.py schema; test score_evidence_051.with_batch_lengths on 231 archived 049 B1 measurements and three negative cases.
```
**Observation:**
```
The worker records its B1 length vector and individual lengths; the sealed reporting function expects a per-batch alias. Projection produced exact lengths and rejected a short vector, non-B1 width and conflicting alias. No original study file or archive was edited.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** KEEP the complement of directed incidence with full self-diagnostics on this inspected split. KILL incidence alone as replacement. A separate retained-public-asset audit observed all 12 clean had public pass and no conflicts, all 72 damaged failed public self-verifier and had conflicts. It motivates prospective bypass accounting, with no unseen generalization claim.
**Action:**
```
python3 a100-forge/research_board.py --session soma-a100-lane2 --archive 051-mesh-crop-evidence; uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_evidence/score_evidence_051.py
```
**Observation:**
```
051 missed the primary incidence-only replacement gate. Bare, incidence, view, incidence+view, full, incidence+full, CPU exact: 7, 26, 9, 28, 10, 32, 72 out of 72. Every non-full model arm edited all 12 clean inputs. Combined kept 12 clean and had zero final regressions, with six net gains over incidence and 22 over full, no losses. Charged 4.89 vs 5.69 sec per exact for incidence. CPU all exact, 12 clean at 0.013 local sec per exact.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** 050's sparse graph gains cut busy time but changed terminal paced span by only 0.357–0.373 seconds. 052 measures selective paid capture with exact parity and a frozen response deadline. Do not infer charged or verified outcomes from live phase duration.
**Action:**
```
Run crop_selective scoring --prepare and --smoke; run test_crop and test_session using pinned local torch/transformers/tokenizers; lane_ctl pack 052, verify readiness seal 6375beeb37730b3399633aced3f44528c851ef60d82261c11279da5af50372e8, then send and refresh status.
```
**Observation:**
```
11 tests and native gold composition passed on 48 damaged, 12 clean and 84 component calls. 14-asset bundle accepted behind 051 and started at 03:28:59 UTC. The first eager and B4-only sessions logged 64.129 and 57.791 seconds. No completed 052 receipt or science result yet.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** A source enrollment and calibration plan is needed for prospective physical tests. An authentic metadata receipt or a single faulty approval does not distinguish an incorrect target; the approval digest is a tiny-candidate target oracle.
**Action:**
```
From capture_future/intake check manifest, run python3 -B -m unittest -v test_intake and intake.py inventory /tmp/realmesh.6P9ftHFv | cmp - inventory.json. From mirror_binding run python3 -B -m unittest -v test_binding && python3 -B verify.py.
```
**Observation:**
```
All four intake tests and exact inventory passed. Verified 120 cached model representations, two historical sources, four retained depths, and zero qualifying unseen orders. Five Mirror tests verified 24 orders, 72 native outcomes, 240 exposures. Independent exact veto deferred on each single-source error; wrong approval alone caused 24 direct wrong proposals, and shared error defeated every method.
```

## Verifier Notes
Final report and inventory gates passed with 150 archived jobs, 159 decisions and 73 verified mesh worker records. 052 continues running. 053 local preflight aims to isolate self-verifier status and scoped topology on a distinct inspected two-family validation control. Next normal second A100 request no earlier than 21:55 Chicago. No promotion.

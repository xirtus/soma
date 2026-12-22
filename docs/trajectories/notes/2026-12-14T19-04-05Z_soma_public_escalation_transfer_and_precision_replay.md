# 2026-12-14T19-04-05Z_soma_public_escalation_transfer_and_precision_replay

- **Timestamp:** `2026-12-14T19:04:05Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `python3 -B a100-forge/research_board.py --check && python3 -B a100-forge/run_index.py --capture && python3 -B a100-forge/run_index.py --check && (cd a100-forge && python3 -B -m unittest -q test_run_index test_moonshot_lane && cd mesh_bench && python3 -B -m unittest -q test_triangular_cap test_mesh_cascade test_mesh_score && python3 -B cap_study.py check && (cd concave_holdout && shasum -a 256 -c manifest.sha256 && python3 -B -m unittest -q test_concave)) && python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check && python3 -B a100-forge/checkpoint_integrity.py && (cd a100-forge/mesh_bench/replication && python3 -B transfer_plan.py && python3 -B -m unittest -q test_replication) && (cd a100-forge/coding_repair && python3 -B -m unittest -q test_public_retry && /tmp/soma-mesh-verifier-env/bin/python -B public_retry.py 3B --check) && (cd soma-next/moonshot && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest -v test_mb019_r004) && (cd soma-next/moonshot && python3 -B -m unittest -v test_verify_mb068_r005) && (cd a100-forge/mesh_bench && python3 -B -m unittest -v test_routing_sections) && (cd a100-forge/mesh_bench && (cd local_groups && python3 -B -m unittest -q test_groups) && (cd guard && python3 -B -m unittest -q test_preserve))` (repaired=True)

## Task
Keep both authorized headless Colab A100 workers supplied. Measure cheaper verified mesh repair on excluded families, audit diagnostic routing and current Soma research gates.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Run 009d-mb019-r004 and inspect checkpoint validation
```
**Observation:**
```
First attempt stopped before scoring. Six cache object names differed from the SHA-256 of their data. No model result was counted.
```

### Turn 2
**Action:**
```
python3 -B a100-forge/checkpoint_integrity.py --upstream
```
**Observation:**
```
Pinned release aedcc2d42b622764e023cf882b6652e646b95671 verified all 13 payloads and 29,551,669,960 bytes. Added strict content verification independent of link names and submitted 009db-mb019-r004 with the same 240 fixtures.
```

### Turn 3
**Action:**
```
Recompute public and private outcomes from online/009da-online-matched.json with routing_sections.py
```
**Observation:**
```
Two AB/BA trials. 3B compact then failed-only 14B full yielded 33/72, 14B full 32/72. Both retained 12 clean controls. Warm means 38.992 and 41.178 s. All 442 public decisions agreed with private replay on this transcript.
```

### Turn 4
**Action:**
```
Archive 009v1 through 009v4 transfer workers and recompute paired results with transfer_score.py and routing_sections.py
```
**Observation:**
```
Identical 11 gains and no losses for 3B cropping on each of two orders. Whole 19/132, cropped 30/132. GPU time per fix fell 25.98% and 26.04%. No adjacent combination succeeded. Independent CPU incidence control restored 132/132 exactly in 22.895 s with all 12 clean preserved.
```

### Turn 5
**Action:**
```
cd a100-forge/mesh_bench/local_groups && python3 -B score_groups.py
```
**Observation:**
```
1.5B whole and grouped repaired 71 and 90 of 216. 120 common replies matched. Final visual regressions 17 and 8. Secondary replay agreed on both totals. Panels were previously inspected.
```

### Turn 6
**Action:**
```
cd a100-forge/mesh_bench/extended14 && python3 -B verify14.py tool
```
**Observation:**
```
14B tool base, compact, full repaired 0, 27, 28 of 84, respectively. Five compact visual regressions and five invalid full responses. No combined cases repaired.
```

### Turn 7
**Action:**
```
D=soma-next/moonshot/colab_20261214/010-mb068-r005; python3 -B soma-next/moonshot/verify_mb068_r005.py $D/result.json --out $D/scored.json
```
**Observation:**
```
26 packet plans reconstructed. Q2 MLP passes the original Rust absolute limit at 2.5304 projection bpp but reaches 1.56× BF16 prose PPL. Two 2.9976 bpp policies meet an exploratory four-domain 1.30× screen. Unpinned r005 model and projection-only accounting preclude deployment claims.
```

### Turn 8
**Action:**
```
python3 a100-forge/research_board.py --session soma-a100-lane2 --archive 010a-mb072-r006 && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B soma-next/moonshot/verify_mb072_r006.py soma-next/moonshot/colab_20261214/010a-mb072-r006 --out soma-next/moonshot/colab_20261214/010a-mb072-r006/scored.json
```
**Observation:**
```
Four-step coverage 60/144 confirmation hits, short6 121/144 despite each passing all 48 monitoring cases. Rejected four-step approach.
```

### Turn 9
**Action:**
```
cd soma-next/moonshot && python3 -B - <<'PY'
import json, hashlib
from pathlib import Path
import experiment_mb157_r005_balanced_prefill as m
f=Path("colab_20261214/011-mb157-r005/result.json")
d=json.loads(f.read_bytes())
rows=m.bank(157005)
m.self_test(m.bank(157005))
for ref,r in zip(rows,d["rows"],strict=True):
 assert ref=={k:v for k,v in r.items()if k not in m.ARMS}
assert d["sham_equal"] is True
assert d['prior_sha']==hashlib.sha256(Path(m.old.__file__).read_bytes()).hexdigest()
assert d['script_sha']==hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
res,v=m.summarize(d['rows'],{k:r['seconds']for k,r in d['summary'].items()})
assert v==d['verdict'] and res==d['summary']
print(v,{k:(row['raw']['correct'],row['integer_correct'],row['raw']['stable'])for k,row in res.items()})
PY
```
**Observation:**
```
Fixture self-test mutates its input with synthetic samples. Isolated it from bank reconstruction. Raw logits reproduced NO_RECOVERY, 31, 27, 31 of 96, and 2 integer solutions each.
```

### Turn 10
**Action:**
```
Run isolated guard_linux/worker.zip 59edc2e1c0873df4748f0e0227421ef9f146b32f7538ae873f36b68238041229 with taskset -c 11 on Linux during 011a-mb181-retry3. cd a100-forge/mesh_bench/guard_linux && python3 -B verify.py linux.json --out linux_check.json
```
**Observation:**
```
Three rotated timings, 442 replies per pass, cut from 440 calls to 178. 178 accepts unchanged. Mean CPU wall 3.153 to 1.315 seconds. Shared VM, CPU transcript timing only.
```

### Turn 11
**Action:**
```
Regenerate and check run_index.py, mesh_bench/refresh_report.py and scoped research_board.py
```
**Observation:**
```
75 jobs, 79 decisions, 38 mesh worker records, report d6029ef0dec3c9364ba4597ec67ba708983392bd16cf785e9fd503bb28227657. No signed promotion.
```

## Verifier Notes
All components exited 0. Includes immutable receipt checks, strict digest verification for 13 checkpoint payloads, 960 synthetic reconstruction checks and mutation controls. No status inference for ongoing jobs.

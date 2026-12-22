# 2026-12-15T01-59-26Z_soma_heartbeat_single_graph_and_serial_crop_start

- **Timestamp:** `2026-12-15T01:59:26Z`
- **Teacher:** `openai/gpt-6.2-sol` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/dispatch_single/replay_graph.py 041-mb181-b1-graph14
(cd a100-forge/mesh_bench/crop_serial && uv run --offline --no-project --python 3.13 --with torch --with transformers==5.24.1 python -B -m unittest discover -p 'test_*.py' -v)
uv run --offline --no-project --python 3.13 --with tokenizers python -B a100-forge/mesh_bench/crop_serial/score_crop.py --smoke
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
python3 -B a100-forge/mesh_bench/refresh_report.py && python3 -B a100-forge/mesh_bench/refresh_report.py --check` (repaired=True)

## Task
Verify single-request inference, diagnose the B4 crop startup cap, and keep the active 40 GB worker on validated work.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
Read the handoff, board and trajectory. Check colab sessions and usage, then submit an ordinary second standard request after 01:53 UTC.
```
**Observation:**
```
One live A100 with 4393.98 units and 9.59/hr. Second standard request hit provider precondition. Original lane unaffected. Revisit capacity after 02:54 UTC.
```

### Turn 2
**Action:**
```
Archive 040 and run score_crop.py against the sealed retry protocol.
```
**Observation:**
```
Complete transport receipt 100.82 s. Scientific result unsupported: startup reserved peak 41,802,530,816 and NVML sampled peak 42,816,045,056, above 36/37 GiB limits. OOM warning on 142,606,336 bytes. No graph or timing runs. REPAIR.
```

### Turn 3
**Action:**
```
Inspect pinned Transformers 5.24.1 loading source and recorded startup counters.
```
**Observation:**
```
Allocator pre-warm plus asynchronous materialization on a different stream is consistent with the transient peak. HF_DEACTIVATE_ASYNC_LOAD routes through the sequential path. This is a mechanism hypothesis, not isolated causal evidence.
```

### Turn 4
**Action:**
```
Archive 041 and independently execute the hidden scorer.
```
**Observation:**
```
547.77 s receipt; all four sequences identical on each of 32 requests and all hidden outcomes retained. 64/64 paired wins, 44.6–44.7% warm service saving. p95 ranges 8.01–8.51 s eager and 4.47–4.68 s graph across 16-instance sets, lifecycle lower after charging 0.633 s capture. KEEP scoped.
```

### Turn 5
**Action:**
```
Verify independently prepared B4 serial-loader retry, run its tests and native smoke, then submit 042 as an 12-asset sealed closure.
```
**Observation:**
```
Four CPU tests passed, and 192 prompts plus 144 native composed outcomes matched the prior sealed test. Same weights, adapter, logits configuration and memory caps. Remote log reported measured memory stress passed at 33,493,614,592 bytes reserved and reached timed batches. Full hardware receipt and quality/cost gates pending.
```

### Turn 6
**Action:**
```
Regenerate mesh report and index, handle a string-valued recipe field reported by the new preflight archive.
```
**Observation:**
```
First render failed while eagerly treating a recipe digest string as a mapping. Normalized optional mapping before fallback fields. Final board checked 139 closed jobs and 144 decisions. 63 mesh-report worker records, digest 8c7ba1b608ff0f8f5cadc0eb66d434542dd3743faed13d3fc51a33e981354cb9.
```

### Turn 7
**Action:**
```
Review derived-depth protocol against captured-source metadata.
```
**Observation:**
```
Pinned frame hashes and released pose metadata are available. Images are pending selective recovery and hash checks. No derivative constructed, no native approval and no added training claims.
```

## Verifier Notes
Operational archive, tests and report gates passed after final edits. 040's scientific memory gate stopped correctly. 041 passed its scientific gate. 042 passed remote memory stress and remains in timed service, pending final equality and replay.

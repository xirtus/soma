# 2026-12-14_soma_polyamour_gates

- **Timestamp:** `2026-12-14T16:58:38Z`
- **Teacher:** `openai/Codex` (`cot_access=none`, `effort=unspecified`)
- **Domain:** `soma-harness`
- **Verifier:** `PASS` via `bash tools/modeling-gate.sh portable && git diff --check` (repaired=True)

## Task
Validate Polyamour correction examples and verify evaluation and receipt gates across Metal and Linux.

## Trajectory
### Turn 1
**Action:**
```
bash tools/modeling-gate.sh metal
```
**Observation:**
```
60 Rust, 6 parity, 21 recovery/eval and 162 portable tests passed on Metal.
```

### Turn 2
**Action:**
```
python -m pytest -q packages/soma-harness/tests --ignore=packages/soma-harness/tests/test_parity.py
```
**Observation:**
```
480 passed, 2 failed. The 50-file fixture excluded required symbols. One HTTP latency sample exceeded 25 ms.
```

### Turn 3
**Action:**
```
SOMA_REQUIRE_CARGO=1 python -m pytest -q packages/soma-harness/tests/{test_parity,test_live_code_organ,test_code_world,test_polyamour}.py --tb=short
```
**Observation:**
```
26 passed after indexing the complete package. Latency threshold unchanged.
```

### Turn 4
**Action:**
```
Linux arm64 VM: bash tools/modeling-gate.sh portable and python3 -m pytest -q packages/soma-harness/tests/test_parity.py --tb=short with SOMA_CORE_CLI set
```
**Observation:**
```
162 portable and 6 parity tests passed, including signature exchange.
```

### Turn 5
**Action:**
```
soma ingest-polyamour ../polyamour/traces/failed-to-fixed.jsonl --out /tmp/checked-soma-repairs.jsonl && cmp traces/polyamour-repairs.jsonl /tmp/checked-soma-repairs.jsonl
```
**Observation:**
```
3 rows. Byte-identical output on Linux and macOS. 27,010 input bytes and 13,617 chat bytes.
```

## Verifier Notes
162 passed. Broad suite failures retested separately.

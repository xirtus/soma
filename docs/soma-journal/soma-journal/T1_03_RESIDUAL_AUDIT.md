# T1-03 residual audit — the last two 446/448 misses are evaluator bugs

**Finding: both residual misses are benchmark/evaluator defects, not missing
model capability.** With two evaluator repairs the recorded candidate becomes
**448/448**. This is not a new `.soma_cascade` and must be re-gated separately.

## #176 — `bit_c99` (task 176)

- Harness checks `bit_crc8([0x31],1) == 0x95`.
- The prompt specifies CRC-8 poly `0x07`, init 0, MSB-first, no final XOR.
  Independent calculation: `0x97` for `0x31`; no common init/xor variant
  yields 0x95. D12-11 already flagged this harness as inconsistent.
- Re-verifying the saved residuals: all 4 fail the original harness; **piece 1
  passes unchanged when `0x95` is corrected to `0x97`** (pieces 0/2/3 still
  fail, so they are genuinely wrong).
- Verdict: harness expectation is wrong. Do not silently change the benchmark;
  record the corrected expectation for a T1 re-gate.

## #336 — `graph_bfs_c99` (task 336)

- With the actual T1-02R max_t=**280** and seed 20261555, the reproduced
  baseline **exactly matches** the saved residual evidence (929 chars).
- `max_t=280` output opens ```` ```c ```` and is truncated before closing it.
  `extract_fenced_block` requires a closing fence (`len(parts) >= 3`), so it
  returns the raw text with the opening backticks (`stray '`'` compile error).
- 4 shorter-rewrite samples at 280 and 2 error-feedback samples: 0 passes.
- A 420-token greedy generation (same checkpoint/seed) is a complete,
  algorithmically plausible Dijkstra implementation. It fails with
  `INT_MAX undeclared`: `verify_c99_fenced` strips **all** `#include` lines
  from candidate and harness, and its base header list lacks `<limits.h>`.
- **Replace `INT_MAX` with `1000000000` (or add `<limits.h>` to base headers):
  the exact long-cap candidate passes verification.**
- Verdict: cap 280 + fence extractor + missing `<limits.h>` are evaluator
  defects. Our `long_cap_420` candidate passes after the header repair.

## Evidence / artifacts

- `soma-next/moonshot/experiment_t1_03_graph_bfs_truncation_repair.py`
- `soma-next/moonshot/t1_03_graph_bfs_truncation_results.json`
- `soma-next/moonshot/t1_03_residual_repair_summary.json`
- D12-11 CRC harness finding: `docs/soma-journal/D12_11_SOMA_IMMUNE_REPORT.md`

Caveat: the 448 count is an audit accounting of repaired evaluator bugs; no
new capability bundle or official gate promotion is claimed. A corrected
benchmark/harness must be re-run through the T1 gate before being promoted.

## Combined verifier fix candidate

`soma-next/moonshot/verify_c99_fixed.py` combines the T1-03 fixes with the
D12-11 hardening:

- robust unterminated-fence extraction
- `<limits.h>` added to base headers
- random post-harness acceptance nonce + constructor/exit/asm screening

Regression: #176 corrected harness PASS; #336 long420 PASS with no manual
string edit; D12-11 exit-constructor attacks 0/10; valid references 9/10 with
original harnesses and **10/10 with the corrected CRC harness**. Not yet
applied to central `soma_v2_engine.verify_c99_fenced`.

## Post-patch full Wave-338 rerun (negative)

After applying the central verifier fix, reran the full v4.12 448-task Wave-338
evaluation on L4 (1775s): **426/448** (354 Stage1 +72 stage2) vs the recorded
**427/448** (355+72). 21 Stage1 arm counts changed in both directions,
including arms the C99 patch cannot touch (rs_alg, py_alg, sql, toml_py) — the
run has substantial nondeterminism. #176/#336 still fail in this rerun because
the CRC harness errata and max_t=420 were not applied. No capability gain is
claimed; the 448 accounting remains a post-hoc union, not a promoted bundle.

## Corrected-benchmark full rerun (benchmark errata + patched verifier)

`experiment_wave338_soma_v412_corrected_benchmark.py` (copy with CRC 0x97 and
graph_bfs max_t=420) produced **423/448** (353 Stage1 +70) in 1646s vs recorded
427 and postpatch no-erratum 426. Target arms improved: bit_c99 total 8→10,
graph_bfs_c99 total 8→10 (Stage1 graph 7→8); but random losses elsewhere
(regex 10→8, ringbuf 9→7, etc.) give net −4. Script verdict KILL. Errata work
at scale; no new bundle/promotion.

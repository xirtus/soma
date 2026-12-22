# Counterexample-repair pilot — result (2026-12-21 ~03:53Z, T4)

**Pre-registered gate verdict: KILL.** One 1.5B plain-model pass: 12 known SomaFuzz value-wrong
accepted texts, 4 samples per arm (witness / matched no-witness control), held-out seed 20261222
with the witness excluded (4,765 scored C cases). T4, bf16, clang 18.1.3 (installed in kernel),
run_id `cxr_8aa91800ef19bdec`, pre-registered before first token.

| metric | witness | control |
|---|---:|---:|
| tasks any repaired_clean | **3/12** | 0/12 |
| tasks any clean (literal) | 4/12 | 4/12 |
| samples clean | 16/48 | 16/48 |
| samples repaired_clean | 5/48 | 0/48 |
| samples changed from original | 9/48 | 6/48 |

- **repaired_clean** = harness pass AND SomaFuzz oracle CLEAN on held-out AND changed text.
  Successes: 238 (2/4), 308 (2/4), 437 (1/4). No full task passes both witness and clean
  (strict_clean diagnostic 0). Witness-any-tasks = 3 < gate floor 6; literal clean 4 vs 4
  → separation 0. **KILL (kill-shot fires: literal separation ≤0 and primary <6).**
- After witness exclusion the originals for 238,242,308,437 were already CLEAN; the literal
  4-vs-4 is the original-clean set, hence the changed filter is the primary signal (3).
- No evidence the witness-driven repair generalises beyond the shown failure on this 1.5B;
  do not continue tuning on this set (KILL).

## Execution caveats (pre-generation amendments / recovery)
- Local dry-run: 312/312 checks (Apple clang 21). On T4: no clang initially → mode fell back to
  cc(gcc) for clang_O2; installed Ubuntu clang 18.1.3, then 308 witness **hard-fails SIGFPE**
  (exit -8) instead of returning 0. Pre-generation amendment accepted a hard failure as
  witness reproduction (got=None, matches_stored_got=false); prompt text still shows original
  SomaFuzz witness msg (expected 1, got 0). No gate/threshold changed.
- Transformers 5.24 rejects `generate(generator=...)`: patched to torch.manual_seed per call.
- Run completed 96/96 samples and all 12 scored outcomes, but a local `out` Tensor shadowed the
  output Path and crashed the final write. Result is re-aggregated from saved partial + prereg
  with `experiment_counterexample_repair_v0_finalize.py` (no regeneration; no gate change).
  Scripts: `experiment_counterexample_repair_v0.py` (fixed shadow), finalizer, result
  `soma-next/moonshot/counterexample_repair_v0_results.json`.
- Raw checkpoints downloaded: `cxrepair_*` in wave338-recovery; log
  `.soma-colab-runtime/wave338-recovery/colab-counterexample-repair.log`.

**Decision: close the counterexample-repair route (KILL).** Keep T4 warm for the next queued
experiment; watchdog scheduled every 30m.

# wave278-mb414-ternary-batch4-tau055-keep

- **Timestamp:** `2026-12-18T03:52:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-ternary-compression`
- **Verifier:** `PASS` via `keep_count >= 3/4 (bo4_10 >= 8/10 AND core_drift_pct <= +0.15%)` (repaired=False)

## Task
Wave 278 (MB-414): 1.58-bit ternary compression (tau=0.55) Batch #4 on pid_ctrl_c99, dsp_filter_c99, queue_stack_c99, codec_c99.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Packed 4 fp16 1.5B cartridges with pack_ternary_bytes(tau=0.55) and swept DoRA alpha on Q4_1 O(1) KV 1.5B.
**Action:**
```
soma_colab_runner.py experiment_wave278_ternary_batch4_tau055.py /tmp/wave278_ternary_batch4_results.json wave278_ternary_batch4_results.json
```
**Observation:**
```
4/4 KEEP! 377.68 KB -> 253.18 KB: pid_ctrl_c99 9/10 (+0.0061%), dsp_filter_c99 9/10 (-0.0793%), queue_stack_c99 9/10 (-0.1002%), codec_c99 8/10 (-0.2134%). Elapsed 417.31s.
```

# 2026-12-20T19-43-39Z_wave338_v412_recovery_restart

- **Timestamp:** `2026-12-20T19:43:39Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `uv run --python 3.13 --with numpy --with torch --with datasets --with scikit-learn --with transformers python -u soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py --recovery-dir .soma-colab-runtime/wave338-recovery --prepare-only` (repaired=False)

## Task
Recover the missing Wave 326 sort teacher and get the Soma benchmark running again.

## Context
Wave 338 v4.12 recovery in soma-next/moonshot. The corrected T1-03 definitions and existing verifier are in use. The v4.7 seed is independently pinned.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The incident note compares a full-file CRC against a historical payload CRC. Compare the same checksum scope and cross-check the original Colab SHA-256 trace.
**Action:**
```
Read .soma-colab-runtime/config/history/deepseek-gpu-rsi.jsonl and compute zlib.crc32(cart_bytes[:-4]), int.from_bytes(cart_bytes[-4:], 'little'), and hashlib.sha256(cart_bytes) for the three teachers.
```
**Observation:**
```
The local sort cart has payload/footer CRC 0x52C3A1E0 and SHA-256 prefix 7ca3e9165ea0. DSU 748e66ef8007 and RLE b975cbfe7c6c also match historical prefixes. The later sort retry has CRC 0xAE4928AE.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** A direct three-member substitution changes the bundle without replaying Wave 338's restore and requantization. The corrected script can reuse the original packer in a freshly staged directory with pinned recovery inputs.
**Action:**
```
Add --recovery-dir and --prepare-only to experiment_wave338_soma_v412_corrected_benchmark.py and run the historical restore/pack path with a clean staging directory.
```
**Observation:**
```
CPU prepare-only passed. The resulting archive contains 44 skills and 89 members, measures 5744781 bytes (5.479 MiB), and has SHA-256 048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7. A separate read verified each manifest member's size and SHA-256 and the three historical teacher payloads.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The surviving teacher removes the regeneration blocker. Preserve the recovered bundle and qualify its behavior with the corrected 448-task benchmark.
**Action:**
```
colab --config "$PWD/.soma-colab-runtime/config/sessions.json" run --session soma-wave338-recovery --gpu L4 --timeout 3900 <generated-wave338-launcher>
```
**Observation:**
```
Colab reported Session READY and the launcher printed WAVE338_GPU NVIDIA L4. Updated the consolidated handoff and added archive/teacher SHA-256 entries to DURABLE_ARTIFACTS_MANIFEST.json.
```

## Verifier Notes
Local reconstruction gate only. All 89 cartridge members passed independent verification. Existing T1-03 verifier unit suite passed 7/7. The L4 accuracy benchmark was launched separately.

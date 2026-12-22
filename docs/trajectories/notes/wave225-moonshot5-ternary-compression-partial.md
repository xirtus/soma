# wave225-moonshot5-ternary-compression-partial

- **Timestamp:** `2026-12-17T14:16:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `ternary_1p58_compression`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave225_ternary_results.json` (repaired=False)

## Task
Moonshot #5 Wave 225: Compress 4 newer fp16 1.5B cartridges (stats_prob_c99, hash_bloom_c99, arena_alloc_c99, simd_swar_c99) to 1.58-bit ternary (tau=0.9) and sweep DoRA alpha.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Unpack 4 fp16 1.5B cartridges from soma_v32_32skill.soma_cascade, quantize via pack_ternary_bytes(tau=0.9), and sweep DoRA alpha [0.35, 0.45, 0.65, 0.85, 1.05].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave225_qat_ternary_healing.py /tmp/wave225_ternary_results.json soma-next/moonshot/wave225_ternary_results.json
```
**Observation:**
```
PARTIAL_NEEDS_QAT_OR_FP16 (3/4 KEEP!): total_fp16_kb=377.68 -> total_ternary_kb=233.17 (1.62x). stats_prob_c99=10/10 Bo4 (+0.0914% @ 0.85), hash_bloom_c99=8/10 Bo4 (+0.0582% @ 0.65), arena_alloc_c99=10/10 Bo4 (-0.0382% healing @ 1.05!), simd_swar_c99=7/10 Bo4 (-0.0619% @ 0.45). elapsed_s=416.2s.
```

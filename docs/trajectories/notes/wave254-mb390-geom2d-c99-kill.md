# wave254-mb390-geom2d-c99-kill

- **Timestamp:** `2026-12-18T05:26:30Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `geom2d_c99`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave254_geom_results.json` (repaired=False)

## Task
MB-390 Wave 254: Zero-teacher RSI for Skill #36 geom2d_c99 on 1.55 GB Q4_1 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 8/8 GEOM_TRAIN_8 winners, distill rank=4 cartridge (124.42 KB), and sweep DoRA alpha [0.75, 0.95].
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave254_geom2d_c99_rsi.py /tmp/wave254_geom_results.json soma-next/moonshot/wave254_geom_results.json
```
**Observation:**
```
KILL: harvested_8=8, cart_kb=124.42 (0x10CF4A3D), gen0=5/6 -> gen1=6/6 @ DoRA=0.95 with -0.1222% Core healing, elapsed_s=264.6s.
```

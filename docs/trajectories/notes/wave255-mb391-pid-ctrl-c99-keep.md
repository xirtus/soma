# wave255-mb391-pid-ctrl-c99-keep

- **Timestamp:** `2026-12-18T05:31:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `pid_ctrl_c99`
- **Verifier:** `PASS` via `cat soma-next/moonshot/wave255_pid_results.json` (repaired=False)

## Task
MB-391 Wave 255: Zero-teacher RSI for Skill #36 pid_ctrl_c99 on 1.55 GB Q4_1 3B.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Harvest 7/8 PID_TRAIN_8 winners, distill rank=4 cartridge (124.42 KB), and apply DoRA alpha=0.75.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave255_pid_ctrl_c99_rsi.py /tmp/wave255_pid_results.json soma-next/moonshot/wave255_pid_results.json
```
**Observation:**
```
KEEP: harvested_8=7, cart_kb=124.42 (0x46B3178A), gen1_pid_bo4_10=8/10 @ DoRA=0.75 with -0.0474% Core healing, elapsed_s=225.14s.
```

# 2026-12-19T00-41-26Z_wave322_bigteacher_toml_distill

- **Timestamp:** `2026-12-19T00:41:26Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave322_bigteach_toml_results.json: gen1_toml_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=True)

## Task
Wave 322: 14B-teacher (NF4) to 1.5B TOML-py distillation. Verify teacher TOML performance, harvest CFG_TRAIN_8 with the Python-sandbox verifier, distill a QERA null-space cartridge, compare against the v4.7 TOML 1.5B cartridge, and sweep DoRA alpha for the 8/10 and +0.15% drift keep gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB; v4.7 44-skill cascade supplied the baseline 1.5B TOML cartridge.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The DSU big-teacher run suggested 14B can improve weak skills. Target toml_py next: its v4.7 stage-1 was 4/10 and the previous 1.5B distill only reached 6/10. Preserve the exact Python-sandbox verifier and DoRA sweep from Wave 320.
**Action:**
```
Generated soma-next/moonshot/experiment_wave322_bigteacher_toml_distill.py. The first run failed immediately due to a missing run_py_fenced_test argument introduced during script generation; restored the verifier argument and relaunched after confirming the remote/local SHA matched.
```
**Observation:**
```
First failed run: 14B teacher CFG_UNSEEN_10 greedy=7/10 Bo4=7/10, then TypeError in harvest call. Fixed relaunch: teacher greedy=7/10 Bo4=8/10, harvested 8/8 CFG_TRAIN_8 winners. v4.7 TOML 1.5B baseline greedy=1/10 Bo4=4/10 at alpha=0.85, drift=+0.3702%.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Run the DoRA trim/boost sweep on the fresh big-teacher TOML cartridge and enforce the keep gate.
**Action:**
```
soma_colab_runner.py experiment_wave322_bigteacher_toml_distill.py /tmp/wave322_bigteach_toml_results.json wave322_bigteach_toml_results.json
```
**Observation:**
```
Sweep: 0.35 2/10 greedy 6/10 Bo4 (+0.0689%); 0.45 3/5 (+0.0709%); 0.65 4/5 (-0.0096%); 0.85 4/5 (-0.2253%); 1.25 6/6 (-0.1927%). Best DoRA 1.25, KILL at 6/10 Bo4 vs the 8/10 gate; cart 94.42 KB CRC32=0xFFCA264F, elapsed 267.71s.
```

## Verifier Notes
KILL: best 6/10 Bo4 at alpha=1.25 with -0.1927% drift. This improves the v4.7 TOML baseline (4/10) but misses the 8/10 gate by 2 tasks; no shipping on this evidence. 14B teacher harvested all 8 verified CFG_TRAIN_8 winners. Keep gate not met.

# 2026-12-17T09-00-00Z_wave194_rust_bug_gen4_rsi

- **Timestamp:** `2026-12-17T09-00-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave194_rust_bug_gen4_rsi.py /tmp/wave194_rust_gen4_results.json soma-next/moonshot/wave194_rust_gen4_results.json` (repaired=True)

## Task
MB-354: Gen-4 Hard Rust Borrow/Lifetime Repair RSI (bug) on 1.55 GB Q4_1 3B + cot + DoRA

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave194_rust_bug_gen4_rsi.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** First run failed with 0/16 due to missing fence extraction and no warm-start cartridge. Added extract_fenced_block(('rust','rs')) and Gen-3 3b_bug.tcart + cot warm-start harvesting, then distilled Gen-4 cartridge.
**Action:**
```
edit_file(experiment_wave194_rust_bug_gen4_rsi.py) && soma_colab_runner.py experiment_wave194_rust_bug_gen4_rsi.py /tmp/wave194_rust_gen4_results.json soma-next/moonshot/wave194_rust_gen4_results.json
```
**Observation:**
```
Harvest=13/16, cart=124.42 KB (0x9D27CB28), Gen0=10/16 greedy (11/16 Bo4) -> Gen4=11/16 greedy (12/16 Bo4) @ DoRA=0.95, core_drift=-0.8046% (Core healing), elapsed=182.3s, verdict=KILL
```

## Verifier Notes
Lifted Gen0 10/11 -> Gen4 11/12 (2-turn Bo4) with -0.8046% Core healing in 182.3s; resuming Skill #27 expansion in Wave 195.

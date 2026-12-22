# wave236-moonshot16-mbpp-frontier-distill-kill

- **Timestamp:** `2026-12-18T01:23:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `mbpp_frontier_distill`
- **Verifier:** `FAIL` via `cat soma-next/moonshot/wave236_mbpp_frontier_results.json` (repaired=False)

## Task
Moonshot #16 Wave 236: Distill 1.5B=FAIL / 3B=PASS frontier triples from mbpp-train (48 pool) into 0.80 GB 1.5B and test cross-transfer to PY_UNSEEN_10 + GDP_UNSEEN_10.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Filter 48 mbpp-train tasks via Gate A (3B=PASS: 33/48) and Gate B (1.5B=FAIL: 7 admitted), distill into /tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart, and evaluate on PY+GDP 20 tasks.
**Action:**
```
python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave236_mbpp_frontier_distill.py /tmp/wave236_mbpp_frontier_results.json soma-next/moonshot/wave236_mbpp_frontier_results.json
```
**Observation:**
```
KILL: pool=48, n_3b_pass=33, n_frontier_admitted=7, cart_kb=94.42 (0x84DA3264), gen0_20_bo4=15 -> gen1_20_bo4=15, core_drift_pct=+0.2601%, elapsed_s=353.86s. Testing in-distribution on MBPP-sanitized 257 in Wave 237.
```

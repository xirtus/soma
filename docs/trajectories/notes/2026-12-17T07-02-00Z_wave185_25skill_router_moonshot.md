# 2026-12-17T07-02-00Z_wave185_25skill_router_moonshot

- **Timestamp:** `2026-12-17T07-02-00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave185_25skill_router_moonshot.py /tmp/wave185_router_results.json soma-next/moonshot/wave185_router_results.json` (repaired=False)

## Task
MB-345: 25-Way Router Moonshot comparing Ridge, Dual-View TF-IDF, Last-Hidden State, and Hybrid Ensemble on 258 unseen tasks

## Context
Repo: xirtus/soma, module: soma-next/moonshot/experiment_wave185_25skill_router_moonshot.py, hardware: Tesla T4

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Benchmarked 4 routing architectures in 27.76s on Tesla T4. Discovered that standalone 2-layer MLP overfit the 8-shot-per-arm training set (93.02% in W184), whereas Ridge baseline hit 96.51% (249/258) and Dual-View TF-IDF + Mean Emb Ridge hit 96.90% (250/258).
**Action:**
```
soma_colab_runner.py experiment_wave185_25skill_router_moonshot.py /tmp/wave185_router_results.json soma-next/moonshot/wave185_router_results.json
```
**Observation:**
```
ridge_baseline=249/258 (96.51%), dual_tfidf_ridge=250/258 (96.90%), last_hidden_dual_ridge=250/258 (96.90%), hybrid_ensemble=250/258 (96.90%), user_only_last_hidden=218/258 (84.50%), elapsed=27.76s, verdict=KILL (<98% gate)
```

## Verifier Notes
Crucial finding: Dual-View TF-IDF Ridge hits 96.90% (250/258) in <1s vs 93.02% for 2-layer MLP; plugging Dual-View TF-IDF Ridge + per-arm DoRA alpha into SOMA v2.4 Wave 186.

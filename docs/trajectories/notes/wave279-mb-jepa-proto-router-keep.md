# wave279-mb-jepa-proto-router-keep

- **Timestamp:** `2026-12-18T03:54:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-jepa-routing`
- **Verifier:** `PASS` via `hybrid_or_proto_top1 > tfidf_top1 + 1.0% AND elapsed_s <= 300` (repaired=False)

## Task
Wave 279 (MB_JEPA_PROTO): Test 360-JEPA-P Prototype-CE (K=256, iBOT centering m=0.95) vs 3-view TF-IDF Ridge on oracle-free 41-skill / 418-task routing.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Trained a 360-JEPA-P prototype head (d=1536->2048->256, EMA 0.996, iBOT centering 0.95, tau_T=0.04, tau_S=0.1) on frozen 1.5B hidden states and evaluated 41-way routing without system prompt oracle.
**Action:**
```
soma_colab_runner.py experiment_wave279_jepa_proto_router.py /tmp/wave279_jepa_proto_results.json wave279_jepa_proto_results.json
```
**Observation:**
```
TF-IDF Full=98.09%, TF-IDF User-Only=72.73%, Raw Hidden=61.72%, JEPA-P=35.41%, Hybrid (TF-IDF + JEPA-P + Hidden)=73.92% (+1.20pp), verdict KEEP, 20.76s.
```

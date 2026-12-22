# 2026-12-18T23-41-00Z_wave319_big_model_scaling

- **Timestamp:** `2026-12-18T23:41:00Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `soma_colab_runner experiment_wave319_big_model_scaling.py -> wave319_bigmodel_results.json: all 3 planned NF4 models complete without OOM and 14B/32B Bo4 >= 7B baseline` (repaired=False)

## Task
Wave 319 (A100-80GB big-model scaling): benchmark Qwen2.5-Coder 7B/14B/32B NF4 on the same 30 unseen vec_c99 + dsu_graph_c99 + arena_alloc_c99 tasks as the Wave 317 SOMA-v4.7 duel, with peak VRAM and nvidia-smi Joule metering.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab dedicated session deepseek-gpu-rsi, NVIDIA L4 22.03 GB. A100-80GB and standard A100 allocation attempts returned 503, so the tiered L4 fallback was used; 14B ran batch 5 and 32B ran batch 1.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read the last agent's post-Wave-219 keeps and 7B duel, then targeted the missing 14B/32B branch from the Wave 307 scaling study. Built a GPU-tiered NF4 evaluation with chunked batching for 32B.
**Action:**
```
Wrote soma-next/moonshot/experiment_wave319_big_model_scaling.py and seeded the dedicated L4 session. A100-80GB allocation returned HTTP 503; L4 allocation succeeded (22.03 GB VRAM).
```
**Observation:**
```
SEED_EXTRACTED 730 python files; GPU NVIDIA L4 vram_gb 22.03.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Run the three-model scaling sweep and measure accuracy, VRAM, time, and Joules on identical unseen tasks.
**Action:**
```
PYTHONPATH=.soma-colab-runtime SOMA_COLAB_SESSION=deepseek-gpu-rsi python3 soma-next/moonshot/soma_colab_runner.py soma-next/moonshot/experiment_wave319_big_model_scaling.py /tmp/wave319_bigmodel_results.json soma-next/moonshot/wave319_bigmodel_results.json
```
**Observation:**
```
KEEP in 1321.18s. 7B NF4: 29/30 Bo4, 25/30 greedy, 5.81 GB eval peak, 3314.2 J, 0.875 pass/100J. 14B NF4: 30/30 Bo4, 28/30 greedy, 10.20 GB peak, 8780.2 J, 0.342 pass/100J. 32B NF4: 30/30 Bo4, 29/30 greedy, 19.64 GB peak, 23167.5 J, 0.129 pass/100J. 32B loaded in 612.31s at 19.52 GB and ran with chunk_size=1.
```

## Verifier Notes
KEEP. 14B gained 1 Bo4 task over 7B (29->30/30); 14B and 32B tied at 30/30 Bo4, while 32B needed about 2.64x the Joules of 14B. The expected 7B->14B->32B VRAM scaling was 5.81->10.20->19.64 GB. A100-80GB remains the preferred next allocation but was unavailable (HTTP 503); results establish the large-model scaling curve on L4.
